#-------------------------------------------------------------------------------
# elftools: elf/streaming.py
#
# Bounded streaming entry point for ELF data arriving from a non-seekable
# binary stream (a pipe, a socket, ...).
#
# The regular ELFFile parser needs a seekable stream: its constructor seeks to
# the end to learn the file length, and parsing jumps between the ELF header,
# the section/segment header tables and section data at arbitrary offsets.
# A pipe cannot satisfy those seeks.
#
# BoundedSpoolStream consumes a sequential source in fixed-size chunks and
# retains every byte in a seekable spool: the first ``max_memory`` bytes live
# in memory and anything larger spills to a named temporary file. Memory usage
# is therefore bounded independently of the input size, while the spool is
# byte-for-byte identical to the source. The unchanged ELFFile parser runs on
# the spool, so its results are identical to parsing a seekable file.
#
# The high-level helpers :func:`open_stream` and :func:`from_stream` own the
# spool and guarantee that the temporary file is removed on success, on parse
# errors and on cancellation (any exception propagating through the context
# manager).
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import io
import os
import tempfile
from contextlib import contextmanager, suppress
from typing import IO, TYPE_CHECKING

from ..common.exceptions import ELFParseError
from .elffile import ELFFile

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

__all__ = [
    'DEFAULT_CHUNK_SIZE',
    'DEFAULT_MAX_IN_MEMORY',
    'TEMP_FILE_PREFIX',
    'BoundedSpoolStream',
    'SpooledStream',
    'StreamingELFFile',
    'from_stream',
    'open_stream',
    'parse_stream',
]

#: Number of bytes pulled from the source per read and written per spool write.
DEFAULT_CHUNK_SIZE = 1 << 20  # 1 MiB

#: Maximum number of spooled bytes kept in memory before spilling to disk.
DEFAULT_MAX_IN_MEMORY = 8 << 20  # 8 MiB

#: Prefix of the temporary spool file names (used for leak diagnostics/tests).
TEMP_FILE_PREFIX = 'pyelftools-stream-'


class BoundedSpoolStream(io.BufferedIOBase, IO[bytes]):
    """ A seekable binary stream backed by a sequentially consumed source.

        The source is read in chunks by :meth:`spool_all` (or transparently,
        when a seek/read goes past the bytes already spooled). All consumed
        bytes are retained in the spool, so the stream supports arbitrary
        forward and backward seeks exactly like an ordinary binary file; a
        forward jump by the parser never discards unread-but-needed data.

        The spool uses an in-memory ``bytearray`` up to ``max_memory`` bytes;
        once that threshold is crossed it spills to a named temporary file
        created with :func:`tempfile.mkstemp` in ``temp_dir``. The temporary
        file is unlinked when :meth:`close` runs (and the object is idempotent
        under repeated closes).

        ``close_source`` controls whether closing the spool also closes the
        wrapped source stream. The high-level entry points leave this at its
        default (``True``), transferring ownership of the source to the
        returned ELFFile, matching :class:`ELFFile`'s ownership convention.
    """

    def __init__(
        self,
        source: IO[bytes],
        *,
        max_memory: int = DEFAULT_MAX_IN_MEMORY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        temp_dir: str | os.PathLike[str] | None = None,
        prefix: str = TEMP_FILE_PREFIX,
        close_source: bool = True,
    ) -> None:
        # Initialize all state before validating arguments: if validation
        # raises, the IOBase finalizer may still call close() on the object.
        self._source: IO[bytes] | None = source
        self._chunk_size = chunk_size
        self._max_memory = max_memory
        self._temp_dir = temp_dir
        self._prefix = prefix
        self._close_source = close_source

        self._pos = 0
        self._size = 0
        self._closed = False
        self._drained = False

        # Tier 1: in-memory spool. Set to None after spilling.
        self._memory: bytearray | None = bytearray()

        # Tier 2: spilled named temporary file (None while fully in memory).
        self._spool_file: IO[bytes] | None = None
        self._temp_path: str | None = None

        if not isinstance(max_memory, int) or isinstance(max_memory, bool) or max_memory < 0:
            raise ValueError('max_memory must be a non-negative int')
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size <= 0:
            raise ValueError('chunk_size must be a positive int')

    #------------------------------------------------------------------ props

    @property
    def spooled_size(self) -> int:
        """ Total number of bytes currently held in the spool. """
        return self._size

    @property
    def temp_path(self) -> str | None:
        """ Path of the spilled temporary file, or None if still in memory. """
        return self._temp_path

    @property
    def in_memory(self) -> bool:
        """ True while the whole spool resides in memory. """
        return self._spool_file is None

    #------------------------------------------------------------- ingestion

    def spool_all(self) -> int:
        """ Consume the source until EOF and retain every byte.

            Returns the total spooled size. Idempotent: a second call returns
            the cached size without touching the source again.
        """
        self._check_open()
        if self._drained:
            return self._size

        while True:
            chunk = self._source_read(self._chunk_size)
            if not chunk:
                break
            self._append(chunk)

        self._drained = True
        if self._spool_file is not None:
            self._spool_file.flush()
        return self._size

    def _source_read(self, size: int) -> bytes:
        assert self._source is not None
        try:
            chunk = self._source.read(size)
        except BaseException:
            # A failure while pulling from the source (including cancellation
            # via KeyboardInterrupt) must not leave the spool/temp file behind.
            self.close()
            raise
        if chunk is None:
            return b''
        if not isinstance(chunk, (bytes, bytearray, memoryview)):
            self.close()
            raise ELFParseError(
                f'Stream source {type(self._source).__name__!r} returned '
                f'{type(chunk).__name__} instead of bytes at spool offset {self._size}')
        return bytes(chunk) if not isinstance(chunk, bytes) else chunk

    def _append(self, chunk: bytes) -> None:
        self._size += len(chunk)
        if self._spool_file is not None:
            self._spool_file.write(chunk)
            return

        assert self._memory is not None
        self._memory.extend(chunk)
        if len(self._memory) > self._max_memory:
            self._spill_to_disk()

    def _spill_to_disk(self) -> None:
        """ Move the in-memory spool into a named temporary file. """
        assert self._memory is not None
        fd, path = tempfile.mkstemp(
            prefix=self._prefix, suffix='.tmp', dir=self._temp_dir)
        try:
            # mkstemp returns an O_RDWR fd opened without O_TRUNC; the file is
            # freshly created and empty, so 'r+b' is the right mode.
            spool_file = os.fdopen(fd, 'r+b')
        except BaseException:
            os.close(fd)
            raise
        try:
            spool_file.write(self._memory)
            spool_file.flush()
        except BaseException:
            spool_file.close()
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        self._spool_file = spool_file
        self._temp_path = path
        # Release the in-memory tier (the bytearray may be large).
        self._memory = None

    #------------------------------------------------------- IOBase protocol

    def readable(self) -> bool:
        return not self._closed

    def writable(self) -> bool:
        return False

    def seekable(self) -> bool:
        return not self._closed

    def tell(self) -> int:
        self._check_open()
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        self._check_open()
        if not isinstance(offset, int):
            raise TypeError(f'offset must be an int, got {type(offset).__name__}')

        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            # The end position is only known after the source is fully spooled.
            self.spool_all()
            target = self._size + offset
        else:
            raise ValueError(f'Invalid seek whence value: {whence}')

        if target < 0:
            raise ValueError(f'Cannot seek to negative absolute offset {target}')

        # A jump beyond the bytes currently spooled pulls the rest of the
        # source in first, so the requested range can never be lost.
        if target > self._size and not self._drained:
            self.spool_all()

        self._pos = target
        return target

    def read(self, size: int | None = -1) -> bytes:
        self._check_open()
        if size is None or size < 0:
            size = max(0, self._size - self._pos)
        if size == 0:
            return b''

        end = self._pos + size
        if end > self._size and not self._drained:
            self.spool_all()

        if self._pos >= self._size:
            return b''

        want = min(size, self._size - self._pos)
        if self._spool_file is not None:
            # The backing file has its own position; always position it at the
            # logical spool offset so external use of the file object cannot
            # desynchronize us.
            self._spool_file.seek(self._pos)
            data = self._spool_file.read(want)
        else:
            assert self._memory is not None
            data = bytes(self._memory[self._pos:self._pos + want])

        self._pos += len(data)
        return data

    def close(self) -> None:
        """ Close the spool and remove its temporary file. Idempotent. """
        if self._closed:
            return
        self._closed = True

        try:
            if self._spool_file is not None:
                try:
                    self._spool_file.close()
                finally:
                    self._spool_file = None

            if self._temp_path is not None:
                path = self._temp_path
                self._temp_path = None
                # Cleanup is best-effort: a missing file is the common case
                # after an explicit unlink, and any other unlink failure must
                # not mask the exception/cancellation that triggered close.
                with suppress(OSError):
                    os.unlink(path)
        finally:
            self._memory = None
            source = self._source
            self._source = None
            if self._close_source and source is not None:
                with suppress(OSError):
                    source.close()

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError('I/O operation on closed BoundedSpoolStream')

    def __repr__(self) -> str:
        backing = 'memory' if self._spool_file is None else f'file:{self._temp_path}'
        return (f'<{type(self).__name__} size={self._size} pos={self._pos} '
                f'backing={backing} closed={self._closed}>')


# Descriptive alias for callers that prefer the "spooled stream" name.
SpooledStream = BoundedSpoolStream


class StreamingELFFile(ELFFile):
    """ An :class:`ELFFile` that accepts a possibly non-seekable stream.

        The source is always passed through a :class:`BoundedSpoolStream`
        before the regular ELF parsing machinery runs, so pipe/socket input is
        supported without changing any ELFFile behavior. The returned object
        is a full ELFFile: headers, sections, segments, symbols and DWARF
        information are all accessed through the same API as for a seekable
        file.

        The streaming ELF owns the spool (and, by default, the source stream);
        close it with :meth:`close` or use it as a context manager to release
        the memory/temporary file. If construction fails, the spool and its
        temporary file are cleaned up automatically.
    """

    def __init__(
        self,
        stream: IO[bytes],
        stream_loader: Callable[[str], IO[bytes]] | None = None,
        *,
        max_memory: int = DEFAULT_MAX_IN_MEMORY,
        chunk_size: int = DEFAULT_CHUNK_SIZE,
        temp_dir: str | os.PathLike[str] | None = None,
        prefix: str = TEMP_FILE_PREFIX,
        close_source: bool = True,
    ) -> None:
        self._spool = BoundedSpoolStream(
            stream,
            max_memory=max_memory,
            chunk_size=chunk_size,
            temp_dir=temp_dir,
            prefix=prefix,
            close_source=close_source,
        )
        try:
            self._spool.spool_all()
            super().__init__(self._spool, stream_loader)
        except BaseException:
            self._spool.close()
            raise

    @property
    def spool(self) -> BoundedSpoolStream:
        """ The bounded spool backing this ELF file. """
        return self._spool


def from_stream(
    source: IO[bytes],
    stream_loader: Callable[[str], IO[bytes]] | None = None,
    *,
    max_memory: int = DEFAULT_MAX_IN_MEMORY,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    temp_dir: str | os.PathLike[str] | None = None,
    prefix: str = TEMP_FILE_PREFIX,
    close_source: bool = True,
) -> ELFFile:
    """ Create an :class:`ELFFile` from a binary stream that may be unseekable.

        The source is spooled through :class:`BoundedSpoolStream` (bounded
        memory, temporary-file spill for large inputs) and the ordinary
        ELFFile parser runs over the spool. The returned ELFFile owns the
        spool; call ``elf.close()`` (or use ``elf`` as a context manager) to
        release it and remove any temporary file.

        If spooling or ELF header parsing fails, the spool/temp file is closed
        and removed before the exception propagates.
    """
    spool = BoundedSpoolStream(
        source,
        max_memory=max_memory,
        chunk_size=chunk_size,
        temp_dir=temp_dir,
        prefix=prefix,
        close_source=close_source,
    )
    try:
        spool.spool_all()
        return ELFFile(spool, stream_loader)
    except BaseException:
        spool.close()
        raise


# Alias for callers that think of the entry as "parse a streaming source".
parse_stream = from_stream


@contextmanager
def open_stream(
    source: IO[bytes],
    stream_loader: Callable[[str], IO[bytes]] | None = None,
    *,
    max_memory: int = DEFAULT_MAX_IN_MEMORY,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    temp_dir: str | os.PathLike[str] | None = None,
    prefix: str = TEMP_FILE_PREFIX,
    close_source: bool = True,
) -> Generator[ELFFile, None, None]:
    """ Context-manager entry point for bounded streaming ELF parsing.

        Yields a regular :class:`ELFFile` parsed from ``source`` (which may be a
        pipe or any other non-seekable binary stream). All existing ELFFile
        methods work unchanged. On normal exit, on a parse error, or on
        cancellation (any ``BaseException``, including ``KeyboardInterrupt``),
        the spool is closed and the temporary file is removed.

        Example::

            with open_stream(sys.stdin.buffer) as elf:
                for section in elf.iter_sections():
                    ...
    """
    elf = from_stream(
        source,
        stream_loader=stream_loader,
        max_memory=max_memory,
        chunk_size=chunk_size,
        temp_dir=temp_dir,
        prefix=prefix,
        close_source=close_source,
    )
    try:
        yield elf
    finally:
        elf.close()
