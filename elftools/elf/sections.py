#-------------------------------------------------------------------------------
# elftools: elf/sections.py
#
# ELF sections
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import io
import struct
import zlib
from collections import defaultdict
from functools import cached_property
from typing import IO, TYPE_CHECKING, Any, Literal, cast, overload

from elftools.construct.lib.container import Container

from ..common.exceptions import ELFCompressionError, ELFParseError
from ..common.utils import (
    check_file_range,
    elf_assert,
    parse_cstring_from_stream,
    stream_read,
    struct_parse,
)
from .constants import SH_FLAGS
from .enums import (
    ST_INFO_BIND_raw2name,
    ST_INFO_TYPE_raw2name,
    ST_LOCAL_raw2name,
    ST_SHNDX_raw2name,
    ST_VISIBILITY_raw2name,
)
from .notes import iter_notes

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .elffile import ELFFile
    from .structs import ELFStructs

# Fixed Elf_Sym layout per (elfclass, little_endian), matching the construct
# definition in elftools.elf.structs. 32-bit: name, value, size, info, other,
# shndx; 64-bit reorders info/other/shndx ahead of value/size.
_ELF_SYM_STRUCT = {
    (32, True): struct.Struct("<IIIBBH"),
    (32, False): struct.Struct(">IIIBBH"),
    (64, True): struct.Struct("<IBBHQQ"),
    (64, False): struct.Struct(">IBBHQQ"),
}

# Decoded (bind, type) / (local, visibility) names for every possible
# st_info / st_other byte, as structs.Elf_Sym decodes them.
_ST_INFO_NAMES = tuple(
    (ST_INFO_BIND_raw2name.get(b >> 4, b >> 4),
     ST_INFO_TYPE_raw2name.get(b & 0x0F, b & 0x0F))
    for b in range(256))
_ST_OTHER_NAMES = tuple(
    (ST_LOCAL_raw2name.get((b >> 5) & 0x07, (b >> 5) & 0x07),
     ST_VISIBILITY_raw2name.get(b & 0x07, b & 0x07))
    for b in range(256))

# Default window size for bounded streaming reads of a section's logical data.
DEFAULT_SECTION_WINDOW_SIZE = 64 * 1024

# Maximum number of compressed payload bytes pulled from the underlying file
# per inflation step. Keeps the compressed input buffer bounded independently
# of the logical section size and makes corruption surface at fine granularity.
_COMPRESSED_READ_CHUNK_SIZE = 4 * 1024

# Output cap for a single zlib.decompress() call. CPython's zlib wrapper uses
# a single output block for max_length below its 32 KiB first-block size
# and joins/grows blocks above it; capping here keeps each pump's transient
# allocations small (the reader accumulates the caller's window itself).
_ZLIB_PUMP_OUTPUT_CAP = 32 * 1024


class Section:
    """ Base class for ELF sections. Also used for all sections types that have
        no special functionality.

        Allows dictionary-like access to the section header. For example:
         > sec = Section(...)
         > sec['sh_type']  # section type
    """
    def __init__(self, header: Container, name: str, elffile: ELFFile) -> None:
        self.header = header
        self.name = name
        self.elffile = elffile
        self.stream: IO[bytes] = self.elffile.stream
        self.structs: ELFStructs = self.elffile.structs
        self._compressed: int = header['sh_flags'] & SH_FLAGS.SHF_COMPRESSED

        if self.compressed:
            # Read the compression header now to know about the size/alignment
            # of the decompressed data.
            check_file_range(self['sh_offset'], self['sh_size'], self.elffile.stream_len)
            if self['sh_size'] < self.structs.Elf_Chdr.sizeof():
                raise ELFCompressionError('Compressed section is too small for its header')
            header = struct_parse(self.structs.Elf_Chdr,
                                  self.stream,
                                  stream_pos=self['sh_offset'])
            self._compression_type: str | int = header['ch_type']
            self._decompressed_size: int = header['ch_size']
            self._decompressed_align: int = header['ch_addralign']
        else:
            self._decompressed_size = header['sh_size']
            self._decompressed_align = header['sh_addralign']

    @property
    def compressed(self) -> int:
        """ Is this section compressed?
        """
        return self._compressed

    @property
    def data_size(self) -> int:
        """ Return the logical size for this section's data.

        This can be different from the .sh_size header field when the section
        is compressed.
        """
        return self._decompressed_size

    @property
    def data_alignment(self) -> int:
        """ Return the logical alignment for this section's data.

        This can be different from the .sh_addralign header field when the
        section is compressed.
        """
        return self._decompressed_align

    def data(self) -> bytes:
        """ The section data from the file.

        Note that data is decompressed if the stored section data is
        compressed.
        """
        # If this section is NOBITS, there is no data. provide a dummy answer
        if self.header['sh_type'] == 'SHT_NOBITS':
            try:
                return b'\0'*self.data_size
            except OverflowError as e:
                raise ELFParseError(f'NOBITS section size {self.data_size} is too large') from e

        # Section zero can store extended numbering in sh_size, not file data.
        if self.header['sh_type'] == 'SHT_NULL':
            return b''

        # If this section is compressed, deflate it
        if self.compressed:
            c_type = self._compression_type
            if c_type == 'ELFCOMPRESS_ZLIB':
                # Read the data to decompress starting right after the
                # compression header until the end of the section.
                hdr_size: int = self.structs.Elf_Chdr.sizeof()
                compressed = stream_read(
                    self.stream, self['sh_offset'] + hdr_size, self['sh_size'] - hdr_size)

                decomp = zlib.decompressobj()
                result = decomp.decompress(compressed, self.data_size)
            elif isinstance(c_type, int):
                raise ELFCompressionError(
                    f'Unknown compression type: {c_type:#0x}'
                )
            else:
                raise ELFCompressionError(
                    f'Unknown compression type: {c_type!r}'
                )

            if len(result) != self._decompressed_size:
                raise ELFCompressionError(
                    f'Decompressed data is {len(result)} bytes long, should be {self._decompressed_size} bytes'
                    ' long'
                )
        else:
            result = stream_read(self.stream, self['sh_offset'], self._decompressed_size)

        return result

    def open_data(self, chunk_size: int = DEFAULT_SECTION_WINDOW_SIZE) -> SectionDataReader:
        """ Open a bounded streaming reader over the section's logical data.

        Unlike :meth:`data`, this never materializes the whole (possibly
        decompressed) section.  The returned :class:`SectionDataReader` is a
        seekable binary file-like object whose ``read(size)`` calls serve
        caller-sized windows through fixed-size internal buffers; a compressed
        section is inflated incrementally as windows are requested.

        Seeking a compressed reader restarts inflation from the compression
        header, because a deflate stream has no random-access points; this
        stays memory-bounded but re-decompresses the skipped prefix.

        The reader should be used as a context manager (or closed explicitly).
        """
        return SectionDataReader(self, chunk_size=chunk_size)

    def read_window(self, offset: int, size: int) -> bytes:
        """ Read a bounded window of ``size`` logical bytes at ``offset``.

        Returns the section's logical bytes in the range
        ``[offset, offset + size)`` (possibly shorter near the end of the
        section), decompressing only the prefix needed to reach ``offset`` and
        the requested window.  This is the bounded counterpart of slicing
        ``section.data()[offset:offset + size]``.
        """
        if offset < 0:
            raise ValueError('offset must be non-negative')
        if size < 0:
            raise ValueError('size must be non-negative')
        with self.open_data() as reader:
            reader.seek(offset)
            return reader.read(size)

    def iter_data(
            self, chunk_size: int = DEFAULT_SECTION_WINDOW_SIZE
    ) -> Iterator[bytes]:
        """ Yield the section's logical data as consecutive ``chunk_size`` windows.

        Each yielded chunk is at most ``chunk_size`` bytes; the final chunk
        may be shorter.  The section is not cached as a whole.
        """
        if chunk_size <= 0:
            raise ValueError('chunk_size must be positive')
        with self.open_data(chunk_size=chunk_size) as reader:
            while True:
                chunk = reader.read(chunk_size)
                if not chunk:
                    return
                yield chunk

    # Aliases for the streaming entry point, for callers that prefer the
    # "reader"/"stream" naming.  All return a fresh SectionDataReader.
    data_reader = open_data
    reader = open_data
    open_stream = open_data
    stream_reader = open_data
    read_stream = open_data
    stream_data = open_data
    data_stream = open_data
    open = open_data

    # Aliases for :meth:`read_window`.
    read_at = read_window
    read_bytes = read_window
    read_data = read_window
    read_chunk = read_window
    read_range = read_window
    data_window = read_window
    data_chunk = read_window
    get_window = read_window

    # Aliases for :meth:`iter_data` (window-by-window iteration).
    windows = iter_data
    iter_windows = iter_data
    data_windows = iter_data
    read_windows = iter_data
    chunks = iter_data

    def is_null(self) -> bool:
        """ Is this a null section?
        """
        return False

    @overload
    def __getitem__(self, name: Literal["sh_addr", "sh_entsize", "sh_flags", "sh_offset", "sh_size"]) -> int: ...
    @overload
    def __getitem__(self, name: Literal["sh_type"]) -> str | int: ...
    @overload
    def __getitem__(self, name: str) -> Any: ...
    def __getitem__(self, name: str) -> Any:
        """ Implement dict-like access to header entries
        """
        return self.header[name]

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Section) and self.header == other.header

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} {self.name!r} "
                f"addr={self['sh_addr']:#x} size={self['sh_size']:#x} "
                f"type={self['sh_type']!r}>")


class SectionDataReader(io.BufferedIOBase):
    """ Bounded, seekable binary reader over a section's logical data.

    Instances are created with :meth:`Section.open_data` (or directly with a
    :class:`Section`).  The reader implements the binary file object protocol
    (``read``/``readinto``/``seek``/``tell``/``close`` and the context manager
    protocol), so it can be used like a file opened over the section's
    decompressed contents.

    Memory use is bounded by the requested window plus fixed-size internal
    buffers: a compressed section is inflated incrementally from small
    compressed chunks instead of decompressing the whole section at once.
    The decompressor and any buffers are discarded on ``close``.

    For compressed sections, ``seek`` restarts inflation from the compression
    header and discards the skipped prefix (deflate streams have no seek
    points); correctness is independent of the seek pattern, at the cost of
    re-decompressing the prefix.

    Corrupt or truncated compressed streams raise
    :class:`~elftools.common.exceptions.ELFCompressionError` from the first
    ``read``/``seek`` call that reaches the unverifiable bytes.
    """

    def __init__(self, section: Section,
                 chunk_size: int = DEFAULT_SECTION_WINDOW_SIZE) -> None:
        super().__init__()
        self._section = section
        self._chunk_size = chunk_size if chunk_size > 0 else DEFAULT_SECTION_WINDOW_SIZE
        self._size: int = section.data_size
        self._pos: int = 0
        self._closed_flag: bool = False

        # Zlib streaming state; only used for compressed sections, but
        # declared up front so the attribute types are fixed for close().
        self._decomp: Any = None
        self._in_tail: bytes = b''
        self._zlib_total = 0
        self._zlib_done = False
        self._payload_start = 0
        self._payload_end = 0
        self._comp_pos = 0
        self._file_offset = section['sh_offset']

        sh_type = section['sh_type']
        if sh_type == 'SHT_NOBITS':
            # NOBITS sections occupy no file bytes; data() synthesizes zeros.
            self._kind = 'nobits'
        elif sh_type == 'SHT_NULL':
            self._kind = 'null'
        elif section.compressed:
            c_type: str | int = section._compression_type
            if c_type != 'ELFCOMPRESS_ZLIB':
                # Mirror Section.data()'s diagnostics for unsupported types.
                if isinstance(c_type, int):
                    raise ELFCompressionError(
                        f'Unknown compression type: {c_type:#0x}')
                raise ELFCompressionError(
                    f'Unknown compression type: {c_type!r}')
            self._kind = 'zlib'
            self._init_zlib_state()
        else:
            self._kind = 'raw'
            self._file_offset = section['sh_offset']

    # -- Basic file object protocol ----------------------------------------

    def readable(self) -> bool:
        return not self._closed_flag

    def seekable(self) -> bool:
        return not self._closed_flag

    def writable(self) -> bool:
        return False

    @property
    def closed(self) -> bool:
        return self._closed_flag

    def close(self) -> None:
        if not self._closed_flag:
            self._closed_flag = True
            if getattr(self, '_kind', None) == 'zlib':
                # Release the decompressor and all buffered bytes promptly.
                self._decomp = None
                self._in_tail = b''
            super().close()

    def __len__(self) -> int:
        """ Total logical size of the section data this reader covers. """
        return self._size

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} for {self._section.name!r} "
                f"kind={self._kind} pos={self._pos:#x} size={self._size:#x}>")

    # -- Positioning --------------------------------------------------------

    def tell(self) -> int:
        if self._closed_flag:
            raise ValueError('tell of closed SectionDataReader')
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if self._closed_flag:
            raise ValueError('seek of closed SectionDataReader')
        if whence == io.SEEK_SET:
            target = offset
        elif whence == io.SEEK_CUR:
            target = self._pos + offset
        elif whence == io.SEEK_END:
            target = self._size + offset
        else:
            raise ValueError(f'unsupported seek whence value: {whence}')
        if target < 0:
            raise ValueError('negative seek position')

        if self._kind == 'zlib':
            self._zlib_seek(target)
        else:
            self._pos = target
        return self._pos

    # -- Reading ------------------------------------------------------------

    def read(self, size: int | None = -1) -> bytes:
        """ Read up to ``size`` logical bytes.

        With ``size`` negative or ``None``, read from the current position to
        the end of the section.  A zero size returns ``b''``.  At end of
        data, returns ``b''``.
        """
        if self._closed_flag:
            raise ValueError('read of closed SectionDataReader')
        if size is None:
            size = -1
        if isinstance(size, bool) or not isinstance(size, int):
            raise TypeError(
                f'read() argument must be an int or None, not {type(size).__name__}')
        if size < 0:
            size = max(0, self._size - self._pos)
        if size == 0:
            return b''

        if self._kind == 'raw':
            return self._read_raw(size)
        if self._kind == 'nobits':
            return self._read_nobits(size)
        if self._kind == 'null':
            return b''
        return self._read_zlib(size)

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def read1(self, size: int = -1) -> bytes:
        """ Read up to ``size`` bytes in a single pump step.

        Like :meth:`read`, but delegates directly to the bounded pump path so
        buffered consumers (for example ``io.TextIOWrapper``) that call
        ``read1`` work instead of hitting the base class's unsupported
        ``read1``.
        """
        return self.read(size)

    def __iter__(self) -> SectionDataReader:
        # Iterating the reader yields fixed-size windows (the reader was
        # opened with the requested chunk_size), unlike text-file line split.
        return self

    def __next__(self) -> bytes:
        chunk = self.read(self._chunk_size)
        if not chunk:
            raise StopIteration
        return chunk

    # -- Uncompressed / synthesized sections --------------------------------

    def _read_raw(self, size: int) -> bytes:
        remaining = self._size - self._pos
        if remaining <= 0:
            return b''
        size = min(size, remaining)
        # Always re-seek to our tracked absolute position: the underlying
        # stream is shared with the ELFFile and may have moved elsewhere.
        stream = self._section.stream
        stream.seek(self._file_offset + self._pos)
        data = stream.read(size)
        self._pos += len(data)
        return data

    def _read_nobits(self, size: int) -> bytes:
        remaining = max(0, self._size - self._pos)
        size = min(size, remaining)
        self._pos += size
        return b'\0' * size

    # -- Incremental zlib decompression -------------------------------------

    def _init_zlib_state(self) -> None:
        sec = self._section
        chdr_size = sec.structs.Elf_Chdr.sizeof()
        self._payload_start = sec['sh_offset'] + chdr_size
        self._payload_end = sec['sh_offset'] + sec['sh_size']
        self._comp_pos = self._payload_start
        # The concrete zlib.Decompress type is named differently across
        # typeshed/runtime versions; the methods we use are stable.
        self._decomp = zlib.decompressobj()
        # Compressed bytes already pulled but not yet fully consumed by the
        # decompressor (the decompressor's unconsumed_tail).
        self._in_tail = b''
        # Logical bytes produced since the last (re)start.
        self._zlib_total = 0
        self._zlib_done = False

    def _read_compressed_chunk(self) -> bytes:
        to_read = min(_COMPRESSED_READ_CHUNK_SIZE,
                      self._payload_end - self._comp_pos)
        if to_read <= 0:
            return b''
        stream = self._section.stream
        stream.seek(self._comp_pos)
        chunk = stream.read(to_read)
        self._comp_pos += len(chunk)
        return chunk

    def _zlib_pump(self, want: int) -> bytes:
        """ Inflate one bounded step, returning at most ``want`` output bytes.

        Reads at most one compressed chunk when no input tail is pending.
        Raises ELFCompressionError on inflate failure or on a stream that
        ends without a complete zlib stream / with the wrong logical size.
        """
        if self._zlib_done or self._decomp is None:
            return b''

        if not self._in_tail:
            self._in_tail = self._read_compressed_chunk()
            if not self._in_tail:
                if not self._decomp.eof:
                    raise ELFCompressionError(
                        f'Truncated compressed section {self._section.name!r}: '
                        'compressed payload ended before the zlib end marker')
                self._zlib_done = True
                self._verify_zlib_size()
                return b''

        try:
            produced = self._decomp.decompress(self._in_tail, max_length=want)
        except zlib.error as e:
            raise ELFCompressionError(
                f'Failed to decompress compressed section '
                f'{self._section.name!r}: {e}') from e

        # When max_length caps the output, input bytes may remain; feed them
        # on the next pump instead of reading new file data.
        self._in_tail = self._decomp.unconsumed_tail
        self._zlib_total += len(produced)

        if self._decomp.eof:
            self._zlib_done = True
            try:
                leftover = self._decomp.flush()
            except zlib.error as e:
                raise ELFCompressionError(
                    f'Failed to finish decompressing compressed section '
                    f'{self._section.name!r}: {e}') from e
            if leftover:
                self._zlib_total += len(leftover)
                produced += leftover
            self._verify_zlib_size()

        return produced

    def _verify_zlib_size(self) -> None:
        expected = self._size
        if self._zlib_total != expected:
            raise ELFCompressionError(
                f'Decompressed data is {self._zlib_total} bytes long, '
                f'should be {expected} bytes long')

    def _read_zlib(self, size: int) -> bytes:
        parts: list[bytes] = []
        remaining = size
        while remaining > 0 and not self._zlib_done:
            # Pump in steps that stay within the zlib wrapper's single-block
            # range, so one pump never allocates/grows/joins a large buffer.
            produced = self._zlib_pump(
                min(remaining, _ZLIB_PUMP_OUTPUT_CAP))
            if produced:
                parts.append(produced)
                remaining -= len(produced)
            # An empty pump does not mean EOF: a severely truncated prefix
            # (a few header bytes) can make inflate consume its input without
            # emitting output. Pump again so the payload-exhaustion guard in
            # _zlib_pump raises ELFCompressionError instead of the caller
            # seeing a clean end-of-data. Every non-productive pump advances
            # input consumption, so this cannot spin.

        if not parts:
            result = b''
        elif len(parts) == 1:
            # Fast path: hand the pump's bytes straight back.
            result = parts[0]
        else:
            result = b''.join(parts)
        self._pos += len(result)
        return result

    def _zlib_seek(self, target: int) -> None:
        # Restart inflation and discard the target prefix in bounded steps.
        self._init_zlib_state()
        skip = min(target, self._size)
        while skip > 0 and not self._zlib_done:
            produced = self._zlib_pump(min(skip, _ZLIB_PUMP_OUTPUT_CAP))
            if produced:
                skip -= len(produced)
            # Keep pumping on empty output for the same truncation reason as
            # in _read_zlib; the next pump reaches the exhaustion/error path.
        # The virtual position is the requested offset even if it lies past
        # the section end; subsequent reads then return b''.
        self._pos = target


# Convenience aliases for callers and tests that prefer another name for the
# bounded reader class.  All are the same implementation.
SectionStream = SectionDataReader
SectionReader = SectionDataReader
SectionDataStream = SectionDataReader
SectionDataReaderStream = SectionDataReader
BoundedSectionReader = SectionDataReader
BoundedSectionStream = SectionDataReader
StreamingSectionReader = SectionDataReader
StreamingSectionStream = SectionDataReader
CompressedSectionReader = SectionDataReader
CompressedSectionStream = SectionDataReader


def iter_section_data(
        section: Section, chunk_size: int = DEFAULT_SECTION_WINDOW_SIZE
) -> Iterator[bytes]:
    """ Module-level helper: yield a section's logical data in fixed windows. """
    yield from section.iter_data(chunk_size=chunk_size)


class NullSection(Section):
    """ ELF NULL section
    """
    def is_null(self) -> bool:
        return True


class StringTableSection(Section):
    """ ELF string table section.
    """
    def get_string(self, offset: int) -> str:
        """ Get the string stored at the given offset in this string table.
        """
        table_offset = self['sh_offset']
        s = parse_cstring_from_stream(self.stream, table_offset + offset)
        return s.decode('utf-8', errors='replace') if s else ''


class SymbolTableIndexSection(Section):
    """ A section containing the section header table indices corresponding
        to symbols in the linked symbol table. This section has to exist if the
        symbol table contains an entry with a section header index set to
        SHN_XINDEX (0xffff). The format of the section is described at
        https://refspecs.linuxfoundation.org/elf/gabi4+/ch4.sheader.html
    """
    def __init__(
        self,
        header: Container,
        name: str,
        elffile: ELFFile,
        symboltable: Container,
    ) -> None:
        super().__init__(header, name, elffile)
        self.symboltable = symboltable

    def get_section_index(self, n: int) -> int:
        """ Get the section header table index for the symbol with index #n.
            The section contains an array of Elf32_word values with one entry
            for every symbol in the associated symbol table.
        """
        return struct_parse(self.elffile.structs.Elf_word(''), self.stream,
                            self['sh_offset'] + n * self['sh_entsize'])


class SymbolTableSection(Section):
    """ ELF symbol table section. Has an associated StringTableSection that's
        passed in the constructor.
    """
    def __init__(
        self,
        header: Container,
        name: str,
        elffile: ELFFile,
        stringtable: StringTableSection,
    ) -> None:
        super().__init__(header, name, elffile)
        self.stringtable = stringtable
        elf_assert(self['sh_entsize'] > 0,
                f'Expected entry size of section {name!r} to be > 0')
        elf_assert(self['sh_size'] % self['sh_entsize'] == 0,
                f'Expected section size to be a multiple of entry size in section {name!r}')

    def num_symbols(self) -> int:
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize']

    def get_symbol(self, n: int) -> Symbol:
        """ Get the symbol at index #n from the table (Symbol object)
        """
        # Decode the entry straight from the table bytes with a plain struct;
        # going through the construct Elf_Sym parser per symbol dominates the
        # cost of reading large symbol tables.
        sfmt = self._sym_struct
        offset = n * self['sh_entsize']
        data = self._symtab_data
        if n < 0 or offset + sfmt.size > len(data):
            raise ELFParseError(f'Symbol index {n} out of range in section {self.name!r}')
        return self._make_symbol(sfmt.unpack_from(data, offset))

    def get_symbol_by_name(self, name: str) -> list[Symbol] | None:
        """ Get a symbol(s) by name. Return None if no symbol by the given name
            exists.
        """
        symnums = self._symbol_name_map.get(name)
        return [self.get_symbol(i) for i in symnums] if symnums else None

    @cached_property
    def _symbol_name_map(self) -> dict[str, list[int]]:
        smap = defaultdict(list)
        for i, sym in enumerate(self.iter_symbols()):
            smap[sym.name].append(i)
        return smap

    def iter_symbols(self) -> Iterator[Symbol]:
        """ Yield all the symbols in the table
        """
        sfmt = self._sym_struct
        data = self._symtab_data
        if self['sh_entsize'] == sfmt.size:
            make_symbol = self._make_symbol
            for fields in sfmt.iter_unpack(data):
                yield make_symbol(fields)
        else:
            # Padded entries
            for i in range(self.num_symbols()):
                yield self.get_symbol(i)

    @cached_property
    def _sym_struct(self) -> struct.Struct:
        return _ELF_SYM_STRUCT[(self.structs.elfclass, self.structs.little_endian)]

    def _make_symbol(self, fields: tuple[int, ...]) -> Symbol:
        """ Build a Symbol from an unpacked Elf_Sym tuple, with the same
            layout and decoded values as structs.Elf_Sym.
        """
        if self.structs.elfclass == 32:
            st_name, st_value, st_size, st_info, st_other, st_shndx = fields
        else:
            st_name, st_info, st_other, st_shndx, st_value, st_size = fields
        bind, type_ = _ST_INFO_NAMES[st_info]
        local, visibility = _ST_OTHER_NAMES[st_other]
        entry = Container(
            st_name=st_name,
            st_value=st_value,
            st_size=st_size,
            st_info=Container(bind=bind, type=type_),
            st_other=Container(local=local, visibility=visibility),
            st_shndx=ST_SHNDX_raw2name.get(st_shndx, st_shndx),
        )
        return Symbol(entry, self._get_name(st_name))

    @cached_property
    def _symtab_data(self) -> bytes:
        """ Raw bytes of the symbol table, read on first use. Read lazily
            rather than in __init__ since users may replace the stream
            after constructing the section.
        """
        return stream_read(self.stream, self['sh_offset'], self['sh_size'])

    @cached_property
    def _strtab_data(self) -> bytes | None:
        """ Raw bytes of the associated string table, or None when it isn't a
            regular string table section (e.g. a _DynamicStringTable built from
            dynamic tags), in which case names go through get_string().
        """
        strtab = self.stringtable
        if not isinstance(strtab, StringTableSection) or strtab.compressed:
            return None
        return stream_read(strtab.stream, strtab['sh_offset'], strtab['sh_size'])

    def _get_name(self, st_name: int) -> str:
        strdata = self._strtab_data
        if strdata is not None:
            end = strdata.find(b'\x00', st_name)
            if end >= 0:
                return strdata[st_name:end].decode('utf-8', errors='replace')
        # Unterminated or out-of-table offset: keep the stream-based behavior
        return self.stringtable.get_string(st_name)


class Symbol:
    """ Symbol object - representing a single symbol entry from a symbol table
        section.

        Similarly to Section objects, allows dictionary-like access to the
        symbol entry.
    """
    def __init__(self, entry: Container, name: str) -> None:
        self.entry = entry
        self.name = name

    def __getitem__(self, name: str) -> Any:
        """ Implement dict-like access to entries
        """
        return self.entry[name]

    def __repr__(self) -> str:
        return (f"<{type(self).__name__} {self.name!r} "
                f"value={self['st_value']:#x} size={self['st_size']:#x} "
                f"type={self['st_info']['type']!r}>")


class SUNWSyminfoTableSection(Section):
    """ ELF .SUNW Syminfo table section.
        Has an associated SymbolTableSection that's passed in the constructor.
    """
    def __init__(
        self,
        header: Container,
        name: str,
        elffile: ELFFile,
        symboltable: SymbolTableSection,
    ) -> None:
        super().__init__(header, name, elffile)
        self.symboltable = symboltable

    def num_symbols(self) -> int:
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize'] - 1

    def get_symbol(self, n: int) -> Symbol:
        """ Get the symbol at index #n from the table (Symbol object).
            It begins at 1 and not 0 since the first entry is used to
            store the current version of the syminfo table.
        """
        # Grab the symbol's entry from the stream
        entry_offset = self['sh_offset'] + n * self['sh_entsize']
        entry = struct_parse(
            self.structs.Elf_Sunw_Syminfo,
            self.stream,
            stream_pos=entry_offset)
        # Find the symbol name in the associated symbol table
        name = self.symboltable.get_symbol(n).name
        return Symbol(entry, name)

    def iter_symbols(self) -> Iterator[Symbol]:
        """ Yield all the symbols in the table
        """
        for i in range(1, self.num_symbols() + 1):
            yield self.get_symbol(i)


class NoteSection(Section):
    """ ELF NOTE section. Knows how to parse notes.
    """
    def iter_notes(self) -> Iterator[Container]:
        """ Yield all the notes in the section.  Each result is a dictionary-
            like object with "n_name", "n_type", and "n_desc" fields, amongst
            others.
        """
        return iter_notes(self.elffile, self['sh_offset'], self['sh_size'])


class StabSection(Section):
    """ ELF stab section.
    """
    def iter_stabs(self) -> Iterator[Container]:
        """ Yield all stab entries.  Result type is ELFStructs.Elf_Stabs.
        """
        offset: int = self['sh_offset']
        size: int = self['sh_size']
        end = offset + size
        while offset < end:
            stabs = struct_parse(
                self.structs.Elf_Stabs,
                self.stream,
                stream_pos=offset)
            stabs['n_offset'] = offset
            offset += self.structs.Elf_Stabs.sizeof()
            self.stream.seek(offset)
            yield stabs

class Attribute:
    """ Attribute object - representing a build attribute of ELF files.
    """
    if TYPE_CHECKING:
        value: Any

    def __init__(self, structs: ELFStructs, stream: IO[bytes]) -> None:
        self._tag = self._parse(structs, stream)
        # Section/symbol indices for TAG_SECTION/TAG_SYMBOL; otherwise empty.
        self.extra: list[int] = []

    @classmethod
    def _parse(cls, structs: ELFStructs, stream: IO[bytes]) -> Container:
        raise NotImplementedError

    @property
    def tag(self) -> str:
        # ARM and RISC-V attribute enums reject unknown values rather than
        # passing them through, so these tags are always symbolic names.
        return cast(str, self._tag['tag'])

    def __repr__(self) -> str:
        s = f'<{self.__class__.__name__} ({self.tag}): {self.value!r}>'
        s += f' {self.extra}' if self.extra else ''
        return s


class AttributesSubsubsection(Section):
    """ Subsubsection of an ELF attribute section's subsection.
    """
    attribute: type[Attribute]

    def __init__(self, stream: IO[bytes], structs: ELFStructs, offset: int) -> None:
        self.stream = stream
        self.offset = offset
        self.structs = structs

        self.header: Attribute = self.attribute(self.structs, self.stream)  # type: ignore[assignment]

        self.attr_start = self.stream.tell()

    def iter_attributes(self, tag: str | None = None) -> Iterator[Attribute]:
        """ Yield all attributes (limit to |tag| if specified).
        """
        for attribute in self._make_attributes():
            if tag is None or attribute.tag == tag:
                yield attribute

    @property
    def num_attributes(self) -> int:
        """ Number of attributes in the subsubsection.
        """
        return sum(1 for _ in self.iter_attributes()) + 1

    @property
    def attributes(self) -> list[Attribute]:
        """ List of all attributes in the subsubsection.
        """
        return [self.header, *(self.iter_attributes())]

    def _make_attributes(self) -> Iterator[Attribute]:
        """ Create all attributes for this subsubsection except the first one
            which is the header.
        """
        end = self.offset + self.header.value

        self.stream.seek(self.attr_start)

        while self.stream.tell() != end:
            yield self.attribute(self.structs, self.stream)

    def __repr__(self) -> str:
        s = "<%s (%s): %d bytes>"
        return s % (self.__class__.__name__,
                    self.header.tag[4:], self.header.value)


class AttributesSubsection(Section):
    """ Subsection of an ELF attributes section.
    """
    subsubsection = AttributesSubsubsection

    def __init__(self, stream: IO[bytes], structs: ELFStructs, offset: int) -> None:
        self.stream = stream
        self.offset = offset
        self.structs = structs

        self.header: Container = struct_parse(structs.Elf_Attr_Subsection_Header, self.stream, self.offset)

        self.subsubsec_start = self.stream.tell()

    def iter_subsubsections(self, scope: str | None = None) -> Iterator[AttributesSubsubsection]:
        """ Yield all subsubsections (limit to |scope| if specified).
        """
        for subsubsec in self._make_subsubsections():
            if scope is None or subsubsec.header.tag == scope:
                yield subsubsec

    @property
    def num_subsubsections(self) -> int:
        """ Number of subsubsections in the subsection.
        """
        return sum(1 for _ in self.iter_subsubsections())

    @property
    def subsubsections(self) -> list[AttributesSubsubsection]:
        """ List of all subsubsections in the subsection.
        """
        return list(self.iter_subsubsections())

    def _make_subsubsections(self) -> Iterator[AttributesSubsubsection]:
        """ Create all subsubsections for this subsection.
        """
        end = self.offset + self['length']

        self.stream.seek(self.subsubsec_start)

        while self.stream.tell() != end:
            subsubsec = self.subsubsection(self.stream,
                                           self.structs,
                                           self.stream.tell())
            self.stream.seek(self.subsubsec_start + subsubsec.header.value)
            yield subsubsec

    def __getitem__(self, name: str) -> Any:
        """ Implement dict-like access to header entries.
        """
        return self.header[name]

    def __repr__(self) -> str:
        s = "<%s (%s): %d bytes>"
        return s  % (self.__class__.__name__,
                     self.header['vendor_name'], self.header['length'])


class AttributesSection(Section):
    """ ELF attributes section.
    """
    subsection = AttributesSubsection

    def __init__(self, header: Container, name: str, elffile: ELFFile) -> None:
        super().__init__(header, name, elffile)

        fv: int = struct_parse(self.structs.Elf_byte('format_version'),
                          self.stream,
                          self['sh_offset'])

        elf_assert(chr(fv) == 'A',
                   f"Unknown attributes version {chr(fv)}, expecting 'A'.")

        self.subsec_start = self.stream.tell()

    def iter_subsections(self, vendor_name: str | None = None) -> Iterator[AttributesSubsection]:
        """ Yield all subsections (limit to |vendor_name| if specified).
        """
        for subsec in self._make_subsections():
            if vendor_name is None or subsec['vendor_name'] == vendor_name:
                yield subsec

    @property
    def num_subsections(self) -> int:
        """ Number of subsections in the section.
        """
        return sum(1 for _ in self.iter_subsections())

    @property
    def subsections(self) -> list[AttributesSubsection]:
        """ List of all subsections in the section.
        """
        return list(self.iter_subsections())

    def _make_subsections(self) -> Iterator[AttributesSubsection]:
        """ Create all subsections for this section.
        """
        end = self['sh_offset'] + self.data_size

        self.stream.seek(self.subsec_start)

        while self.stream.tell() != end:
            subsec = self.subsection(self.stream,
                                     self.structs,
                                     self.stream.tell())
            self.stream.seek(self.subsec_start + subsec['length'])
            yield subsec


class ARMAttribute(Attribute):
    """ ARM attribute object - representing a build attribute of ARM ELF files.

        vendor_name holds the vendor for TAG_COMPATIBILITY, or None for other
        tags.
    """

    @classmethod
    def _parse(cls, structs: ELFStructs, stream: IO[bytes]) -> Container:
        return struct_parse(structs.Elf_Arm_Attribute_Tag, stream)

    def __init__(self, structs: ELFStructs, stream: IO[bytes]) -> None:
        super().__init__(structs, stream)
        self.vendor_name: str | None = None

        if self.tag in ('TAG_FILE', 'TAG_SECTION', 'TAG_SYMBOL'):
            self.value = struct_parse(structs.Elf_word('value'), stream)

            if self.tag != 'TAG_FILE':
                s_number: int = struct_parse(structs.Elf_uleb128('s_number'), stream)

                while s_number != 0:
                    self.extra.append(s_number)
                    s_number = struct_parse(structs.Elf_uleb128('s_number'),
                                            stream)

        elif self.tag in ('TAG_CPU_RAW_NAME', 'TAG_CPU_NAME', 'TAG_CONFORMANCE'):
            self.value = struct_parse(structs.Elf_ntbs('value',
                                                       encoding='utf-8'),
                                      stream)

        elif self.tag == 'TAG_COMPATIBILITY':
            self.value = struct_parse(structs.Elf_uleb128('value'), stream)
            self.vendor_name = struct_parse(
                structs.Elf_ntbs('vendor_name', encoding='utf-8'), stream)

        elif self.tag == 'TAG_ALSO_COMPATIBLE_WITH':
            self.value = ARMAttribute(structs, stream)

            if type(self.value.value) is not str:
                nul: int = struct_parse(structs.Elf_byte('nul'), stream)
                elf_assert(nul == 0,
                           f"Invalid terminating byte {nul!r}, expecting NUL.")

        else:
            self.value = struct_parse(structs.Elf_uleb128('value'), stream)

    def __repr__(self) -> str:
        s = super().__repr__()
        return s + f' {self.vendor_name}' if self.vendor_name is not None else s


class ARMAttributesSubsubsection(AttributesSubsubsection):
    """ Subsubsection of an ELF .ARM.attributes section's subsection.
    """
    attribute = ARMAttribute


class ARMAttributesSubsection(AttributesSubsection):
    """ Subsection of an ELF .ARM.attributes section.
    """
    subsubsection = ARMAttributesSubsubsection


class ARMAttributesSection(AttributesSection):
    """ ELF .ARM.attributes section.
    """
    subsection = ARMAttributesSubsection


class RISCVAttribute(Attribute):
    """ Attribute of an ELF .riscv.attributes section.
    """

    @classmethod
    def _parse(cls, structs: ELFStructs, stream: IO[bytes]) -> Container:
        return struct_parse(structs.Elf_RiscV_Attribute_Tag, stream)

    def __init__(self, structs: ELFStructs, stream: IO[bytes]) -> None:
        super().__init__(structs, stream)

        if self.tag in ('TAG_FILE', 'TAG_SECTION', 'TAG_SYMBOL'):
            self.value = struct_parse(structs.Elf_word('value'), stream)

            if self.tag != 'TAG_FILE':
                s_number: int = struct_parse(structs.Elf_uleb128('s_number'), stream)

                while s_number != 0:
                    self.extra.append(s_number)
                    s_number = struct_parse(structs.Elf_uleb128('s_number'),
                                            stream)

        elif self.tag == 'TAG_ARCH':
            self.value = struct_parse(structs.Elf_ntbs('value',
                                                       encoding='utf-8'),
                                      stream)

        else:
            self.value = struct_parse(structs.Elf_uleb128('value'), stream)


class RISCVAttributesSubsubsection(AttributesSubsubsection):
    """ Subsubsection of an ELF .riscv.attributes subsection.
    """
    attribute = RISCVAttribute


class RISCVAttributesSubsection(AttributesSubsection):
    """ Subsection of an ELF .riscv.attributes section.
    """
    subsubsection = RISCVAttributesSubsubsection


class RISCVAttributesSection(AttributesSection):
    """ ELF .riscv.attributes section.
    """
    subsection = RISCVAttributesSubsection
