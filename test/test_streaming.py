#-------------------------------------------------------------------------------
# elftools tests: bounded streaming ELF parsing from non-seekable streams
#
# Covers the streaming entry point (elftools.elf.streaming):
#   * parity of headers / sections / segments / symbols / compressed debug
#     sections against a seekable file, including out-of-order on-demand reads
#   * bounded memory + timing on a 256 MiB input, and temp-file cleanup
#     after success and cancellation
#   * combined error coverage: truncated header, section out of bounds,
#     corrupt compression data, parser/entry reuse; errors carry absolute
#     offsets and no temporary files leak
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import glob
import io
import os
import shutil
import struct
import tempfile
import threading
import time
import tracemalloc
import unittest
from contextlib import contextmanager, suppress
from typing import Any

from elftools.common.exceptions import ELFCompressionError, ELFError, ELFParseError
from elftools.construct import Container
from elftools.elf.elffile import ELFFile
from elftools.elf.streaming import (
    DEFAULT_MAX_IN_MEMORY,
    BoundedSpoolStream,
    StreamingELFFile,
    from_stream,
    open_stream,
)

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
UNIT_DIR = os.path.join(TEST_DIR, 'testfiles_for_unittests')
READELF_DIR = os.path.join(TEST_DIR, 'testfiles_for_readelf')

# A representative spread: 32/64-bit, SHF_COMPRESSED and legacy .zdebug,
# symbol tables, segments and ARM sections.
PARITY_FIXTURES = [
    os.path.join(UNIT_DIR, 'compressed_64.o'),
    os.path.join(UNIT_DIR, 'compressed_32.o'),
    os.path.join(READELF_DIR, 'zdebug_mixed.so.elf'),
    os.path.join(UNIT_DIR, 'arm_exidx_test.so'),
    os.path.join(UNIT_DIR, 'lib_with_two_dynstr_sections_reversed.so.elf'),
    os.path.join(UNIT_DIR, 'dwarfv5_basic.elf'),
]


def read_file(path: str) -> bytes:
    with open(path, 'rb') as f:
        return f.read()


class SequentialReader(io.RawIOBase):
    """ A non-seekable binary source over in-memory bytes.

        Mimics a pipe: only sequential ``read`` is available and ``seek``
        raises UnsupportedOperation (as on a real pipe fd). Optionally raises
        after ``fail_after`` bytes to simulate cancellation / a broken feed.
    """

    def __init__(
        self,
        data: bytes,
        chunk_size: int = 4096,
        fail_after: int | None = None,
        error: type[BaseException] = KeyboardInterrupt,
    ) -> None:
        super().__init__()
        self._data = data
        self._pos = 0
        self._chunk_size = chunk_size
        self._fail_after = fail_after
        self._error = error
        self.close_count = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return False

    def read(self, size: int | None = -1) -> bytes:
        if self._fail_after is not None and self._pos >= self._fail_after:
            raise self._error(f'simulated feed interruption at source offset {self._pos}')
        if size is None or size < 0:
            size = len(self._data) - self._pos
        size = min(size, self._chunk_size)
        if self._fail_after is not None:
            size = min(size, max(0, self._fail_after - self._pos))
        chunk = self._data[self._pos:self._pos + size]
        self._pos += len(chunk)
        return chunk

    def close(self) -> None:
        self.close_count += 1
        super().close()


@contextmanager
def real_pipe(path: str, chunk_size: int = 1 << 20):
    """ Feed a file through a real OS pipe with a writer thread. """
    r_fd, w_fd = os.pipe()

    def writer() -> None:
        try:
            with os.fdopen(w_fd, 'wb') as out, open(path, 'rb') as inp:
                while True:
                    chunk = inp.read(chunk_size)
                    if not chunk:
                        break
                    out.write(chunk)
        except (BrokenPipeError, OSError):
            # The consumer may have closed the read end after an error/cancel.
            pass

    thread = threading.Thread(target=writer, daemon=True)
    thread.start()
    reader = os.fdopen(r_fd, 'rb')
    try:
        yield reader
    finally:
        with suppress(OSError):
            reader.close()
        thread.join(timeout=15)


def freeze(obj: Any) -> Any:
    """ Reduce parsed ELF/DWARF objects to deterministic, comparable data. """
    if isinstance(obj, Container):
        return {str(k): freeze(v) for k, v in obj.items()}
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return bytes(obj).hex()
    if isinstance(obj, dict):
        return {str(k): freeze(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [freeze(v) for v in obj]
    if isinstance(obj, (int, float, str, bool)) or obj is None:
        return obj
    if hasattr(obj, '_asdict'):  # NamedTuple / AttributeValue
        return freeze(obj._asdict())
    return repr(obj)


def die_tree(die: Any) -> dict[str, Any] | None:
    if die is None:
        return None
    attrs = {av.name: freeze(av.value) for av in die.attributes.values()}
    return {
        'offset': die.offset,
        'tag': str(die.tag),
        'attrs': attrs,
        'children': [die_tree(child) for child in die.iter_children()],
    }


def elf_snapshot(elf: ELFFile, *, with_dwarf: bool = True) -> dict[str, Any]:
    """ Collect a complete, order-sensitive result snapshot of an ELFFile. """
    sections: list[dict[str, Any]] = []
    for i in range(elf.num_sections()):
        section = elf.get_section(i)
        data: Any = None
        data_error: tuple[str, str] | None = None
        try:
            data = freeze(section.data())
        except ELFError as exc:  # parity records parse/compression failures
            data_error = (type(exc).__name__, str(exc))
        sections.append({
            'index': i,
            'name': section.name,
            'header': freeze(dict(section.header)),
            'data': data,
            'data_error': data_error,
        })

    segments = [
        {'header': freeze(dict(elf.get_segment(i).header)),
         'data': freeze(elf.get_segment(i).data())}
        for i in range(elf.num_segments())
    ]

    symbols: dict[str, list[Any]] = {}
    for section in elf.iter_sections():
        if section['sh_type'] in ('SHT_SYMTAB', 'SHT_DYNSYM'):
            symbols[section.name] = [
                (sym.name, freeze(dict(sym.entry)))
                for sym in section.iter_symbols()
            ]

    dwarf: list[dict[str, Any]] | None = None
    if with_dwarf and elf.has_dwarf_info():
        dwarf_info = elf.get_dwarf_info()
        dwarf = [
            {'cu_offset': cu.cu_offset, 'top': die_tree(cu.get_top_DIE())}
            for cu in dwarf_info.iter_CUs()
        ]

    return {
        'header': freeze(dict(elf.header)),
        'e_ident_raw': elf.e_ident_raw.hex(),
        'elfclass': elf.elfclass,
        'little_endian': elf.little_endian,
        'sections': sections,
        'segments': segments,
        'symbols': symbols,
        'dwarf': dwarf,
    }


class TestStreamingParity(unittest.TestCase):
    """ Criterion 1: streaming results equal the seekable-file results. """

    def test_parity_on_pipe_like_stream(self) -> None:
        for path in PARITY_FIXTURES:
            with self.subTest(path=os.path.basename(path)):
                data = read_file(path)
                with open(path, 'rb') as f:
                    expected = elf_snapshot(ELFFile(f))

                reader = SequentialReader(data, chunk_size=37)
                with open_stream(reader) as streamed:
                    actual = elf_snapshot(streamed)

                self.assertEqual(actual, expected)
                # The spool owned the reader and closed it.
                self.assertEqual(reader.close_count, 1)

    def test_parity_on_real_os_pipe(self) -> None:
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        with open(path, 'rb') as f:
            expected = elf_snapshot(ELFFile(f))

        with real_pipe(path) as pipe, ELFFile.open_stream(pipe) as streamed:
            actual = elf_snapshot(streamed)
        self.assertEqual(actual, expected)

    def test_streaming_accepts_all_entry_styles(self) -> None:
        path = os.path.join(UNIT_DIR, 'arm_exidx_test.so')
        data = read_file(path)
        with open(path, 'rb') as f:
            expected_names = [s.name for s in ELFFile(f).iter_sections()]

        # Module-level context manager.
        with open_stream(SequentialReader(data)) as elf:
            self.assertEqual([s.name for s in elf.iter_sections()], expected_names)

        # ELFFile classmethod context manager.
        with ELFFile.open_stream(SequentialReader(data)) as elf:
            self.assertEqual([s.name for s in elf.iter_sections()], expected_names)

        # Factory returning an owned ELFFile.
        elf = from_stream(SequentialReader(data))
        try:
            self.assertEqual([s.name for s in elf.iter_sections()], expected_names)
        finally:
            elf.close()

        # Dedicated subclass constructor + context manager.
        with StreamingELFFile(SequentialReader(data)) as elf:
            self.assertIsInstance(elf, ELFFile)
            self.assertEqual([s.name for s in elf.iter_sections()], expected_names)

    def test_out_of_order_on_demand_reads_never_lose_data(self) -> None:
        """ Jump between high/low offsets; every read matches the raw file. """
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        data = read_file(path)
        with open(path, 'rb') as f:
            reference = ELFFile(f)
            expected_debug = reference.get_section_by_name('.debug_info').data()

        with open_stream(SequentialReader(data, chunk_size=13)) as elf:
            # Force the full section-name index (reads shstrtab at a remote
            # offset while section headers are parsed from e_shoff).
            name_map = dict(elf._section_name_map)
            self.assertIn('.debug_info', name_map)

            # Access sections in deliberately non-monotonic order.
            debug_info = elf.get_section_by_name('.debug_info')
            shstrndx = elf.get_shstrndx()
            first = elf.get_section(0)
            last = elf.get_section(elf.num_sections() - 1)

            # Direct spool reads at arbitrary absolute offsets.
            stream = elf.stream
            for offset, size in ((0, 16), (0x70, 24), (len(data) - 32, 32),
                                 (0x216, 177)):
                stream.seek(offset)
                self.assertEqual(stream.read(size), data[offset:offset + size])

            # The compressed debug section decompresses to the same bytes as
            # the seekable reference, even after all the jumps.
            self.assertEqual(debug_info.data(), expected_debug)
            self.assertEqual(debug_info.data_size, 807)
            self.assertEqual(first.name, '')
            self.assertIsNotNone(last)
            self.assertGreaterEqual(shstrndx, 0)

    def test_repeated_parser_use_and_cached_maps(self) -> None:
        """ One streaming ELFFile serves repeated section/symbol/DWARF use. """
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        data = read_file(path)
        with StreamingELFFile(SequentialReader(data)) as elf:
            symtab = elf.get_section_by_name('.symtab')
            first_pass = [(s.name, s['st_value']) for s in symtab.iter_symbols()]
            second_pass = [(s.name, s['st_value']) for s in symtab.iter_symbols()]
            self.assertEqual(first_pass, second_pass)
            # Cached symbol lookup keeps returning the same symbols.
            by_name = symtab.get_symbol_by_name('compressed.c')
            self.assertIsNotNone(by_name)
            self.assertEqual([s.name for s in by_name], ['compressed.c'])
            dwarf = elf.get_dwarf_info()
            self.assertEqual(len(list(dwarf.iter_CUs())), 1)
            self.assertEqual(len(list(elf.get_dwarf_info().iter_CUs())), 1)

    def test_plain_constructor_auto_spools_non_seekable(self) -> None:
        """ The original ELFFile(stream) API works directly on a pipe-like source. """
        path = os.path.join(UNIT_DIR, 'arm_exidx_test.so')
        data = read_file(path)
        with open(path, 'rb') as f:
            expected_count = len(list(ELFFile(f).iter_sections()))

        reader = SequentialReader(data)
        with ELFFile(reader) as elf:
            # The constructor transparently replaced the source with its spool.
            self.assertIsInstance(elf.stream, BoundedSpoolStream)
            self.assertEqual(len(list(elf.iter_sections())), expected_count)
        # Closing the ELFFile closed the auto-created spool and the source.
        self.assertEqual(reader.close_count, 1)

    def test_plain_constructor_real_pipe(self) -> None:
        path = os.path.join(UNIT_DIR, 'compressed_32.o')
        with open(path, 'rb') as f:
            expected_cus = len(list(ELFFile(f).get_dwarf_info().iter_CUs()))

        with real_pipe(path) as pipe, ELFFile(pipe) as elf:
            self.assertIsInstance(elf.stream, BoundedSpoolStream)
            self.assertEqual(len(list(elf.get_dwarf_info().iter_CUs())), expected_cus)

    def test_plain_constructor_failure_releases_auto_spool(self) -> None:
        """ A truncated pipe-like input fails construction and closes the source. """
        full = read_file(os.path.join(UNIT_DIR, 'compressed_64.o'))
        reader = SequentialReader(full[:40], chunk_size=7)
        with self.assertRaises(ELFError):
            ELFFile(reader)
        # The failed constructor closed the auto-spool, which owned the reader.
        self.assertEqual(reader.close_count, 1)


class TestBoundedSpoolMechanics(unittest.TestCase):
    def test_memory_tier_and_spill_tier(self) -> None:
        data = os.urandom(100_000)
        with tempfile.TemporaryDirectory() as tmp:
            # Small threshold forces the disk tier immediately.
            spool = BoundedSpoolStream(
                SequentialReader(data, chunk_size=4096),
                max_memory=0, temp_dir=tmp)
            self.assertEqual(spool.spool_all(), len(data))
            self.assertIsNotNone(spool.temp_path)
            self.assertTrue(os.path.exists(spool.temp_path))
            spool.seek(0)
            self.assertEqual(spool.read(), data)
            spool.close()
            self.assertIsNone(spool.temp_path)
            self.assertEqual(os.listdir(tmp), [])
            spool.close()  # idempotent

            # Generous threshold keeps a small input in memory.
            spool2 = BoundedSpoolStream(
                SequentialReader(data), max_memory=DEFAULT_MAX_IN_MEMORY)
            self.assertEqual(spool2.spool_all(), len(data))
            self.assertTrue(spool2.in_memory)
            self.assertIsNone(spool2.temp_path)
            spool2.close()

    def test_invalid_arguments_cleanly_rejected(self) -> None:
        reader = SequentialReader(b'')
        with self.assertRaises(ValueError):
            BoundedSpoolStream(reader, max_memory=-1)
        with self.assertRaises(ValueError):
            BoundedSpoolStream(SequentialReader(b''), chunk_size=0)

    def test_seek_past_end_then_read_is_eof(self) -> None:
        spool = BoundedSpoolStream(SequentialReader(b'abc'), max_memory=1024)
        spool.spool_all()
        spool.seek(10_000)
        self.assertEqual(spool.read(16), b'')
        spool.close()

    def test_close_removes_default_prefix_files(self) -> None:
        before = set(glob.glob(os.path.join(tempfile.gettempdir(), 'pyelftools-stream-*')))
        spool = BoundedSpoolStream(
            SequentialReader(b'x' * 100_000, chunk_size=1024),
            max_memory=0)  # spill into the default temp directory
        spool.spool_all()
        self.assertIsNotNone(spool.temp_path)
        spool.close()
        after = set(glob.glob(os.path.join(tempfile.gettempdir(), 'pyelftools-stream-*')))
        self.assertEqual(after - before, set())

    def test_close_source_false_keeps_source_open(self) -> None:
        reader = SequentialReader(b'abcdefghij')
        spool = BoundedSpoolStream(reader, max_memory=1024, close_source=False)
        self.assertEqual(spool.spool_all(), 10)
        spool.close()
        self.assertEqual(reader.close_count, 0)
        # The caller still owns and can close the source.
        reader.close()
        self.assertEqual(reader.close_count, 1)


class TestStreamingErrorsAndCleanup(unittest.TestCase):
    """ Criterion 3: the four combined failure/reuse cases + no temp leaks. """

    def setUp(self) -> None:
        self.tmp = tempfile.mkdtemp(prefix='pyelftools-stream-test-')

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _assert_temp_dir_empty(self) -> None:
        leftovers = os.listdir(self.tmp)
        self.assertEqual(leftovers, [], f'temporary files leaked: {leftovers}')

    def test_truncated_header_has_absolute_offset_and_cleans_up(self) -> None:
        full = read_file(os.path.join(UNIT_DIR, 'compressed_64.o'))
        # Valid magic/ident but the 64-byte ELF64 header is cut mid-structure.
        for truncated in (0, 4, 6, 32, 40, 63):
            with self.subTest(truncated=truncated):
                reader = SequentialReader(full[:truncated], chunk_size=7)
                with self.assertRaises(ELFError) as caught, open_stream(
                        reader, temp_dir=self.tmp):
                    pass
                message = str(caught.exception)
                if truncated >= 6:
                    # The header parse starts at absolute file offset 0 and the
                    # wrapped construct error carries that offset.
                    self.assertIn('offset 0', message)
                self._assert_temp_dir_empty()

    def test_section_header_table_out_of_bounds_has_offset(self) -> None:
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        data = bytearray(read_file(path))

        # Corrupt e_shoff so the section header table starts past EOF.
        e_shoff = struct.unpack_from('<Q', data, 40)[0]
        self.assertGreater(e_shoff, 0)
        bad_shoff = len(data) + 0x1000
        struct.pack_into('<Q', data, 40, bad_shoff)

        with open_stream(SequentialReader(bytes(data)), temp_dir=self.tmp) as elf, \
                self.assertRaises(ELFParseError) as caught:
            elf.get_section(0)
        message = str(caught.exception)
        self.assertIn(str(bad_shoff), message)
        self.assertIn('past EOF', message)
        self._assert_temp_dir_empty()

    def test_section_data_out_of_bounds_has_offset_and_cleans_up(self) -> None:
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        raw = read_file(path)
        with open(path, 'rb') as f:
            reference = ELFFile(f)
            target_index = reference.get_section_index('.symtab')
            shoff = reference['e_shoff']
            shentsize = reference['e_shentsize']
        header_pos = shoff + target_index * shentsize
        sh_offset_field = header_pos + 24  # Elf64_Shdr.sh_offset (ELF64)

        bad_offset = len(raw) + 4096
        patched = bytearray(raw)
        struct.pack_into('<Q', patched, sh_offset_field, bad_offset)

        with open_stream(SequentialReader(bytes(patched)), temp_dir=self.tmp) as elf:
            section = elf.get_section(target_index)
            with self.assertRaises(ELFParseError) as caught:
                section.data()
        self.assertIn(str(bad_offset), str(caught.exception))
        self._assert_temp_dir_empty()

    def test_corrupt_shf_compressed_data_has_offset_and_cleans_up(self) -> None:
        path = os.path.join(UNIT_DIR, 'compressed_64.o')
        raw = read_file(path)
        with open(path, 'rb') as f:
            reference = ELFFile(f)
            section = reference.get_section_by_name('.debug_info')
            sh_offset = section['sh_offset']
            chdr_size = reference.structs.Elf_Chdr.sizeof()
        compressed_start = sh_offset + chdr_size

        patched = bytearray(raw)
        # An invalid deflate block type at the start of the payload.
        patched[compressed_start:compressed_start + 8] = b'\xff' * 8

        with open_stream(SequentialReader(bytes(patched)), temp_dir=self.tmp) as elf:
            corrupt_section = elf.get_section_by_name('.debug_info')
            with self.assertRaises(ELFCompressionError) as caught:
                corrupt_section.data()
        message = str(caught.exception)
        self.assertIn(str(compressed_start), message)
        self._assert_temp_dir_empty()

    def test_corrupt_legacy_zdebug_data_has_offset_and_cleans_up(self) -> None:
        path = os.path.join(READELF_DIR, 'zdebug_mixed.so.elf')
        raw = read_file(path)
        with open(path, 'rb') as f:
            reference = ELFFile(f)
            section = reference.get_section_by_name('.zdebug_info')
            zdebug_offset = section['sh_offset']
        # Legacy ZLIB header is 4 bytes magic + 8 bytes uncompressed size.
        payload_start = zdebug_offset + 12

        patched = bytearray(raw)
        patched[payload_start:payload_start + 8] = b'\xff' * 8

        with open_stream(SequentialReader(bytes(patched)), temp_dir=self.tmp) as elf, \
                self.assertRaises(ELFCompressionError) as caught:
            elf.get_dwarf_info()
        self.assertIn(str(payload_start), str(caught.exception))
        self._assert_temp_dir_empty()

    def test_entry_reuse_after_error_and_good_parse(self) -> None:
        """ The entry/parser machinery is reusable across good and bad inputs. """
        good_path = os.path.join(UNIT_DIR, 'compressed_32.o')
        good = read_file(good_path)
        with open(good_path, 'rb') as f:
            good_section_count = len(list(ELFFile(f).iter_sections()))
        bad = good[:20]

        # First use: truncated input fails and cleans up.
        with self.assertRaises(ELFError), open_stream(
                SequentialReader(bad), temp_dir=self.tmp):
            pass
        self._assert_temp_dir_empty()

        # Second use: a good input through the same temp directory works and
        # yields the expected section count / DWARF CU.
        with open_stream(SequentialReader(good), temp_dir=self.tmp) as elf:
            self.assertEqual(elf.num_sections(), good_section_count)
            self.assertEqual(len(list(elf.get_dwarf_info().iter_CUs())), 1)
        self._assert_temp_dir_empty()

        # A third use via the factory with the disk tier, closed explicitly.
        elf = from_stream(SequentialReader(good), temp_dir=self.tmp, max_memory=0)
        try:
            self.assertIsNotNone(elf.stream.temp_path)
            self.assertEqual(len(list(elf.iter_sections())), good_section_count)
        finally:
            elf.close()
        self._assert_temp_dir_empty()

    def test_cancellation_during_feed_cleans_temp(self) -> None:
        data = os.urandom(256 * 1024)
        reader = SequentialReader(data, chunk_size=4096, fail_after=64 * 1024)
        with self.assertRaises(KeyboardInterrupt), open_stream(
                reader, temp_dir=self.tmp, max_memory=0):
            pass
        self._assert_temp_dir_empty()
        self.assertEqual(reader.close_count, 1)

    def test_exception_inside_context_body_cleans_temp(self) -> None:
        data = read_file(os.path.join(UNIT_DIR, 'compressed_64.o'))
        with self.assertRaises(RuntimeError), open_stream(
                SequentialReader(data), temp_dir=self.tmp, max_memory=0) as elf:
            self.assertEqual(elf.num_sections(), 21)
            raise RuntimeError('consumer cancelled processing')
        self._assert_temp_dir_empty()

    def test_explicit_factory_close_cleans_temp(self) -> None:
        data = read_file(os.path.join(UNIT_DIR, 'compressed_64.o'))
        elf = from_stream(
            SequentialReader(data, chunk_size=8192),
            temp_dir=self.tmp, max_memory=0)
        self.assertIsNotNone(elf.stream.temp_path)
        elf.close()
        self._assert_temp_dir_empty()
        elf.close()  # double close must be harmless


class TestLargeStreamingBounds(unittest.TestCase):
    """ Criterion 2: 256 MiB indexing < 4 s, extra peak memory <= 64 MiB. """

    BIG_SIZE = 256 << 20
    TIME_LIMIT = 4.0
    MEMORY_LIMIT = 64 << 20

    big_path: str
    work_dir: str
    spool_dir: str

    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = tempfile.mkdtemp(prefix='pyelftools-stream-large-')
        cls.spool_dir = os.path.join(cls.work_dir, 'spools')
        os.makedirs(cls.spool_dir)
        cls.big_path = os.path.join(cls.work_dir, 'big256.elf')
        _write_large_fixture(cls.big_path, cls.BIG_SIZE)
        # The fixture must itself be a valid ELF with the expected layout.
        with open(cls.big_path, 'rb') as f:
            elf = ELFFile(f)
            assert elf.num_sections() == 6
            assert elf.get_section_by_name('.bigdata')['sh_size'] == cls.BIG_SIZE

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.work_dir, ignore_errors=True)

    def _spool_dir_empty(self) -> bool:
        return os.listdir(self.spool_dir) == []

    def test_large_indexing_time_and_cleanup(self) -> None:
        with real_pipe(self.big_path) as pipe:
            start = time.perf_counter()
            with open_stream(pipe, temp_dir=self.spool_dir) as elf:
                self.assertEqual(elf.num_sections(), 6)
                # Building the name map indexes every section header/name.
                name_map = dict(elf._section_name_map)
                self.assertIn('.bigdata', name_map)
                self.assertEqual(elf.num_segments(), 1)
                list(elf.iter_segments())
                symtab = elf.get_section_by_name('.symtab')
                symbols = list(symtab.iter_symbols())
                self.assertEqual([s.name for s in symbols if s.name],
                                 ['foo', 'bar', 'big_sym'])
                # On-demand high-offset read through the spool.
                big = elf.get_section_by_name('.bigdata')
                elf.stream.seek(big['sh_offset'])
                self.assertEqual(elf.stream.read(8), b'ABCDEFGH')
            elapsed = time.perf_counter() - start
        self.assertLess(
            elapsed, self.TIME_LIMIT,
            f'256 MiB indexing took {elapsed:.2f}s (limit {self.TIME_LIMIT}s)')
        self.assertTrue(self._spool_dir_empty())

    def test_large_indexing_memory_bounded_and_cleanup(self) -> None:
        tracemalloc.start(25)
        try:
            with real_pipe(self.big_path) as pipe, open_stream(
                    pipe, temp_dir=self.spool_dir) as elf:
                list(elf._section_name_map.items())
                list(elf.get_section_by_name('.symtab').iter_symbols())
                # The spool's in-memory tier is capped by construction.
                self.assertLessEqual(elf.stream._max_memory, DEFAULT_MAX_IN_MEMORY)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(
            peak, self.MEMORY_LIMIT,
            f'peak traced memory {peak / (1 << 20):.1f} MiB exceeds '
            f'{self.MEMORY_LIMIT / (1 << 20):.0f} MiB')
        self.assertTrue(self._spool_dir_empty())


def _write_large_fixture(path: str, big_size: int) -> None:
    """ Write a valid ELF64-LE with one ``big_size``-byte .bigdata section.

        Layout (all offsets computed up front so the 256 MiB payload is
        streamed in chunks rather than assembled in memory):
        Ehdr + one PT_LOAD Phdr | .text | .bigdata (8-aligned) |
        .symtab | .strtab | .shstrtab | padding | section header table.
    """
    ehdr_size = 64
    phdr_size = 56
    shdr_size = 64
    nsec = 6  # NULL, .text, .bigdata, .symtab, .strtab, .shstrtab

    shstr = b'\x00.text\x00.bigdata\x00.symtab\x00.strtab\x00.shstrtab\x00'
    n_text = shstr.index(b'.text')
    n_big = shstr.index(b'.bigdata')
    n_sym = shstr.index(b'.symtab')
    n_str = shstr.index(b'.strtab')
    n_shstr = shstr.index(b'.shstrtab')

    text = b'\x90' * 32
    strtab = b'\x00foo\x00bar\x00big_sym\x00'

    def sym(name: int, info: int, shndx: int, value: int, size: int) -> bytes:
        return struct.pack('<IBBHQQ', name, info, 0, shndx, value, size)

    symtab = b''.join([
        sym(0, 0, 0, 0, 0),
        sym(1, 0x12, 1, 0x1000, 16),        # foo
        sym(5, 0x10, 1, 0x1010, 16),        # bar
        sym(9, 0x11, 2, 0x2000, big_size),  # big_sym
    ])

    off = ehdr_size + phdr_size
    text_off = off
    off += len(text)
    off = (off + 7) & ~7
    big_off = off
    off += big_size
    sym_off = off
    off += len(symtab)
    str_off = off
    off += len(strtab)
    shstr_off = off
    off += len(shstr)
    off = (off + 7) & ~7
    shoff = off
    total = shoff + nsec * shdr_size

    block = b'ABCDEFGH' * (1 << 17)  # exactly 1 MiB of repeating pattern
    with open(path, 'wb') as f:
        f.write(struct.pack(
            '<16sHHIQQQIHHHHHH',
            b'\x7fELF\x02\x01\x01\x00' + b'\x00' * 8,
            2, 62, 1, 0x400000, ehdr_size, shoff, 0,
            ehdr_size, phdr_size, 1, shdr_size, nsec, 5))
        f.write(struct.pack(
            '<IIQQQQQQ', 1, 4, 0, 0x400000, 0x400000, total, total, 0x1000))
        f.seek(text_off)
        f.write(text)
        f.seek(big_off)
        remaining = big_size
        while remaining:
            chunk = block[:min(1 << 20, remaining)]
            f.write(chunk)
            remaining -= len(chunk)
        f.seek(sym_off)
        f.write(symtab)
        f.write(strtab)
        f.write(shstr)
        f.seek(shoff)

        def shdr(name: int, typ: int, flags: int, addr: int, offset: int,
                 size: int, link: int, info: int, align: int,
                 entsize: int) -> bytes:
            return struct.pack('<IIQQQQIIQQ', name, typ, flags, addr, offset,
                               size, link, info, align, entsize)

        f.write(shdr(0, 0, 0, 0, 0, 0, 0, 0, 0, 0))
        f.write(shdr(n_text, 1, 0x6, 0x401000, text_off, len(text), 0, 0, 1, 0))
        f.write(shdr(n_big, 1, 0x3, 0x402000, big_off, big_size, 0, 0, 8, 0))
        f.write(shdr(n_sym, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24))
        f.write(shdr(n_str, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0))
        f.write(shdr(n_shstr, 3, 0, 0, shstr_off, len(shstr), 0, 0, 1, 0))


if __name__ == '__main__':
    unittest.main()
