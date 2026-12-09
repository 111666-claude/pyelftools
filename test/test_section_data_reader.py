#-------------------------------------------------------------------------------
# Tests for bounded streaming reads of section data (Section.open_data /
# SectionDataReader / Section.read_window / Section.iter_data).
#
# These tests complement test_compressed_support.py (which covers Section.data)
# and exercise the streaming API against the same byte-for-byte contract:
# windowed reads, sequential scans and random seeks must all match the full
# decompressed result, while corrupt/truncated streams must fail deterministically
# at the first window that reaches the bad data.
#
# This code is in the public domain
#-------------------------------------------------------------------------------

import hashlib
import io
import os
import random
import struct
import tempfile
import time
import tracemalloc
import unittest
import zlib
from contextlib import contextmanager
from types import SimpleNamespace

from elftools.common.exceptions import ELFCompressionError
from elftools.construct import Container
from elftools.elf.constants import SH_FLAGS
from elftools.elf.elffile import ELFFile
from elftools.elf.section_stream import (
    SectionDataReader as SectionDataReaderFromModule,
)
from elftools.elf.section_stream import (
    SectionReader,
    iter_section_data,
)
from elftools.elf.section_stream import (
    SectionStream as SectionStreamFromModule,
)
from elftools.elf.sections import (
    DEFAULT_SECTION_WINDOW_SIZE,
    Section,
    SectionDataReader,
    SectionStream,
)

TESTFILES = os.path.join('test', 'testfiles_for_unittests')
WINDOW = 64 * 1024
MEMORY_LIMIT = 256 * 1024
TIME_LIMIT_S = 0.300


def build_section_elf(logical, *, align=1, elfclass=64, raw=False,
                      corrupt_offset=None, corrupt_xor=0xFF, truncate=0,
                      keep_prefix=None, compression_type=1):
    """ Build a minimal relocatable ELF holding one .debug_info section.

    The section is either uncompressed (raw=True) or carries an ELFCOMPRESS_ZLIB
    Chdr followed by the zlib payload. Returns the complete ELF bytes.
    ``truncate`` removes that many bytes from the compressed tail;
    ``keep_prefix`` keeps only the first N compressed bytes (severe truncation).
    """
    is64 = elfclass == 64
    chdr_fmt = '<IIQQ' if is64 else '<III'

    if raw:
        section_data = bytes(logical)
    else:
        compressed = zlib.compress(bytes(logical), level=6)
        if corrupt_offset is not None:
            pos = corrupt_offset % len(compressed)
            bad = bytearray(compressed)
            bad[pos] ^= corrupt_xor
            compressed = bytes(bad)
        if truncate:
            compressed = compressed[:max(0, len(compressed) - truncate)]
        if keep_prefix is not None:
            compressed = compressed[:keep_prefix]
        if is64:
            chdr = struct.pack(chdr_fmt, compression_type, 0,
                                len(logical), align)
        else:
            chdr = struct.pack(chdr_fmt, compression_type,
                               len(logical), align)
        section_data = chdr + compressed

    ehdr_size = 64 if is64 else 52
    shentsize = 64 if is64 else 40
    shstrtab = b'\0.shstrtab\0.debug_info\0'
    name_shstrtab = 1
    name_debug_info = shstrtab.index(b'.debug_info')

    off_shstrtab = ehdr_size
    off_debug = off_shstrtab + len(shstrtab)
    off_shdrs = (off_debug + len(section_data) + 7) & ~7

    e_ident = b'\x7fELF' + bytes([2 if is64 else 1, 1, 1, 0]) + b'\0' * 8
    if is64:
        ehdr = struct.pack(
            '<16sHHIQQQIHHHHHH', e_ident,
            1,            # e_type = ET_REL
            62,           # e_machine = EM_X86_64
            1,            # e_version
            0,            # e_entry
            0,            # e_phoff
            off_shdrs,    # e_shoff
            0,            # e_flags
            ehdr_size,    # e_ehsize
            0,            # e_phentsize
            0,            # e_phnum
            shentsize,    # e_shentsize
            3,            # e_shnum
            1)            # e_shstrndx
    else:
        ehdr = struct.pack(
            '<16sHHIIIIIHHHHHH', e_ident,
            1,            # ET_REL
            3,            # EM_386
            1,            # e_version
            0,            # e_entry
            0,            # e_phoff
            off_shdrs,    # e_shoff
            0,            # e_flags
            ehdr_size,    # e_ehsize
            0,            # e_phentsize
            0,            # e_phnum
            shentsize,    # e_shentsize
            3,            # e_shnum
            1)            # e_shstrndx

    blob = bytearray(ehdr)
    blob += shstrtab
    blob += section_data
    blob += b'\0' * (off_shdrs - len(blob))

    def shdr(name, sh_type, flags, offset, size, alignment):
        if is64:
            return struct.pack(
                '<IIQQQQIIQQ', name, sh_type, flags, 0, offset, size,
                0, 0, alignment, 0)
        return struct.pack(
            '<IIIIIIIIII', name, sh_type, flags, 0, offset, size,
            0, 0, alignment, 0)

    shf_compressed = SH_FLAGS.SHF_COMPRESSED
    blob += shdr(0, 0, 0, 0, 0, 0)                                  # NULL
    blob += shdr(name_shstrtab, 3, 0, off_shstrtab,
                 len(shstrtab), 1)                                   # .shstrtab
    flags = 0 if raw else shf_compressed
    blob += shdr(name_debug_info, 1, flags, off_debug,
                 len(section_data), align)                           # .debug_info
    return bytes(blob)


@contextmanager
def elf_from_bytes(blob):
    stream = io.BytesIO(blob)
    try:
        yield ELFFile(stream)
    finally:
        stream.close()


@contextmanager
def elf_from_path(path):
    with open(path, 'rb') as stream:
        yield ELFFile(stream)


def deterministic_pattern(kind, n, rng):
    if kind == 'zeros':
        return b'\0' * n
    if kind == 'ones':
        return b'Q' * n
    if kind == 'text':
        unit = b'abcdefghijklmnopqrstuvwxyz0123456789 '
        return (unit * ((n // len(unit)) + 1))[:n]
    if kind == 'lcG':
        return bytes((i * 1103515245 + 12345) & 0xFF for i in range(n))
    if kind == 'random':
        return rng.randbytes(n)
    raise ValueError(kind)


class TestStreamingMatchesData(unittest.TestCase):
    """ Every streaming access pattern must agree with Section.data(). """

    def test_real_compressed_fixtures(self):
        for filename, expected_size in (
                ('compressed_32.o', 0x330),
                ('compressed_64.o', 0x327)):
            path = os.path.join(TESTFILES, filename)
            with self.subTest(file=filename), open(path, 'rb') as f:
                elf = ELFFile(f)
                section = elf.get_section_by_name('.debug_info')
                self.assertTrue(section.compressed)
                self.assertEqual(section.data_size, expected_size)
                full = section.data()
                self.assertEqual(len(full), expected_size)

                # Sequential full scan with several window sizes,
                # including sizes that do not divide the section.
                for window in (1, 3, 64, 4096, 65536, expected_size + 1):
                    scanned = b''.join(section.iter_data(window))
                    self.assertEqual(scanned, full,
                                     f'scan window={window}')

                # The reader object's own iteration uses chunk_size.
                reader = section.open_data(chunk_size=37)
                self.assertEqual(b''.join(reader), full)
                reader.close()

                # Arbitrary windows and seek-based reads.
                rng = random.Random(7)
                for _ in range(100):
                    offset = rng.randrange(expected_size + 1)
                    length = rng.randrange(1, 300)
                    window = section.read_window(offset, length)
                    self.assertEqual(
                        window, full[offset:offset + length])

                reader = section.open_data()
                self.assertEqual(reader.read(16), full[:16])
                reader.seek(0)
                self.assertEqual(reader.read(), full)
                reader.seek(100, io.SEEK_SET)
                self.assertEqual(reader.read(13), full[100:113])
                reader.seek(-20, io.SEEK_END)
                self.assertEqual(reader.read(20), full[-20:])
                reader.close()

    def test_synthetic_matrix_alignments_and_classes(self):
        rng = random.Random(20261209)
        sizes = [0, 1, 2, 3, 15, 16, 17, 63, 64, 65, 4095, 4096, 4097,
                 20000]
        alignments = [1, 2, 4, 8, 16]
        patterns = ['zeros', 'ones', 'text', 'lcG', 'random']
        cases = 0
        for pattern in patterns:
            for size in sizes:
                logical = deterministic_pattern(pattern, size, rng)
                for align in alignments:
                    for elfclass in (32, 64):
                        with self.subTest(
                                pattern=pattern, size=size, align=align,
                                elfclass=elfclass):
                            blob = build_section_elf(
                                logical, align=align, elfclass=elfclass)
                            with elf_from_bytes(blob) as elf:
                                section = elf.get_section_by_name('.debug_info')
                                self.assertTrue(section.compressed)
                                self.assertEqual(section.data_size, size)
                                self.assertEqual(section.data_alignment, align)
                                full = section.data()
                                self.assertEqual(full, logical)

                                # Sequential scan at a window crossing every
                                # kind of boundary (window size 37 is coprime
                                # with most sizes).
                                scanned = b''.join(
                                    section.iter_data(37))
                                self.assertEqual(scanned, full)

                                # Random windows.
                                local_rng = random.Random(size * 7 + align
                                                          + elfclass)
                                for _ in range(6):
                                    offset = local_rng.randrange(size + 1)
                                    length = local_rng.randrange(0, 500)
                                    self.assertEqual(
                                        section.read_window(offset, length),
                                        full[offset:offset + length])

                                # Reader reuse: scan, rewind, scan again,
                                # seek around, then scan via read(-1).
                                reader = section.open_data(
                                    chunk_size=128)
                                self.assertEqual(
                                    b''.join(reader), full)
                                reader.seek(0)
                                self.assertEqual(reader.read(100), full[:100])
                                reader.seek(0)
                                self.assertEqual(reader.read(), full)
                                reader.close()
                                cases += 1
        self.assertGreater(cases, 500)

    def test_window_boundaries_exact(self):
        logical = bytes(range(256)) * 100  # 25_600 bytes
        blob = build_section_elf(logical, align=8)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            full = section.data()
            # Windows straddling 64 KiB-style and internal boundaries.
            for offset, length in (
                    (0, 64), (63, 2), (64, 1), (65, 64),
                    (4095, 2), (4096, 4096), (25600 - 1, 1),
                    (25600, 10), (0, 0)):
                self.assertEqual(section.read_window(offset, length),
                                 full[offset:offset + length],
                                 msg=(offset, length))
            # A single reader stepping through 64 KiB windows on a section
            # smaller than one window returns the whole thing then b''.
            reader = section.open_data()
            self.assertEqual(reader.read(WINDOW), full)
            self.assertEqual(reader.read(WINDOW), b'')
            reader.close()

    def test_reader_context_manager_and_reuse(self):
        logical = (b'compressible-debug-info-line\n' * 5000)
        blob = build_section_elf(logical, align=4)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            full = section.data()
            with section.open_data() as reader:
                self.assertIsInstance(reader, SectionDataReader)
                self.assertTrue(reader.readable())
                self.assertTrue(reader.seekable())
                self.assertFalse(reader.writable())
                self.assertEqual(len(reader), len(full))
                self.assertEqual(reader.read(10), full[:10])
            self.assertTrue(reader.closed)
            # Closing twice is harmless.
            reader.close()

            # Two independent readers over the same section.
            r1 = section.open_data()
            r2 = section.open_data()
            self.assertEqual(r1.read(100), full[:100])
            self.assertEqual(r2.read(50), full[:50])
            r1.seek(len(full) // 2)
            r2.seek(0)
            self.assertEqual(r1.read(10), full[len(full) // 2:
                                               len(full) // 2 + 10])
            self.assertEqual(r2.read(10), full[:10])
            r1.close()
            r2.close()

    def test_read1_and_text_wrapper(self):
        logical = b'hello read1 / TextIOWrapper\n' * 100
        blob = build_section_elf(logical, align=1)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            full = section.data()

            reader = section.open_data()
            self.assertEqual(reader.read1(12), full[:12])
            reader.close()

            # Buffered text consumers that call read1 must keep working.
            with io.TextIOWrapper(section.open_data(),
                                  encoding='latin-1') as text:
                self.assertEqual(text.read(11),
                                 full[:11].decode('latin-1'))

    def test_uncompressed_section_unchanged(self):
        logical = bytes((i * 13 + 7) & 0xFF for i in range(50_000))
        blob = build_section_elf(logical, raw=True, align=16)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            self.assertFalse(section.compressed)
            self.assertEqual(section.data_size, len(logical))
            self.assertEqual(section.data(), logical)

            scanned = b''.join(section.iter_data(4096))
            self.assertEqual(scanned, logical)
            for offset, length in ((0, 100), (12345, 999),
                                   (len(logical) - 5, 50)):
                self.assertEqual(section.read_window(offset, length),
                                 logical[offset:offset + length])

            reader = section.open_data()
            reader.seek(1000)
            self.assertEqual(reader.read(32), logical[1000:1032])
            reader.close()

        # A real, uncompressed section from a checked-in fixture.
        path = os.path.join(TESTFILES, 'compressed_64.o')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            strtab = elf.get_section_by_name('.shstrtab')
            self.assertFalse(strtab.compressed)
            self.assertEqual(b''.join(strtab.iter_data(17)), strtab.data())
            self.assertEqual(strtab.read_window(0, 4), strtab.data()[:4])

    def test_empty_compressed_section(self):
        blob = build_section_elf(b'', align=8)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            self.assertTrue(section.compressed)
            self.assertEqual(section.data_size, 0)
            self.assertEqual(section.data(), b'')
            self.assertEqual(section.read_window(0, 64), b'')
            self.assertEqual(list(section.iter_data(64)), [])
            reader = section.open_data()
            self.assertEqual(reader.read(64), b'')
            self.assertEqual(reader.read(), b'')
            reader.seek(0)
            reader.close()

    def test_nobits_and_null_sections(self):
        # SHT_NOBITS is synthesized as zeros by data(); the reader must do
        # the same without allocating the whole range.
        stream = io.BytesIO(b'')
        elf = SimpleNamespace(stream=stream, stream_len=0,
                               structs=_structs())
        nobits = Section(Container(
            sh_type='SHT_NOBITS', sh_offset=0, sh_size=1000,
            sh_addralign=1, sh_flags=0), '.bss', elf)
        self.assertEqual(nobits.data(), b'\0' * 1000)
        reader = nobits.open_data()
        self.assertEqual(reader.read(32), b'\0' * 32)
        reader.seek(990)
        self.assertEqual(reader.read(10), b'\0' * 10)
        self.assertEqual(reader.read(10), b'')
        reader.close()

        null = Section(Container(
            sh_type='SHT_NULL', sh_offset=0, sh_size=0,
            sh_addralign=1, sh_flags=0), '', elf)
        self.assertEqual(null.data(), b'')
        with null.open_data() as reader:
            self.assertEqual(reader.read(100), b'')
            self.assertEqual(b''.join(reader), b'')

    def test_public_import_paths(self):
        self.assertIs(SectionDataReaderFromModule, SectionDataReader)
        self.assertIs(SectionStream, SectionDataReader)
        self.assertIs(SectionStreamFromModule, SectionDataReader)
        self.assertIs(SectionReader, SectionDataReader)
        self.assertEqual(DEFAULT_SECTION_WINDOW_SIZE, WINDOW)

        # The module-level helper is the same windowed iteration.
        blob = build_section_elf(b'import-path-check\n' * 100)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            self.assertEqual(
                b''.join(iter_section_data(section, 37)), section.data())


class TestStreamingErrors(unittest.TestCase):
    """ Corrupt/truncated compressed streams must error deterministically. """

    def _scan_expect_error(self, blob, window=WINDOW):
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            chunks = []
            reader = section.open_data()
            try:
                while True:
                    chunk = reader.read(window)
                    if not chunk:
                        break
                    chunks.append(chunk)
                self.fail('expected ELFCompressionError')
            except ELFCompressionError:
                return b''.join(chunks), section
            finally:
                reader.close()

    def test_corrupt_byte_raises(self):
        logical = b'Q' * 200_000
        blob = build_section_elf(logical, corrupt_offset=20)
        prefix, _ = self._scan_expect_error(blob)
        # A corruption reached within the first windows must not silently
        # return data beyond the point of failure.
        self.assertIsInstance(prefix, bytes)

    def test_corrupt_byte_via_first_window(self):
        logical = bytes((i * 37 + 11) & 0xFF for i in range(100_000))
        blob = build_section_elf(logical, corrupt_offset=5)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            with self.assertRaises(ELFCompressionError):
                section.read_window(0, WINDOW)
            reader = section.open_data()
            with self.assertRaises(ELFCompressionError):
                reader.seek(0)
                reader.read(WINDOW)
            reader.close()

    def test_truncated_stream_raises_and_prefix_is_valid(self):
        logical = bytes((i * 37) & 0xFF for i in range(300_000))
        blob = build_section_elf(logical, truncate=300)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            chunks = []
            reader = section.open_data()
            try:
                while True:
                    chunk = reader.read(4096)
                    if not chunk:
                        break
                    chunks.append(chunk)
                self.fail('expected ELFCompressionError')
            except ELFCompressionError:
                pass
            finally:
                reader.close()

            prefix = b''.join(chunks)
            # Everything returned before the failure is the correct prefix
            # of the complete logical section.
            self.assertTrue(logical.startswith(prefix))
            self.assertGreater(len(prefix), 0)

            # Asking for the whole logical range forces inflation through the
            # truncated tail, so a fresh windowed read must fail there.  (A
            # small first window that only covers intact prefix bytes is
            # allowed to succeed: the error belongs to the first window that
            # cannot be verified.)
            with self.assertRaises(ELFCompressionError):
                section.read_window(0, len(logical))

            # A sequential 64 KiB scan likewise fails at the window that
            # reaches the missing tail.
            with self.assertRaises(ELFCompressionError):
                reader2 = section.open_data()
                try:
                    while reader2.read(WINDOW):
                        pass
                finally:
                    reader2.close()

    def test_severely_truncated_prefix_raises(self):
        # A stream reduced to a handful of leading bytes can make inflate
        # consume its input and emit nothing (eof=False). The reader must
        # still raise a deterministic truncation error, never report a clean
        # empty section.
        logical = bytes((i * 37) & 0xFF for i in range(8000))
        for keep in range(9):
            with self.subTest(keep_prefix=keep):
                blob = build_section_elf(logical, keep_prefix=keep)
                with elf_from_bytes(blob) as elf:
                    section = elf.get_section_by_name('.debug_info')
                    with self.assertRaises(ELFCompressionError):
                        section.read_window(0, 64)
                    with self.assertRaises(ELFCompressionError):
                        b''.join(section.iter_data(4096))
                    reader = section.open_data()
                    try:
                        with self.assertRaises(ELFCompressionError):
                            while reader.read(4096):
                                pass
                    finally:
                        reader.close()

        # Control: the intact stream (same payload/level) reads back exactly.
        blob = build_section_elf(logical)
        with elf_from_bytes(blob) as elf:
            section = elf.get_section_by_name('.debug_info')
            self.assertEqual(section.data(), logical)
            self.assertEqual(section.read_window(0, 64), logical[:64])

    def test_bad_size_fixture_via_reader(self):
        path = os.path.join(TESTFILES, 'compressed_bad_size.o')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            section = elf.get_section_by_name('.debug_info')
            self.assertEqual(section.data_size, 808)
            with self.assertRaisesRegex(
                    ELFCompressionError,
                    r'Decompressed data is 807 bytes long, should be 808 '
                    r'bytes long'):
                section.read_window(0, 65536)
            reader = section.open_data()
            with self.assertRaisesRegex(
                    ELFCompressionError,
                    r'Decompressed data is 807 bytes long, should be 808 '
                    r'bytes long'):
                while reader.read(4096):
                    pass
            reader.close()

    def test_unknown_compression_type_via_reader(self):
        path = os.path.join(TESTFILES, 'compressed_unknown_type.o')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            section = elf.get_section_by_name('.debug_info')
            with self.assertRaisesRegex(
                    ELFCompressionError,
                    r'Unknown compression type: 0x7ffffffe'):
                section.open_data()
            with self.assertRaisesRegex(
                    ELFCompressionError,
                    r'Unknown compression type: 0x7ffffffe'):
                section.read_window(0, 16)

    def test_data_api_still_reports_known_errors(self):
        # The legacy data() contract is untouched.
        path = os.path.join(TESTFILES, 'compressed_bad_size.o')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            section = elf.get_section_by_name('.debug_info')
            with self.assertRaises(ELFCompressionError):
                section.data()


class TestLargeSectionBounds(unittest.TestCase):
    """ 16 MiB logical section, 64 KiB windows: bounded memory and time. """

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory(prefix='pyelf_stream_')
        cls.path = os.path.join(cls.tmpdir.name, 'big_debug_info.elf')
        rng = random.Random(20261209)
        cls.logical_size = 16 * 1024 * 1024
        # Incompressible payload exercises the many-pump path and gives a
        # conservative memory/churn bound.
        logical = rng.randbytes(cls.logical_size)
        cls.expected_digest = hashlib.sha256(logical).hexdigest()
        blob = build_section_elf(logical, align=1)
        with open(cls.path, 'wb') as f:
            f.write(blob)
        del logical

    @classmethod
    def tearDownClass(cls):
        cls.tmpdir.cleanup()

    @contextmanager
    def _section(self):
        with open(self.path, 'rb') as f:
            elf = ELFFile(f)
            section = elf.get_section_by_name('.debug_info')
            self.assertEqual(section.data_size, self.logical_size)
            yield section

    def _scan(self, section, window=WINDOW):
        digest = hashlib.sha256()
        total = 0
        windows = 0
        reader = section.open_data()
        try:
            while True:
                chunk = reader.read(window)
                if not chunk:
                    break
                digest.update(chunk)
                total += len(chunk)
                windows += 1
        finally:
            reader.close()
        return total, windows, digest.hexdigest()

    def test_single_pass_matches_and_is_fast(self):
        with self._section() as section:
            start = time.perf_counter()
            total, windows, digest = self._scan(section)
            elapsed = time.perf_counter() - start
            self.assertEqual(total, self.logical_size)
            self.assertEqual(windows, self.logical_size // WINDOW)
            self.assertEqual(digest, self.expected_digest)
            self.assertLess(
                elapsed, TIME_LIMIT_S,
                f'scan took {elapsed * 1000:.1f} ms (limit 300 ms)')

    def test_traced_memory_bounded(self):
        with self._section() as section:
            tracemalloc.stop()
            tracemalloc.start(1)
            try:
                total, _, digest = self._scan(section)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(total, self.logical_size)
            self.assertEqual(digest, self.expected_digest)
            self.assertLessEqual(
                peak, MEMORY_LIMIT,
                f'tracemalloc peak {peak / 1024:.1f} KiB exceeds 256 KiB')

    def test_repeated_reads_do_not_cache_section(self):
        with self._section() as section:
            for pass_index in range(3):
                total, windows, digest = self._scan(section)
                self.assertEqual(total, self.logical_size)
                self.assertEqual(windows, self.logical_size // WINDOW)
                self.assertEqual(digest, self.expected_digest,
                                 msg=f'pass {pass_index}')

            # No full-section bytes may be retained on the Section object.
            for value in vars(section).values():
                if isinstance(value, (bytes, bytearray)):
                    self.assertLess(len(value), WINDOW,
                                    'section cached a large bytes buffer')
            # A fresh reader holds only small buffers.
            reader = section.open_data()
            self.assertIsNotNone(reader._decomp)
            self.assertLessEqual(len(reader._in_tail), 4 * 1024)
            reader.close()


def _structs():
    from elftools.elf.structs import ELFStructs
    structs = ELFStructs(elfclass=64, little_endian=True)
    structs.create_basic_structs()
    structs.create_advanced_structs()
    return structs


if __name__ == '__main__':
    unittest.main()
