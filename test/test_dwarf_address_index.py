#-------------------------------------------------------------------------------
# elftools tests: dwarf address-to-source-location index
#
# Acceptance coverage for elftools/dwarf/addressindex.py:
#
# 1. Multiple CUs, mid-function addresses, statement boundaries and
#    end_sequence boundaries resolve to the correct file/line/column/CU;
#    unmapped addresses are explicitly None.
# 2. 1,000,000 queries finish inside 1 second, the compact index stays well
#    below the 16 MiB extra-memory budget and uses packed arrays.
# 3. One combined hand-built ELF exercises overlapping address ranges, the
#    constant address 0, a truncated line program and multiple CUs; corrupt
#    input is reported with absolute file offsets.  The legacy iter_CUs()
#    and LineProgram APIs keep working.
#
# The ELF/DWARF fixtures are generated in-process (no compiler required), in
# the same spirit as test/test_symbol_name_index.py in the feedback suite.
#-------------------------------------------------------------------------------
from __future__ import annotations

import os
import random
import re
import struct
import time
import unittest
from array import array
from io import BytesIO

from elftools.common.exceptions import ELFParseError
from elftools.dwarf.addressindex import (
    AddressIndex,
    LineAddressIndex,
    SourceLocation,
    build_address_index,
)
from elftools.dwarf.lineprogram import LineProgram
from elftools.dwarf.structs import DWARFStructs
from elftools.elf.elffile import ELFFile

TEST_DIR = os.path.dirname(os.path.abspath(__file__))
UNITTEST_FILES = os.path.join(TEST_DIR, 'testfiles_for_unittests')
READelf_FILES = os.path.join(TEST_DIR, 'testfiles_for_readelf')


#-------------------------------------------------------------------------------
# Minimal DWARF line-program / ELF64 fixture builders
#-------------------------------------------------------------------------------

def uleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        sign = b & 0x40
        if (n == 0 and not sign) or (n == -1 and sign):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def line_header_v4(dirs: list[bytes], files: list[tuple[bytes, int]]) -> bytes:
    """DWARF v4 32-bit line program header (without the unit_length field)."""
    body = bytearray()
    body += struct.pack('<H', 4)            # version
    header_len_pos = len(body)
    body += b'\x00\x00\x00\x00'            # header_length, patched below
    # min_instruction_length, max_ops_per_instruction (v4),
    # default_is_stmt, line_base (signed), line_range, opcode_base
    body += struct.pack('<BBB b BB', 1, 1, 1, -5, 14, 13)
    # standard_opcode_lengths for opcodes 1..12
    body += bytes([0, 1, 1, 1, 1, 0, 0, 0, 2, 0, 0, 1])
    for directory in dirs:
        body += directory + b'\x00'
    body += b'\x00'                        # end include_directory table
    for name, dir_index in files:
        body += name + b'\x00' + uleb(dir_index) + uleb(0) + uleb(0)
    body += b'\x00'                        # end file_entry table
    header_length = len(body) - (header_len_pos + 4)
    struct.pack_into('<I', body, header_len_pos, header_length)
    return bytes(body)


def encode_rows(rows: list[tuple[int, int, int, int, bool]]) -> bytes:
    """Encode line-program statements for the given rows.

    Each row is ``(address, file_register, line, column, is_end_sequence)``.
    Normal rows emit register updates, DW_LNE_set_address and DW_LNS_copy;
    an end marker emits DW_LNE_set_address followed by DW_LNE_end_sequence.
    """
    out = bytearray()
    cur_col, cur_file, cur_line = 0, 1, 1   # LineState register defaults
    for addr, file_register, line, column, is_end in rows:
        if column != cur_col:
            out += b'\x05' + uleb(column)          # DW_LNS.set_column
            cur_col = column
        if file_register != cur_file:
            out += b'\x04' + uleb(file_register)   # DW_LNS.set_file
            cur_file = file_register
        if line != cur_line:
            out += b'\x03' + sleb(line - cur_line) # DW_LNS.advance_line
            cur_line = line
        # DW_LNE.set_address: zero marker, length (opcode + 8 address bytes),
        # extended opcode 0x02, target address (ELF64 -> 8 bytes).
        out += b'\x00' + uleb(1 + 8) + b'\x02' + struct.pack('<Q', addr)
        if is_end:
            out += b'\x00\x01\x01'                 # DW_LNE.end_sequence
            cur_col, cur_file, cur_line = 0, 1, 1
        else:
            out += b'\x01'                          # DW_LNS.copy
    return bytes(out)


def line_unit(header: bytes, body: bytes) -> bytes:
    unit = header + body
    # unit_length counts every byte after the 4-byte length field.
    return struct.pack('<I', len(unit)) + unit


DEBUG_ABBREV = bytes([
    0x01,                 # abbreviation code 1
    0x11,                 # DW_TAG_compile_unit
    0x00,                 # DW_CHILDREN_no
    0x10, 0x06,           # DW_AT_stmt_list / DW_FORM_data4
    0x00, 0x00,           # end of attribute list
    0x00,                 # end of abbreviation table
])


def debug_info_for_cus(stmt_offsets: list[int]) -> bytes:
    """Concatenate minimal DWARF v4 CUs pointing at .debug_line offsets."""
    out = bytearray()
    for stmt_offset in stmt_offsets:
        die = b'\x01' + struct.pack('<I', stmt_offset)
        # CU header: version=4, abbrev offset=0, address size=8.
        body = struct.pack('<H', 4) + struct.pack('<I', 0) + b'\x08' + die
        out += struct.pack('<I', len(body)) + body
    return bytes(out)


def build_elf64(sections: dict[str, bytes]) -> bytes:
    """Build a minimal valid little-endian ELF64 ET_EXEC with sections."""
    names = b''
    name_offsets: dict[str, int] = {}
    for name in list(sections) + ['.shstrtab']:
        if name not in name_offsets:
            name_offsets[name] = len(names)
            names += name.encode('ascii') + b'\x00'

    all_sections = dict(sections)
    all_sections['.shstrtab'] = names

    cursor = 64                           # sizeof(Elf64_Ehdr)
    layouts: list[tuple[str, int, int]] = []
    for name, data in all_sections.items():
        layouts.append((name, cursor, len(data)))
        cursor += len(data)
    shoff = (cursor + 7) & ~7
    shnum = len(all_sections) + 1
    shstrndx = list(all_sections).index('.shstrtab') + 1

    ident = b'\x7fELF\x02\x01\x01\x00' + b'\x00' * 9
    ehdr = struct.pack(
        '<16sHHIQQQIHHHHHH', ident,
        2,            # e_type = ET_EXEC
        62,           # e_machine = EM_X86_64
        1,            # e_version
        0, 0,         # e_entry, e_phoff
        shoff,        # e_shoff
        0,            # e_flags
        64,           # e_ehsize
        0, 0,         # e_phentsize, e_phnum
        64, shnum, shstrndx)
    image = bytearray(ehdr)
    for name, offset, size in layouts:
        if len(image) < offset:
            image.extend(b'\x00' * (offset - len(image)))
        image.extend(all_sections[name])
        assert len(image) == offset + size
    image.extend(b'\x00' * (shoff - len(image)))

    shdrs = bytearray(64 * shnum)
    for index, (name, offset, size) in enumerate(layouts, start=1):
        sh_type = 3 if name == '.shstrtab' else 1   # SHT_STRTAB / SHT_PROGBITS
        struct.pack_into(
            '<IIQQQQIIQQ', shdrs, index * 64,
            name_offsets[name], sh_type, 0, 0, offset, size,
            0, 0, 1, 0)
    image.extend(shdrs)
    return bytes(image)


# The combined acceptance fixture:
#   CU 0 "a.c": addresses [0, 0x1030), includes a constant-0 first row.
#   CU 1 "b.c": the SAME address range (overlapping CUs, both anchored at 0).
#   CU 2 "main.c": a disjoint high range [0x4000, 0x4030).
ACCEPTANCE_ROWS_A = [
    (0x0000, 1, 10, 1, False),    # constant address 0
    (0x1000, 1, 11, 5, False),    # mid-function statement
    (0x1010, 1, 12, 8, False),    # statement boundary
    (0x1020, 1, 13, 1, False),
    (0x1030, 1, 13, 1, True),     # end_sequence boundary
]
ACCEPTANCE_ROWS_B = [
    (0x0000, 1, 20, 2, False),    # overlaps CU 0 at address 0
    (0x1000, 1, 21, 6, False),
    (0x1010, 1, 22, 9, False),
    (0x1020, 1, 23, 1, False),
    (0x1030, 1, 23, 1, True),
]
ACCEPTANCE_ROWS_C = [
    (0x4000, 1, 30, 1, False),
    (0x4010, 1, 31, 4, False),
    (0x4020, 1, 32, 1, False),
    (0x4030, 1, 32, 1, True),
]


def build_acceptance_elf() -> bytes:
    unit_a = line_unit(
        line_header_v4([b'/work'], [(b'a.c', 1)]),
        encode_rows(ACCEPTANCE_ROWS_A))
    unit_b = line_unit(
        line_header_v4([b'/work'], [(b'b.c', 1)]),
        encode_rows(ACCEPTANCE_ROWS_B))
    unit_c = line_unit(
        line_header_v4([b'/work'], [(b'main.c', 1)]),
        encode_rows(ACCEPTANCE_ROWS_C))
    debug_line = unit_a + unit_b + unit_c
    debug_info = debug_info_for_cus([0, len(unit_a), len(unit_a) + len(unit_b)])
    return build_elf64({
        '.debug_info': debug_info,
        '.debug_abbrev': DEBUG_ABBREV,
        '.debug_line': debug_line,
    })


def build_truncated_elf() -> tuple[bytes, int]:
    """A .debug_line unit whose header claims 0x1000 bytes but whose program
    body is a single DW_LNS.advance_pc opcode with no ULEB operand.

    Returns the image and the section-relative offset where the decoder is
    expected to stop (the first program byte).
    """
    header = line_header_v4([b'/work'], [(b'bad.c', 1)])
    unit = line_unit(header, b'\x02')
    program_start = 4 + len(header)      # 4-byte unit_length + header
    # Inflate the declared unit length far past the available section bytes.
    unit = struct.pack('<I', 0x1000) + unit[4:]
    image = build_elf64({
        '.debug_info': debug_info_for_cus([0]),
        '.debug_abbrev': DEBUG_ABBREV,
        '.debug_line': unit,
    })
    return image, program_start


def build_perf_elf(n_intervals: int, n_cu: int = 4) -> bytes:
    """Large disjoint multi-CU fixture with roughly n_intervals rows."""
    debug_line = bytearray()
    stmt_offsets: list[int] = []
    per_cu = n_intervals // n_cu
    for cu in range(n_cu):
        header = line_header_v4([b'/big'], [(f'f{cu}.c'.encode('ascii'), 1)])
        rows: list[tuple[int, int, int, int, bool]] = []
        base = 0x100000 + cu * 0x10000000
        for i in range(per_cu):
            rows.append((base + i * 16, 1, 1 + (i % 100000),
                          1 + (i % 40), False))
        rows.append((base + per_cu * 16, 1, 1 + (per_cu - 1) % 100000,
                     1, True))
        unit = line_unit(header, encode_rows(rows))
        stmt_offsets.append(len(debug_line))
        debug_line += unit
    debug_info = debug_info_for_cus(stmt_offsets)
    return build_elf64({
        '.debug_info': debug_info,
        '.debug_abbrev': DEBUG_ABBREV,
        '.debug_line': bytes(debug_line),
    })


def open_dwarf(image: bytes) -> tuple[ELFFile, object]:
    elf = ELFFile(BytesIO(image))
    return elf, elf.get_dwarf_info()


def reference_lookup(dwarfinfo, address: int):
    """Independent oracle: the exact entry-pair semantics of
    examples/dwarf_decode_address.py, extended with column and CU."""
    for cu in dwarfinfo.iter_CUs():
        lineprog = dwarfinfo.line_program_for_CU(cu)
        if lineprog is None:
            continue
        delta = 1 if lineprog.header.version < 5 else 0
        prev_state = None
        for entry in lineprog.get_entries():
            if entry.state is None:
                continue
            if prev_state and prev_state.address <= address < entry.state.address:
                filename = lineprog['file_entry'][prev_state.file - delta].name
                return SourceLocation(
                    filename, prev_state.line, prev_state.column, cu)
            if entry.state.end_sequence:
                prev_state = None
            else:
                prev_state = entry.state
    return None


#-------------------------------------------------------------------------------
# Tests
#-------------------------------------------------------------------------------

class TestSourceLocationContract(unittest.TestCase):
    def test_namedtuple_fields_and_filename(self) -> None:
        loc = SourceLocation(b'foo.c', 42, 7, None)
        self.assertEqual(loc.file, b'foo.c')
        self.assertEqual(loc.line, 42)
        self.assertEqual(loc.column, 7)
        self.assertIsNone(loc.cu)
        self.assertEqual(loc.filename, 'foo.c')
        self.assertEqual(loc[:3], (b'foo.c', 42, 7))

    def test_missing_address_is_none(self) -> None:
        image = build_acceptance_elf()
        elf, dwarfinfo = open_dwarf(image)
        try:
            index = AddressIndex(dwarfinfo)
            for address in (0x9999, 0xDEADBEEF, 0x1030, 0x4030, -1):
                self.assertIsNone(index.lookup(address), hex(address))
        finally:
            elf.close()


class TestCombinedAcceptanceFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.image = build_acceptance_elf()
        cls.elf, cls.dwarfinfo = open_dwarf(cls.image)
        # Use the DWARFInfo-cached singleton, exactly as callers obtain it.
        cls.index = cls.dwarfinfo.address_index

    @classmethod
    def tearDownClass(cls) -> None:
        cls.elf.close()

    def test_index_structure_and_cu_order(self) -> None:
        self.assertEqual(self.index.cu_count, 3)
        self.assertTrue(self.index.has_overlapping_ranges)
        self.assertEqual(
            [cu.cu_offset for cu in self.dwarfinfo.iter_CUs()],
            [cu_index.cu.cu_offset for cu_index in self.index.cu_indexes])
        # The DWARFInfo accessors return the same cached index object.
        self.assertIs(self.dwarfinfo.get_address_index(),
                      self.dwarfinfo.address_index)
        self.assertIs(self.dwarfinfo.address_index, self.index)
        # The functional shortcut builds an independent equivalent index.
        fresh = build_address_index(self.dwarfinfo)
        self.assertIsInstance(fresh, AddressIndex)
        self.assertEqual(fresh.lookup(0).file, b'a.c')
        self.assertEqual(fresh.lookup(0x1000).line, 11)

    def test_constant_zero_and_overlapping_cus(self) -> None:
        # First-CU precedence mirrors the historical example decoder.
        loc = self.index.lookup(0)
        self.assertIsNotNone(loc)
        assert loc is not None
        self.assertEqual((loc.file, loc.line, loc.column), (b'a.c', 10, 1))
        self.assertIs(loc.cu, self.index.cu_indexes[0].cu)

        all_matches = self.index.lookup_all(0)
        self.assertEqual(
            [(loc.file, loc.line, loc.column) for loc in all_matches],
            [(b'a.c', 10, 1), (b'b.c', 20, 2)])
        self.assertEqual([loc.cu for loc in all_matches],
                         [ci.cu for ci in self.index.cu_indexes[:2]])

        # Every overlapping interior address is returned by both CUs.
        for address, expected_a, expected_b in (
                (0x0FFF, (b'a.c', 10, 1), (b'b.c', 20, 2)),
                (0x1000, (b'a.c', 11, 5), (b'b.c', 21, 6)),
                (0x100F, (b'a.c', 11, 5), (b'b.c', 21, 6)),
                (0x1010, (b'a.c', 12, 8), (b'b.c', 22, 9)),
                (0x101F, (b'a.c', 12, 8), (b'b.c', 22, 9)),
                (0x1020, (b'a.c', 13, 1), (b'b.c', 23, 1)),
                (0x102F, (b'a.c', 13, 1), (b'b.c', 23, 1))):
            with self.subTest(address=hex(address)):
                first = self.index.lookup(address)
                self.assertIsNotNone(first)
                assert first is not None
                self.assertEqual((first.file, first.line, first.column),
                                 expected_a)
                matches = self.index.lookup_all(address)
                self.assertEqual(
                    [(m.file, m.line, m.column) for m in matches],
                    [expected_a, expected_b])

    def test_end_sequence_boundaries_are_empty(self) -> None:
        # 0x1030 is the end_sequence address of CUs A and B: the first byte
        # after each sequence, whose own row carries no usable location.
        self.assertIsNone(self.index.lookup(0x1030))
        self.assertEqual(self.index.lookup_all(0x1030), [])
        # The last real instruction interval ends exactly at that boundary.
        loc = self.index.lookup(0x102F)
        self.assertEqual((loc.file, loc.line), (b'a.c', 13))

        # CU C has a disjoint range with its own end boundary at 0x4030.
        self.assertEqual(
            (self.index.lookup(0x4000).file,
             self.index.lookup(0x4000).line,
             self.index.lookup(0x4000).column),
            (b'main.c', 30, 1))
        self.assertEqual(
            (self.index.lookup(0x4010).line,
             self.index.lookup(0x4010).column),
            (31, 4))
        self.assertEqual(
            (self.index.lookup(0x4020).line,
             self.index.lookup(0x4020).column),
            (32, 1))
        self.assertIsNone(self.index.lookup(0x4030))
        self.assertIsNone(self.index.lookup(0x4031))

    def test_every_probe_matches_entry_scan_oracle(self) -> None:
        rng = random.Random(282)
        probes = {0, 1, 0x1000, 0x1030, 0x4000, 0x4030, 0x9999}
        for cu_index in self.index.cu_indexes:
            for run in cu_index._runs:
                probes.update(run.start)
                probes.update(a + 1 for a in run.start)
        probes.update(rng.randrange(0, 0x5000) for _ in range(200))

        for address in sorted(probes):
            got = self.index.lookup(address)
            expected = reference_lookup(self.dwarfinfo, address)
            got_tuple = None if got is None else (
                got.file, got.line, got.column, got.cu)
            expected_tuple = (
                None if expected is None else
                (expected.file, expected.line, expected.column, expected.cu))
            self.assertEqual(
                got_tuple, expected_tuple,
                f'address {address:#x} index={got_tuple} oracle={expected_tuple}')

    def test_per_cu_index_and_lineprogram_factory(self) -> None:
        cus = list(self.dwarfinfo.iter_CUs())
        for cu, cu_index in zip(cus, self.index.cu_indexes):
            self.assertIs(self.index.index_for_cu(cu), cu_index)
            lineprog = self.dwarfinfo.line_program_for_CU(cu)
            self.assertIsNotNone(lineprog)
            built = lineprog.build_address_index(cu)
            self.assertIsInstance(built, LineAddressIndex)
            # The factory index and the global index's per-CU view agree.
            for address in (0, 0x1000, 0x1010, 0x1020, 0x1030, 0x4000):
                own = built.lookup(address)
                via_global = cu_index.lookup(address)
                self.assertEqual(
                    None if own is None else (own.file, own.line, own.column),
                    None if via_global is None else
                    (via_global.file, via_global.line, via_global.column))

    def test_legacy_apis_unchanged(self) -> None:
        cus = list(self.dwarfinfo.iter_CUs())
        self.assertEqual(len(cus), 3)
        for cu in cus:
            lineprog = self.dwarfinfo.line_program_for_CU(cu)
            self.assertIsNotNone(lineprog)
            entries = lineprog.get_entries()
            # Every new-state entry is still decoded, including end rows.
            self.assertTrue(any(e.state is not None for e in entries))
            # The cached program object is the same one the index used.
            self.assertIs(
                self.dwarfinfo._linetable_cache[
                    cu.get_top_DIE().attributes['DW_AT_stmt_list'].value],
                lineprog)


class TestTruncatedCorruptInput(unittest.TestCase):
    def test_corrupt_line_reports_absolute_offset(self) -> None:
        image, program_start = build_truncated_elf()
        elf = ELFFile(BytesIO(image))
        try:
            section = elf.get_section_by_name('.debug_line')
            self.assertIsNotNone(section)
            sh_offset = section['sh_offset']
            dwarfinfo = elf.get_dwarf_info()

            with self.assertRaises(ELFParseError) as caught:
                AddressIndex(dwarfinfo)
            message = str(caught.exception)
            self.assertIn('absolute file offset 0x', message)
            # The CU points at .debug_line offset 0, so the unit header's
            # absolute file offset is the section's sh_offset.
            self.assertIn(f'0x{sh_offset:x}', message)
            # The decoder consumes the DW_LNS.advance_pc opcode byte at
            # program_start and then fails reading its ULEB operand; the
            # reported stop position is therefore program_start + 1.
            self.assertIn(
                f'0x{sh_offset + program_start + 1:x}', message)
            # Every reported absolute offset must lie inside the ELF image.
            for hex_offset in re.findall(
                    r'absolute file offset (0x[0-9a-f]+)', message):
                offset = int(hex_offset, 16)
                self.assertGreaterEqual(offset, sh_offset)
                self.assertLessEqual(offset, sh_offset + section['sh_size'])
            # The parse failure is chained to the underlying parse error.
            self.assertIsNotNone(caught.exception.__cause__)

            # The legacy line_program API still raises on the same corrupt
            # program rather than silently returning partial rows.
            cu = next(dwarfinfo.iter_CUs())
            lineprog = dwarfinfo.line_program_for_CU(cu)
            with self.assertRaises(ELFParseError):
                lineprog.get_entries()
        finally:
            elf.close()


class TestTailWithoutEndSequenceSemantics(unittest.TestCase):
    """A parseable program whose final row has no successor maps nothing
    past that row -- the strict consecutive-row interval rule."""

    def test_last_row_without_boundary_is_not_open_ended(self) -> None:
        header = line_header_v4([b'/work'], [(b'ar', 1), (b'EPQ', 1)])
        # Three rows: two at address 0 (lines 5 and 7), one at 0x7 (line 9);
        # no end_sequence, mirroring testfiles_for_readelf/lineprogram.elf.
        body = encode_rows([
            (0x00, 1, 5, 0, False),
            (0x00, 1, 7, 0, False),
            (0x07, 1, 9, 0, False),
        ])
        unit = line_unit(header, body)
        structs = DWARFStructs(
            little_endian=True, dwarf_format=32, address_size=8,
            dwarf_version=4)
        stream = BytesIO(unit)
        parsed_header = struct_parse_header(structs, stream)
        program_start = stream.tell()
        lineprog = LineProgram(
            parsed_header, stream, structs,
            program_start_offset=program_start,
            program_end_offset=len(unit))
        index = LineAddressIndex(lineprog)

        # Addresses inside the [0, 7) interval use the second row (line 7);
        # the address 0 picks the newest same-address row.
        self.assertEqual(index.lookup(0).line, 7)
        self.assertEqual(index.lookup(6).line, 7)
        # Exactly at / beyond the final row address there is no successor
        # boundary, so no mapping is produced.
        self.assertIsNone(index.lookup(7))
        self.assertIsNone(index.lookup(0x1000))


def struct_parse_header(structs: DWARFStructs, stream: BytesIO):
    from elftools.common.utils import struct_parse
    return struct_parse(structs.Dwarf_lineprog_header, stream, 0)


class TestPerformanceAndMemory(unittest.TestCase):
    N_INTERVALS = 100_000
    QUERIES = 1_000_000
    TIME_LIMIT = 1.0
    MEMORY_LIMIT = 16 * 1024 * 1024

    def test_one_million_queries_and_memory_budget(self) -> None:
        image = build_perf_elf(self.N_INTERVALS, n_cu=4)
        elf = ELFFile(BytesIO(image))
        try:
            dwarfinfo = elf.get_dwarf_info()

            build_start = time.perf_counter()
            index = AddressIndex(dwarfinfo)
            build_elapsed = time.perf_counter() - build_start
            self.assertLess(
                build_elapsed, 5.0,
                f'index build took {build_elapsed:.3f}s for '
                f'{self.N_INTERVALS} intervals')

            memory_bytes = index.memory_bytes()
            self.assertLessEqual(
                memory_bytes, self.MEMORY_LIMIT,
                f'index uses {memory_bytes / 1024 / 1024:.2f} MiB '
                f'(limit {self.MEMORY_LIMIT // 1024 // 1024} MiB)')

            # The hot columns are compact typed arrays, not Python dicts /
            # lists of per-row objects.
            self.assertIsInstance(index._starts, array)
            self.assertIsInstance(index._ends, array)
            self.assertFalse(index.has_overlapping_ranges)
            self.assertEqual(index.cu_count, 4)

            # Deterministic query stream spanning every CU band plus misses.
            def queries():
                span = self.N_INTERVALS * 16
                for i in range(self.QUERIES):
                    if i % 10 == 0:
                        # Wild addresses: mostly unmapped.
                        yield 0x90000000 + (i * 1103515245 & 0xFFFFFF)
                    else:
                        yield 0x100000 + (i * 2654435761 % span)

            # Warm up caches/branches.
            for address in (0x100000, 0x100010, 0x10000000, 0x20000000):
                index.lookup(address)

            start = time.perf_counter()
            hits = 0
            for address in queries():
                if index.lookup(address) is not None:
                    hits += 1
            elapsed = time.perf_counter() - start

            self.assertLess(
                elapsed, self.TIME_LIMIT,
                f'{self.QUERIES} queries on {self.N_INTERVALS} intervals '
                f'took {elapsed:.3f}s '
                f'({self.QUERIES / elapsed / 1e6:.1f} M queries/s, '
                f'{memory_bytes / 1024 / 1024:.2f} MiB index)')
            # The workload must actually exercise hits (sanity for the bench).
            self.assertGreater(hits, 100_000)
        finally:
            elf.close()


class TestRealCorpusSmoke(unittest.TestCase):
    """Build the index over a real DWARFv5 multi-CU corpus file."""

    def test_dwarf_v5_multi_cu_file(self) -> None:
        path = os.path.join(READelf_FILES, 'dwarf_v5ops.so.elf')
        if not os.path.exists(path):
            self.skipTest('corpus file not available')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            try:
                self.assertTrue(elf.has_dwarf_info())
                dwarfinfo = elf.get_dwarf_info()
                index = AddressIndex(dwarfinfo)
                self.assertGreaterEqual(index.cu_count, 5)
                self.assertLess(index.memory_bytes(), 16 * 1024 * 1024)

                # Build a deterministic probe set from interval starts and
                # compare against the independent entry-pair oracle.
                rng = random.Random(505)
                probes = {0, 1, 0x1000, 0xDEADBEEF}
                for cu_index in index.cu_indexes:
                    for run in cu_index._runs:
                        starts = list(run.start)
                        probes.update(starts[::max(1, len(starts) // 25)])
                        probes.update(rng.choice(starts) for _ in range(10))
                mismatches = 0
                for address in probes:
                    got = index.lookup(address)
                    expected = reference_lookup(dwarfinfo, address)
                    got_tuple = None if got is None else (
                        got.file, got.line, got.column)
                    expected_tuple = None if expected is None else (
                        expected.file, expected.line, expected.column)
                    if got_tuple != expected_tuple:
                        mismatches += 1
                self.assertEqual(mismatches, 0)
                # A clearly unmapped address is explicitly empty.
                self.assertIsNone(index.lookup(0x123456789ABC))
            finally:
                elf.close()

    def test_unit_test_lineprogram_fixtures_still_decode(self) -> None:
        # The existing line-program unit test file's sample binaries must
        # remain usable through the new factory as well.
        path = os.path.join(UNITTEST_FILES, 'dwarf_gnuops1.o')
        if not os.path.exists(path):
            self.skipTest('corpus file not available')
        with open(path, 'rb') as f:
            elf = ELFFile(f)
            try:
                dwarfinfo = elf.get_dwarf_info()
                index = dwarfinfo.address_index
                self.assertGreaterEqual(index.cu_count, 1)
                for cu_index in index.cu_indexes:
                    self.assertGreater(cu_index.interval_count, 0)
            finally:
                elf.close()


if __name__ == '__main__':
    unittest.main()
