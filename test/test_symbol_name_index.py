"""Acceptance tests for explicit data-source replacement and the
memory-efficient symbol-name index.

Covers the task's acceptance criteria:

1. Replacing the data source immediately reflects the new symbol table;
   old names do not hit; duplicate names return their real indices; new
   names resolve correctly.
2. 80k symbols / 1000 random name queries finish well under 2 s and the
   cached compact index stays under 4 MiB; empty tables and misses keep
   the original ``None`` contract.
3. Combined coverage of compressed string tables, duplicate names, data
   source replacement and concurrent read-only queries; full-table
   iteration stays compatible with the original symbol API.
"""
from __future__ import annotations

import random
import struct
import sys
import threading
import time
import unittest
import zlib
from array import array
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from types import SimpleNamespace

from elftools.construct import Container
from elftools.elf.elffile import ELFFile
from elftools.elf.sections import (
    StringTableSection,
    SymbolTableSection,
    _SymbolNameIndex,
)
from elftools.elf.structs import ELFStructs

MARKER_COUNT = 7
DUP_NAME = 'duplicate_common'
MISS_NAMES = ('definitely_missing_symbol_aaa', 'another_missing_symbol_bbb!')


def symbol_name(i: int, variant: int) -> str:
    """Name of symbol-table index |i| (0 is the null symbol)."""
    if 1 <= i <= MARKER_COUNT:
        return '$a'
    j = i - MARKER_COUNT
    if j % 1000 == 0:
        return DUP_NAME
    return f'fn_{"new_" if variant else ""}{j:06d}'


def symbol_value(i: int, variant: int) -> int:
    return 0x1000 + i * 0x10 + variant * 0x100000


def expected_groups(n_named: int, variant: int) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = {'': [0]}
    for i in range(1, n_named + 1):
        groups.setdefault(symbol_name(i, variant), []).append(i)
    return groups


def build_elf(
    n_named: int = 2000,
    variant: int = 0,
    *,
    compressed_strtab: bool = False,
) -> bytes:
    """Build a valid ELF64 little-endian ET_REL with one .symtab/.strtab.

    Every named symbol gets its own appended string (duplicate names live at
    distinct st_name offsets) and a unique st_value encoding its real index.
    Variant 1 uses longer names, which shifts section offsets so replacement
    must refresh held section headers.
    """
    shstr = b'\0.shstrtab\0.strtab\0.symtab\0'
    off_shstr_name = 1
    off_strtab_name = shstr.index(b'.strtab')
    off_symtab_name = shstr.index(b'.symtab')

    strtab = bytearray(b'\0')
    sym_records = bytearray()

    def add_sym(st_name: int, info: int, shndx: int, value: int) -> None:
        sym_records.extend(struct.pack('<IBBHQQ', st_name, info, 0, shndx, value, 0x20))

    add_sym(0, 0, 0, 0)  # null symbol at index 0
    for i in range(1, n_named + 1):
        name = symbol_name(i, variant)
        st_name = len(strtab)
        strtab.extend(name.encode('utf-8'))
        strtab.append(0)
        info = (0 << 4) | 0 if name == '$a' else (1 << 4) | 2
        add_sym(st_name, info, 0, symbol_value(i, variant))

    raw_strtab = bytes(strtab)
    if compressed_strtab:
        payload = struct.pack('<IIQQ', 1, 0, len(raw_strtab), 1) + zlib.compress(raw_strtab, 6)
        strtab_flags = 0x800  # SHF_COMPRESSED
        strtab_align = 8
    else:
        payload = raw_strtab
        strtab_flags = 0
        strtab_align = 1
    sym_payload = bytes(sym_records)

    cur = 64

    def place(payload_len: int, align: int) -> int:
        nonlocal cur
        cur = (cur + align - 1) & ~(align - 1)
        offset = cur
        cur += payload_len
        return offset

    off_shstr = place(len(shstr), 1)
    off_strtab = place(len(payload), strtab_align)
    off_symtab = place(len(sym_payload), 8)
    cur = (cur + 7) & ~7
    shoff = cur
    shnum = 4

    def shdr(name_off: int, typ: int, flags: int, offset: int, size: int,
             link: int, info: int, align: int, entsize: int) -> bytes:
        return struct.pack('<IIQQQQIIQQ', name_off, typ, flags, 0, offset,
                           size, link, info, align, entsize)

    shdrs = bytearray(bytes(64))
    shdrs += shdr(off_shstr_name, 3, 0, off_shstr, len(shstr), 0, 0, 1, 0)
    shdrs += shdr(off_strtab_name, 3, strtab_flags, off_strtab, len(payload),
                  0, 0, strtab_align, 0)
    shdrs += shdr(off_symtab_name, 2, 0, off_symtab, len(sym_payload),
                  2, 1, 8, 24)

    ident = b'\x7fELF\x02\x01\x01' + bytes(9)
    ehdr = struct.pack(
        '<16sHHIQQQIHHHHHH', ident, 1, 62, 1, 0, 0, shoff, 0,
        64, 0, 0, 64, shnum, 1)

    image = bytearray(ehdr)
    image.extend(bytes(off_shstr - len(image)))
    image.extend(shstr)
    image.extend(bytes(off_strtab - len(image)))
    image.extend(payload)
    image.extend(bytes(off_symtab - len(image)))
    image.extend(sym_payload)
    image.extend(bytes(shoff - len(image)))
    image.extend(shdrs)
    return bytes(image)


def indices_from_symbols(symbols: list, variant: int) -> list[int]:
    return sorted((s['st_value'] - 0x1000 - variant * 0x100000) // 0x10
                  for s in symbols)


class TestNameLookupContract(unittest.TestCase):
    def setUp(self) -> None:
        self.image = build_elf(n_named=2000, variant=0)
        self.elf = ELFFile(BytesIO(self.image))
        self.symtab = self.elf.get_section_by_name('.symtab')
        self.groups = expected_groups(2000, 0)

    def tearDown(self) -> None:
        self.elf.close()

    def test_existing_and_missing_contract(self) -> None:
        found = self.symtab.get_symbol_by_name('fn_000001')
        self.assertIsNotNone(found)
        self.assertEqual(len(found), 1)
        self.assertEqual(found[0].name, 'fn_000001')
        self.assertEqual(found[0]['st_value'], symbol_value(8, 0))
        self.assertIsNone(self.symtab.get_symbol_by_name(MISS_NAMES[0]))

    def test_empty_name_matches_null_symbol(self) -> None:
        # The original map keys included the null symbol's empty name.
        found = self.symtab.get_symbol_by_name('')
        self.assertIsNotNone(found)
        self.assertEqual([s['st_value'] for s in found], [0])
        self.assertEqual(found[0].name, '')

    def test_duplicate_names_return_real_indices(self) -> None:
        markers = self.symtab.get_symbol_by_name('$a')
        self.assertIsNotNone(markers)
        self.assertEqual(indices_from_symbols(markers, 0), list(range(1, 8)))
        dup = self.symtab.get_symbol_by_name(DUP_NAME)
        self.assertIsNotNone(dup)
        self.assertEqual(indices_from_symbols(dup, 0), [1007])
        for sym in dup:
            self.assertEqual(sym.name, DUP_NAME)
            self.assertIsInstance(sym.entry, Container)

    def test_empty_table_returns_none(self) -> None:
        structs = ELFStructs(elfclass=64, little_endian=True)
        structs.create_basic_structs()
        structs.create_advanced_structs()
        fake_elf = SimpleNamespace(stream=BytesIO(b''), structs=structs,
                                   stream_len=0)
        strtab = StringTableSection(
            Container(sh_offset=0, sh_size=1, sh_flags=0, sh_addralign=1),
            '.strtab', fake_elf)
        strtab.stream = BytesIO(b'\0')
        symtab = SymbolTableSection(
            Container(sh_offset=0, sh_size=0, sh_entsize=24, sh_flags=0,
                      sh_addralign=8),
            '.symtab', fake_elf, strtab)
        self.assertEqual(symtab.num_symbols(), 0)
        self.assertIsNone(symtab.get_symbol_by_name('anything'))
        self.assertIsNone(symtab.get_symbol_by_name(''))
        self.assertEqual(list(symtab.iter_symbols()), [])

    def test_iteration_matches_indices_and_api(self) -> None:
        symbols = list(self.symtab.iter_symbols())
        self.assertEqual(len(symbols), self.symtab.num_symbols())
        for i, sym in enumerate(symbols):
            expected_name = '' if i == 0 else symbol_name(i, 0)
            self.assertEqual(sym.name, expected_name)
            self.assertEqual(sym['st_value'], symbol_value(i, 0) if i else 0)
            # get_symbol(i) decodes the same real entry independently.
            single = self.symtab.get_symbol(i)
            self.assertEqual(single.name, sym.name)
            self.assertEqual(single['st_value'], sym['st_value'])
            self.assertEqual(single.entry, sym.entry)


class TestDataSourceReplacement(unittest.TestCase):
    def _pair(self, n: int = 2000, compressed_b: bool = False):
        img_a = build_elf(n_named=n, variant=0)
        img_b = build_elf(n_named=n, variant=1, compressed_strtab=compressed_b)
        return img_a, img_b, expected_groups(n, 0), expected_groups(n, 1)

    def assertImageB(self, symtab: SymbolTableSection, groups_b: dict,
                     variant: int = 1) -> None:
        # Old-image-only names must no longer hit.
        self.assertIsNone(symtab.get_symbol_by_name('fn_000001'))
        self.assertIsNone(symtab.get_symbol_by_name('fn_001000'))
        # New names resolve to the real indices/values.
        new_one = symtab.get_symbol_by_name('fn_new_000001')
        self.assertIsNotNone(new_one)
        self.assertEqual(indices_from_symbols(new_one, variant), [8])
        self.assertEqual(new_one[0]['st_value'], symbol_value(8, variant))
        # Shared duplicate names return B's real indices.
        dup = symtab.get_symbol_by_name(DUP_NAME)
        self.assertIsNotNone(dup)
        self.assertEqual(indices_from_symbols(dup, variant),
                         groups_b[DUP_NAME])
        markers = symtab.get_symbol_by_name('$a')
        self.assertEqual(indices_from_symbols(markers, variant),
                         list(range(1, MARKER_COUNT + 1)))
        # Full iteration stays compatible and reflects B.
        names = [s.name for s in symtab.iter_symbols()]
        self.assertEqual(len(names), symtab.num_symbols())
        self.assertEqual(names[8], 'fn_new_000001')
        self.assertEqual(names[1007], DUP_NAME)

    def test_replace_stream_reflects_new_table(self) -> None:
        img_a, img_b, _groups_a, groups_b = self._pair()
        elf = ELFFile(BytesIO(img_a))
        symtab = elf.get_section_by_name('.symtab')
        assert symtab is not None
        # Warm the old caches (index + raw buffers).
        self.assertIsNotNone(symtab.get_symbol_by_name('fn_000001'))
        self.assertIsNotNone(symtab.get_symbol_by_name(DUP_NAME))
        old_index = symtab._name_index
        self.assertIsNotNone(old_index)

        elf.replace_stream(BytesIO(img_b))

        # The held section object is the same one, but its caches are gone
        # and its header now describes image B (offsets shifted by layout).
        self.assertIsNone(symtab._name_index)
        self.assertNotIn('_symtab_data', symtab.__dict__)
        with ELFFile(BytesIO(img_b)) as probe:
            self.assertEqual(
                symtab['sh_offset'],
                probe.get_section_by_name('.symtab')['sh_offset'])
        self.assertImageB(symtab, groups_b)

        # A freshly fetched section works as well.
        fresh = elf.get_section_by_name('.symtab')
        self.assertIsNotNone(fresh.get_symbol_by_name('fn_new_000001'))
        elf.close()

    def test_replace_data_source_alias_and_clear_cache_alias(self) -> None:
        img_a, img_b, _ga, groups_b = self._pair(n=1200)
        elf = ELFFile(BytesIO(img_a))
        symtab = elf.get_section_by_name('.symtab')
        symtab.get_symbol_by_name('fn_000001')
        elf.replace_data_source(BytesIO(img_b))  # alias
        self.assertImageB(symtab, groups_b)
        # Section-level alias drops and rebuilds the index.
        symtab.clear_cache()
        self.assertIsNone(symtab._name_index)
        self.assertIsNotNone(symtab.get_symbol_by_name('fn_new_000001'))
        elf.close()

    def test_invalidate_caches_after_in_place_mutation(self) -> None:
        img_a, img_b, _ga, groups_b = self._pair()
        stream = BytesIO(img_a)
        elf = ELFFile(stream)
        symtab = elf.get_section_by_name('.symtab')
        self.assertIsNotNone(symtab.get_symbol_by_name('fn_000001'))

        # Replace the bytes behind the SAME stream object in place.
        stream.seek(0)
        stream.write(img_b)
        stream.truncate()
        elf.invalidate_caches()

        self.assertImageB(symtab, groups_b)
        elf.close()

    def test_stream_assignment_replaces_source(self) -> None:
        img_a, img_b, _ga, groups_b = self._pair(n=1200)
        elf = ELFFile(BytesIO(img_a))
        symtab = elf.get_section_by_name('.symtab')
        self.assertIsNotNone(symtab.get_symbol_by_name('fn_000001'))
        elf.stream = BytesIO(img_b)  # setter performs full replacement
        self.assertImageB(symtab, groups_b)
        elf.close()

    def test_replace_compressed_strtab(self) -> None:
        img_a = build_elf(n_named=1500, variant=0, compressed_strtab=False)
        img_b = build_elf(n_named=1500, variant=1, compressed_strtab=True)
        groups_b = expected_groups(1500, 1)
        elf = ELFFile(BytesIO(img_a))
        symtab = elf.get_section_by_name('.symtab')
        self.assertIsNotNone(symtab.get_symbol_by_name('fn_000001'))
        elf.replace_stream(BytesIO(img_b))
        strtab = elf.get_section_by_name('.strtab')
        self.assertTrue(strtab.compressed)
        self.assertImageB(symtab, groups_b)
        # Direct compressed string access also works.
        self.assertEqual(strtab.get_string(0), '')
        elf.close()


class TestCompressedDuplicatesReplacementConcurrency(unittest.TestCase):
    def _run_concurrent_readers(
        self,
        symtab: SymbolTableSection,
        workload: list[str],
        groups: dict[str, list[int]],
        variant: int,
        n_threads: int = 8,
    ) -> None:
        """ Run the same read-only query workload from |n_threads| threads.

            Assertion failures in workers propagate through future.result()
            on the main thread. A barrier maximizes simultaneous readers.
        """
        barrier = threading.Barrier(n_threads)

        def worker() -> None:
            barrier.wait()
            for _ in range(4):
                for name in workload:
                    result = symtab.get_symbol_by_name(name)
                    self.assertIsNotNone(result, name)
                    self.assertEqual(indices_from_symbols(result, variant),
                                     groups[name], name)

        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            futures = [pool.submit(worker) for _ in range(n_threads)]
            for future in futures:
                future.result()

    def test_combined_scenario(self) -> None:
        n = 4000
        img_a = build_elf(n_named=n, variant=0, compressed_strtab=True)
        img_b = build_elf(n_named=n, variant=1, compressed_strtab=True)
        groups_a = expected_groups(n, 0)
        groups_b = expected_groups(n, 1)

        elf = ELFFile(BytesIO(img_a))
        symtab = elf.get_section_by_name('.symtab')
        self.assertTrue(elf.get_section_by_name('.strtab').compressed)

        rng = random.Random(1234)
        names_a = [name for name in groups_a if name]
        workload_a = [rng.choice(names_a) for _ in range(300)]
        self._run_concurrent_readers(symtab, workload_a, groups_a, 0)

        # Replace the image after readers finish; the held section must
        # immediately serve the new table.
        elf.replace_stream(BytesIO(img_b))
        names_b = [name for name in groups_b if name]
        workload_b = [rng.choice(names_b) for _ in range(300)]
        self._run_concurrent_readers(symtab, workload_b, groups_b, 1)
        elf.close()


class TestLargeTablePerformanceAndMemory(unittest.TestCase):
    N = 80_000
    QUERIES = 1000
    MEMORY_LIMIT = 4 * 1024 * 1024
    TIME_LIMIT = 2.0

    def test_80k_queries_under_time_and_memory_budget(self) -> None:
        image = build_elf(n_named=self.N, variant=0)
        groups = expected_groups(self.N, 0)
        rng = random.Random(248)
        existing = [name for name in groups if name]
        queries = [rng.choice(existing) for _ in range(self.QUERIES - 50)]
        queries += [MISS_NAMES[i % len(MISS_NAMES)] for i in range(50)]
        rng.shuffle(queries)

        elf = ELFFile(BytesIO(image))
        symtab = elf.get_section_by_name('.symtab')
        self.assertEqual(symtab.num_symbols(), self.N + 1)

        # Time the full cold path: first lookup builds the compact index,
        # then all 1000 random queries run.
        start = time.perf_counter()
        for name in queries:
            result = symtab.get_symbol_by_name(name)
            expected = groups.get(name)
            if expected is None:
                self.assertIsNone(result, name)
            else:
                self.assertIsNotNone(result, name)
                self.assertEqual(indices_from_symbols(result, 0), expected, name)
        elapsed = time.perf_counter() - start
        self.assertLess(
            elapsed, self.TIME_LIMIT,
            f'{self.QUERIES} queries on {self.N} symbols took {elapsed:.3f}s')

        # The cached name index must be a compact array structure, not a
        # dict of decoded per-symbol strings.
        index = symtab._name_index
        self.assertIsInstance(index, _SymbolNameIndex)
        self.assertIsInstance(index.slots, array)
        self.assertIsInstance(index.next_sym, array)
        cache_bytes = sum(
            getattr(index, attr).buffer_info()[1] * getattr(index, attr).itemsize
            for attr in ('slots', 'group_off', 'group_head', 'next_sym'))
        if index.group_names is not None:  # bytes-backed tables leave this None
            cache_bytes += sum(sys.getsizeof(name) for name in index.group_names)
        self.assertLessEqual(
            cache_bytes, self.MEMORY_LIMIT,
            f'name index uses {cache_bytes/1024/1024:.2f} MiB')

        # Repeated queries stay fast (cache warm).
        start = time.perf_counter()
        for name in queries[:500]:
            symtab.get_symbol_by_name(name)
        warm_elapsed = time.perf_counter() - start
        self.assertLess(warm_elapsed, 0.5)
        elf.close()


if __name__ == '__main__':
    unittest.main()
