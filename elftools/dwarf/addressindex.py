#-------------------------------------------------------------------------------
# elftools: dwarf/addressindex.py
#
# Compact address -> source location index built from DWARF line programs.
#
# The classic way to resolve a crash address with pyelftools is to iterate
# every CU, decode its line program and scan the state rows (see
# examples/dwarf_decode_address.py).  That puts the indexing burden on the
# caller and re-scans the whole .debug_line section for every query.
#
# This module provides a compact, immutable index:
#
#   * LineAddressIndex  - one packed interval table per LineProgram, with
#                         binary search over interval starts;
#   * AddressIndex      - a global index over every CU/line program of a
#                         DWARFInfo, with a merged sorted table for the common
#                         case of disjoint CU address ranges and a CU-ordered
#                         fallback for overlapping ranges (e.g. relocatable
#                         objects or hand-crafted inputs).
#
# All numeric storage uses compact ``array`` objects; file names are resolved
# once at build time from the line program header.  The index is fully built
# before it is published and is then read-only, so concurrent lookups need no
# locking.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import bisect
import sys
from array import array
from typing import TYPE_CHECKING, NamedTuple

from ..common.exceptions import DWARFError, ELFParseError
from .lineprogram import LineProgram

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .compileunit import CompileUnit
    from .dwarfinfo import DWARFInfo


# A file register value that does not index a file table entry.
_NO_FILE_SLOT = 0xFFFFFFFF


class SourceLocation(NamedTuple):
    """A source-level location resolved for a single address.

    Attributes:
        file: File name exactly as recorded in the line program header.
            As elsewhere in pyelftools DWARF APIs, DWARF strings are bytes.
        line: Source line number carried by the line state (1-based).
        column: Source column carried by the line state; 0 when the producer
            did not record column information.
        cu: The compile unit whose line program owns the mapping.  Always
            set for indexes built through ``DWARFInfo.address_index``; may be
            ``None`` for a standalone :class:`LineAddressIndex` constructed
            without a CU.
    """
    file: bytes
    line: int
    column: int
    cu: CompileUnit | None

    @property
    def filename(self) -> str:
        """The file name decoded as UTF-8 with replacement."""
        return self.file.decode('utf-8', errors='replace')


class _Run:
    """A maximal slice of address intervals with non-decreasing starts.

    A line program's rows define half-open mapping intervals
    ``[row_i.address, row_{i+1}.address)`` described by row_i -- the same
    pair rule used by ``examples/dwarf_decode_address.py``.  After an
    ``end_sequence`` the state machine resets its address, so the following
    intervals start a new run; an explicit backward address jump
    (DW_LNE.set_address in the middle of a sequence) also starts a new run.

    Intervals are stored in program order and ``start`` is sorted
    non-decreasingly within a run, so ``bisect_right`` on ``start`` selects
    the only interval that can contain a query address.
    """

    __slots__ = ('column', 'end', 'file_slot', 'line', 'start')

    def __init__(self) -> None:
        self.start: array[int] = array('Q')
        self.end: array[int] = array('Q')
        # Index into LineAddressIndex._file_names, normalized to 0-based.
        self.file_slot: array[int] = array('I')
        self.line: array[int] = array('I')
        self.column: array[int] = array('I')

    def memory_bytes(self) -> int:
        return (
            len(self.start) * self.start.itemsize
            + len(self.end) * self.end.itemsize
            + len(self.file_slot) * self.file_slot.itemsize
            + len(self.line) * self.line.itemsize
            + len(self.column) * self.column.itemsize
        )


def _extract_file_names(line_program: LineProgram) -> tuple[bytes, ...]:
    """Resolve the line program's file table to a tuple of name bytes.

    DWARF v2-v4 number file entries 1-based (the state's ``file`` register is
    one greater than the ``file_entry`` index); DWARF v5 numbers them
    0-based.  The normalization to a slot into this tuple happens while
    building rows.
    """
    entries = line_program.header.get('file_entry', ())
    names: list[bytes] = []
    for entry in entries:
        name = entry['name']
        if isinstance(name, bytes):
            names.append(name)
        elif name is None:
            names.append(b'')
        else:
            names.append(str(name).encode('utf-8', 'replace'))
    return tuple(names)


class LineAddressIndex:
    """Compact address index for one :class:`~.lineprogram.LineProgram`.

    Build with ``LineAddressIndex(line_program, cu)`` (or
    ``line_program.build_address_index(cu)``) and query with
    :meth:`lookup`.  The index reuses the line program's decoded entries, so
    every opcode/version quirk handled by :class:`LineProgram` is reflected
    here without duplicating the state machine.
    """

    def __init__(
        self,
        line_program: LineProgram,
        cu: CompileUnit | None = None,
    ) -> None:
        self._line_program = line_program
        #: The compile unit owning this program, if known.
        self.cu = cu
        self._file_names = _extract_file_names(line_program)
        self._runs: list[_Run] = []
        self._interval_count = 0
        self._build()

    #------ Construction ------#

    def _file_slot(self, file_register: int) -> int:
        version = self._line_program.header['version']
        if version < 5:
            # Legacy file indices are 1-based; register value 0 names no file.
            return file_register - 1 if file_register > 0 else _NO_FILE_SLOT
        # DWARF v5 file tables are 0-based.
        return file_register

    def _build(self) -> None:
        # Emit the half-open intervals defined by consecutive new-state rows,
        # exactly like the reference decoder in dwarf_decode_address.py:
        # row_i's location covers [row_i.address, row_{i+1}.address).
        # An end_sequence row is the boundary of the preceding interval and
        # resets the state; the final row of a program without an
        # end_sequence has no successor and therefore defines no interval.
        intervals: list[tuple[int, int, int, int, int]] = []
        prev_state = None
        prev_slot = 0
        for entry in self._line_program.get_entries():
            state = entry.state
            if state is None:
                # Commands that only mutate registers (advance_pc, set_file,
                # ...) do not create a matrix row; the next new-state entry
                # carries the accumulated state.
                continue

            slot = self._file_slot(state.file)
            if prev_state is not None:
                intervals.append((
                    prev_state.address, state.address, prev_slot,
                    prev_state.line, prev_state.column))

            if state.end_sequence:
                # The end_sequence row closes the current sequence; its own
                # file/line registers are meaningless and it never becomes a
                # "previous state" for a following interval.
                prev_state = None
                prev_slot = 0
            else:
                prev_state = state
                prev_slot = slot

        self._interval_count = len(intervals)

        # Group program-order intervals into monotonic runs so each run can
        # be binary-searched.  A start decrease marks a sequence reset or a
        # backward address jump.
        run = _Run()
        for start, end, slot, line, column in intervals:
            if len(run.start) > 0 and start < run.start[-1]:
                self._runs.append(run)
                run = _Run()
            run.start.append(start)
            run.end.append(end)
            run.file_slot.append(slot)
            run.line.append(line)
            run.column.append(column)
        if len(run.start) > 0:
            self._runs.append(run)

    #------ Query ------#

    def lookup(self, address: int) -> SourceLocation | None:
        """Return the :class:`SourceLocation` for ``address``.

        Returns ``None`` when the address is not covered by an interval of
        this line program (before the first row, in a gap between sequences,
        at or beyond an ``end_sequence`` boundary, or past the last row of a
        program that lacks an end_sequence marker).
        """
        for run in self._runs:
            location = self._lookup_run(run, address)
            if location is not None:
                return location
        return None

    def lookup_all(self, address: int) -> list[SourceLocation]:
        """Return every matching location across this program's runs.

        Normally at most one location matches.  Multiple matches are possible
        when a single program contains overlapping sequences.
        """
        result: list[SourceLocation] = []
        for run in self._runs:
            location = self._lookup_run(run, address)
            if location is not None:
                result.append(location)
        return result

    def _lookup_run(self, run: _Run, address: int) -> SourceLocation | None:
        # Last interval with start <= query.  For a sorted chain of half-open
        # intervals this is the only candidate that can contain the address.
        i = bisect.bisect_right(run.start, address) - 1
        if i < 0 or run.end[i] <= address:
            return None
        slot = run.file_slot[i]
        if slot == _NO_FILE_SLOT or slot >= len(self._file_names):
            file_name = b''
        else:
            file_name = self._file_names[slot]
        return SourceLocation(
            file_name, run.line[i], run.column[i], self.cu)

    def iter_intervals(self) -> Iterator[tuple[int, int, int, int, int]]:
        """Yield ``(start, end_exclusive, file_slot, line, column)`` intervals.

        These are the same half-open intervals used by :meth:`lookup`.
        """
        for run in self._runs:
            for i in range(len(run.start)):
                yield (run.start[i], run.end[i], run.file_slot[i],
                       run.line[i], run.column[i])

    #------ Introspection ------#

    @property
    def row_count(self) -> int:
        """Number of indexed address intervals."""
        return self._interval_count

    @property
    def interval_count(self) -> int:
        """Number of indexed address intervals."""
        return self._interval_count

    @property
    def file_names(self) -> tuple[bytes, ...]:
        """Resolved file names of the underlying line program header."""
        return self._file_names

    def memory_bytes(self) -> int:
        """Approximate extra memory used by the packed index, in bytes."""
        total = sum(run.memory_bytes() for run in self._runs)
        total += sum(sys.getsizeof(name) for name in self._file_names)
        return total

    def __len__(self) -> int:
        return self._interval_count

    def __repr__(self) -> str:
        return (f'<LineAddressIndex intervals={self._interval_count} '
                f'runs={len(self._runs)} files={len(self._file_names)}>')


class AddressIndex:
    """Global address-to-source-location index for a :class:`~.dwarfinfo.DWARFInfo`.

    Build once with :meth:`build` (or access ``dwarfinfo.address_index``) and
    query any address with :meth:`lookup`.  Every CU that has a line program
    contributes a :class:`LineAddressIndex` (available in :attr:`cu_indexes`).

    The merged table accelerates the common case where CU address ranges are
    disjoint (a linked executable/shared object): one binary search answers a
    query.  When ranges overlap (multiple CUs anchored at address 0 in
    relocatable objects, or crafted inputs), :meth:`lookup` falls back to
    scanning CUs in ``iter_CUs`` order, preserving the first-match semantics
    of the historical example decoder; :meth:`lookup_all` returns all matches.
    """

    def __init__(self, dwarfinfo: DWARFInfo) -> None:
        self._dwarfinfo = dwarfinfo
        #: One :class:`LineAddressIndex` per CU that has a line program,
        #: in ``DWARFInfo.iter_CUs()`` order.
        self.cu_indexes: list[LineAddressIndex] = []
        self._cu_by_offset: dict[int, LineAddressIndex] = {}

        # Merged, address-sorted interval table used by the disjoint fast path.
        self._starts: array[int] = array('Q')
        self._ends: array[int] = array('Q')
        self._cu_id: array[int] = array('I')
        self._file_slot: array[int] = array('I')
        self._line: array[int] = array('I')
        self._column: array[int] = array('I')

        self._disjoint = True
        self._build()

    @classmethod
    def build(cls, dwarfinfo: DWARFInfo) -> AddressIndex:
        """Build an :class:`AddressIndex` over all CUs of ``dwarfinfo``."""
        return cls(dwarfinfo)

    #------ Construction ------#

    def _build(self) -> None:
        for cu in self._dwarfinfo.iter_CUs():
            try:
                line_program = self._dwarfinfo.line_program_for_CU(cu)
                if line_program is None:
                    continue
                cu_index = LineAddressIndex(line_program, cu)
            except (ELFParseError, DWARFError) as exc:
                raise self._corrupt_program_error(cu, exc) from exc

            cu_id = len(self.cu_indexes)
            self.cu_indexes.append(cu_index)
            cu_offset = getattr(cu, 'cu_offset', None)
            if isinstance(cu_offset, int):
                self._cu_by_offset[cu_offset] = cu_index

            for start, end, slot, line, column in cu_index.iter_intervals():
                self._starts.append(start)
                self._ends.append(end)
                self._cu_id.append(cu_id)
                self._file_slot.append(slot)
                self._line.append(line)
                self._column.append(column)

        self._sort_global_table()

    def _sort_global_table(self) -> None:
        if len(self._starts) == 0:
            return

        # Sort interval records by (start, cu id); the packed arrays are then
        # rebuilt in sorted order.  The record list is transient.
        records = sorted(
            zip(self._starts, self._ends, self._cu_id, self._file_slot,
                self._line, self._column),
            key=lambda r: (r[0], r[2]))

        starts = array('Q', (r[0] for r in records))
        ends = array('Q', (r[1] for r in records))
        cu_id = array('I', (r[2] for r in records))
        file_slot = array('I', (r[3] for r in records))
        line = array('I', (r[4] for r in records))
        column = array('I', (r[5] for r in records))
        self._starts, self._ends = starts, ends
        self._cu_id, self._file_slot = cu_id, file_slot
        self._line, self._column = line, column

        # Detect overlap with a sweep over the start-sorted intervals.
        max_end = 0
        for start, end, _cu, _slot, _line, _col in records:
            if start < max_end:
                self._disjoint = False
            max_end = max(max_end, end)

    def _corrupt_program_error(self, cu: CompileUnit, exc: Exception) -> ELFParseError:
        """Add absolute file-offset context to a line-program parse failure."""
        parts = ['corrupt DWARF line program']
        stmt_offset: int | None = None
        try:
            top_die = cu.get_top_DIE()
            attr = top_die.attributes.get('DW_AT_stmt_list')
            if attr is not None:
                stmt_offset = attr.value
        except Exception:  # noqa: BLE001 - context gathering must not mask the error
            stmt_offset = None

        section = getattr(self._dwarfinfo, 'debug_line_sec', None)
        global_offset = getattr(section, 'global_offset', None)
        section_name = getattr(section, 'name', '.debug_line')

        if stmt_offset is not None:
            parts.append(f'line program at {section_name} offset 0x{stmt_offset:x}')
            if isinstance(global_offset, int) and not str(section_name).startswith('.z'):
                parts.append(
                    f'(absolute file offset 0x{global_offset + stmt_offset:x})')
        elif isinstance(global_offset, int):
            parts.append(f'{section_name} section at file offset 0x{global_offset:x}')

        # The decoder leaves the shared section stream at (or near) the byte
        # that failed to parse; report that position as an absolute offset too.
        stream_pos: int | None = None
        try:
            # The failing LineProgram is not directly reachable from the
            # exception; the CU's cached program is available via the info.
            lp = self._dwarfinfo.line_program_for_CU(cu)
            if lp is not None:
                stream_pos = lp.stream.tell()
        except Exception:  # noqa: BLE001
            stream_pos = None
        if stream_pos is not None and isinstance(global_offset, int) \
                and not str(section_name).startswith('.z'):
            parts.append(
                f'parse stopped at section offset 0x{stream_pos:x} '
                f'(absolute file offset 0x{global_offset + stream_pos:x})')

        return ELFParseError(
            'Failed to build DWARF address index: ' + '; '.join(parts)
            + f': {exc}')

    #------ Query ------#

    def lookup(self, address: int) -> SourceLocation | None:
        """Resolve ``address`` to file/line/column/CU.

        Returns ``None`` when no line program maps the address.  For indexes
        with disjoint CU ranges this is a single binary search over the
        merged table.  For overlapping ranges the first matching CU in
        ``iter_CUs`` order is returned (the same precedence as the historical
        ``decode_file_line`` example).
        """
        if address < 0:
            return None

        if self._disjoint:
            i = bisect.bisect_right(self._starts, address) - 1
            if i < 0 or self._ends[i] <= address:
                return None
            return self._location_at(i)

        for cu_index in self.cu_indexes:
            location = cu_index.lookup(address)
            if location is not None:
                return location
        return None

    def lookup_all(self, address: int) -> list[SourceLocation]:
        """Return all locations mapping ``address`` across every CU, in CU order.

        Use this when CU address ranges overlap (e.g. relocatable object
        files where several CUs are anchored at address 0).
        """
        result: list[SourceLocation] = []
        for cu_index in self.cu_indexes:
            result.extend(cu_index.lookup_all(address))
        return result

    def _location_at(self, global_index: int) -> SourceLocation:
        cu_id = self._cu_id[global_index]
        cu_index = self.cu_indexes[cu_id]
        slot = self._file_slot[global_index]
        names = cu_index.file_names
        file_name = names[slot] if slot < len(names) else b''
        return SourceLocation(
            file_name,
            self._line[global_index],
            self._column[global_index],
            cu_index.cu)

    def index_for_cu(self, cu: CompileUnit) -> LineAddressIndex | None:
        """Return the per-CU :class:`LineAddressIndex` for ``cu`` if present."""
        offset = getattr(cu, 'cu_offset', None)
        if isinstance(offset, int):
            return self._cu_by_offset.get(offset)
        return None

    #------ Introspection ------#

    @property
    def cu_count(self) -> int:
        """Number of CUs with a usable line program."""
        return len(self.cu_indexes)

    @property
    def interval_count(self) -> int:
        """Number of address intervals in the merged table."""
        return len(self._starts)

    @property
    def has_overlapping_ranges(self) -> bool:
        """Whether the merged intervals contain overlaps across/within CUs."""
        return not self._disjoint

    def memory_bytes(self) -> int:
        """Approximate extra memory used by the index, in bytes."""
        total = sum(cu_index.memory_bytes() for cu_index in self.cu_indexes)
        for arr in (self._starts, self._ends, self._cu_id,
                    self._file_slot, self._line, self._column):
            total += len(arr) * arr.itemsize
        return total

    def __len__(self) -> int:
        return self.interval_count

    def __repr__(self) -> str:
        return (f'<AddressIndex cus={self.cu_count} intervals={self.interval_count} '
                f'overlap={self.has_overlapping_ranges}>')


def build_address_index(dwarfinfo: DWARFInfo) -> AddressIndex:
    """Functional shortcut for :meth:`AddressIndex.build`."""
    return AddressIndex(dwarfinfo)


#: Descriptive aliases for callers who think of the index as an
#: address-to-source map or as an "address line index".
AddressToSourceIndex = AddressIndex
AddressLineIndex = AddressIndex
