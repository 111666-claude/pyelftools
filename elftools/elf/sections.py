#-------------------------------------------------------------------------------
# elftools: elf/sections.py
#
# ELF sections
#
# Eli Bendersky (eliben@gmail.com)
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

import struct
import threading
import zlib
from array import array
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

# Sentinel for the end of a per-name chain of symbol indices. Symbol counts
# in real ELF files fit comfortably in 32 bits; compact unsigned arrays keep
# the name index on the order of a few MiB even for 80k-symbol tables.
_NO_SYMBOL_INDEX = 0xFFFFFFFF


class _SymbolNameIndex:
    """Compact name -> symbol-index index for a SymbolTableSection.

    The historical implementation built a ``dict[str, list[int]]`` that
    materialized every symbol name as a Python ``str`` together with a list
    and integer objects per name -- roughly 15-20 MiB for an 80k-symbol
    table, and the whole map had to be rebuilt whenever the data source
    changed.

    This index instead stores:

    * an open-addressed hash table (``slots``) mapping a hash probe slot to a
      name group;
    * per-group the ``st_name`` offset of a representative entry
      (``group_off``) and the head of a linked chain of symbol indices;
    * one ``next_sym`` entry per symbol linking same-name symbols together.

    All numeric storage is in compact ``array`` objects. Name equality is
    always verified against the decoded string (never the hash alone), so
    hash collisions and duplicate names are handled correctly, and duplicate
    names yield every real symbol index in ascending order.

    The index is fully built before it is published and is then immutable,
    so concurrent read-only queries need no locking.
    """

    __slots__ = (
        'cap',
        'group_head',
        'group_names',
        'group_off',
        'mask',
        'next_sym',
        'slots',
        'strdata',
    )

    def __init__(self, n_symbols: int, strdata: bytes | None) -> None:
        # Keep the load factor at or below 0.5 so linear probing stays cheap.
        cap = 1
        while cap < n_symbols * 2:
            cap <<= 1
        self.cap = cap
        self.mask = cap - 1
        # Slot value is (group id + 1); 0 marks an empty slot.
        self.slots: array[int] = array('I', [0]) * cap
        self.group_off: array[int] = array('I')
        self.group_head: array[int] = array('I')
        # Only used when names cannot be resolved from a bytes string table
        # (e.g. a _DynamicStringTable); None otherwise.
        self.group_names: list[str] | None = [] if strdata is None else None
        self.next_sym: array[int] = array(
            'I', [_NO_SYMBOL_INDEX]) * n_symbols
        self.strdata = strdata

    @classmethod
    def build(cls, section: SymbolTableSection) -> _SymbolNameIndex:
        """Scan the symbol table once and build the compact index."""
        data = section._symtab_data
        n_symbols = section.num_symbols()
        entsize = section['sh_entsize']
        name_struct = struct.Struct(
            ('<' if section.structs.little_endian else '>') + 'I')
        strdata = section._strtab_data
        index = cls(n_symbols, strdata)
        # Tail of each group's symbol chain, only needed during construction.
        group_tail = array('I')

        for i in range(n_symbols):
            st_name = name_struct.unpack_from(data, i * entsize)[0]
            if strdata is None:
                # No raw logical string bytes (e.g. a _DynamicStringTable):
                # resolve the name through the section's stream fallback.
                name = section._get_name(st_name)
            else:
                name = index._decode_name(st_name)
            key = name.encode('utf-8')
            slot = zlib.crc32(key) & index.mask

            for _ in range(index.cap):
                group_id_plus_one = index.slots[slot]
                if group_id_plus_one == 0:
                    group_id = len(index.group_off)
                    index.slots[slot] = group_id + 1
                    index.group_off.append(st_name)
                    index.group_head.append(i)
                    group_tail.append(i)
                    index.next_sym[i] = _NO_SYMBOL_INDEX
                    if index.group_names is not None:
                        index.group_names.append(name)
                    break

                group_id = group_id_plus_one - 1
                if index._group_matches(group_id, name):
                    # Append this symbol to the group's chain, preserving
                    # ascending index order (the scan is in index order).
                    tail = group_tail[group_id]
                    index.next_sym[tail] = i
                    group_tail[group_id] = i
                    break

                slot = (slot + 1) & index.mask
            else:  # pragma: no cover - cap >= 2*n makes this unreachable
                raise ELFParseError(
                    f'Symbol name index overflow in section {section.name!r}')

        return index

    def _decode_name(self, st_name: int) -> str:
        """ Decode the name at |st_name| from the retained logical bytes.
            Only called when a bytes string table is available.
        """
        strdata = self.strdata
        assert strdata is not None
        end = strdata.find(b'\x00', st_name)
        raw = strdata[st_name:end] if end >= 0 else strdata[st_name:]
        return raw.decode('utf-8', errors='replace')

    def _name_at(self, group_id: int) -> str:
        if self.group_names is not None:
            return self.group_names[group_id]
        strdata = self.strdata
        assert strdata is not None
        st_name = self.group_off[group_id]
        end = strdata.find(b'\x00', st_name)
        raw = strdata[st_name:end] if end >= 0 else strdata[st_name:]
        return raw.decode('utf-8', errors='replace')

    def _group_matches(self, group_id: int, name: str) -> bool:
        return self._name_at(group_id) == name

    def lookup(self, name: str) -> list[int] | None:
        """Return all symbol indices carrying |name| in ascending order,
        or None when no symbol has that name."""
        slot = zlib.crc32(name.encode('utf-8')) & self.mask
        for _ in range(self.cap):
            group_id_plus_one = self.slots[slot]
            if group_id_plus_one == 0:
                return None
            group_id = group_id_plus_one - 1
            if self._group_matches(group_id, name):
                indices: list[int] = []
                i = self.group_head[group_id]
                while i != _NO_SYMBOL_INDEX:
                    indices.append(i)
                    i = self.next_sym[i]
                return indices
            slot = (slot + 1) & self.mask
        # The table is sized with spare capacity; a full probe means the
        # structure is corrupt rather than a ordinary miss.
        return None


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
        # Section-table index, assigned by ELFFile._make_section for sections
        # created through the file; None for directly constructed sections.
        self._elf_section_index: int | None = None
        self._configure_compression(header)

    def _configure_compression(self, header: Container) -> None:
        """Read compression metadata from |header|.

        Factored out of __init__ so a data-source replacement can refresh a
        live section's header in place (see ELFFile.replace_stream).
        """
        self._compressed: int = header['sh_flags'] & SH_FLAGS.SHF_COMPRESSED

        if self.compressed:
            # Read the compression header now to know about the size/alignment
            # of the decompressed data.
            check_file_range(self['sh_offset'], self['sh_size'], self.elffile.stream_len)
            if self['sh_size'] < self.structs.Elf_Chdr.sizeof():
                raise ELFCompressionError('Compressed section is too small for its header')
            chdr = struct_parse(self.structs.Elf_Chdr,
                                self.stream,
                                stream_pos=self['sh_offset'])
            self._compression_type: str | int = chdr['ch_type']
            self._decompressed_size: int = chdr['ch_size']
            self._decompressed_align: int = chdr['ch_addralign']
        else:
            self._decompressed_size = header['sh_size']
            self._decompressed_align = header['sh_addralign']

    def invalidate_cache(self) -> None:
        """Drop lazily cached parsed data held by this section.

        Every ``cached_property`` on the section (and its subclasses) is
        cleared; the next access recomputes it from the current stream and
        header. Called by ``ELFFile.invalidate_caches`` and
        ``ELFFile.replace_stream``. Sections with additional mutable cache
        state override this method and call ``super().invalidate_cache()``.
        """
        for cls in type(self).__mro__:
            for attr_name, attr in vars(cls).items():
                if isinstance(attr, cached_property):
                    self.__dict__.pop(attr_name, None)

    def refresh_header(self, header: Container, name: str) -> None:
        """Replace this section's header/name after the data source changed,
        re-reading compression metadata for the new header."""
        self.header = header
        self.name = name
        self._configure_compression(header)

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
        if self.compressed:
            # A compressed string table stores zlib-compressed logical bytes
            # after an Elf_Chdr; resolve names from the decompressed data
            # (inflated once and cached by _decompressed_data).
            data = self._decompressed_data
            if offset < 0 or offset >= len(data):
                return ''
            end = data.find(b'\x00', offset)
            raw = data[offset:end] if end >= 0 else data[offset:]
        else:
            table_offset = self['sh_offset']
            raw = parse_cstring_from_stream(self.stream, table_offset + offset)
            return raw.decode('utf-8', errors='replace') if raw else ''
        return raw.decode('utf-8', errors='replace') if raw else ''

    @cached_property
    def _decompressed_data(self) -> bytes:
        """ Logical (decompressed) bytes of a compressed string table.
            Only reached for SHF_COMPRESSED sections.
        """
        return self.data()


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

        On first symbol access, the complete symbol table and its associated
        string table bytes are read into memory (the string table is
        decompressed once when compressed). These raw buffers are retained
        for this section object's lifetime and are not refreshed from the
        streams unless the cache is explicitly invalidated -- see
        :meth:`invalidate_cache` and
        :meth:`elftools.elf.elffile.ELFFile.replace_stream`. Memory use and
        initial read cost are proportional to the combined table size, even
        when only one symbol is requested. This trades memory and first-lookup
        latency for faster iteration and repeated lookups. Decoded Symbol
        objects are created on demand and are not cached.

        Name lookups via :meth:`get_symbol_by_name` use a compact
        :class:`_SymbolNameIndex` (arrays plus an open-addressed hash table)
        instead of a ``dict`` of decoded names, so the persistent cache for
        an 80k-symbol table is only a few MiB. The index is built lazily on
        the first name lookup, is safe for concurrent read-only queries, and
        is dropped by :meth:`invalidate_cache` (which is also called by
        ``ELFFile.replace_stream`` / ``ELFFile.invalidate_caches``).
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
        # Guards lazy construction/publication of the name index. The index
        # itself is immutable after publication, so query paths are
        # lock-free and safe for concurrent readers.
        self._index_lock = threading.Lock()
        self._name_index: _SymbolNameIndex | None = None
        # Serializes stream-based string resolution in the unusual case
        # where no raw string-table bytes are available (shared stream seek).
        self._string_read_lock = threading.Lock()

    def num_symbols(self) -> int:
        """ Number of symbols in the table
        """
        return self['sh_size'] // self['sh_entsize']

    def get_symbol(self, n: int) -> Symbol:
        """ Get the symbol at index #n from the table (Symbol object)

            The first lookup loads the table buffers described in the class
            docstring; subsequent lookups decode only the requested entry.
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

            Duplicate names return every matching symbol, in ascending symbol
            index order; each Symbol corresponds to its real table index.
            The lookup index is built once and cached in compact form; use
            :meth:`invalidate_cache` after replacing the underlying data
            source.
        """
        index = self._get_name_index()
        symnums = index.lookup(name)
        return [self.get_symbol(i) for i in symnums] if symnums else None

    def _get_name_index(self) -> _SymbolNameIndex:
        index = self._name_index
        if index is None:
            with self._index_lock:
                index = self._name_index
                if index is None:
                    index = _SymbolNameIndex.build(self)
                    self._name_index = index
        return index

    def invalidate_cache(self) -> None:
        """ Drop all cached table buffers and the name index.

            The next symbol or name lookup re-reads the section and string
            table from the (possibly replaced) stream and rebuilds the name
            index. Also invalidates the associated string table's cache.
            Called automatically by
            :meth:`elftools.elf.elffile.ELFFile.replace_stream` and
            :meth:`elftools.elf.elffile.ELFFile.invalidate_caches`.
        """
        super().invalidate_cache()
        with self._index_lock:
            self._name_index = None
        stringtable = self.stringtable
        invalidate = getattr(stringtable, 'invalidate_cache', None)
        if callable(invalidate):
            invalidate()

    # Compatibility aliases for the common "clear/refresh cache" naming.
    clear_cache = invalidate_cache
    refresh_cache = invalidate_cache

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
        """ Raw logical bytes of the associated string table, or None when it
            isn't a regular string table section (e.g. a _DynamicStringTable
            built from dynamic tags), in which case names go through
            get_string(). Compressed string tables are decompressed so name
            offsets resolve against the logical table.
        """
        strtab = self.stringtable
        if not isinstance(strtab, StringTableSection):
            return None
        if strtab.compressed:
            return strtab._decompressed_data
        return stream_read(strtab.stream, strtab['sh_offset'], strtab['sh_size'])

    def _get_name(self, st_name: int) -> str:
        strdata = self._strtab_data
        if strdata is not None:
            end = strdata.find(b'\x00', st_name)
            if end >= 0:
                return strdata[st_name:end].decode('utf-8', errors='replace')
        # Unterminated or out-of-table offset: keep the stream-based behavior.
        # The lock only serializes shared-stream seeks in this fallback path.
        with self._string_read_lock:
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
