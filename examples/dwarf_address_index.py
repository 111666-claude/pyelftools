#-------------------------------------------------------------------------------
# elftools example: dwarf_address_index.py
#
# Build the compact DWARF line-program address index and resolve one or
# more addresses to source file / line / column / compile unit in O(log N)
# per query, instead of scanning every line program for every address.
#
# Usage:
#   python dwarf_address_index.py <executable-or-object> <address> [<address> ...]
#
# Addresses are hexadecimal (e.g. 0x400503) or decimal.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
import sys

from elftools.elf.elffile import ELFFile


def resolve_addresses(filename, addresses):
    print('Processing file:', filename)
    with open(filename, 'rb') as f:
        elffile = ELFFile(f)

        if not elffile.has_dwarf_info():
            print('  file has no DWARF info')
            return

        # The index is built once and cached on the DWARFInfo object;
        # repeated lookups only do a binary search over packed arrays.
        address_index = elffile.get_dwarf_info().address_index

        for address in addresses:
            location = address_index.lookup(address)
            if location is None:
                print(f'Address 0x{address:x}: no source mapping')
                continue
            cu_offset = location.cu.cu_offset if location.cu is not None else '?'
            print(
                f'Address 0x{address:x}: {location.filename}:'
                f'{location.line}:{location.column} '
                f'(CU offset {cu_offset})')


def main(argv):
    if len(argv) >= 2 and argv[1] == '--test':
        # Stable smoke test used by test/run_examples_test.py against
        # examples/sample_exe64.elf.
        filename = argv[2] if len(argv) > 2 else './examples/sample_exe64.elf'
        resolve_addresses(
            filename,
            [0x400400, 0x400503, 0x400520, 0x400596, 0xDEADBEEF])
        return 0

    if len(argv) < 3:
        sys.exit(f'Expected usage: {argv[0]} <executable> <address> [<address> ...]')

    filename = argv[1]
    addresses = [int(arg, 0) for arg in argv[2:]]
    resolve_addresses(filename, addresses)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
