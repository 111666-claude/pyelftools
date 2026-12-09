#-------------------------------------------------------------------------------
# elftools: elf package
#
# Public entry points for ELF parsing, including the bounded streaming entry
# point for non-seekable sources (pipes, sockets, ...).
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from .elffile import ELFFile
from .streaming import (
    DEFAULT_CHUNK_SIZE,
    DEFAULT_MAX_IN_MEMORY,
    TEMP_FILE_PREFIX,
    BoundedSpoolStream,
    SpooledStream,
    StreamingELFFile,
    from_stream,
    open_stream,
    parse_stream,
)

__all__ = [
    'DEFAULT_CHUNK_SIZE',
    'DEFAULT_MAX_IN_MEMORY',
    'TEMP_FILE_PREFIX',
    'BoundedSpoolStream',
    'ELFFile',
    'SpooledStream',
    'StreamingELFFile',
    'from_stream',
    'open_stream',
    'parse_stream',
]
