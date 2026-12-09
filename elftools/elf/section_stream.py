#-------------------------------------------------------------------------------
# elftools: elf/section_stream.py
#
# Bounded streaming reads for ELF sections.
#
# The implementation lives next to Section in elftools.elf.sections; this
# module provides a stable, focused import path for the streaming reader and
# the windowed iteration helper.
#
# This code is in the public domain
#-------------------------------------------------------------------------------
from __future__ import annotations

from .sections import (
    DEFAULT_SECTION_WINDOW_SIZE,
    BoundedSectionReader,
    BoundedSectionStream,
    CompressedSectionReader,
    CompressedSectionStream,
    SectionDataReader,
    SectionDataReaderStream,
    SectionDataStream,
    SectionReader,
    SectionStream,
    StreamingSectionReader,
    StreamingSectionStream,
    iter_section_data,
)

__all__ = [
    'DEFAULT_SECTION_WINDOW_SIZE',
    'BoundedSectionReader',
    'BoundedSectionStream',
    'CompressedSectionReader',
    'CompressedSectionStream',
    'SectionDataReader',
    'SectionDataReaderStream',
    'SectionDataStream',
    'SectionReader',
    'SectionStream',
    'StreamingSectionReader',
    'StreamingSectionStream',
    'iter_section_data',
]
