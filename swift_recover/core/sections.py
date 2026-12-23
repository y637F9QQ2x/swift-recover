"""Where the Swift 5 reflection metadata lives: section names of Mach-O and ELF, and the ELF symbol fallback."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

__all__ = ["COFF_PREFIX", "ELF_NAMES", "KEYS", "LEGACY_PREFIXES", "LIST_KEYS", "MACHO_NAMES", "RECORD_KEYS",
           "SwiftSections", "canonical", "locate"]

#: The canonical keys of the sections this plugin reads.
KEYS = ("types", "types2", "fieldmd", "protos", "proto", "assocty", "reflstr", "typeref")
#: Keys of the sections that are lists of 32-bit relative pointers.
LIST_KEYS = ("types", "types2", "protos", "proto")
#: Keys of the sections made of 4-byte aligned records (the others hold strings of any length).
RECORD_KEYS = LIST_KEYS + ("fieldmd", "assocty")
MACHO_NAMES: Mapping[str, str] = MappingProxyType({
    "__swift5_types": "types",
    "__swift5_types2": "types2",
    "__swift5_fieldmd": "fieldmd",
    "__swift5_protos": "protos",
    "__swift5_proto": "proto",
    "__swift5_assocty": "assocty",
    "__swift5_reflstr": "reflstr",
    "__swift5_typeref": "typeref",
})
ELF_NAMES: Mapping[str, str] = MappingProxyType({
    "swift5_type_metadata": "types",
    "swift5_fieldmd": "fieldmd",
    "swift5_protocols": "protos",
    "swift5_protocol_conformances": "proto",
    "swift5_assocty": "assocty",
    "swift5_reflstr": "reflstr",
    "swift5_typeref": "typeref",
})
#: Section names of the reflection metadata of Swift before 5 (a different, unsupported format).
LEGACY_PREFIXES = ("__swift3_", "__swift4_", "swift3_", "swift4_")
#: Prefix of the section names of the Swift 5 metadata in PE/COFF images (``.sw5tymd``, ``.sw5flmd``, ``.sw5prt``,
#: ``.sw5prtc``, ``.sw5asty``, ``.sw5rfst``, ``.sw5tyrf`` and more, after SwiftRT-COFF.cpp), a format not read here.
COFF_PREFIX = "sw5"
#: The PE/COFF Swift 5 section names (without the leading dot) that SwiftRT-COFF.cpp lists.
_COFF_NAMES = ("sw5tymd", "sw5flmd", "sw5prtc", "sw5prt", "sw5asty", "sw5rfst", "sw5tyrf", "sw5bltn", "sw5cptr",
               "sw5mpen", "sw5acfn", "sw5ratt", "sw5test", "sw5repl", "sw5reps")
#: Most Swift sections read, and separately most legacy, PE/COFF or unreadable section entries listed (other
#: sections do not count; unread entries past the cap are counted, not listed, and do not end the scan).
_MAX_RANGES = 4096
#: Most section entries looked at in all (each one that is not a Swift section costs one name lookup).
_MAX_SECTIONS = 1 << 20


@dataclass(frozen=True)
class SwiftSections:
    """Address ranges per canonical key, the object format they say, legacy sections, warnings and the names of
    PE/COFF Swift sections (``coff``: Swift 5 metadata in a format not read here)."""

    ranges: Mapping[str, Tuple[Tuple[int, int], ...]]
    fmt: Optional[str]
    legacy: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    coff: Tuple[str, ...] = ()

    def get(self, key: str) -> Tuple[Tuple[int, int], ...]:
        return self.ranges.get(key, ())

    @property
    def empty(self) -> bool:
        return not any(self.ranges.get(key) for key in KEYS)


def canonical(name: str) -> str:
    """A section name without a Mach-O segment prefix (``SEG.`` or ``SEG,``) or one leading dot."""
    name = str(name).strip()
    if name.startswith("."):
        return name[1:]
    for separator in (",", "."):
        segment, found, section = name.partition(separator)
        if found and segment.startswith("__") and section:
            return section
    return name


def locate(sections: Iterable[Tuple[str, int, int]], symbols: Iterable[Tuple[str, int]] = ()) -> SwiftSections:
    """Find the Swift sections among ``(name, start, end)`` triples.

    Mach-O names may carry a segment prefix; ELF names have no leading dot
    (one is tolerated).  When the ELF sections are missing (no section
    headers), the ``__start_<name>``/``__stop_<name>`` symbols the linker
    defines are used instead.  Several sections with the same name are all
    kept; a record section whose size is not a multiple of 4 is cut down
    with a warning.  PE/COFF Swift sections (``.sw5*``) are not read; their
    names are listed in ``coff`` so that the caller can say why nothing was
    found.
    """
    found: Dict[str, List[Tuple[int, int]]] = {key: [] for key in KEYS}
    warnings: List[str] = []
    legacy: List[str] = []
    coff: List[str] = []
    macho = elf = False
    count = kept = unread_count = 0
    for entry in sections:
        count += 1
        if count > _MAX_SECTIONS:
            warnings.append(f"more than {_MAX_SECTIONS} sections; the rest are ignored")
            break
        key: Optional[str] = None
        unread: List[str] = legacy
        try:
            name, start, end = entry
            start, end = int(start), int(end)
        except (TypeError, ValueError):
            name = None
        else:
            short = canonical(name)
            if not short.startswith(LEGACY_PREFIXES):
                key = MACHO_NAMES.get(short) or ELF_NAMES.get(short)
                if key is None:
                    if not _is_coff(name):
                        continue
                    unread = coff
        if key is None:
            unread_count += 1
            if unread_count > _MAX_RANGES:
                continue
        else:
            kept += 1
            if kept > _MAX_RANGES:
                warnings.append(f"more than {_MAX_RANGES} Swift sections; the rest are ignored")
                break
        if name is None:
            warnings.append("a section entry could not be read")
        elif key is None:
            unread.append(str(name))
        else:
            if short in MACHO_NAMES:
                macho = True
            else:
                elf = True
            _add(found, key, str(name), start, end, warnings)
    if unread_count > _MAX_RANGES:
        warnings.append(f"more than {_MAX_RANGES} Swift sections that are not read; "
                        f"{unread_count - _MAX_RANGES} more are not listed")
    symbol_table: Dict[str, int] = {}
    for entry in symbols:
        try:
            name, address = entry
            if isinstance(name, str) and name.startswith(("__start_swift5_", "__stop_swift5_")):
                symbol_table.setdefault(name, int(address))
        except (TypeError, ValueError):
            continue
    for elf_name, key in ELF_NAMES.items():
        if found[key]:
            continue
        start = symbol_table.get(f"__start_{elf_name}")
        stop = symbol_table.get(f"__stop_{elf_name}")
        if start is None or stop is None:
            continue
        if stop < start:
            warnings.append(f"__stop_{elf_name} lies before __start_{elf_name}; ignored")
            continue
        elf = True
        _add(found, key, f"__start_{elf_name}", start, stop, warnings)
    fmt = "mach-o" if macho else "elf" if elf else None
    ranges = MappingProxyType({key: tuple(sorted(set(spans))) for key, spans in found.items()})
    return SwiftSections(ranges, fmt, tuple(legacy), tuple(warnings), tuple(coff))


def _is_coff(name: str) -> bool:
    """Whether ``name`` (no segment prefix, at most one leading dot) is a PE/COFF Swift 5 section name."""
    name = str(name).strip()
    if name.startswith("."):
        name = name[1:]
    return name.startswith(_COFF_NAMES)


def _add(found: Dict[str, List[Tuple[int, int]]], key: str, name: str, start: int, end: int,
         warnings: List[str]) -> None:
    if start < 0 or end < start:
        warnings.append(f"section {name} has an invalid range; ignored")
        return
    size = end - start
    if size % 4 and key in RECORD_KEYS:
        warnings.append(f"section {name} is {size} bytes, not a multiple of 4; the last {size % 4} are ignored")
        end = start + size - size % 4
    if end > start:
        found[key].append((start, end))
