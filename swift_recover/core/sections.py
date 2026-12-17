"""Where the Swift 5 reflection metadata lives: section names of Mach-O and ELF, and the ELF symbol fallback."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Dict, Iterable, List, Mapping, Optional, Tuple

__all__ = ["ELF_NAMES", "KEYS", "LEGACY_PREFIXES", "LIST_KEYS", "MACHO_NAMES", "RECORD_KEYS", "SwiftSections",
           "canonical", "locate"]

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
_MAX_RANGES = 4096


@dataclass(frozen=True)
class SwiftSections:
    """Address ranges per canonical key, the object format they say, legacy sections and warnings."""

    ranges: Mapping[str, Tuple[Tuple[int, int], ...]]
    fmt: Optional[str]
    legacy: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()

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
    with a warning.
    """
    found: Dict[str, List[Tuple[int, int]]] = {key: [] for key in KEYS}
    warnings: List[str] = []
    legacy: List[str] = []
    macho = elf = False
    count = 0
    for entry in sections:
        count += 1
        if count > _MAX_RANGES:
            warnings.append(f"more than {_MAX_RANGES} sections; the rest are ignored")
            break
        try:
            name, start, end = entry
            start, end = int(start), int(end)
        except (TypeError, ValueError):
            warnings.append("a section entry could not be read")
            continue
        short = canonical(name)
        if short.startswith(LEGACY_PREFIXES):
            legacy.append(str(name))
            continue
        key = MACHO_NAMES.get(short)
        if key is not None:
            macho = True
        else:
            key = ELF_NAMES.get(short)
            if key is None:
                continue
            elf = True
        _add(found, key, str(name), start, end, warnings)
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
    return SwiftSections(ranges, fmt, tuple(legacy), tuple(warnings))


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
