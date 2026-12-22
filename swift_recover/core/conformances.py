"""The record lists (types, protocols, conformances), protocol conformance descriptors and associated types."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple, TypeVar

from .context import CStringCache, read_cstring
from .errors import LimitError, ParseError
from .image import MemoryImage, Target
from .mangled import MangledName, NameCache, read_name

__all__ = [
    "DIRECT_OBJC_CLASS_NAME", "DIRECT_TYPE_DESCRIPTOR", "INDIRECT_OBJC_CLASS", "INDIRECT_TYPE_DESCRIPTOR",
    "MAX_ASSOC_RECORDS", "MAX_LIST_ENTRIES", "AssocTypeDescriptor", "Conformance", "TypeRecord",
    "decode_conformance_record", "decode_protocol_record", "decode_type_record", "parse_assoc", "parse_conformance",
    "walk_assocty", "walk_records",
]

#: ``TypeReferenceKind`` values.
DIRECT_TYPE_DESCRIPTOR = 0
INDIRECT_TYPE_DESCRIPTOR = 1
DIRECT_OBJC_CLASS_NAME = 2
INDIRECT_OBJC_CLASS = 3
TYPE_REFERENCE_KINDS = ("direct type descriptor", "indirect type descriptor", "ObjC class name",
                        "indirect ObjC class")
MAX_LIST_ENTRIES = 1_000_000
MAX_ASSOC_RECORDS = 4096
_ASSOC_HEADER = 16
_FLAG_RETROACTIVE = 1 << 6
_FLAG_RESILIENT_WITNESSES = 1 << 16
_FLAG_GENERIC_WITNESS_TABLE = 1 << 17
_MAX_WARNINGS = 32

T = TypeVar("T")


@dataclass(frozen=True)
class TypeRecord:
    """One entry of ``__swift5_types``: the descriptor it points at (directly or through a slot)."""

    address: int
    kind: int
    target: Target


@dataclass(frozen=True)
class Conformance:
    """A protocol conformance descriptor."""

    address: int
    protocol: Optional[Target]
    type_kind: int
    type_target: Optional[Target]
    objc_name: Optional[str]
    witness_table: Optional[int]
    flags: int
    #: Why the Objective-C class name could not be read (``objc_name`` is then ``None``).
    error: str = ""

    @property
    def retroactive(self) -> bool:
        return bool(self.flags & _FLAG_RETROACTIVE)

    @property
    def conditional(self) -> int:
        return (self.flags >> 8) & 0xFF

    @property
    def resilient_witnesses(self) -> bool:
        return bool(self.flags & _FLAG_RESILIENT_WITNESSES)

    @property
    def generic_witness_table(self) -> bool:
        return bool(self.flags & _FLAG_GENERIC_WITNESS_TABLE)


@dataclass(frozen=True)
class AssocTypeDescriptor:
    """An associated type descriptor: the conforming type, the protocol and ``(name, type)`` records.

    A name or type that cannot be read is ``None`` (a record name ``""``)
    and the problem is in ``errors``; the record keeps its place.
    """

    address: int
    conforming: Optional[MangledName]
    protocol: Optional[MangledName]
    records: Tuple[Tuple[str, Optional[MangledName]], ...]
    record_size: int = 8
    errors: Tuple[str, ...] = ()

    @property
    def size(self) -> int:
        return _ASSOC_HEADER + len(self.records) * self.record_size


def _resolve_slot(image: MemoryImage, slot: int) -> Target:
    value = image.ptr(slot)
    return Target(value if value and image.mapped(value) else None, slot)


def decode_type_record(image: MemoryImage, addr: int) -> TypeRecord:
    """A ``__swift5_types`` entry: a relative pointer whose low 2 bits are a TypeReferenceKind (0 or 1)."""
    offset = image.i32(addr)
    if offset == 0:
        raise ParseError("null type record", addr)
    kind = offset & 3
    target = addr + (offset & ~3)
    if kind == DIRECT_TYPE_DESCRIPTOR:
        return TypeRecord(addr, kind, Target(target, None))
    if kind == INDIRECT_TYPE_DESCRIPTOR:
        return TypeRecord(addr, kind, _resolve_slot(image, target))
    raise ParseError(f"type record of unsupported kind {kind}", addr)


def decode_protocol_record(image: MemoryImage, addr: int) -> Target:
    """A ``__swift5_protos`` entry: an indirectable relative pointer (bit 0) with a reserved bit 1."""
    offset = image.i32(addr)
    if offset == 0:
        raise ParseError("null protocol record", addr)
    target = addr + (offset & ~3)
    if offset & 1:
        return _resolve_slot(image, target)
    return Target(target, None)


def decode_conformance_record(image: MemoryImage, addr: int) -> int:
    """A ``__swift5_proto`` entry: a direct relative pointer to a conformance descriptor."""
    target = image.rel_direct(addr, nullable=False)
    return target  # type: ignore[return-value]


def walk_records(image: MemoryImage, start: int, end: int, decode: Callable[[MemoryImage, int], T],
                 tick: Optional[Callable[[], None]] = None,
                 limit: int = MAX_LIST_ENTRIES) -> Tuple[List[T], List[str]]:
    """Decode every 32-bit entry of ``start..end``; bad entries are skipped with a warning.

    At most ``limit`` entries are read (a longer list gives a partial result
    and a warning).
    """
    items: List[T] = []
    warnings: List[str] = []
    count = max(0, (end - start) // 4)
    if count > limit:
        warnings.append(f"the list at {start:#x} has {count} entries; only the first {limit} are read")
        count = limit
    skipped = 0
    for index in range(count):
        addr = start + 4 * index
        if tick is not None and index % 256 == 0:
            tick()
        try:
            items.append(decode(image, addr))
        except ParseError as exc:
            skipped += 1
            if skipped <= _MAX_WARNINGS:
                warnings.append(f"skipped the list entry at {addr:#x}: {exc}")
    if skipped > _MAX_WARNINGS:
        warnings.append(f"{skipped - _MAX_WARNINGS} more list entries at {start:#x} were skipped")
    return items, warnings


def parse_conformance(image: MemoryImage, addr: int, strings: Optional[CStringCache] = None) -> Conformance:
    """Parse the protocol conformance descriptor at ``addr`` (all four TypeReferenceKinds; an Objective-C class name
    is read through ``strings`` when it is given)."""
    if addr % 4:
        raise ParseError("conformance descriptor is not 4-byte aligned", addr)
    protocol = image.rel_indirectable(addr)
    flags = image.u32(addr + 12)
    kind = (flags >> 3) & 7
    reference = image.rel_direct(addr + 4, nullable=False)
    type_target: Optional[Target] = None
    objc_name: Optional[str] = None
    error = ""
    if kind == DIRECT_TYPE_DESCRIPTOR:
        type_target = Target(reference, None)
    elif kind in (INDIRECT_TYPE_DESCRIPTOR, INDIRECT_OBJC_CLASS):
        type_target = _resolve_slot(image, reference)  # type: ignore[arg-type]
    elif kind == DIRECT_OBJC_CLASS_NAME:
        try:
            objc_name, _bad = read_cstring(image, reference, strings)  # type: ignore[arg-type]
        except ParseError as exc:
            error = f"the Objective-C class name could not be read: {exc}"
    else:
        raise ParseError(f"conformance of unknown type reference kind {kind}", addr)
    witness_table = image.rel_direct(addr + 8, nullable=True)
    return Conformance(addr, protocol, kind, type_target, objc_name, witness_table, flags, error)


def parse_assoc(image: MemoryImage, addr: int, names: Optional[NameCache] = None,
                tick: Optional[Callable[[], None]] = None,
                strings: Optional[CStringCache] = None) -> AssocTypeDescriptor:
    """Parse the associated type descriptor at ``addr`` (mangled names through ``names`` and the associated type
    names through ``strings`` when they are given)."""
    if addr % 4:
        raise ParseError("associated type descriptor is not 4-byte aligned", addr)
    remaining = image.remaining(addr)
    if remaining < _ASSOC_HEADER:
        raise ParseError("truncated associated type descriptor", addr)
    count = image.u32(addr + 8)
    record_size = image.u32(addr + 12)
    if count > MAX_ASSOC_RECORDS:
        raise LimitError(f"{count} associated types is more than {MAX_ASSOC_RECORDS}", addr)
    if not 8 <= record_size <= 64 or record_size % 4:
        raise ParseError(f"implausible associated type record size {record_size}", addr)
    if count * record_size > remaining - _ASSOC_HEADER:
        raise ParseError(f"{count} associated type records do not fit in the data", addr)
    errors: List[str] = []

    def mangled(field: int, nullable: bool, what: str) -> Optional[MangledName]:
        try:
            target = image.rel_direct(field, nullable=nullable)
            return read_name(image, target, names) if target is not None else None
        except ParseError as exc:
            errors.append(f"{what}: {exc}")
            return None

    conforming = mangled(addr, False, "conforming type")
    protocol = mangled(addr + 4, False, "protocol")
    records: List[Tuple[str, Optional[MangledName]]] = []
    for index in range(count):
        if tick is not None and not index & 63:
            tick()
        at = addr + _ASSOC_HEADER + index * record_size
        name = ""
        try:
            name_at = image.rel_direct(at, nullable=False)
            name, _bad = read_cstring(image, name_at, strings)  # type: ignore[arg-type]
        except ParseError as exc:
            errors.append(f"associated type {index}: {exc}")
        records.append((name, mangled(at + 4, True, f"associated type {name or index}")))
    return AssocTypeDescriptor(addr, conforming, protocol, tuple(records), record_size, tuple(errors))


def walk_assocty(image: MemoryImage, start: int, end: int, tick: Optional[Callable[[], None]] = None,
                 names: Optional[NameCache] = None,
                 strings: Optional[CStringCache] = None) -> Tuple[List[AssocTypeDescriptor], List[str]]:
    """Every associated type descriptor laid out back to back in ``start..end`` (stops at the first one whose
    header is bad; a name that cannot be read is kept in the descriptor's ``errors``)."""
    found: List[AssocTypeDescriptor] = []
    warnings: List[str] = []
    pos = start
    while pos + _ASSOC_HEADER <= end:
        if tick is not None:
            tick()
        try:
            descriptor = parse_assoc(image, pos, names, tick, strings)
        except ParseError as exc:
            warnings.append(f"the associated type descriptors at {start:#x} could not be read past {pos:#x}: {exc}")
            break
        found.append(descriptor)
        if pos + descriptor.size > end:
            warnings.append(f"the associated type descriptor at {pos:#x} runs past the end of its section")
            break
        pos += descriptor.size
    return found, warnings
