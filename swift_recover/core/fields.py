"""Field descriptors (``__swift5_fieldmd``): the stored properties, enum cases and superclass of a type."""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, List, Mapping, Optional, Tuple

from .context import CStringCache, read_cstring
from .errors import LimitError, ParseError
from .image import MemoryImage
from .mangled import MangledName, NameCache, read_name

__all__ = ["FIELD_KINDS", "FieldDescriptor", "FieldRecord", "MAX_FIELDS", "parse_field_descriptor",
           "walk_fieldmd"]

#: ``FieldDescriptorKind`` values and their names.
FIELD_KINDS: Mapping[int, str] = MappingProxyType({
    0: "struct", 1: "class", 2: "enum", 3: "multi-payload enum", 4: "protocol", 5: "class protocol",
    6: "objc protocol", 7: "objc class", 8: "COM protocol",
})
MAX_FIELDS = 65536
HEADER_SIZE = 16
MIN_RECORD_SIZE = 12
MAX_RECORD_SIZE = 64
FLAG_INDIRECT = 0x1
FLAG_VAR = 0x2
FLAG_ARTIFICIAL = 0x4


@dataclass(frozen=True)
class FieldRecord:
    """One stored property or enum case."""

    address: int
    flags: int
    name: str
    type: Optional[MangledName]
    error: str = ""

    @property
    def indirect(self) -> bool:
        return bool(self.flags & FLAG_INDIRECT)

    @property
    def var(self) -> bool:
        return bool(self.flags & FLAG_VAR)

    @property
    def artificial(self) -> bool:
        return bool(self.flags & FLAG_ARTIFICIAL)


@dataclass(frozen=True)
class FieldDescriptor:
    """A field descriptor: the mangled type it describes, its superclass and its records."""

    address: int
    kind: int
    type_name: Optional[MangledName]
    superclass: Optional[MangledName]
    records: Tuple[FieldRecord, ...]
    record_size: int = MIN_RECORD_SIZE
    #: Why the type name or the superclass could not be read (that name is then ``None``).
    error: str = ""

    @property
    def size(self) -> int:
        return HEADER_SIZE + len(self.records) * self.record_size

    @property
    def kind_name(self) -> str:
        return FIELD_KINDS.get(self.kind, f"kind {self.kind}")


def _mangled(image: MemoryImage, field: int, names: Optional[NameCache]) -> Tuple[Optional[MangledName], str]:
    try:
        target = image.rel_direct(field, nullable=True)
        if target is None:
            return None, ""
        return read_name(image, target, names), ""
    except ParseError as exc:
        return None, str(exc)


def parse_field_descriptor(image: MemoryImage, addr: int, names: Optional[NameCache] = None,
                           tick: Optional[Callable[[], None]] = None, *, allow_unknown_kind: bool = False,
                           max_records: Optional[int] = None,
                           strings: Optional[CStringCache] = None) -> FieldDescriptor:
    """Parse the field descriptor at ``addr``.

    The record size must be 12 to 64 bytes (records are stepped by it), the
    count at most :data:`MAX_FIELDS` (and at most ``max_records`` when the
    caller has a budget), and the records must fit in the bytes the region
    has left.  A record whose name or type cannot be read keeps its place
    with the problem in ``error``.  An unknown ``FieldDescriptorKind`` is a
    ``ParseError`` unless ``allow_unknown_kind`` (its size does not depend on
    the kind).  Mangled names are read through ``names`` and field names
    through ``strings`` when they are given (records that share a name then
    share one ``str``); ``tick`` is called while the records are read.
    """
    if addr % 4:
        raise ParseError("field descriptor is not 4-byte aligned", addr)
    remaining = image.remaining(addr)
    if remaining < HEADER_SIZE:
        raise ParseError("truncated field descriptor", addr)
    kind = image.u16(addr + 8)
    if kind not in FIELD_KINDS and not allow_unknown_kind:
        raise ParseError(f"unknown field descriptor kind {kind}", addr)
    record_size = image.u16(addr + 10)
    if not MIN_RECORD_SIZE <= record_size <= MAX_RECORD_SIZE or record_size % 4:
        raise ParseError(f"implausible field record size {record_size}", addr)
    count = image.u32(addr + 12)
    if count > MAX_FIELDS:
        raise LimitError(f"{count} fields is more than {MAX_FIELDS}", addr)
    if count * record_size > remaining - HEADER_SIZE:
        raise ParseError(f"{count} field records do not fit in the data", addr)
    if max_records is not None and count > max_records:
        raise LimitError(f"{count} field records are more than the {max(0, max_records)} this analysis still reads",
                         addr)
    type_name, type_error = _mangled(image, addr, names)
    superclass, superclass_error = _mangled(image, addr + 4, names)
    problems = [f"type name: {type_error}"] if type_error else []
    if superclass_error:
        problems.append(f"superclass: {superclass_error}")
    records: List[FieldRecord] = []
    for index in range(count):
        if tick is not None and not index & 63:
            tick()
        at = addr + HEADER_SIZE + index * record_size
        flags = image.u32(at)
        field_type, error = _mangled(image, at + 4, names)
        name = ""
        try:
            name_at = image.rel_direct(at + 8, nullable=True)
            if name_at is not None:
                name, bad = read_cstring(image, name_at, strings)
                if bad:
                    error = error or "field name is not valid UTF-8"
        except ParseError as exc:
            error = error or str(exc)
        records.append(FieldRecord(at, flags, name, field_type, error))
    return FieldDescriptor(addr, kind, type_name, superclass, tuple(records), record_size, "; ".join(problems))


def walk_fieldmd(image: MemoryImage, start: int, end: int, tick: Optional[Callable[[], None]] = None,
                 names: Optional[NameCache] = None,
                 strings: Optional[CStringCache] = None) -> Tuple[List[FieldDescriptor], List[str]]:
    """Every field descriptor laid out back to back in ``start..end``.

    A descriptor of an unknown kind is kept (shown as ``kind N``): its size
    does not depend on the kind, so the walk can step over it.  The walk
    stops at the first descriptor that cannot be parsed (with a warning):
    what follows it cannot be found without its size.
    """
    found: List[FieldDescriptor] = []
    warnings: List[str] = []
    pos = start
    while pos + HEADER_SIZE <= end:
        if tick is not None:
            tick()
        try:
            descriptor = parse_field_descriptor(image, pos, names, tick, allow_unknown_kind=True,
                                                strings=strings)
        except ParseError as exc:
            warnings.append(f"the field descriptors at {start:#x} could not be read past {pos:#x}: {exc}")
            break
        if pos + descriptor.size > end:
            warnings.append(f"the field descriptor at {pos:#x} runs past the end of its section")
            found.append(descriptor)
            break
        found.append(descriptor)
        pos += descriptor.size
    return found, warnings
