"""Plans for Binary Ninja types: structures for fixed-layout structs and classes, enumerations for simple enums.

A structure is planned only from facts the binary states: a non-generic
type whose metadata needs no runtime initialization, with a static field
offset vector and a size.  Member types are chosen conservatively: Swift's
fixed-width integers, floating point types and ``Bool``; one pointer for a
class reference (also optional or unowned), ``AnyObject``, an
``Unsafe*Pointer``/``OpaquePointer`` and the single reference of an
``Array``, ``Dictionary`` or ``Set``; ``void*`` for a ``weak`` reference
(it holds a side table reference, not the object); a planned struct or enum
by name when its width fits; ``uint8_t[span]`` for everything else.  An
enumeration is planned only for an enum whose layout shows the native
no-payload numbering (cases 0 to n-1 in the smallest tag, with the unused
tag values as extra inhabitants); a C-compatible ``@objc`` enum stores its
raw values instead.  Names are one qualified-name component,
``module.Type``, with control characters and backticks replaced.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Set, Tuple

from .context import CLASS, ENUM
from .metadata import Layout
from .mangled import Shape
from .recover import SwiftAnalysis, SwiftType, TypeText

__all__ = ["REASON_INCOMPLETE_NAME", "REASON_OBJC_ENUM", "EnumPlan", "MemberPlan", "StructPlan", "TypePlan",
           "member_type", "plan_types", "primitive"]

MAX_MEMBER_NAME = 256
MAX_TYPE_NAME = 1024
#: Most members and cases one plan holds in all (types past it are not planned).
MAX_PLANNED_MEMBERS = 1 << 20
REASON_OBJC_ENUM = "C-compatible (@objc) enum: case values are raw values"
REASON_INCOMPLETE_NAME = "the full name of the type could not be recovered"
REASON_TOO_MANY = "this analysis has more members than are planned in all"
#: Parts of a full name that mean a parent could not be named.
_INCOMPLETE = ("(cycle)", "(extension)", "<invalid", "<external", "(...)")
_FIXED: Mapping[str, Tuple] = MappingProxyType({
    "Swift.Int8": ("int", 1, True), "Swift.Int16": ("int", 2, True), "Swift.Int32": ("int", 4, True),
    "Swift.Int64": ("int", 8, True), "Swift.UInt8": ("int", 1, False), "Swift.UInt16": ("int", 2, False),
    "Swift.UInt32": ("int", 4, False), "Swift.UInt64": ("int", 8, False), "Swift.Float": ("float", 4),
    "Swift.Double": ("float", 8), "Swift.Bool": ("bool",), "Builtin.Int8": ("int", 1, False),
    "Builtin.Int16": ("int", 2, False), "Builtin.Int32": ("int", 4, False), "Builtin.Int64": ("int", 8, False),
})
_POINTERS = frozenset({
    "Swift.UnsafePointer", "Swift.UnsafeMutablePointer", "Swift.UnsafeRawPointer", "Swift.UnsafeMutableRawPointer",
    "Swift.OpaquePointer", "Swift.AutoreleasingUnsafeMutablePointer", "Builtin.NativeObject", "Builtin.RawPointer",
    "Builtin.BridgeObject", "Builtin.UnknownObject",
})
_REFERENCES = frozenset({"array", "dictionary", "set", "anyobject"})


class MemberPlan(NamedTuple):
    """One member: ``bn`` is ``('int', width, signed)``, ``('float', width)``, ``('bool',)``,
    ``('pointer', target name or None, target class or None, target width)``,
    ``('named', name, 'struct'|'enum'|'class', width)`` or ``('bytes', count)``."""

    offset: int
    name: str
    swift_type: str
    bn: Tuple


class StructPlan(NamedTuple):
    name: str
    descriptor: int
    kind: str
    width: int
    members: Tuple[MemberPlan, ...]
    full_name: str = ""


class EnumPlan(NamedTuple):
    name: str
    descriptor: int
    width: int
    cases: Tuple[Tuple[str, int], ...]
    full_name: str = ""


class TypePlan(NamedTuple):
    structs: Tuple[StructPlan, ...]
    enums: Tuple[EnumPlan, ...]
    skipped: Mapping[int, str]

    def reason(self, address: int) -> Optional[str]:
        return self.skipped.get(address)


class _Planned(NamedTuple):
    name: str
    cls: str
    width: int


def primitive(name: str, ptrsize: int) -> Optional[Tuple]:
    """The member type of a Swift primitive (``Swift.Int`` is pointer-sized), ``None`` for anything else."""
    if name == "Swift.Int":
        return ("int", ptrsize, True)
    if name in ("Swift.UInt", "Builtin.Word"):
        return ("int", ptrsize, False)
    return _FIXED.get(name)


def _width(bn: Tuple, ptrsize: int) -> int:
    kind = bn[0]
    if kind in ("int", "float"):
        return bn[1]
    if kind == "bool":
        return 1
    if kind == "pointer":
        return ptrsize
    if kind == "named":
        return bn[3]
    return bn[1]


def _class_pointer(name: str, planned: Mapping[str, _Planned]) -> Tuple:
    target = planned.get(name)
    if target is not None and target.cls == "class":
        return ("pointer", target.name, "class", target.width)
    return ("pointer", None, None, 0)


def member_type(shape: Optional[Shape], ptrsize: int, planned: Mapping[str, _Planned] = MappingProxyType({})
                ) -> Optional[Tuple]:
    """The member type for a field of ``shape`` (``None``: bytes), before checking that it fits."""
    if shape is None:
        return None
    kind = shape.kind
    if kind in ("struct", "enum", "builtin"):
        if shape.nominal in _POINTERS:
            return ("pointer", None, None, 0)
        if shape.generic:
            return None
        found = primitive(shape.nominal, ptrsize)
        if found is not None:
            return found
        target = planned.get(shape.nominal)
        if target is not None and target.cls in ("struct", "enum"):
            return ("named", target.name, target.cls, target.width)
        return None
    if kind == "class":
        return _class_pointer(shape.nominal, planned)
    if kind in _REFERENCES:
        return ("pointer", None, None, 0)
    if kind == "tuple":
        return ("bytes", 0)  # the empty tuple takes no space
    inner = shape.inner
    if kind == "reference" and inner is not None and inner.kind == "optional":
        inner = inner.inner
    if kind in ("optional", "reference") and inner is not None:
        if inner.kind == "class":
            if shape.storage == "weak":
                return ("pointer", None, None, 0)  # a weak reference holds a side table reference
            return _class_pointer(inner.nominal, planned)
        if inner.kind in _REFERENCES or inner.nominal in _POINTERS:
            return ("pointer", None, None, 0)
    return None


def _text_type(text: str, ptrsize: int) -> Optional[Tuple]:
    found = primitive(text, ptrsize)
    if found is not None:
        return found
    return ("pointer", None, None, 0) if text in _POINTERS else None


def _clean(name: str, limit: int) -> str:
    """``name`` cut to ``limit`` characters, with control characters and backticks replaced by ``_``."""
    return "".join(c if c.isprintable() and c != "`" else "_" for c in name[:limit])


class _Names:
    """Unique names: a repeated name gets ``_2``, ``_3``... continuing from the last suffix used for it."""

    __slots__ = ("used", "suffixes")

    def __init__(self) -> None:
        self.used: Set[str] = set()
        self.suffixes: Dict[str, int] = {}

    def add(self, name: str) -> str:
        if name not in self.used:
            self.used.add(name)
            return name
        suffix = self.suffixes.get(name, 2)
        candidate = f"{name}_{suffix}"
        while candidate in self.used:
            suffix += 1
            candidate = f"{name}_{suffix}"
        self.suffixes[name] = suffix + 1
        self.used.add(candidate)
        return candidate


def _member_name(name: str, index: int, used: _Names) -> str:
    return used.add(_clean(name, MAX_MEMBER_NAME) or f"field_{index}")


def _struct_reason(item: SwiftType) -> Optional[str]:
    layout = item.layout
    if not isinstance(layout, Layout):
        return layout if isinstance(layout, str) else "no static type metadata was found"
    descriptor = item.descriptor
    if descriptor.num_fields and item.field_descriptor is None:
        return "the field descriptor is missing"
    if len(item.fields) != descriptor.num_fields:
        return f"the field descriptor lists {len(item.fields)} fields, the type descriptor {descriptor.num_fields}"
    if len(layout.offsets) != descriptor.num_fields:
        return "the metadata has no field offset for every field"
    if layout.size == 0:
        return "empty type (size 0)"
    return None


def _enum_reason(item: SwiftType) -> Optional[str]:
    descriptor = item.descriptor
    if descriptor.num_payload_cases:
        return "enum with payload cases: no enumeration is made"
    if descriptor.num_empty_cases < 2:
        return "enum with fewer than two cases (size 0)"
    layout = item.layout
    if not isinstance(layout, Layout):
        return layout if isinstance(layout, str) else "no static type metadata was found"
    if layout.size not in (1, 2, 4, 8):
        return f"unexpected enum size {layout.size}"
    cases = descriptor.num_empty_cases
    if len(item.fields) != cases:
        return f"the field descriptor lists {len(item.fields)} cases, the type descriptor {cases}"
    # A native enum without payloads numbers its cases 0 to n-1 in the smallest tag that holds them, and the
    # tag values it does not use are its extra inhabitants.  A C-compatible (@objc) enum is laid out as its raw
    # type (often with the builtin integer value witness table) and stores the raw values.
    tag = 1 if cases <= 1 << 8 else 2 if cases <= 1 << 16 else 4
    if not layout.vwt_local or layout.size != tag or layout.extra_inhabitants != (1 << (8 * tag)) - cases:
        return REASON_OBJC_ENUM
    return None


Tick = Optional[Callable[[], None]]


def plan_types(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]] = None,
               ptrsize: Optional[int] = None, tick: Tick = None) -> TypePlan:
    """Structures and enumerations to create, and why the other types get none.

    ``tick`` (a cancellation poll) is called for every type and every 256
    members.  Type names are cleaned once here (control characters and
    backticks replaced, at most :data:`MAX_TYPE_NAME` characters); a name
    that several types share gets the descriptor address as a suffix.
    """
    ptrsize = ptrsize or analysis.ptrsize
    display = display or {}
    skipped: Dict[int, str] = {}
    candidates: List[Tuple[SwiftType, str, int]] = []
    owners: Dict[int, SwiftType] = {}
    budget = MAX_PLANNED_MEMBERS
    for item in analysis.types:
        if tick is not None:
            tick()
        kind = item.descriptor.kind
        if any(marker in item.full_name for marker in _INCOMPLETE):
            skipped[item.address] = REASON_INCOMPLETE_NAME
            continue
        fields = item.field_descriptor
        if fields is not None and fields.records:
            # Every type has a field descriptor of its own; one that several types point at is planned once.
            owner = owners.setdefault(fields.address, item)
            if owner is not item:
                skipped[item.address] = f"its field descriptor is the one of {owner.full_name}"
                continue
        reason = _enum_reason(item) if kind == ENUM else _struct_reason(item)
        if reason is None and len(item.fields) > budget:
            reason = REASON_TOO_MANY
        if reason is not None:
            skipped[item.address] = reason
            continue
        budget -= len(item.fields)
        layout = item.layout
        candidates.append((item, "enum" if kind == ENUM else "class" if kind == CLASS else "struct",
                           layout.size))  # type: ignore[union-attr]
    raw_counts: Dict[str, int] = {}
    clean_counts: Dict[str, int] = {}
    cleaned: Dict[int, str] = {}
    for item, _cls, _width_ in candidates:
        cleaned[item.address] = _clean(item.full_name, MAX_TYPE_NAME)
        raw_counts[item.full_name] = raw_counts.get(item.full_name, 0) + 1
        clean_counts[cleaned[item.address]] = clean_counts.get(cleaned[item.address], 0) + 1
    planned: Dict[str, _Planned] = {}
    names: Dict[int, str] = {}
    taken = _Names()
    for item, cls, width in candidates:
        base = cleaned[item.address]
        name = taken.add(base if clean_counts[base] == 1 else f"{base}_{item.address:x}")
        names[item.address] = name
        if raw_counts[item.full_name] == 1:
            planned[item.full_name] = _Planned(name, cls, width)
    structs: List[StructPlan] = []
    enums: List[EnumPlan] = []
    for item, cls, width in candidates:
        if tick is not None:
            tick()
        name = names[item.address]
        if cls == "enum":
            used = _Names()
            cases = []
            for index, info in enumerate(item.fields):
                if tick is not None and not index & 255:
                    tick()
                cases.append((_member_name(info.name, index, used), index))
            enums.append(EnumPlan(name, item.address, width, tuple(cases), item.full_name))
            continue
        members = _members(item, width, ptrsize, planned, display, tick)
        structs.append(StructPlan(name, item.address, cls, width, tuple(members), item.full_name))
    return TypePlan(tuple(structs), tuple(enums), MappingProxyType(skipped))


def _members(item: SwiftType, width: int, ptrsize: int, planned: Mapping[str, _Planned],
             display: Mapping[str, str], tick: Tick = None) -> List[MemberPlan]:
    layout = item.layout
    offsets = list(layout.offsets)  # type: ignore[union-attr]
    members: List[MemberPlan] = []
    used = _Names()
    first = offsets[0] if offsets else width
    if item.descriptor.kind == CLASS:
        members += _class_header(item, first, ptrsize, planned, used)
    # The next larger offset after each field (offsets never decrease): one pass from the end.
    following = [width] * len(offsets)
    for index in range(len(offsets) - 2, -1, -1):
        following[index] = offsets[index + 1] if offsets[index + 1] > offsets[index] else following[index + 1]
    for index, info in enumerate(item.fields):
        if tick is not None and not index & 255:
            tick()
        offset = offsets[index]
        span = following[index] - offset
        if span <= 0 or (index + 1 < len(offsets) and offsets[index + 1] == offset):
            continue  # nothing after it, or the next field starts at the same offset: this one takes no space
        name = _member_name(info.name, index, used)
        bn = _field_type(info.type, ptrsize, planned, display)
        if bn == ("bytes", 0):
            continue
        if bn is None or _width(bn, ptrsize) > span:
            bn = ("bytes", span)
        members.append(MemberPlan(offset, name, info.type.show(display) or "?", bn))
    return members


def _field_type(text: TypeText, ptrsize: int, planned: Mapping[str, _Planned],
                display: Mapping[str, str]) -> Optional[Tuple]:
    if text.shape is not None:
        return member_type(text.shape, ptrsize, planned)
    if text.pure is not None and text.pure in display:
        return _text_type(display[text.pure], ptrsize)
    return None


def _class_header(item: SwiftType, first: int, ptrsize: int, planned: Mapping[str, _Planned],
                  used: _Names) -> List[MemberPlan]:
    if item.superclass.name is None:
        if first < 2 * ptrsize:
            return []
        used.add("metadata")
        used.add("refCounts")
        return [MemberPlan(0, "metadata", "metadata", ("pointer", None, None, 0)),
                MemberPlan(ptrsize, "refCounts", "reference counts", ("int", ptrsize, False))]
    if first <= 0:
        return []
    shape = item.superclass.shape
    target = planned.get(shape.nominal) if shape is not None and shape.kind == "class" else None
    used.add("super")
    if target is not None and target.cls == "class" and target.width <= first:
        return [MemberPlan(0, "super", item.superclass.show(), ("named", target.name, "class", target.width))]
    return [MemberPlan(0, "super", item.superclass.show() or "superclass", ("bytes", first))]
