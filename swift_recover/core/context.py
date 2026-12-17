"""Context descriptors (modules, extensions, anonymous contexts, protocols and nominal types) and their names.

Only the fixed-offset headers of ``TargetContextDescriptor`` and its
subclasses are read (the layouts of ``include/swift/ABI/Metadata.h``); the
trailing objects (generic parameters, vtables, override tables) are not.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, Optional, Set, Tuple, Union

from .errors import LimitError, ParseError
from .image import MAX_CSTRING, MemoryImage, Target
from .mangled import MangledName, NameCache, SymRef, read_name, render, symbol_type

__all__ = [
    "ANONYMOUS", "CLASS", "ENUM", "EXTENSION", "KIND_NAMES", "MAX_EXTERNAL_NAME", "MAX_NAME", "MAX_PARENT_DEPTH",
    "MAX_RENAMES", "MODULE", "OPAQUE_TYPE", "PROTOCOL", "STRUCT", "TYPE_KINDS", "ContextDescriptor", "ContextTable",
    "decode_name", "parse_context",
]

MODULE = 0
EXTENSION = 1
ANONYMOUS = 2
PROTOCOL = 3
OPAQUE_TYPE = 4
CLASS = 16
STRUCT = 17
ENUM = 18
KIND_NAMES: Mapping[int, str] = MappingProxyType({
    MODULE: "module", EXTENSION: "extension", ANONYMOUS: "anonymous", PROTOCOL: "protocol",
    OPAQUE_TYPE: "opaque type", CLASS: "class", STRUCT: "struct", ENUM: "enum",
})
TYPE_KINDS = frozenset({CLASS, STRUCT, ENUM})
#: Deepest chain of parents (and of names that refer to other contexts) that is followed.
MAX_PARENT_DEPTH = 64
#: Longest full name kept (longer ones are cut and end in ``...``).
MAX_NAME = 4096
#: Longest symbol name used for a context outside the image (longer ones are shown as ``<external 0x...>``).
MAX_EXTERNAL_NAME = 1024
#: How often one table names a context again (a name that depends on where it was asked from) before it
#: answers with the name it gave last time.
MAX_RENAMES = 1 << 16
_FLAG_GENERIC = 0x80
_CLASS_RESILIENT_SUPERCLASS = 1 << 13
_MAX_REQUIREMENTS = 1 << 16


def decode_name(data: bytes) -> Tuple[str, bool]:
    """``data`` as UTF-8 text and whether it was malformed (replacement characters stand in)."""
    text = data.decode("utf-8", errors="replace")
    return text, "�" in text


@dataclass(frozen=True, slots=True)
class ContextDescriptor:
    """The header of one context descriptor."""

    address: int
    kind: int
    flags: int
    is_generic: bool = False
    name: str = ""
    bad_name: bool = False
    parent: Optional[Target] = None
    access_function: Optional[int] = None
    fields: Optional[int] = None
    num_fields: int = 0
    field_offset_vector_offset: int = 0
    num_payload_cases: int = 0
    payload_size_offset: int = 0
    num_empty_cases: int = 0
    superclass: Optional[MangledName] = None
    metadata_init: int = 0
    resilient_superclass: bool = False
    extended: Optional[MangledName] = None
    num_requirements_in_signature: int = 0
    num_requirements: int = 0
    associated_type_names: Tuple[str, ...] = ()
    size: int = 8

    @property
    def kind_name(self) -> str:
        return KIND_NAMES.get(self.kind, f"kind {self.kind}")

    @property
    def is_type(self) -> bool:
        return self.kind in TYPE_KINDS

    @property
    def kind_flags(self) -> int:
        return (self.flags >> 16) & 0xFFFF


def _name(image: MemoryImage, field: int) -> Tuple[str, bool]:
    target = image.rel_direct(field, nullable=True)
    if target is None:
        return "", False
    return decode_name(image.cstring(target, MAX_CSTRING))


def parse_context(image: MemoryImage, addr: int, names: Optional[NameCache] = None) -> ContextDescriptor:
    """Parse the context descriptor at ``addr`` (``ParseError`` for anything malformed).

    Mangled names are read through ``names`` when it is given.
    """
    if addr % 4:
        raise ParseError("context descriptor is not 4-byte aligned", addr)
    flags = image.u32(addr)
    kind = flags & 0x1F
    if kind not in KIND_NAMES:
        raise ParseError(f"unknown context descriptor kind {kind}", addr)
    generic = bool(flags & _FLAG_GENERIC)
    parent = image.rel_indirectable(addr + 4)
    kind_flags = (flags >> 16) & 0xFFFF
    if kind == MODULE:
        name, bad = _name(image, addr + 8)
        return ContextDescriptor(addr, kind, flags, generic, name, bad, parent, size=12)
    if kind == EXTENSION:
        target = image.rel_direct(addr + 8, nullable=False)
        extended = read_name(image, target, names)  # type: ignore[arg-type]
        return ContextDescriptor(addr, kind, flags, generic, parent=parent, extended=extended, size=12)
    if kind in (ANONYMOUS, OPAQUE_TYPE):
        return ContextDescriptor(addr, kind, flags, generic, parent=parent)
    name, bad = _name(image, addr + 8)
    if kind == PROTOCOL:
        in_signature = image.u32(addr + 12)
        requirements = image.u32(addr + 16)
        if in_signature > _MAX_REQUIREMENTS or requirements > _MAX_REQUIREMENTS:
            raise LimitError("implausible protocol requirement count", addr)
        names_at = image.rel_direct(addr + 20, nullable=True)
        names: Tuple[str, ...] = ()
        if names_at is not None:
            text, _bad = decode_name(image.cstring(names_at, MAX_CSTRING))
            names = tuple(part for part in text.split(" ") if part)
        return ContextDescriptor(addr, kind, flags, generic, name, bad, parent,
                                 num_requirements_in_signature=in_signature, num_requirements=requirements,
                                 associated_type_names=names, size=24)
    access = image.rel_direct(addr + 12, nullable=True)
    fields = image.rel_direct(addr + 16, nullable=True)
    common = dict(address=addr, kind=kind, flags=flags, is_generic=generic, name=name, bad_name=bad, parent=parent,
                  access_function=access, fields=fields, metadata_init=kind_flags & 3)
    if kind == STRUCT:
        return ContextDescriptor(num_fields=image.u32(addr + 20), field_offset_vector_offset=image.u32(addr + 24),
                                 size=28, **common)
    if kind == ENUM:
        payload = image.u32(addr + 20)
        return ContextDescriptor(num_payload_cases=payload & 0xFFFFFF, payload_size_offset=payload >> 24,
                                 num_empty_cases=image.u32(addr + 24), size=28, **common)
    superclass_at = image.rel_direct(addr + 20, nullable=True)
    superclass = read_name(image, superclass_at, names) if superclass_at is not None else None
    return ContextDescriptor(num_fields=image.u32(addr + 36), field_offset_vector_offset=image.u32(addr + 40),
                             superclass=superclass, resilient_superclass=bool(kind_flags & _CLASS_RESILIENT_SUPERCLASS),
                             size=44, **common)


def _cap(name: str) -> str:
    return name if len(name) <= MAX_NAME else name[:MAX_NAME - 3] + "..."


class ContextTable:
    """The context descriptors of one analysis, parsed once each, and their full names.

    ``full_name`` walks parents iteratively (at most
    :data:`MAX_PARENT_DEPTH`, with a visited set).  Extensions are named by
    the type they extend, whose mangled name can refer to other contexts:
    one guard (the contexts being named and the depth) covers both walks, so
    a reference back into the chain ends as ``(cycle)``.

    The work is bounded as a whole, not only in depth.  A complete name is
    kept for good.  A name that is not complete (a cycle, or an extension
    whose type cannot be rendered) depends on where it was asked from, so
    it is kept for the rest of the outermost request (each context is named
    at most once per request, however many references reach it), and the
    name an outermost request gives is kept too.  Naming a context again
    later is allowed :data:`MAX_RENAMES` times per table; after that the
    last name given is reused.  ``tick`` (a cancellation poll) is called
    for every name that is worked out.
    """

    def __init__(self, image: MemoryImage, names: Optional[NameCache] = None,
                 tick: Optional[Callable[[], None]] = None) -> None:
        self.image = image
        self.names = names if names is not None else NameCache(image)
        self.tick = tick
        self._parsed: Dict[int, Union[ContextDescriptor, str]] = {}
        self._names: Dict[int, str] = {}
        self._outer: Dict[int, str] = {}
        self._memo: Dict[int, str] = {}
        self._last: Dict[int, str] = {}
        self._active: Set[int] = set()
        self._depth = 0
        self._renames = 0

    def __len__(self) -> int:
        return len(self._parsed)

    @property
    def renames(self) -> int:
        """How often a context was named again (bounded by :data:`MAX_RENAMES`)."""
        return self._renames

    def get(self, addr: int) -> ContextDescriptor:
        """The descriptor at ``addr`` (``ParseError`` when it cannot be parsed; remembered either way)."""
        found = self._parsed.get(addr)
        if found is None:
            try:
                found = parse_context(self.image, addr, self.names)
            except ParseError as exc:
                self._parsed[addr] = str(exc)
                raise
            self._parsed[addr] = found
        if isinstance(found, str):
            raise ParseError(found, addr)
        return found

    def try_get(self, addr: Optional[int]) -> Optional[ContextDescriptor]:
        if addr is None:
            return None
        try:
            return self.get(addr)
        except ParseError:
            return None

    def descriptors(self) -> List[ContextDescriptor]:
        return [d for d in self._parsed.values() if isinstance(d, ContextDescriptor)]

    def external_name(self, target: Optional[Target]) -> str:
        """A name for a context outside the image, from the symbol at its slot or address.

        A symbol name longer than :data:`MAX_EXTERNAL_NAME` characters is not
        used (the symbol table is input too).
        """
        where = target.slot if target is not None and target.slot is not None else 0
        symbol = self.image.target_name(target)
        if symbol and len(symbol) <= MAX_EXTERNAL_NAME:
            info = symbol_type(symbol)
            if info is not None and info.text:
                return info.text
            if symbol.startswith(("_OBJC_CLASS_$_", "OBJC_CLASS_$_")):
                return symbol.split("$_", 1)[1]
            return symbol
        return f"<external {where:#x}>"

    def full_name(self, addr: int) -> str:
        """``main.Outer.Inner``: the names of the context at ``addr`` and its parents, outermost first."""
        cached = self._names.get(addr)
        if cached is not None:
            return cached
        if addr in self._active or self._depth >= MAX_PARENT_DEPTH:
            return "(cycle)"
        outermost = self._depth == 0
        if outermost:
            cached = self._outer.get(addr)
            if cached is not None:
                return cached
            self._memo = {}
        else:
            cached = self._memo.get(addr)
            if cached is not None:
                return cached
        previous = self._last.get(addr)
        if previous is not None:
            if self._renames >= MAX_RENAMES:
                return previous
            self._renames += 1
        if self.tick is not None:
            self.tick()
        self._active.add(addr)
        self._depth += 1
        try:
            name, complete = self._walk(addr)
        finally:
            self._depth -= 1
            self._active.discard(addr)
        name = _cap(name)
        self._last[addr] = name
        if complete:
            self._names[addr] = name
        elif outermost:
            self._outer[addr] = name
        else:
            self._memo[addr] = name
        return name

    def _walk(self, addr: int) -> Tuple[str, bool]:
        parts: List[str] = []
        seen: Set[int] = set()
        current: Optional[int] = addr
        complete = True
        while current is not None:
            if current in seen or len(seen) >= MAX_PARENT_DEPTH:
                parts.append("(cycle)")
                complete = False
                break
            seen.add(current)
            try:
                descriptor = self.get(current)
            except ParseError:
                parts.append(f"<invalid context {current:#x}>")
                break
            if descriptor.kind == MODULE:
                parts.append(descriptor.name or "<module>")
                break
            if descriptor.kind == EXTENSION:
                text = self.render_name(descriptor.extended, active=current)
                if text is None:
                    text = "(extension)"
                    complete = False
                parts.append(text)
                break
            if descriptor.kind == ANONYMOUS:
                parts.append("(private)")
            elif descriptor.kind == OPAQUE_TYPE:
                parts.append("(opaque type)")
            else:
                parts.append(descriptor.name or f"<unnamed {current:#x}>")
            parent = descriptor.parent
            if parent is None:
                break
            if parent.address is None:
                parts.append(self.external_name(parent))
                break
            current = parent.address
        return ".".join(reversed(parts)), complete

    def render_name(self, name: Optional[MangledName], active: Optional[int] = None) -> Optional[str]:
        """Render a mangled name whose symbolic references name contexts of this table.

        ``active`` is the context being named while the name is rendered (an
        extension): a reference back to it ends as ``(cycle)``.
        """
        if name is None or self._depth >= MAX_PARENT_DEPTH:
            return None
        if self._depth == 0:
            self._memo = {}  # an outermost request: names kept for an earlier one may not apply
        added = active is not None and active not in self._active
        if added:
            self._active.add(active)  # type: ignore[arg-type]
        self._depth += 1
        try:
            return render(name, self.resolve)
        finally:
            self._depth -= 1
            if added:
                self._active.discard(active)  # type: ignore[arg-type]

    def resolve(self, ref: SymRef) -> Optional[Tuple[str, str]]:
        """The name and kind of the context a symbolic reference points at (``None`` when it cannot say)."""
        if ref.kind not in (0x01, 0x02):
            return None
        target = ref.target
        if target.address is None:
            symbol = self.image.target_name(target)
            info = symbol_type(symbol) if symbol else None
            if info is None or not info.text or info.suffix not in ("Mn", "Mp"):
                return None
            return info.text, info.kind if info.suffix == "Mn" else "protocol"
        descriptor = self.try_get(target.address)
        if descriptor is None or descriptor.kind not in TYPE_KINDS | {PROTOCOL}:
            return None
        if target.address in self._active:
            return "(cycle)", descriptor.kind_name
        return self.full_name(target.address), descriptor.kind_name
