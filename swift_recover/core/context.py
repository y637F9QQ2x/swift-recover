"""Context descriptors (modules, extensions, anonymous contexts, protocols and nominal types) and their names.

Only the fixed-offset headers of ``TargetContextDescriptor`` and its
subclasses are read (the layouts of ``include/swift/ABI/Metadata.h``); the
trailing objects (generic parameters, vtables, override tables) are not.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Set, Tuple, Union

from .errors import LimitError, ParseError
from .image import MAX_CSTRING, MemoryImage, Target
from .mangled import MangledName, NameCache, SymRef, read_name, render, symbol_type

__all__ = [
    "ANONYMOUS", "CLASS", "ENUM", "EXTENSION", "KIND_NAMES", "MAX_ASSOCIATED_TYPE_NAMES", "MAX_EXTERNAL_NAME",
    "MAX_NAME", "MAX_PARENT_DEPTH", "MAX_RENAMES", "MAX_RENDER_BYTES", "MAX_STRING_CHARS", "MODULE", "OPAQUE_TYPE",
    "PROTOCOL", "STRUCT", "TYPE_KINDS", "CStringCache", "ContextDescriptor", "ContextTable", "decode_name",
    "objc_class_name", "parse_context", "read_cstring",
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
#: Most bytes of mangled extension names one table renders in all (each rendering is charged the length of the
#: name); past it, an extension is named ``(extension)`` and the table warns once.
MAX_RENDER_BYTES = 64 << 20
#: Most associated type names kept for one protocol (never more than its requirement count: every associated
#: type is a requirement).
MAX_ASSOCIATED_TYPE_NAMES = 256
#: Most characters of plain names one :class:`CStringCache` keeps in all; a name past it cannot be read.
MAX_STRING_CHARS = 64 << 20
_FLAG_GENERIC = 0x80
_CLASS_RESILIENT_SUPERCLASS = 1 << 13
_MAX_REQUIREMENTS = 1 << 16
_OBJC_CLASS_PREFIXES = ("_OBJC_CLASS_$_", "OBJC_CLASS_$_")


def decode_name(data: bytes) -> Tuple[str, bool]:
    """``data`` as UTF-8 text and whether it was malformed (replacement characters stand in)."""
    text = data.decode("utf-8", errors="replace")
    return text, "�" in text


def objc_class_name(symbol: str) -> str:
    """An Objective-C class symbol (``_OBJC_CLASS_$_NSView``) as the class name (``NSView``); other names as they
    are."""
    if symbol.startswith(_OBJC_CLASS_PREFIXES):
        return symbol.split("$_", 1)[1]
    return symbol


class _Failed(NamedTuple):
    """A read that failed, remembered: whether it hit a cap, the message and the address."""

    limited: bool
    message: str
    offset: Optional[int]


class CStringCache:
    """The plain NUL-terminated names of one analysis, each read and decoded once per address.

    A name is at most :data:`~.image.MAX_CSTRING` bytes; a failure is
    remembered too.  Many records can point at one name: they share one
    ``str`` (and a space-separated list of names shares one tuple), so the
    memory kept follows the distinct strings, not the records.  Names that
    overlap (records pointing one byte apart into one long string) are
    distinct strings, so the characters kept in all are capped at
    :data:`MAX_STRING_CHARS`; a name past the cap is a ``LimitError``.
    """

    __slots__ = ("image", "_found", "_words", "_kept", "_chars")

    def __init__(self, image: MemoryImage) -> None:
        self.image = image
        self._found: Dict[int, Union[Tuple[str, bool], _Failed]] = {}
        self._words: Dict[int, Tuple[str, ...]] = {}
        self._kept: Dict[Tuple[int, int], Tuple[str, ...]] = {}
        self._chars = 0

    def __len__(self) -> int:
        return len(self._found)

    @property
    def chars(self) -> int:
        """Characters of the names kept (at most :data:`MAX_STRING_CHARS`)."""
        return self._chars

    def read(self, addr: int) -> Tuple[str, bool]:
        """The text at ``addr`` and whether it was malformed UTF-8 (``ParseError``/``LimitError`` as the read
        raises them)."""
        found = self._found.get(addr)
        if found is None:
            try:
                found = decode_name(self.image.cstring(addr, MAX_CSTRING))
            except ParseError as exc:
                found = _Failed(isinstance(exc, LimitError), exc.message, exc.offset)
            else:
                if self._chars + len(found[0]) > MAX_STRING_CHARS:
                    found = _Failed(True, f"the names of this analysis are longer than {MAX_STRING_CHARS} "
                                          "characters in all", addr)
                else:
                    self._chars += len(found[0])
            self._found[addr] = found
        if isinstance(found, _Failed):
            if found.limited:
                raise LimitError(found.message, found.offset)
            raise ParseError(found.message, found.offset)
        return found

    def words(self, addr: int, limit: int) -> Tuple[Tuple[str, ...], int]:
        """The first ``limit`` space-separated words of the text at ``addr`` and how many more there are."""
        words = self._words.get(addr)
        if words is None:
            words = self._words[addr] = _split(self.read(addr)[0])
        if len(words) <= limit:
            return words, 0
        kept = self._kept.get((addr, limit))
        if kept is None:
            kept = self._kept[(addr, limit)] = words[:limit]
        return kept, len(words) - limit


def _split(text: str) -> Tuple[str, ...]:
    return tuple(part for part in text.split(" ") if part)


def read_cstring(image: MemoryImage, addr: int, strings: Optional[CStringCache] = None) -> Tuple[str, bool]:
    """The plain name at ``addr`` and whether it was malformed UTF-8, through ``strings`` when there is a cache."""
    if strings is not None:
        return strings.read(addr)
    return decode_name(image.cstring(addr, MAX_CSTRING))


def _words(image: MemoryImage, addr: int, limit: int,
           strings: Optional[CStringCache]) -> Tuple[Tuple[str, ...], int]:
    if strings is not None:
        return strings.words(addr, limit)
    words = _split(read_cstring(image, addr)[0])
    return words[:limit], max(0, len(words) - limit)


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
    #: Associated type names the descriptor lists past those kept (see :data:`MAX_ASSOCIATED_TYPE_NAMES`).
    more_associated_types: int = 0
    #: Why the name could not be read (``name`` is then ``""`` and ``bad_name`` is set), or a protocol's associated
    #: type names (none are then kept).
    name_error: str = ""

    @property
    def kind_name(self) -> str:
        return KIND_NAMES.get(self.kind, f"kind {self.kind}")

    @property
    def is_type(self) -> bool:
        return self.kind in TYPE_KINDS

    @property
    def kind_flags(self) -> int:
        return (self.flags >> 16) & 0xFFFF


def _name(image: MemoryImage, field: int, strings: Optional[CStringCache]) -> Tuple[str, bool, str]:
    """The name at the relative pointer ``field``, whether it is bad and why it could not be read (a failed read
    keeps the descriptor: ``("", True, message)``)."""
    target = image.rel_direct(field, nullable=True)
    if target is None:
        return "", False, ""
    try:
        name, bad = read_cstring(image, target, strings)
    except ParseError as exc:
        return "", True, f"the name could not be read: {exc}"
    return name, bad, ""


def parse_context(image: MemoryImage, addr: int, names: Optional[NameCache] = None,
                  strings: Optional[CStringCache] = None) -> ContextDescriptor:
    """Parse the context descriptor at ``addr`` (``ParseError`` for anything malformed).

    Mangled names are read through ``names`` and plain names through
    ``strings`` when they are given.  A protocol keeps at most as many
    associated type names as it has requirements (and at most
    :data:`MAX_ASSOCIATED_TYPE_NAMES`); ``more_associated_types`` counts the
    rest.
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
        name, bad, name_error = _name(image, addr + 8, strings)
        return ContextDescriptor(addr, kind, flags, generic, name, bad, parent, size=12, name_error=name_error)
    if kind == EXTENSION:
        target = image.rel_direct(addr + 8, nullable=False)
        extended = read_name(image, target, names)  # type: ignore[arg-type]
        return ContextDescriptor(addr, kind, flags, generic, parent=parent, extended=extended, size=12)
    if kind in (ANONYMOUS, OPAQUE_TYPE):
        return ContextDescriptor(addr, kind, flags, generic, parent=parent)
    name, bad, name_error = _name(image, addr + 8, strings)
    if kind == PROTOCOL:
        in_signature = image.u32(addr + 12)
        requirements = image.u32(addr + 16)
        if in_signature > _MAX_REQUIREMENTS or requirements > _MAX_REQUIREMENTS:
            raise LimitError("implausible protocol requirement count", addr)
        names_at = image.rel_direct(addr + 20, nullable=True)
        associated: Tuple[str, ...] = ()
        more = 0
        if names_at is not None:
            try:
                associated, more = _words(image, names_at, min(requirements, MAX_ASSOCIATED_TYPE_NAMES), strings)
            except ParseError as exc:
                problem = f"the associated type names could not be read: {exc}"
                name_error = f"{name_error}; {problem}" if name_error else problem
        return ContextDescriptor(addr, kind, flags, generic, name, bad, parent,
                                 num_requirements_in_signature=in_signature, num_requirements=requirements,
                                 associated_type_names=associated, size=24, more_associated_types=more,
                                 name_error=name_error)
    access = image.rel_direct(addr + 12, nullable=True)
    fields = image.rel_direct(addr + 16, nullable=True)
    common = dict(address=addr, kind=kind, flags=flags, is_generic=generic, name=name, bad_name=bad, parent=parent,
                  access_function=access, fields=fields, metadata_init=kind_flags & 3, name_error=name_error)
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


def _join(parts: List[str]) -> str:
    """``parts`` (innermost first) joined outermost first, only as far as :func:`_cap` keeps the text."""
    kept: List[str] = []
    length = -1
    for part in reversed(parts):
        kept.append(part)
        length += 1 + len(part)
        if length > MAX_NAME:
            break
    return ".".join(kept)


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

    The text of an extension (the rendered name of the type it extends) is
    kept the same way: for good when every reference in it resolved to a
    name kept for good (it cannot change), else for the rest of the
    outermost request.  So an extension that many types share is rendered
    once, not once per type, and all renderings of one table together read
    at most :data:`MAX_RENDER_BYTES` bytes of mangled names; past that an
    extension is named ``(extension)`` and ``warn`` is called once.  Plain
    names are read through ``strings``.
    """

    def __init__(self, image: MemoryImage, names: Optional[NameCache] = None,
                 tick: Optional[Callable[[], None]] = None, strings: Optional[CStringCache] = None,
                 warn: Optional[Callable[[str], None]] = None) -> None:
        self.image = image
        self.names = names if names is not None else NameCache(image)
        self.strings = strings if strings is not None else CStringCache(image)
        self.tick = tick
        self.warn = warn
        self._parsed: Dict[int, Union[ContextDescriptor, str]] = {}
        self._names: Dict[int, str] = {}
        self._outer: Dict[int, str] = {}
        self._memo: Dict[int, str] = {}
        self._last: Dict[int, str] = {}
        self._extensions: Dict[int, Optional[str]] = {}
        self._extension_memo: Dict[int, Optional[str]] = {}
        self._active: Set[int] = set()
        self._depth = 0
        self._renames = 0
        self._rendered = 0
        self._spent = False

    def __len__(self) -> int:
        return len(self._parsed)

    @property
    def renames(self) -> int:
        """How often a context was named again (bounded by :data:`MAX_RENAMES`)."""
        return self._renames

    @property
    def rendered(self) -> int:
        """Bytes of mangled names rendered for extensions (bounded by :data:`MAX_RENDER_BYTES`)."""
        return self._rendered

    def get(self, addr: int) -> ContextDescriptor:
        """The descriptor at ``addr`` (``ParseError`` when it cannot be parsed; remembered either way)."""
        found = self._parsed.get(addr)
        if found is None:
            try:
                found = parse_context(self.image, addr, self.names, self.strings)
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
            return objc_class_name(symbol)
        return f"<external {where:#x}>"

    def _begin_request(self) -> None:
        """Start an outermost request: what was kept for an earlier one only may not apply."""
        self._memo = {}
        self._extension_memo = {}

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
            self._begin_request()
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
                text = self._extension_text(current, descriptor.extended)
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
        return _join(parts), complete

    def _extension_text(self, addr: int, extended: Optional[MangledName]) -> Optional[str]:
        """The rendered name of the type the extension at ``addr`` extends, kept as the class docstring says."""
        if addr in self._extensions:
            return self._extensions[addr]
        if addr in self._extension_memo:
            return self._extension_memo[addr]
        text, settled = self._render(extended, addr)
        if settled:
            self._extensions[addr] = text
        else:
            self._extension_memo[addr] = text
        return text

    def render_name(self, name: Optional[MangledName], active: Optional[int] = None) -> Optional[str]:
        """Render a mangled name whose symbolic references name contexts of this table.

        ``active`` is the context being named while the name is rendered (an
        extension): a reference back to it ends as ``(cycle)``.
        """
        return self._render(name, active)[0]

    def _render(self, name: Optional[MangledName], active: Optional[int]) -> Tuple[Optional[str], bool]:
        """:meth:`render_name`, and whether the text is settled: every reference in it resolved to a name kept for
        good (or to an imported symbol), so no later request can render it differently."""
        if name is None or self._depth >= MAX_PARENT_DEPTH:
            return None, False
        if self._depth == 0:
            self._begin_request()
        cost = len(name.raw)
        if self._rendered + cost > MAX_RENDER_BYTES:
            if not self._spent:
                self._spent = True
                if self.warn is not None:
                    self.warn(f"the mangled names of extensions are longer than {MAX_RENDER_BYTES} bytes in all; "
                              "the extensions past that are named (extension)")
            return None, False
        self._rendered += cost
        settled = True

        def resolve(ref: SymRef) -> Optional[Tuple[str, str]]:
            nonlocal settled
            got = self.resolve(ref)
            address = ref.target.address
            if got is not None and address is not None and self._names.get(address) != got[0]:
                settled = False
            return got

        added = active is not None and active not in self._active
        if added:
            self._active.add(active)  # type: ignore[arg-type]
        self._depth += 1
        try:
            text = render(name, resolve)
        finally:
            self._depth -= 1
            if added:
                self._active.discard(active)  # type: ignore[arg-type]
        return text, settled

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
