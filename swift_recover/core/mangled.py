"""Mangled type names of the Swift reflection metadata: reading them and rendering a documented subset.

A mangled type name in the metadata is a Swift type mangling (without the
``$s`` prefix) whose nominal types may be *symbolic references*: a byte
``\\x01``-``\\x17`` followed by a 32-bit offset relative to the offset
itself, or ``\\x18``-``\\x1F`` followed by a pointer-sized absolute address.
``\\x01`` points directly at a context descriptor and ``\\x02`` at a slot
that holds its address.  ``\\xFF`` bytes are alignment padding.

The renderer is a postfix stack machine over the subset of
``docs/ABI/Mangling.rst`` that type names in field records commonly use:
standard substitutions (``S`` + KNOWN-TYPE-KIND, ``Sc`` + KNOWN-TYPE-KIND-2,
``S`` NATURAL KIND), ``Sg`` optionals, the modules ``s``/``So``/``SC``,
identifiers with ``V``/``C``/``O``/``P``, single-level bound generics
``y ... G`` (with ``[T]``, ``[K : V]`` and ``T?`` sugar), ``yp`` (Any),
``yXl`` (AnyObject), protocol existentials ``P_p`` (a protocol in a list is
also the bare ``context decl-name`` form, ``s5Error_p``, as the compiler
mangles it), ``yt`` (the empty tuple), builtins, ``Xw``/``Xo``/``Xu``
reference storage and ``m`` metatypes.  Anything else (``A`` substitutions, function types, tuples with
elements, nested generic levels, generic parameters, word-substituted or
punycode identifiers) renders as ``None``.  A symbolic reference is never
re-mangled into text, because modules are substitution candidates and text
in place of a reference would shift every later ``A`` index.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple, Union

from .errors import LimitError, ParseError
from .image import MAX_CSTRING, MemoryImage, Target

__all__ = ["KNOWN_TYPES", "KNOWN_TYPES_2", "MAX_DEPTH", "MAX_IDENTIFIER", "MAX_OUTPUT", "MAX_STACK", "MangledName",
           "NameCache", "Resolver", "Shape", "SymRef", "SymbolInfo", "pure_text", "raw_text", "read_mangled",
           "read_name", "render", "render_shape", "symbol_type"]

MAX_STACK = 256
MAX_DEPTH = 64
MAX_OUTPUT = 4096
MAX_IDENTIFIER = 1024
MAX_REFS = 256

#: ``S`` + KNOWN-TYPE-KIND: the standard library types and protocols with a one-letter substitution, as
#: ``docs/ABI/Mangling.rst`` lists them (``d`` and ``f`` are written with the names the typealiases
#: ``Float64`` and ``Float32`` stand for, as demanglers print them).
KNOWN_TYPES: Mapping[str, Tuple[str, str]] = MappingProxyType({
    "A": ("Swift.AutoreleasingUnsafeMutablePointer", "struct"),
    "a": ("Swift.Array", "struct"),
    "B": ("Swift.BinaryFloatingPoint", "protocol"),
    "b": ("Swift.Bool", "struct"),
    "D": ("Swift.Dictionary", "struct"),
    "d": ("Swift.Double", "struct"),
    "E": ("Swift.Encodable", "protocol"),
    "e": ("Swift.Decodable", "protocol"),
    "F": ("Swift.FloatingPoint", "protocol"),
    "f": ("Swift.Float", "struct"),
    "G": ("Swift.RandomNumberGenerator", "protocol"),
    "H": ("Swift.Hashable", "protocol"),
    "h": ("Swift.Set", "struct"),
    "I": ("Swift.DefaultIndices", "struct"),
    "i": ("Swift.Int", "struct"),
    "J": ("Swift.Character", "struct"),
    "j": ("Swift.Numeric", "protocol"),
    "K": ("Swift.BidirectionalCollection", "protocol"),
    "k": ("Swift.RandomAccessCollection", "protocol"),
    "L": ("Swift.Comparable", "protocol"),
    "l": ("Swift.Collection", "protocol"),
    "M": ("Swift.MutableCollection", "protocol"),
    "m": ("Swift.RangeReplaceableCollection", "protocol"),
    "N": ("Swift.ClosedRange", "struct"),
    "n": ("Swift.Range", "struct"),
    "O": ("Swift.ObjectIdentifier", "struct"),
    "P": ("Swift.UnsafePointer", "struct"),
    "p": ("Swift.UnsafeMutablePointer", "struct"),
    "Q": ("Swift.Equatable", "protocol"),
    "q": ("Swift.Optional", "enum"),
    "R": ("Swift.UnsafeBufferPointer", "struct"),
    "r": ("Swift.UnsafeMutableBufferPointer", "struct"),
    "S": ("Swift.String", "struct"),
    "s": ("Swift.Substring", "struct"),
    "T": ("Swift.Sequence", "protocol"),
    "t": ("Swift.IteratorProtocol", "protocol"),
    "U": ("Swift.UnsignedInteger", "protocol"),
    "u": ("Swift.UInt", "struct"),
    "V": ("Swift.UnsafeRawPointer", "struct"),
    "v": ("Swift.UnsafeMutableRawPointer", "struct"),
    "W": ("Swift.UnsafeRawBufferPointer", "struct"),
    "w": ("Swift.UnsafeMutableRawBufferPointer", "struct"),
    "X": ("Swift.RangeExpression", "protocol"),
    "x": ("Swift.Strideable", "protocol"),
    "Y": ("Swift.RawRepresentable", "protocol"),
    "y": ("Swift.StringProtocol", "protocol"),
    "Z": ("Swift.SignedInteger", "protocol"),
    "z": ("Swift.BinaryInteger", "protocol"),
})
#: ``Sc`` + KNOWN-TYPE-KIND-2: the concurrency types and protocols.
KNOWN_TYPES_2: Mapping[str, Tuple[str, str]] = MappingProxyType({
    "A": ("Swift.Actor", "protocol"),
    "C": ("Swift.CheckedContinuation", "struct"),
    "c": ("Swift.UnsafeContinuation", "struct"),
    "E": ("Swift.CancellationError", "struct"),
    "e": ("Swift.UnownedSerialExecutor", "struct"),
    "F": ("Swift.Executor", "protocol"),
    "f": ("Swift.SerialExecutor", "protocol"),
    "G": ("Swift.TaskGroup", "struct"),
    "g": ("Swift.ThrowingTaskGroup", "struct"),
    "I": ("Swift.AsyncIteratorProtocol", "protocol"),
    "i": ("Swift.AsyncSequence", "protocol"),
    "J": ("Swift.UnownedJob", "struct"),
    "M": ("Swift.MainActor", "class"),
    "P": ("Swift.TaskPriority", "struct"),
    "S": ("Swift.AsyncStream", "struct"),
    "s": ("Swift.AsyncThrowingStream", "struct"),
    "T": ("Swift.Task", "struct"),
    "t": ("Swift.UnsafeCurrentTask", "struct"),
})
_BUILTINS: Mapping[str, Tuple[str, str]] = MappingProxyType({
    "o": ("Builtin.NativeObject", "builtin"),
    "p": ("Builtin.RawPointer", "builtin"),
    "w": ("Builtin.Word", "builtin"),
    "O": ("Builtin.UnknownObject", "builtin"),
    "b": ("Builtin.BridgeObject", "builtin"),
})
_NOMINAL_SUFFIX: Mapping[str, str] = MappingProxyType({"V": "struct", "C": "class", "O": "enum", "P": "protocol"})
_STORAGE: Mapping[str, str] = MappingProxyType({"w": "weak", "o": "unowned", "u": "unowned(unsafe)"})
#: Modules whose name Binary Ninja's type names (and this renderer) leave out.
_HIDDEN_MODULES = frozenset({"__C"})
_SYMBOL_SUFFIXES = ("MXM", "Mn", "Mp", "WV", "N")


class SymRef(NamedTuple):
    """A symbolic reference at ``offset`` in the raw name: its ``kind`` byte, target, ``size`` in bytes and
    the address ``at`` of its payload (the offset or pointer after the kind byte)."""

    kind: int
    offset: int
    target: Target
    size: int = 5
    at: int = 0


class MangledName(NamedTuple):
    """A mangled name read at ``address``: its bytes (padding removed) and its symbolic references."""

    address: int
    raw: bytes
    refs: Tuple[SymRef, ...] = ()


class Shape(NamedTuple):
    """A rendered type: its text and what kind of type it is.

    ``kind`` is ``struct``, ``class``, ``enum``, ``protocol``, ``existential``,
    ``class_existential``, ``anyobject``, ``optional``, ``reference``,
    ``array``, ``dictionary``, ``set``, ``tuple``, ``metatype`` or
    ``builtin``.  ``nominal`` is the nominal type's name without generic
    arguments, ``generic`` tells whether it has them, ``inner`` is the
    wrapped type of an optional, a reference or a metatype, ``storage`` the
    reference storage (``weak``, ``unowned``, ``unowned(unsafe)``) and
    ``depth`` how deeply the type nests.
    """

    text: str
    kind: str
    nominal: str = ""
    generic: bool = False
    inner: Optional["Shape"] = None
    storage: str = ""
    depth: int = 1


class SymbolInfo(NamedTuple):
    """What a Swift symbol name (``$s...Mn`` and friends) says: the type or module text, suffix and kind."""

    text: Optional[str]
    suffix: str
    kind: str


#: ``resolve(ref) -> (text, kind)`` for a symbolic reference, or ``None`` when it cannot be resolved.
Resolver = Callable[[SymRef], Optional[Tuple[str, str]]]


# --------------------------------------------------------------------------- reading


def read_mangled(image: MemoryImage, addr: int, limit: int = MAX_CSTRING) -> MangledName:
    """The mangled name at ``addr``: up to the NUL, at most ``limit`` bytes (``LimitError`` beyond).

    ``limit`` counts every byte the name spans, ``\\xFF`` padding included, so
    a run of padding cannot make one read scan a whole region.  Each symbolic
    reference payload is checked against the bounds of the region; the slot
    of an indirect reference (``\\x02``) is read when it is mapped.
    """
    reader = image.reader_at(addr)
    out = bytearray()
    refs: List[SymRef] = []
    pos = addr
    while True:
        if pos - addr > limit:
            raise LimitError(f"mangled name longer than {limit} bytes", addr)
        byte = reader.u8(pos)
        if byte == 0:
            break
        if byte == 0xFF:
            pos += 1
            continue
        if 0x01 <= byte <= 0x1F:
            if len(refs) >= MAX_REFS:
                raise LimitError(f"more than {MAX_REFS} symbolic references", addr)
            if byte <= 0x17:
                payload = bytes(reader.bytes(pos + 1, 4))
                target = pos + 1 + reader.i32(pos + 1)
                if byte == 0x02:
                    value = image.slot_value(target)
                    resolved = Target(value if value and image.mapped(value) else None, target)
                else:
                    resolved = Target(target, None)
            else:
                payload = bytes(reader.bytes(pos + 1, image.ptrsize))
                resolved = Target(reader.ptr(pos + 1, image.ptrsize), None)
            refs.append(SymRef(byte, len(out), resolved, 1 + len(payload), pos + 1))
            out.append(byte)
            out += payload
            pos += 1 + len(payload)
            continue
        out.append(byte)
        pos += 1
    return MangledName(addr, bytes(out), tuple(refs))


class NameCache:
    """The mangled names of one analysis, each read once per address (a failure is remembered too).

    Many records can point at one name; reading it once keeps a shared name
    from being scanned again for every record that names it.
    """

    __slots__ = ("image", "_found")

    def __init__(self, image: MemoryImage) -> None:
        self.image = image
        self._found: Dict[int, Union[MangledName, Tuple[bool, str, Optional[int]]]] = {}

    def __len__(self) -> int:
        return len(self._found)

    def read(self, addr: int) -> MangledName:
        """The name at ``addr`` (``ParseError`` or ``LimitError`` as :func:`read_mangled` raises them)."""
        found = self._found.get(addr)
        if found is None:
            try:
                found = read_mangled(self.image, addr)
            except ParseError as exc:
                found = (isinstance(exc, LimitError), exc.message, exc.offset)
            self._found[addr] = found
        if isinstance(found, MangledName):
            return found
        limited, message, offset = found
        if limited:
            raise LimitError(message, offset)
        raise ParseError(message, offset)


def read_name(image: MemoryImage, addr: int, names: Optional[NameCache] = None) -> MangledName:
    """The mangled name at ``addr``, through ``names`` when there is a cache."""
    return names.read(addr) if names is not None else read_mangled(image, addr)


# --------------------------------------------------------------------------- rendering

# A stack entry: (tag, value).  tag: "ident" or "module" (text), "type" or "proto" (a Shape),
# "list" (the empty-list operator ``y``) or "marker" (the first-element marker ``_``).
_Entry = Tuple[str, object]


def _printable(data: bytes) -> bool:
    return all(0x21 <= b <= 0x7E for b in data)


def _natural(raw: bytes, pos: int, digits: int = 6) -> Tuple[int, int]:
    """The decimal number at ``pos`` and the position after it (``(-1, pos)`` when absent or too long)."""
    end = pos
    while end < len(raw) and 0x30 <= raw[end] <= 0x39 and end - pos < digits:
        end += 1
    if end == pos or (end < len(raw) and 0x30 <= raw[end] <= 0x39):
        return -1, pos
    return int(raw[pos:end].decode("ascii")), end


def _qualify(context: str, name: str) -> str:
    return name if context in _HIDDEN_MODULES else f"{context}.{name}"


def _optional(inner: Shape) -> Shape:
    text = inner.text
    if text.startswith("any "):
        text = f"({text})"
    return Shape(f"{text}?", "optional", "Swift.Optional", True, inner, "", inner.depth + 1)


def _bound(nominal: Shape, args: List[Shape]) -> Shape:
    name = nominal.nominal or nominal.text
    depth = 1 + max(arg.depth for arg in args)
    if name == "Swift.Array" and len(args) == 1:
        return Shape(f"[{args[0].text}]", "array", name, True, None, "", depth)
    if name == "Swift.Dictionary" and len(args) == 2:
        return Shape(f"[{args[0].text} : {args[1].text}]", "dictionary", name, True, None, "", depth)
    if name == "Swift.Optional" and len(args) == 1:
        return _optional(args[0])
    kind = "set" if name == "Swift.Set" else nominal.kind
    return Shape(f"{name}<{', '.join(a.text for a in args)}>", kind, name, True, None, "", depth)


def _known(table: Mapping[str, Tuple[str, str]], letter: str) -> Optional[Shape]:
    entry = table.get(letter)
    if entry is None:
        return None
    text, kind = entry
    return Shape(text, kind, text)


class _Machine:
    """The postfix stack machine of :func:`render_shape` (one per name)."""

    __slots__ = ("stack",)

    def __init__(self) -> None:
        self.stack: List[_Entry] = []

    def push(self, tag: str, value: object) -> bool:
        if len(self.stack) >= MAX_STACK:
            return False
        if isinstance(value, Shape) and (len(value.text) > MAX_OUTPUT or value.depth > MAX_DEPTH):
            return False
        self.stack.append((tag, value))
        return True

    def push_shape(self, shape: Optional[Shape]) -> bool:
        if shape is None:
            return False
        return self.push("proto" if shape.kind == "protocol" else "type", shape)

    def top(self) -> str:
        return self.stack[-1][0] if self.stack else ""

    def take(self, tag: str) -> bool:
        """Pop the top entry if it has ``tag``."""
        if self.top() != tag:
            return False
        self.stack.pop()
        return True

    def pop_shape(self, tag: str = "type") -> Optional[Shape]:
        if self.top() != tag:
            return None
        value = self.stack.pop()[1]
        return value if isinstance(value, Shape) else None

    def pop_ident(self) -> Optional[str]:
        if self.top() != "ident":
            return None
        value = self.stack.pop()[1]
        return value if isinstance(value, str) else None

    def pop_protocol(self) -> Optional[Shape]:
        """Pop a protocol as ``Demangler::popProtocol`` does: a protocol entry, or the ``context decl-name`` pair
        that ``protocol ::= context decl-name`` mangles without a ``P`` (``s5Error`` in ``s5Error_p``)."""
        if self.top() == "proto":
            return self.pop_shape("proto")
        if self.top() != "ident" or len(self.stack) < 2:
            return None
        tag, context = self.stack[-2]
        if tag in ("ident", "module"):
            context_text = str(context)
        elif isinstance(context, Shape) and not context.generic and \
                context.kind in ("struct", "class", "enum", "protocol"):
            context_text = context.nominal or context.text
        else:
            return None
        ident = str(self.stack.pop()[1])
        self.stack.pop()
        text = _qualify(context_text, ident)
        return Shape(text, "protocol", text)

    def protocol_list(self, kind: str) -> Optional[Shape]:
        """Pop a protocol list (``y``, or ``P1 _ P2 ...``) and build an existential of ``kind``."""
        if self.take("list"):
            if kind == "existential":
                return Shape("Any", "existential")
            return Shape("AnyObject", "anyobject", "AnyObject")
        protocols: List[Shape] = []
        while True:
            first = self.take("marker")
            shape = self.pop_protocol()
            if shape is None:
                return None
            protocols.append(shape)
            if first:
                break
        protocols.reverse()
        names = [p.text for p in protocols] + (["AnyObject"] if kind == "class_existential" else [])
        return Shape("any " + " & ".join(names), kind, "", False, None, "", 1 + max(p.depth for p in protocols))

    def nominal(self, kind: str) -> bool:
        ident = self.pop_ident()
        if ident is None or not self.stack:
            return False
        tag, context = self.stack.pop()
        if tag in ("ident", "module"):
            context_text = str(context)
        elif isinstance(context, Shape) and not context.generic and \
                context.kind in ("struct", "class", "enum", "protocol"):
            context_text = context.nominal or context.text
        else:
            return False
        text = _qualify(context_text, ident)
        return self.push_shape(Shape(text, kind, text))

    def bound_generic(self) -> bool:
        args: List[Shape] = []
        while self.top() == "type":
            args.append(self.stack.pop()[1])  # type: ignore[arg-type]
        if not args or not self.take("list"):
            return False  # a "_" here separates nested generic levels, which are outside the subset
        nominal = self.pop_shape("type")
        if nominal is None or nominal.generic or nominal.kind not in ("struct", "class", "enum"):
            return False
        args.reverse()
        return self.push_shape(_bound(nominal, args))

    def wrap(self, kind: str, storage: str = "") -> bool:
        inner = self.pop_shape("type")
        if inner is None:
            return False
        if kind == "metatype":
            text = f"{inner.text}.Type"
        else:
            text = f"{storage} {inner.text}"
        return self.push_shape(Shape(text, kind, "", False, inner, storage, inner.depth + 1))


def render_shape(name: MangledName, resolve: Optional[Resolver] = None) -> Optional[Shape]:
    """Render ``name`` as a :class:`Shape`, or ``None`` when it is outside the supported subset.

    Never raises for bad input: unknown operators, a stack deeper than
    :data:`MAX_STACK`, nesting deeper than :data:`MAX_DEPTH` or text longer
    than :data:`MAX_OUTPUT` characters all give ``None``.
    """
    raw = name.raw
    refs = {ref.offset: ref for ref in name.refs}
    machine = _Machine()
    size = len(raw)
    pos = 0
    while pos < size:
        ref = refs.get(pos)
        if ref is not None:
            got = None
            if resolve is not None:
                try:
                    got = resolve(ref)
                except ParseError:
                    got = None
            if got is None or not machine.push_shape(Shape(got[0], got[1], got[0])):
                return None
            pos += ref.size
            continue
        char = chr(raw[pos])
        if "1" <= char <= "9":
            length, after = _natural(raw, pos)
            if length < 0 or length > MAX_IDENTIFIER or after + length > size:
                return None
            ident = raw[after:after + length]
            if not _printable(ident) or not machine.push("ident", ident.decode("ascii")):
                return None
            pos = after + length
            continue
        pos += 1
        letter = chr(raw[pos]) if pos < size else ""
        if char == "s":
            ok = machine.push("module", "Swift")
        elif char == "S":
            pos += 1
            if letter == "g":
                inner = machine.pop_shape("type")
                ok = inner is not None and machine.push_shape(_optional(inner))
            elif letter == "o":
                ok = machine.push("module", "__C")
            elif letter == "C":
                ok = machine.push("module", "__C_Synthesized")
            elif letter == "c":
                ok = pos < size and machine.push_shape(_known(KNOWN_TYPES_2, chr(raw[pos])))
                pos += 1
            elif "1" <= letter <= "9":
                count, after = _natural(raw, pos - 1, 4)
                shape = _known(KNOWN_TYPES, chr(raw[after])) if 0 < count <= MAX_STACK and after < size else None
                pos = after + 1
                ok = shape is not None and all(machine.push_shape(shape) for _ in range(count))
            else:
                ok = machine.push_shape(_known(KNOWN_TYPES, letter))
        elif char in _NOMINAL_SUFFIX:
            ok = machine.nominal(_NOMINAL_SUFFIX[char])
        elif char == "y":
            ok = machine.push("list", None)
        elif char == "_":
            ok = machine.push("marker", None)
        elif char == "G":
            ok = machine.bound_generic()
        elif char == "p":
            ok = machine.push_shape(machine.protocol_list("existential"))
        elif char == "X":
            pos += 1
            if letter == "l":
                ok = machine.push_shape(machine.protocol_list("class_existential"))
            elif letter in _STORAGE:
                ok = machine.wrap("reference", _STORAGE[letter])
            else:
                ok = False
        elif char == "t":
            ok = machine.take("list") and machine.push_shape(Shape("()", "tuple"))
        elif char == "m":
            ok = machine.wrap("metatype")
        elif char == "B":
            pos += 1
            if letter == "i":
                bits, after = _natural(raw, pos)
                ok = 0 < bits <= 4096 and after < size and raw[after] == 0x5F
                pos = after + 1
                ok = ok and machine.push_shape(Shape(f"Builtin.Int{bits}", "builtin", f"Builtin.Int{bits}"))
            else:
                ok = machine.push_shape(_known(_BUILTINS, letter))
        else:
            ok = False
        if not ok:
            return None
    if len(machine.stack) != 1 or machine.top() not in ("type", "proto"):
        return None
    result = machine.stack[0][1]
    return result if isinstance(result, Shape) else None


def render(name: MangledName, resolve: Optional[Resolver] = None) -> Optional[str]:
    """The Swift spelling of ``name`` (``None`` outside the supported subset)."""
    shape = render_shape(name, resolve)
    return shape.text if shape is not None else None


def pure_text(name: MangledName) -> Optional[str]:
    """``name`` as text when it has no symbolic references and only printable ASCII (for a demangler)."""
    if name.refs or not name.raw or not _printable(name.raw):
        return None
    return name.raw.decode("ascii")


def raw_text(name: MangledName, resolve: Optional[Resolver] = None, limit: int = 1024) -> str:
    """An escaped form of ``name``: references as ``{resolved name}``, other bytes as ``\\xNN``."""
    refs = {ref.offset: ref for ref in name.refs}
    parts: List[str] = []
    length = 0
    pos = 0
    raw = name.raw
    while pos < len(raw) and length <= limit:
        ref = refs.get(pos)
        if ref is not None:
            got = None
            if resolve is not None:
                try:
                    got = resolve(ref)
                except ParseError:
                    got = None
            if got is not None:
                text = got[0]
            elif ref.target.address is not None:
                text = f"<ref {ref.kind:#04x} {ref.target.address:#x}>"
            else:
                text = f"<external {ref.target.slot or 0:#x}>"
            piece = "{" + text + "}"
            pos += ref.size
        else:
            byte = raw[pos]
            piece = chr(byte) if 0x21 <= byte <= 0x7E and byte not in (0x7B, 0x7D, 0x5C) else f"\\x{byte:02x}"
            pos += 1
        parts.append(piece)
        length += len(piece)
    text = "".join(parts)
    if len(text) > limit or pos < len(raw):
        return text[:limit] + "..."
    return text


def symbol_type(raw_symbol: str) -> Optional[SymbolInfo]:
    """What a Swift symbol names: ``$s4main5PointVMn`` is the nominal type descriptor of ``main.Point``.

    Handles the suffixes ``Mn`` (nominal type descriptor), ``Mp`` (protocol
    descriptor, ``$ss5ErrorMp``: the protocol name has no ``P``), ``N`` (type
    metadata), ``WV`` (value witness table) and ``MXM`` (module descriptor);
    a leading ``_`` (Mach-O) is ignored.
    ``None`` for any other name.  ``text`` is ``None`` when the type is
    outside the rendered subset.
    """
    if not isinstance(raw_symbol, str):
        return None
    name = raw_symbol[1:] if raw_symbol.startswith("_") else raw_symbol
    if not name.startswith(("$s", "$S")) or len(name) > MAX_OUTPUT:
        return None
    body = name[2:]
    suffix = next((s for s in _SYMBOL_SUFFIXES if body.endswith(s) and len(body) > len(s)), None)
    if suffix is None:
        return None
    try:
        data = body[:-len(suffix)].encode("ascii")
    except UnicodeEncodeError:
        return None
    if suffix == "MXM":
        return SymbolInfo(_module_text(data), suffix, "module")
    shape = render_shape(MangledName(0, data, ()))
    if shape is None and suffix == "Mp":
        # A protocol descriptor is ``protocol Mp`` with ``protocol ::= context decl-name``: no ``P`` follows the
        # name (``$ss5ErrorMp``), so the name is reduced as a protocol, as the ``P`` suffix would reduce it.
        shape = render_shape(MangledName(0, data + b"P", ()))
    if shape is None:
        return SymbolInfo(None, suffix, "protocol" if suffix == "Mp" else "type")
    return SymbolInfo(shape.text, suffix, shape.kind)


def _module_text(data: bytes) -> Optional[str]:
    if data == b"s":
        return "Swift"
    if data == b"So":
        return "__C"
    length, after = _natural(data, 0)
    if length > 0 and after + length == len(data) and _printable(data[after:]):
        return data[after:].decode("ascii")
    return None
