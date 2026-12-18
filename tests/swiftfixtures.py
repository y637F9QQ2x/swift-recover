"""Deterministic synthetic Swift images: the records a Swift 5 compiler emits, laid out as a loader maps them.

``SwiftImageBuilder`` collects items (descriptors, names, lists, metadata,
GOT slots) per section, lays the sections out in a code region, a read-only
region (Mach-O ``__TEXT``, which is executable, or ELF read-only data) and a
writable data region, and then patches every relative and absolute pointer.
Addresses outside the regions stand for imported symbols (``names``).
Nothing here is copied from a real binary: the layouts follow the Swift ABI
documentation, so the tests can check every number the analysis reports.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple, Union

from swift_recover.core.image import MemoryImage, Region

# ContextDescriptorKind and flags
MODULE, EXTENSION, ANONYMOUS, PROTOCOL, OPAQUE = 0, 1, 2, 3, 4
CLASS, STRUCT, ENUM = 16, 17, 18
GENERIC = 0x80
UNIQUE = 0x40

#: A part of a mangled name: text bytes, or a symbolic reference ``("ref", kind, label)`` (kind 1 direct, 2 GOT).
Part = Union[bytes, Tuple[str, int, str]]


def ref(label: str) -> Tuple[str, int, str]:
    """A direct symbolic reference (``\\x01``) to the context descriptor ``label``."""
    return ("ref", 1, label)


def got_ref(label: str) -> Tuple[str, int, str]:
    """An indirect symbolic reference (``\\x02``) through the GOT slot ``label``."""
    return ("ref", 2, label)


@dataclass
class Item:
    section: str
    data: bytearray
    align: int = 4
    fixups: List[Tuple[int, str, str, int]] = field(default_factory=list)  # (offset, kind, label, addend)


@dataclass
class SwiftFixture:
    """What a builder produced: the image, sections, symbols and every label's address."""

    image: MemoryImage
    sections: List[Tuple[str, int, int]]
    symbols: List[Tuple[str, int]]
    names: Dict[int, str]
    labels: Dict[str, int]
    externs: Dict[str, int]
    fmt: str
    ptrsize: int
    big_endian: bool
    objc: bool
    code_sections: Tuple[str, ...]
    expected: Dict[str, object] = field(default_factory=dict)

    def addr(self, label: str) -> int:
        return self.labels[label]


class SwiftImageBuilder:
    """Assemble a synthetic Swift image for ``fmt`` (``mach-o`` or ``elf``) of ``ptrsize`` bytes per pointer."""

    def __init__(self, ptrsize: int = 8, big_endian: bool = False, fmt: str = "mach-o",
                 objc: Optional[bool] = None, section_style: str = "plain") -> None:
        self.ptrsize = ptrsize
        self.big_endian = big_endian
        self.fmt = fmt
        self.objc = (fmt == "mach-o") if objc is None else objc
        self.section_style = section_style
        self.order = "big" if big_endian else "little"
        self.items: Dict[str, Item] = {}
        self.aliases: Dict[str, Tuple[str, int]] = {}
        self.sequence: List[str] = []
        self.externs: Dict[str, int] = {}
        self.slot_names = True
        self.extra_symbols: List[Tuple[str, str]] = []
        self.counter = 0
        self.expected: Dict[str, object] = {}

    # -- low level ------------------------------------------------------------------------------------------
    def label(self, prefix: str) -> str:
        self.counter += 1
        return f"{prefix}#{self.counter}"

    def add(self, section: str, label: str, data: bytes = b"", align: int = 4) -> Item:
        if label in self.items:
            raise ValueError(f"duplicate label {label}")
        item = Item(section, bytearray(data), align)
        self.items[label] = item
        self.sequence.append(label)
        return item

    def alias(self, label: str, base: str, offset: int) -> None:
        self.aliases[label] = (base, offset)

    def u8(self, value: int) -> bytes:
        return value.to_bytes(1, "little")

    def u16(self, value: int) -> bytes:
        return value.to_bytes(2, self.order)

    def u32(self, value: int) -> bytes:
        return (value & 0xFFFFFFFF).to_bytes(4, self.order)

    def word(self, value: int) -> bytes:
        return (value & ((1 << (8 * self.ptrsize)) - 1)).to_bytes(self.ptrsize, self.order)

    def rel(self, item: Item, offset: int, target: Optional[str], addend: int = 0) -> None:
        if target is not None:
            item.fixups.append((offset, "rel32", target, addend))

    def ptr(self, item: Item, offset: int, target: Optional[str], addend: int = 0) -> None:
        if target is not None:
            item.fixups.append((offset, "ptr", target, addend))

    def extern(self, name: str) -> str:
        if name not in self.externs:
            base = 0x7F0000000000 if self.ptrsize == 8 else 0x7F000000
            self.externs[name] = base + 0x10 * len(self.externs)
        return f"ext:{name}"

    def got(self, target: str) -> str:
        """A GOT slot holding ``target`` (a label or ``ext:NAME``)."""
        label = self.label("got")
        item = self.add("got", label, bytes(self.ptrsize), self.ptrsize)
        self.ptr(item, 0, target)
        return label

    def cstring(self, text: Union[str, bytes], section: str = "strings") -> str:
        data = text.encode("utf-8") if isinstance(text, str) else text
        label = self.label("str")
        self.add(section, label, data + b"\x00", 1)
        return label

    def mangled(self, parts: Sequence[Part], section: str = "typeref") -> str:
        """A mangled name made of text and symbolic references (NUL-terminated, in ``section``)."""
        label = self.label("mangled")
        item = self.add(section, label, b"", 2)
        for part in parts:
            if isinstance(part, (bytes, bytearray)):
                item.data += part
            else:
                _tag, kind, target = part
                item.data.append(kind)
                item.fixups.append((len(item.data), "rel32", target, 0))
                item.data += bytes(4)
        item.data.append(0)
        return label

    def name_of(self, parts: Optional[Sequence[Part]]) -> Optional[str]:
        return None if parts is None else self.mangled(parts)

    def code(self, name: str = "fn") -> str:
        label = self.label(f"code:{name}")
        self.add("code", label, b"\xc3" * 16, 16)
        return label

    # -- lists ------------------------------------------------------------------------------------------------
    def list_entry(self, section: str, target: str, low_bits: int = 0) -> str:
        label = self.label(f"entry:{section}")
        item = self.add(section, label, bytes(4), 4)
        self.rel(item, 0, target, low_bits)
        return label

    # -- context descriptors --------------------------------------------------------------------------------
    def _context(self, label: str, flags: int, parent: Optional[str], size: int, parent_via_got: bool = False) -> Item:
        item = self.add("desc", label, bytes(size), 4)
        item.data[0:4] = self.u32(flags)
        if parent is not None:
            if parent_via_got:
                self.rel(item, 4, self.got(parent), 1)
            else:
                self.rel(item, 4, parent)
        return item

    def module(self, name: str) -> str:
        label = f"desc:{name}"
        item = self._context(label, MODULE, None, 12)
        self.rel(item, 8, self.cstring(name))
        return label

    def extension(self, parent: str, extended: Sequence[Part], label: Optional[str] = None) -> str:
        label = label or self.label("ext")
        item = self._context(label, EXTENSION, parent, 12)
        self.rel(item, 8, self.mangled(extended))
        return label

    def anonymous(self, parent: str, label: Optional[str] = None) -> str:
        label = label or self.label("anon")
        self._context(label, ANONYMOUS | UNIQUE, parent, 8)
        return label

    def opaque(self, parent: str) -> str:
        label = self.label("opaque")
        self._context(label, OPAQUE, parent, 8)
        return label

    def protocol(self, name: str, parent: str, assoc: Sequence[str] = (), requirements: int = 0,
                 listed: bool = True) -> str:
        label = f"desc:{name}"
        item = self._context(label, PROTOCOL | UNIQUE, parent, 24)
        self.rel(item, 8, self.cstring(name.rsplit(".", 1)[-1]))
        item.data[12:16] = self.u32(0)
        item.data[16:20] = self.u32(requirements)
        if assoc:
            self.rel(item, 20, self.cstring(" ".join(assoc)))
        if listed:
            self.list_entry("protos", label)
        return label

    def _fields(self, owner: str, kind: int, records: Sequence[Tuple[str, Optional[Sequence[Part]], int]],
                superclass: Optional[Sequence[Part]] = None, type_name: Optional[Sequence[Part]] = None,
                record_size: int = 12) -> str:
        label = f"fields:{owner.split(':', 1)[-1]}"
        item = self.add("fieldmd", label, bytes(16 + record_size * len(records)), 4)
        self.rel(item, 0, self.name_of(type_name if type_name is not None else [ref(owner)]))
        self.rel(item, 4, self.name_of(superclass))
        item.data[8:10] = self.u16(kind)
        item.data[10:12] = self.u16(record_size)
        item.data[12:16] = self.u32(len(records))
        for index, (name, field_type, flags) in enumerate(records):
            at = 16 + index * record_size
            item.data[at:at + 4] = self.u32(flags)
            self.rel(item, at + 4, self.name_of(field_type))
            self.rel(item, at + 8, self.cstring(name, "reflstr"))
        return label

    def _type(self, kind: int, name: str, parent: str, size: int, generic: bool, init: int,
              kind_flags: int, listed: Union[bool, str], accessor: bool) -> Tuple[str, Item]:
        label = f"desc:{name}"
        flags = kind | UNIQUE | (GENERIC if generic else 0) | ((init | kind_flags) << 16)
        item = self._context(label, flags, parent, size)
        self.rel(item, 8, self.cstring(name.rsplit(".", 1)[-1]))
        if accessor:
            self.rel(item, 12, self.code(f"accessor:{name}"))
        if listed == "got":
            self.list_entry("types", self.got(label), 1)
        elif listed:
            self.list_entry("types", label)
        return label, item

    def struct(self, name: str, parent: str, fields: Sequence[Tuple[str, Optional[Sequence[Part]], int]] = (),
               generic: bool = False, init: int = 0, listed: Union[bool, str] = True, accessor: bool = True,
               vector: int = 2, with_fields: bool = True) -> str:
        label, item = self._type(STRUCT, name, parent, 28, generic, init, 0, listed, accessor)
        item.data[20:24] = self.u32(len(fields))
        item.data[24:28] = self.u32(vector if fields else 0)
        if with_fields:
            self.rel(item, 16, self._fields(label, 0, fields))
        return label

    def enum(self, name: str, parent: str, cases: Sequence[Tuple[str, Optional[Sequence[Part]], int]],
             payload_cases: int = 0, generic: bool = False, listed: Union[bool, str] = True) -> str:
        label, item = self._type(ENUM, name, parent, 28, generic, 0, 0, listed, True)
        item.data[20:24] = self.u32(payload_cases)
        item.data[24:28] = self.u32(len(cases) - payload_cases)
        kind = 3 if payload_cases > 1 else 2
        self.rel(item, 16, self._fields(label, kind, cases))
        return label

    def klass(self, name: str, parent: str, fields: Sequence[Tuple[str, Optional[Sequence[Part]], int]] = (),
              superclass: Optional[Sequence[Part]] = None, vector: Optional[int] = None,
              resilient_superclass: bool = False, generic: bool = False, init: int = 0,
              listed: Union[bool, str] = True) -> str:
        kind_flags = (1 << 13) if resilient_superclass else 0
        label, item = self._type(CLASS, name, parent, 44, generic, init, kind_flags, listed, True)
        self.rel(item, 20, self.name_of(superclass))
        if vector is None:
            vector = self.class_vector_base()
        item.data[24:28] = self.u32(2)
        item.data[28:32] = self.u32(vector + len(fields))
        item.data[32:36] = self.u32(len(fields))
        item.data[36:40] = self.u32(len(fields))
        item.data[40:44] = self.u32(vector)
        self.rel(item, 16, self._fields(label, 1, fields, superclass))
        return label

    def class_description_offset(self, objc: Optional[bool] = None) -> int:
        objc = self.objc if objc is None else objc
        return {(8, True): 0x40, (8, False): 0x28, (4, True): 0x2C, (4, False): 0x20}[(self.ptrsize, objc)]

    def class_vector_base(self) -> int:
        """The first word after the Description and IVarDestroyer fields."""
        return (self.class_description_offset() + 2 * self.ptrsize) // self.ptrsize

    # -- conformances and associated types ----------------------------------------------------------------
    def conformance(self, protocol: str, type_kind: int, type_target: str, *, protocol_via_got: bool = False,
                    witness_table: bool = True, flags: int = 0) -> str:
        label = self.label("conformance")
        item = self.add("conf", label, bytes(16), 4)
        if protocol_via_got:
            self.rel(item, 0, self.got(protocol), 1)
        else:
            self.rel(item, 0, protocol)
        if type_kind == 0:
            self.rel(item, 4, type_target)
        elif type_kind in (1, 3):
            self.rel(item, 4, self.got(type_target))
        else:
            self.rel(item, 4, self.cstring(type_target))
        if witness_table:
            table = self.label("pwt")
            self.add("data", table, bytes(2 * self.ptrsize), self.ptrsize)
            self.rel(item, 8, table)
            self.alias(f"pwt:{label}", table, 0)
        item.data[12:16] = self.u32(flags | (type_kind << 3))
        self.list_entry("proto", label)
        return label

    def assoc(self, conforming: Sequence[Part], protocol: Sequence[Part],
              records: Sequence[Tuple[str, Optional[Sequence[Part]]]]) -> str:
        label = self.label("assoc")
        item = self.add("assocty", label, bytes(16 + 8 * len(records)), 4)
        self.rel(item, 0, self.mangled(conforming))
        self.rel(item, 4, self.mangled(protocol))
        item.data[8:12] = self.u32(len(records))
        item.data[12:16] = self.u32(8)
        for index, (name, substituted) in enumerate(records):
            self.rel(item, 16 + 8 * index, self.cstring(name, "reflstr"))
            self.rel(item, 20 + 8 * index, self.name_of(substituted))
        return label

    def orphan_fields(self, name: str, type_name: Sequence[Part], kind: int,
                      records: Sequence[Tuple[str, Optional[Sequence[Part]], int]]) -> str:
        return self._fields(f"orphan:{name}", kind, records, type_name=type_name)

    # -- metadata -------------------------------------------------------------------------------------------
    def vwt(self, name: str, size: int, align: int = 8, extra_inhabitants: int = 0) -> str:
        p = self.ptrsize
        label = f"vwt:{name}"
        item = self.add("data", label, bytes(10 * p + 8), p)
        function = self.code(f"witness:{name}")
        for index in range(8):
            self.ptr(item, index * p, function)
        item.data[8 * p:9 * p] = self.word(size)
        item.data[9 * p:10 * p] = self.word(max(size, 1))
        item.data[10 * p:10 * p + 4] = self.u32(max(align, 1) - 1)
        item.data[10 * p + 4:10 * p + 8] = self.u32(extra_inhabitants)
        return label

    def enum_vwt(self, name: str, cases: int) -> str:
        """The value witness table of a native enum without payloads: the smallest tag, the unused tag values
        as extra inhabitants."""
        size = 1 if cases <= 256 else 2
        return self.vwt(name, size, size, (1 << (8 * size)) - cases)

    def value_metadata(self, name: str, descriptor: str, vwt: str, offsets: Sequence[int] = (),
                       kind: int = 0x200, vector: int = 2) -> str:
        """Struct (0x200) or enum (0x201) metadata; ``vwt`` is a label or ``ext:NAME``."""
        p = self.ptrsize
        label = f"meta:{name}"
        words = max(vector, 2) if offsets else 2
        item = self.add("data", label + "@full", bytes(p + words * p + 4 * len(offsets)), p)
        self.ptr(item, 0, vwt)
        item.data[p:2 * p] = self.word(kind)
        self.ptr(item, 2 * p, descriptor)
        for index, offset in enumerate(offsets):
            at = p + vector * p + 4 * index
            item.data[at:at + 4] = self.u32(offset)
        self.alias(label, label + "@full", p)
        return label

    def class_metadata(self, name: str, descriptor: str, instance_size: int, offsets: Sequence[int],
                       vector: Optional[int] = None, align_mask: int = 7, superclass: Optional[str] = None,
                       objc: Optional[bool] = None) -> str:
        p = self.ptrsize
        objc = self.objc if objc is None else objc
        description = self.class_description_offset(objc)
        if vector is None:
            vector = (description + 2 * p) // p
        prefix = 2 * p
        positive = (vector + len(offsets)) * p
        label = f"meta:{name}"
        item = self.add("data", label + "@full", bytes(prefix + positive), p)
        self.ptr(item, 0, self.code(f"destroy:{name}"))
        self.ptr(item, p, self.extern("$sBoWV"))
        base = prefix
        if objc:
            self.ptr(item, base, self.extern(f"OBJC_METACLASS_$_{name}"))
        self.ptr(item, base + p, superclass)
        at = base + description
        item.data[at - 0x18:at - 0x14] = self.u32(2)  # class flags
        item.data[at - 0x14:at - 0x10] = self.u32(0)
        item.data[at - 0x10:at - 0xC] = self.u32(instance_size)
        item.data[at - 0xC:at - 0xA] = self.u16(align_mask)
        item.data[at - 0x8:at - 0x4] = self.u32(prefix + positive)
        item.data[at - 0x4:at] = self.u32(prefix)
        self.ptr(item, at, descriptor)
        for index, offset in enumerate(offsets):
            item.data[base + (vector + index) * p:base + (vector + index + 1) * p] = self.word(offset)
        self.alias(label, label + "@full", prefix)
        return label

    # -- layout ---------------------------------------------------------------------------------------------
    def _section_name(self, key: str) -> str:
        macho = {"code": ("__TEXT", "__text"), "desc": ("__TEXT", "__const"), "strings": ("__TEXT", "__cstring"),
                 "typeref": ("__TEXT", "__swift5_typeref"), "reflstr": ("__TEXT", "__swift5_reflstr"),
                 "fieldmd": ("__TEXT", "__swift5_fieldmd"), "types": ("__TEXT", "__swift5_types"),
                 "types2": ("__TEXT", "__swift5_types2"),
                 "protos": ("__TEXT", "__swift5_protos"), "proto": ("__TEXT", "__swift5_proto"),
                 "conf": ("__TEXT", "__const2"), "assocty": ("__TEXT", "__swift5_assocty"),
                 "data": ("__DATA", "__data"), "got": ("__DATA_CONST", "__got")}
        elf = {"code": ".text", "desc": ".rodata", "strings": ".rodata.str", "typeref": "swift5_typeref",
               "reflstr": "swift5_reflstr", "fieldmd": "swift5_fieldmd", "types": "swift5_type_metadata",
               "types2": "swift5_types2_unused",
               "protos": "swift5_protocols", "proto": "swift5_protocol_conformances", "conf": ".rodata.conf",
               "assocty": "swift5_assocty", "data": ".data.rel.ro", "got": ".got"}
        if self.fmt == "elf":
            return elf[key]
        segment, section = macho[key]
        if self.section_style == "dot":
            return f"{segment}.{section}"
        if self.section_style == "comma":
            return f"{segment},{section}"
        return section

    REGIONS = (
        ("code", ("code",), False, True),
        ("text", ("desc", "strings", "typeref", "reflstr", "fieldmd", "types", "types2", "protos", "proto", "conf",
                  "assocty"),
         False, None),
        ("data", ("data", "got"), True, False),
    )

    def build(self) -> SwiftFixture:
        base = 0x100000000 if self.ptrsize == 8 else 0x10000
        position = base
        addresses: Dict[str, int] = {}
        layout: List[Tuple[str, int, bool, bool, List[Tuple[str, int, int]]]] = []
        for region_name, keys, writable, executable in self.REGIONS:
            if executable is None:
                executable = self.fmt == "mach-o"  # Mach-O keeps the Swift sections in the executable __TEXT
            start = position
            sections = []
            for key in keys:
                labels = [label for label in self.sequence if self.items[label].section == key]
                if not labels:
                    continue
                position = (position + 15) // 16 * 16
                section_start = position
                for label in labels:
                    item = self.items[label]
                    position = (position + item.align - 1) // item.align * item.align
                    addresses[label] = position
                    position += len(item.data)
                sections.append((key, section_start, position))
            layout.append((region_name, start, writable, executable, sections))
            position = (position + 0xFFF) // 0x1000 * 0x1000 + 0x1000
        for name, (target, offset) in self.aliases.items():
            addresses[name] = addresses[target] + offset
        for name, address in self.externs.items():
            addresses[f"ext:{name}"] = address
        regions: List[Region] = []
        section_list: List[Tuple[str, int, int]] = []
        for region_name, start, writable, executable, sections in layout:
            end = max((section_end for _k, _s, section_end in sections), default=start)
            data = bytearray(end - start)
            for key, section_start, section_end in sections:
                section_list.append((self._section_name(key), section_start, section_end))
            for label in self.sequence:
                item = self.items[label]
                address = addresses[label]
                if not start <= address < end or (address == end and not item.data):
                    continue
                payload = bytearray(item.data)
                for offset, kind, target, addend in item.fixups:
                    value = addresses[target] + addend
                    if kind == "rel32":
                        payload[offset:offset + 4] = self.u32(value - (address + offset))
                    else:
                        payload[offset:offset + self.ptrsize] = self.word(value)
                data[address - start:address - start + len(payload)] = payload
            if data:
                regions.append(Region(start, bytes(data), region_name, writable, executable, not executable))
        names = {address: name for name, address in self.externs.items()}
        if self.slot_names:
            for label in self.sequence:
                item = self.items[label]
                if item.section == "got" and item.fixups and item.fixups[0][2].startswith("ext:"):
                    names[addresses[label]] = item.fixups[0][2][4:]
        symbols = [(name, address) for address, name in sorted(names.items())]
        symbols += [(name, addresses[label]) for name, label in self.extra_symbols]
        image = MemoryImage(regions, ptrsize=self.ptrsize, big_endian=self.big_endian, names=names)
        code = tuple(self._section_name(key) for key in ("code",))
        return SwiftFixture(image, section_list, symbols, names, addresses, dict(self.externs), self.fmt,
                            self.ptrsize, self.big_endian, self.objc, code, dict(self.expected))


def string_size(ptrsize: int) -> int:
    return 16 if ptrsize == 8 else 12


def zoo(ptrsize: int = 8, big_endian: bool = False, fmt: str = "mach-o", objc: Optional[bool] = None,
        section_style: str = "plain") -> SwiftFixture:
    """A small module of every kind of record the analysis reads (see the module docstring of the tests)."""
    b = SwiftImageBuilder(ptrsize, big_endian, fmt, objc, section_style)
    p = ptrsize
    var, let = 2, 0
    main = b.module("main")
    # struct Point { var x: Int; var y: Int } with the builtin value witness table of 16 bytes
    point = b.struct("main.Point", main, [("x", [b"Si"], var), ("y", [b"Si"], var)])
    b.value_metadata("main.Point", point, b.extern("$sBi128_WV"), [0, 8])
    # class Animal { var name: String; var age: Int }
    s = string_size(p)
    animal_size = 2 * p + s + p
    animal = b.klass("main.Animal", main, [("name", [b"SS"], var), ("age", [b"Si"], var)])
    b.class_metadata("main.Animal", animal, animal_size, [2 * p, 2 * p + s])
    # class Dog: Animal { weak var friend: Animal?; let tag: String }
    dog = b.klass("main.Dog", main, [("friend", [ref(animal), b"SgXw"], var), ("tag", [b"SS"], let)],
                  superclass=[ref(animal)], vector=b.class_vector_base() + 2)
    b.class_metadata("main.Dog", dog, animal_size + p + s, [animal_size, animal_size + p],
                     vector=b.class_vector_base() + 2, superclass="meta:main.Animal")
    # class Widget: NSObject { var count: Int }
    widget = b.klass("main.Widget", main, [("count", [b"Si"], var)], superclass=[b"So8NSObjectC"])
    b.class_metadata("main.Widget", widget, 2 * p, [p])
    # enum Direction { case north, south, east, west }
    direction = b.enum("main.Direction", main, [("north", None, 0), ("south", None, 0), ("east", None, 0),
                                                ("west", None, 0)])
    b.value_metadata("main.Direction", direction, b.enum_vwt("main.Direction", 4), kind=0x201)
    # enum Shape { case circle(Double); indirect case node(Shape); case none }
    shape = b.enum("main.Shape", main, [("circle", [b"Sd"], 0), ("node", [ref("desc:main.Shape")], 1),
                                        ("none", None, 0)], payload_cases=2)
    b.value_metadata("main.Shape", shape, b.vwt("main.Shape", 9, 8), kind=0x201)
    # struct Outer { struct Inner { var value: Int32 }; var inner: Inner }
    outer = b.struct("main.Outer", main, [("inner", [ref("desc:main.Outer.Inner")], var)])
    inner = b.struct("main.Outer.Inner", outer, [("value", [b"s5Int32V"], var)])
    b.value_metadata("main.Outer", outer, b.vwt("main.Outer", 4, 4), [0])
    b.value_metadata("main.Outer.Inner", inner, b.extern("$sBi32_WV"), [0])
    # extension Int { struct Helper { var flag: Bool } }
    extension = b.extension(main, [b"Si"], "ext:Int")
    helper = b.struct("Swift.Int.Helper", extension, [("flag", [b"Sb"], var)])
    b.value_metadata("Swift.Int.Helper", helper, b.extern("$sBi8_WV"), [0])
    # private struct Secret { let key: UInt8 } in an anonymous context
    anonymous = b.anonymous(main, "anon:main")
    secret = b.struct("main.(private).Secret", anonymous, [("key", [b"s5UInt8V"], let)])
    b.value_metadata("main.(private).Secret", secret, b.extern("$sBi8_WV"), [0])
    # struct Box<T> { var value: T }
    b.struct("main.Box", main, [("value", [b"x"], var)], generic=True)
    # protocol Container { associatedtype Item }
    container = b.protocol("main.Container", main, ["Item"], requirements=2)
    b.list_entry("protos", b.got(b.extern("$s3Lib7HelpersMp")), 1)  # protocol Mp: no P after the name
    # struct Resilient { var data: Foundation.Data } needs singleton metadata initialization
    b.struct("main.Resilient", main, [("data", [b"10Foundation4DataV"], var)], init=1)
    # conformances
    b.conformance(b.extern("$sSQMp"), 0, point, protocol_via_got=True)
    b.conformance(container, 0, point)
    b.conformance(container, 2, "NSString")
    b.conformance(container, 3, b.extern("OBJC_CLASS_$_NSArray"))
    b.conformance(container, 1, b.extern("$sSiMn"), flags=1 << 6)
    b.conformance(b.extern("$sSQMp"), 0, "desc:main.Box", protocol_via_got=True, flags=(1 << 8) | (1 << 17))
    # associated types
    b.assoc([ref(point)], [ref(container)], [("Item", [b"Si"])])
    b.assoc([b"Si"], [b"4main9ContainerP"], [("Item", [b"SS"])])
    # a type of another image in the type list, and a field descriptor of an imported C type
    b.list_entry("types", b.got(b.extern("$s3Lib3FooVMn")), 1)
    b.orphan_fields("CGPoint", [b"So7CGPointV"], 0, [("x", [b"12CoreGraphics7CGFloatV"], var),
                                                      ("y", [b"12CoreGraphics7CGFloatV"], var)])
    b.expected.update(animal_size=animal_size, string_size=s)
    return b.build()
