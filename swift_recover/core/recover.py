"""The whole analysis: lists, descriptors, fields, conformances, associated types and static layouts."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple, Union

from .conformances import (DIRECT_OBJC_CLASS_NAME, INDIRECT_OBJC_CLASS, MAX_LIST_ENTRIES, AssocTypeDescriptor,
                           Conformance, TypeRecord, decode_conformance_record, decode_protocol_record,
                           decode_type_record, parse_conformance, walk_assocty, walk_records)
from .context import (CLASS, ENUM, EXTENSION, MODULE, PROTOCOL, STRUCT, ContextDescriptor, ContextTable,
                      CStringCache, objc_class_name)
from .errors import AnalysisCancelled, LimitError, ParseError, cancel_poll
from .fields import FieldDescriptor, FieldRecord, parse_field_descriptor, walk_fieldmd
from .image import MemoryImage, Target
from .mangled import MangledName, NameCache, Shape, SymRef, pure_text, raw_text, render_shape
from .metadata import Layout, find_layouts
from .sections import SwiftSections

__all__ = [
    "MAX_FIELD_RECORDS", "MAX_PURE_NAMES", "MAX_REFERENCES", "MAX_WARNINGS", "REASON_FOREIGN", "REASON_GENERIC",
    "REASON_INIT", "REASON_NO_SCAN", "REASON_RESILIENT", "AssocInfo", "ConformanceInfo", "FieldInfo", "OtherFields",
    "RecoverOptions", "SwiftAnalysis", "SwiftProtocol", "SwiftType", "TypeText", "analyze", "pure_names",
]

MAX_WARNINGS = 200
MAX_PURE_NAMES = 200_000
MAX_REFERENCES = 2_000_000
#: Most field records read from descriptors outside the walked ``fieldmd`` sections in one analysis (the walk
#: itself reads each byte of those sections at most once).
MAX_FIELD_RECORDS = 1 << 18
REASON_GENERIC = "generic type: the layout depends on the generic arguments"
REASON_INIT = "layout needs runtime metadata initialization"
REASON_FOREIGN = "foreign metadata (an imported type): layout needs runtime metadata initialization"
REASON_RESILIENT = "resilient superclass: layout needs runtime metadata initialization"
REASON_NO_SCAN = "the static metadata search is off"


@dataclass(frozen=True)
class RecoverOptions:
    scan_metadata: bool = True
    max_types: int = 1_000_000


@dataclass(frozen=True)
class TypeText:
    """A mangled type name as rendered here (``text``/``shape``), as pure text for a demangler, and escaped."""

    name: Optional[MangledName]
    text: Optional[str] = None
    shape: Optional[Shape] = None
    pure: Optional[str] = None
    raw: str = ""

    def show(self, display: Optional[Dict[str, str]] = None) -> str:
        """The best text there is: rendered, else what the demangler gave, else the escaped raw form."""
        if self.text is not None:
            return self.text
        if display and self.pure is not None and self.pure in display:
            return display[self.pure]
        return self.raw


NO_TYPE = TypeText(None)


@dataclass(frozen=True)
class FieldInfo:
    """One field record with its rendered type."""

    record: FieldRecord
    type: TypeText

    @property
    def name(self) -> str:
        return self.record.name


@dataclass(frozen=True)
class OtherFields:
    """A field descriptor that no type descriptor of the image points at (ObjC classes, protocols, C types)."""

    descriptor: FieldDescriptor
    name: TypeText
    fields: Tuple[FieldInfo, ...]


@dataclass
class ConformanceInfo:
    conformance: Conformance
    type_name: str
    protocol_name: str
    type_descriptor: Optional[int] = None
    protocol_descriptor: Optional[int] = None


@dataclass
class AssocInfo:
    descriptor: AssocTypeDescriptor
    conforming: TypeText
    protocol: TypeText
    records: Tuple[Tuple[str, TypeText], ...]
    type_descriptor: Optional[int] = None


@dataclass
class SwiftType:
    descriptor: ContextDescriptor
    full_name: str
    field_descriptor: Optional[FieldDescriptor] = None
    fields: Tuple[FieldInfo, ...] = ()
    superclass: TypeText = NO_TYPE
    layout: Union[Layout, str, None] = None
    conformances: List[ConformanceInfo] = field(default_factory=list)
    assoc: List[AssocInfo] = field(default_factory=list)

    @property
    def address(self) -> int:
        return self.descriptor.address

    @property
    def kind(self) -> str:
        return self.descriptor.kind_name


@dataclass
class SwiftProtocol:
    descriptor: ContextDescriptor
    full_name: str

    @property
    def address(self) -> int:
        return self.descriptor.address


@dataclass
class SwiftAnalysis:
    """What :func:`analyze` found, with warnings (the first :data:`MAX_WARNINGS`, and a count)."""

    ptrsize: int
    big_endian: bool
    fmt: Optional[str]
    sections: SwiftSections
    objc_interop: Optional[bool] = None
    ranges: Dict[str, List[Tuple[int, int]]] = field(default_factory=dict)
    types: List[SwiftType] = field(default_factory=list)
    protocols: List[SwiftProtocol] = field(default_factory=list)
    modules: List[ContextDescriptor] = field(default_factory=list)
    extensions: List[ContextDescriptor] = field(default_factory=list)
    conformances: List[ConformanceInfo] = field(default_factory=list)
    assoc_types: List[AssocInfo] = field(default_factory=list)
    field_descriptors: List[FieldDescriptor] = field(default_factory=list)
    orphan_field_descriptors: List[OtherFields] = field(default_factory=list)
    references: List[Tuple[int, int]] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    warning_count: int = 0
    stats: Dict[str, int] = field(default_factory=dict)

    @property
    def legacy(self) -> Tuple[str, ...]:
        return self.sections.legacy

    @property
    def coff(self) -> Tuple[str, ...]:
        """Names of PE/COFF Swift sections (``.sw5*``), a format this plugin does not read."""
        return self.sections.coff

    @property
    def empty(self) -> bool:
        return not (self.types or self.protocols or self.conformances or self.field_descriptors or self.assoc_types)

    def warn(self, text: Union[str, Callable[[], str]]) -> None:
        """Count a warning and keep its text while fewer than :data:`MAX_WARNINGS` are kept.

        ``text`` may be a function that makes the text: it is only called
        when the text is kept.
        """
        self.warning_count += 1
        if len(self.warnings) < MAX_WARNINGS:
            self.warnings.append(text() if callable(text) else text)

    def type_at(self, address: int) -> Optional[SwiftType]:
        return next((t for t in self.types if t.address == address), None)


Progress = Optional[Callable[[str], None]]
Cancel = Optional[Callable[[], bool]]


class _Run:
    """The state of one :func:`analyze` call (nothing of it outlives the call but the analysis)."""

    def __init__(self, image: MemoryImage, analysis: SwiftAnalysis, should_cancel: Cancel, progress: Progress) -> None:
        self.image = image
        self.analysis = analysis
        self.tick = cancel_poll(should_cancel)
        self.names = NameCache(image)
        self.strings = CStringCache(image)
        self.table = ContextTable(image, self.names, self.tick, self.strings, analysis.warn)
        self.should_cancel = should_cancel
        self.progress = progress
        self.by_address: Dict[int, SwiftType] = {}
        self.protocols: Dict[int, SwiftProtocol] = {}
        self.records: List[TypeRecord] = []
        self.protocol_records: List[Tuple[int, Target]] = []
        self.conformance_records: List[int] = []
        self.texts: Dict[int, TypeText] = {}

    def check(self, index: int, text: str = "") -> None:
        """Poll for cancellation (by time), ask ``should_cancel`` every 256 items and say how far the analysis got."""
        if self.tick is not None:
            self.tick()
        if index % 256:
            return
        if self.should_cancel is not None and self.should_cancel():
            raise AnalysisCancelled("analysis cancelled")
        if self.progress is not None and text:
            self.progress(text)

    def type_text(self, name: Optional[MangledName]) -> TypeText:
        """``name`` rendered once per address; the escaped form reuses the references the renderer resolved."""
        if name is None:
            return NO_TYPE
        found = self.texts.get(name.address)
        if found is not None and found.name is name:
            return found
        resolved: Dict[int, Optional[Tuple[str, str]]] = {}

        def resolve(ref: SymRef) -> Optional[Tuple[str, str]]:
            if ref.offset not in resolved:
                resolved[ref.offset] = self.table.resolve(ref)
            return resolved[ref.offset]

        shape = render_shape(name, resolve)
        if shape is not None:
            found = TypeText(name, shape.text, shape, None, "")
        else:
            found = TypeText(name, None, None, pure_text(name), raw_text(name, resolve))
        self.texts[name.address] = found
        return found

    def walk(self, key: str, decode) -> List:
        found: List = []
        for start, end in self.analysis.ranges.get(key, []):
            items, warnings = walk_records(self.image, start, end, lambda image, addr: (addr, decode(image, addr)),
                                           self.tick)
            found += items
            for text in warnings:
                self.analysis.warn(text)
        return found


def _clip(image: MemoryImage, ranges: Iterable[Tuple[int, int]], analysis: SwiftAnalysis) -> List[Tuple[int, int]]:
    """The mapped part of each range; ranges that overlap are merged, so no byte is read twice."""
    clipped = []
    for start, end in ranges:
        region = image.region_at(start)
        if region is None:
            analysis.warn(f"the section at {start:#x} is not mapped (or has no file data); it is skipped")
            continue
        if end > region.end:
            analysis.warn(f"the section at {start:#x} runs past its mapped data; it is cut at {region.end:#x}")
            end = start + (region.end - start) // 4 * 4
        if end > start:
            clipped.append((start, end))
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(clipped):
        if merged and start < merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def analyze(image: MemoryImage, sections: SwiftSections, *, objc_interop: Optional[bool] = None,
            options: RecoverOptions = RecoverOptions(), progress: Progress = None,
            should_cancel: Cancel = None) -> SwiftAnalysis:
    """Read the Swift 5 reflection metadata of ``image``.

    The steps: the record lists, the type descriptors (deduplicated by
    address), their field descriptors (and every other one in the fieldmd
    sections), protocols, conformances, associated types and, last, the
    static metadata layouts.  Per-record problems become warnings and the
    rest is still read; only :class:`~.errors.AnalysisCancelled` propagates.
    """
    analysis = SwiftAnalysis(image.ptrsize, image.big_endian, sections.fmt, sections, objc_interop)
    for text in sections.warnings:
        analysis.warn(text)
    for key, spans in sections.ranges.items():
        analysis.ranges[key] = _clip(image, spans, analysis)
    run = _Run(image, analysis, should_cancel, progress)
    run.check(0, "Reading the record lists")
    run.records = [record for _addr, record in run.walk("types", decode_type_record)]
    run.records += [record for _addr, record in run.walk("types2", decode_type_record)]
    _types(run, options)
    _fields(run)
    _protocols(run)
    _conformances(run)
    _assoc(run)
    _layouts(run, options)
    analysis.modules = [d for d in run.table.descriptors() if d.kind == MODULE]
    analysis.extensions = [d for d in run.table.descriptors() if d.kind == EXTENSION]
    run.check(0, "Collecting references")
    analysis.references = _references(run)
    analysis.stats = _stats(run)
    return analysis


def _types(run: _Run, options: RecoverOptions) -> None:
    addresses: List[int] = []
    seen: Set[int] = set()
    for record in run.records:
        address = record.target.address
        if address is None or address in seen:
            continue
        seen.add(address)
        addresses.append(address)
    if len(addresses) > options.max_types:
        error = LimitError(f"{len(addresses)} type descriptors is more than {options.max_types}; only the first "
                           f"{options.max_types} are read")
        run.analysis.warn(str(error))
        addresses = addresses[:options.max_types]
    for index, address in enumerate(addresses):
        run.check(index, f"Reading type descriptors ({index}/{len(addresses)})")
        try:
            descriptor = run.table.get(address)
        except ParseError as exc:
            run.analysis.warn(f"the type descriptor at {address:#x} could not be read: {exc}")
            continue
        if not descriptor.is_type:
            run.analysis.warn(f"the type list points at a {descriptor.kind_name} descriptor at {address:#x}")
            continue
        if descriptor.name_error:
            run.analysis.warn(lambda: f"the type descriptor at {address:#x} is kept unnamed: {descriptor.name_error}")
        item = SwiftType(descriptor, run.table.full_name(address))
        run.analysis.types.append(item)
        run.by_address[address] = item


class _FieldIndex:
    """The field descriptors of one analysis.

    The ``fieldmd`` sections are walked first; a type's field descriptor is
    taken from that walk by address.  A pointer into the middle of a walked
    descriptor is refused (it would read the same bytes as other records
    again); a pointer the walk did not reach is parsed on its own, within
    :data:`MAX_FIELD_RECORDS` records for the whole analysis.  Each
    descriptor's records are made into :class:`FieldInfo` once, and every
    type that points at the descriptor shares them.
    """

    def __init__(self, run: _Run, walked: List[FieldDescriptor]) -> None:
        self.run = run
        self.walked: Dict[int, FieldDescriptor] = {}
        for descriptor in walked:
            self.walked.setdefault(descriptor.address, descriptor)
        self.spans = sorted((d.address, d.address + d.size) for d in self.walked.values())
        self.starts = [start for start, _end in self.spans]
        self.parsed: Dict[int, Union[FieldDescriptor, str]] = {}
        self.fields: Dict[int, Tuple[FieldInfo, ...]] = {}
        self.left = MAX_FIELD_RECORDS

    def _inside(self, address: int) -> Optional[int]:
        index = bisect.bisect_right(self.starts, address) - 1
        if index >= 0 and self.spans[index][0] < address < self.spans[index][1]:
            return self.spans[index][0]
        return None

    def get(self, address: int) -> Union[FieldDescriptor, str]:
        """The descriptor at ``address``, or why there is none."""
        found = self.walked.get(address)
        if found is not None:
            return found
        known = self.parsed.get(address)
        if known is not None:
            return known
        inside = self._inside(address)
        if inside is not None:
            result: Union[FieldDescriptor, str] = f"it points inside the field descriptor at {inside:#x}"
        else:
            try:
                result = parse_field_descriptor(self.run.image, address, self.run.names, self.run.tick,
                                                max_records=self.left, strings=self.run.strings)
                self.left -= len(result.records)
            except ParseError as exc:
                result = str(exc)
        self.parsed[address] = result
        return result

    def infos(self, descriptor: FieldDescriptor, owner: str) -> Tuple[FieldInfo, ...]:
        """The records of ``descriptor`` with their rendered types (made once; problems warned about once)."""
        found = self.fields.get(descriptor.address)
        if found is None:
            run = self.run
            if descriptor.error:
                run.analysis.warn(lambda: f"the field descriptor at {descriptor.address:#x} of {owner or '<unnamed>'}: "
                                          f"{descriptor.error}")
            infos = []
            for index, record in enumerate(descriptor.records):
                if not index & 255:
                    run.check(1)
                infos.append(FieldInfo(record, run.type_text(record.type)))
                if record.error:
                    run.analysis.warn(lambda: f"field {record.name or '?'} of {owner}: {record.error}")
            found = self.fields[descriptor.address] = tuple(infos)
        return found


def _fields(run: _Run) -> None:
    analysis = run.analysis
    walked: List[FieldDescriptor] = []
    for start, end in analysis.ranges.get("fieldmd", []):
        found_list, warnings = walk_fieldmd(run.image, start, end, run.tick, run.names, run.strings)
        walked += found_list
        for text in warnings:
            analysis.warn(text)
    index = _FieldIndex(run, walked)
    reached: Dict[int, FieldDescriptor] = {}
    for position, item in enumerate(analysis.types):
        run.check(position, f"Reading field descriptors ({position}/{len(analysis.types)})")
        descriptor = item.descriptor
        if descriptor.superclass is not None:
            item.superclass = run.type_text(descriptor.superclass)
        address = descriptor.fields
        if address is None:
            continue
        found = index.get(address)
        if isinstance(found, str):
            analysis.warn(lambda: f"the field descriptor of {item.full_name} at {address:#x} could not be read: "
                                  f"{found}")
            continue
        reached[found.address] = found
        item.field_descriptor = found
        item.fields = index.infos(found, item.full_name)
    analysis.field_descriptors = list(reached.values())
    for position, descriptor in enumerate(walked):
        run.check(position)
        if descriptor.address in reached:
            continue
        reached[descriptor.address] = descriptor
        analysis.field_descriptors.append(descriptor)
        name = run.type_text(descriptor.type_name)
        analysis.orphan_field_descriptors.append(OtherFields(descriptor, name, index.infos(descriptor, name.show())))


def _protocol_target(run: _Run, target: Optional[Target]) -> Tuple[str, Optional[int]]:
    """The name of the protocol ``target`` leads to, and its descriptor address when it is in the image."""
    if target is None:
        return "<no protocol>", None
    if target.address is None:
        return run.table.external_name(target), None
    descriptor = run.table.try_get(target.address)
    if descriptor is None or descriptor.kind != PROTOCOL:
        return f"<invalid protocol {target.address:#x}>", None
    known = run.protocols.get(target.address)
    if known is None:
        known = run.protocols[target.address] = SwiftProtocol(descriptor, run.table.full_name(target.address))
        run.analysis.protocols.append(known)
        if descriptor.name_error:
            run.analysis.warn(lambda: f"the protocol descriptor at {target.address:#x} is kept: "
                                      f"{descriptor.name_error}")
        if descriptor.more_associated_types:
            name = known.full_name
            run.analysis.warn(lambda: f"the protocol {name} names {descriptor.more_associated_types} associated "
                                      f"types more than the {len(descriptor.associated_type_names)} kept")
    return known.full_name, target.address


def _protocols(run: _Run) -> None:
    run.protocol_records = run.walk("protos", decode_protocol_record)
    for index, (addr, target) in enumerate(run.protocol_records):
        run.check(index, f"Reading protocol descriptors ({index}/{len(run.protocol_records)})")
        if target.address is None:
            continue
        name, address = _protocol_target(run, target)
        if address is None:
            run.analysis.warn(f"the protocol list entry at {addr:#x} points at {name}")


def _conforming_type(run: _Run, conformance: Conformance) -> Tuple[str, Optional[int]]:
    """The name of the conforming type, and its descriptor address when it is a type of the image."""
    if conformance.type_kind == DIRECT_OBJC_CLASS_NAME:
        return conformance.objc_name or "<unnamed ObjC class>", None
    target = conformance.type_target
    if target is None:  # pragma: no cover - parse_conformance always sets one of the two
        return "<no type>", None
    if conformance.type_kind == INDIRECT_OBJC_CLASS:
        if target.address is None:
            return run.table.external_name(target), None
        symbol = run.image.name_at(target.address)  # a class of this image: named as an imported one is
        return (objc_class_name(symbol) if symbol else f"<ObjC class {target.address:#x}>"), None
    if target.address is None:
        return run.table.external_name(target), None
    descriptor = run.table.try_get(target.address)
    if descriptor is None or not descriptor.is_type:
        return f"<invalid type descriptor {target.address:#x}>", None
    return run.table.full_name(target.address), target.address


def _conformances(run: _Run) -> None:
    analysis = run.analysis
    run.conformance_records = [target for _addr, target in run.walk("proto", decode_conformance_record)]
    seen: Set[int] = set()
    for index, address in enumerate(run.conformance_records):
        run.check(index, f"Reading conformances ({index}/{len(run.conformance_records)})")
        if address in seen:
            continue
        seen.add(address)
        try:
            conformance = parse_conformance(run.image, address, run.strings)
        except ParseError as exc:
            analysis.warn(f"the conformance descriptor at {address:#x} could not be read: {exc}")
            continue
        if conformance.error:
            analysis.warn(lambda: f"the conformance descriptor at {address:#x}: {conformance.error}")
        protocol_name, protocol_address = _protocol_target(run, conformance.protocol)
        type_name, type_address = _conforming_type(run, conformance)
        info = ConformanceInfo(conformance, type_name, protocol_name, type_address, protocol_address)
        analysis.conformances.append(info)
        owner = run.by_address.get(type_address) if type_address is not None else None
        if owner is not None:
            owner.conformances.append(info)


def _single_ref(name: MangledName) -> Optional[int]:
    """The descriptor a name that is nothing but one direct symbolic reference points at."""
    if len(name.refs) == 1 and name.refs[0].kind in (0x01, 0x02) and name.refs[0].size == len(name.raw):
        return name.refs[0].target.address
    return None


def _assoc(run: _Run) -> None:
    analysis = run.analysis
    by_name: Dict[str, SwiftType] = {}
    for item in analysis.types:
        by_name.setdefault(item.full_name, item)
    for start, end in analysis.ranges.get("assocty", []):
        found, warnings = walk_assocty(run.image, start, end, run.tick, run.names, run.strings)
        for text in warnings:
            analysis.warn(text)
        for index, descriptor in enumerate(found):
            run.check(index, f"Reading associated types ({index}/{len(found)})")
            for error in descriptor.errors:
                analysis.warn(lambda error=error, at=descriptor.address:
                              f"the associated type descriptor at {at:#x}: {error}")
            conforming = run.type_text(descriptor.conforming)
            info = AssocInfo(descriptor, conforming, run.type_text(descriptor.protocol),
                             tuple((name, run.type_text(mangled)) for name, mangled in descriptor.records))
            analysis.assoc_types.append(info)
            single = _single_ref(descriptor.conforming) if descriptor.conforming is not None else None
            owner = run.by_address.get(single or -1)
            if owner is None and conforming.text is not None:
                owner = by_name.get(conforming.text)
            if owner is not None:
                info.type_descriptor = owner.address
                owner.assoc.append(info)


def _layouts(run: _Run, options: RecoverOptions) -> None:
    eligible: List[ContextDescriptor] = []
    for item in run.analysis.types:
        descriptor = item.descriptor
        if descriptor.is_generic:
            item.layout = REASON_GENERIC
        elif descriptor.metadata_init == 2:
            item.layout = REASON_FOREIGN
        elif descriptor.metadata_init:
            item.layout = REASON_INIT
        elif descriptor.resilient_superclass:
            item.layout = REASON_RESILIENT
        elif not options.scan_metadata:
            item.layout = REASON_NO_SCAN
        else:
            eligible.append(descriptor)
    if not eligible:
        return
    run.check(0, f"Searching static metadata of {len(eligible)} types")
    counts = {item.address: len(item.field_descriptor.records) for item in run.analysis.types
              if item.field_descriptor is not None}
    layouts = find_layouts(run.image, eligible, run.analysis.objc_interop, run.tick, counts)
    for descriptor in eligible:
        run.by_address[descriptor.address].layout = layouts.get(descriptor.address,
                                                                "no static type metadata was searched")


# --------------------------------------------------------------------------- references and statistics


class _References:
    """The ``(source, target)`` pairs of one analysis, each once.

    The references a mangled name holds depend only on its address, so they
    are collected the first time the name is seen, however many records
    share it.
    """

    def __init__(self, image: MemoryImage) -> None:
        self.image = image
        self.pairs: List[Tuple[int, int]] = []
        self.seen: Set[Tuple[int, int]] = set()
        self.named: Set[int] = set()

    @property
    def full(self) -> bool:
        return len(self.pairs) >= MAX_REFERENCES

    def add(self, source: int, target: Optional[int]) -> None:
        if target is None or self.full or not self.image.mapped(target):
            return
        self._pair(source, target)

    def add_code(self, source: int, target: Optional[int]) -> None:
        """A reference to code (a metadata accessor): kept although the image leaves the code sections out (the
        adapter checks that the view has the address)."""
        if target is None or self.full:
            return
        self._pair(source, target)

    def _pair(self, source: int, target: int) -> None:
        pair = (source, target)
        if pair not in self.seen:
            self.seen.add(pair)
            self.pairs.append(pair)

    def relative(self, field_addr: int, mask: int = 0) -> None:
        try:
            offset = self.image.i32(field_addr)
        except ParseError:
            return
        if offset:
            self.add(field_addr, field_addr + (offset & ~mask))

    def target(self, source: int, target: Optional[Target]) -> None:
        if target is not None:
            self.add(source, target.slot if target.slot is not None else target.address)

    def name(self, name: Optional[MangledName]) -> None:
        if name is None or name.address in self.named:
            return
        self.named.add(name.address)
        for ref in name.refs:
            if ref.kind <= 0x17 and ref.at:
                self.target(ref.at, ref.target)


def _references(run: _Run) -> List[Tuple[int, int]]:
    """The relative pointers that were followed, as ``(source, target)`` (at most :data:`MAX_REFERENCES`; reaching
    the cap is warned about, with the count as "at least")."""
    refs = _References(run.image)
    pairs = _collect_references(run, refs)
    if refs.full:
        run.analysis.warn(f"at least {MAX_REFERENCES} data references were found; only the first {MAX_REFERENCES} "
                          "are added")
    return pairs


def _collect_references(run: _Run, refs: _References) -> List[Tuple[int, int]]:
    lists = [(key, span) for key in ("types", "types2", "protos", "proto") for span in run.analysis.ranges.get(key, [])]
    for key, (start, end) in lists:
        mask = 0 if key == "proto" else 3
        for index in range(min((end - start) // 4, MAX_LIST_ENTRIES)):
            if refs.full:
                return refs.pairs
            run.check(index)
            refs.relative(start + 4 * index, mask)
    for index, descriptor in enumerate(run.table.descriptors()):
        if refs.full:
            return refs.pairs
        run.check(index)
        refs.target(descriptor.address + 4, descriptor.parent)
        if descriptor.size >= 12:
            refs.relative(descriptor.address + 8)
        if descriptor.kind == PROTOCOL:
            refs.relative(descriptor.address + 20)
        if descriptor.is_type:
            refs.add_code(descriptor.address + 12, descriptor.access_function)
            refs.add(descriptor.address + 16, descriptor.fields)
            if descriptor.kind == CLASS:
                refs.relative(descriptor.address + 20)
                refs.name(descriptor.superclass)
        refs.name(descriptor.extended)
    for index, descriptor in enumerate(run.analysis.field_descriptors):
        if refs.full:
            return refs.pairs
        run.check(index)
        refs.relative(descriptor.address)
        refs.relative(descriptor.address + 4)
        refs.name(descriptor.type_name)
        refs.name(descriptor.superclass)
        for position, record in enumerate(descriptor.records):
            if not position & 255:
                if refs.full:
                    return refs.pairs
                run.check(0)
            refs.relative(record.address + 4)
            refs.relative(record.address + 8)
            refs.name(record.type)
    for index, info in enumerate(run.analysis.conformances):
        if refs.full:
            return refs.pairs
        run.check(index)
        conformance = info.conformance
        refs.target(conformance.address, conformance.protocol)
        refs.relative(conformance.address + 4)
        refs.add(conformance.address + 8, conformance.witness_table)
    for position, info in enumerate(run.analysis.assoc_types):
        if refs.full:
            return refs.pairs
        run.check(position)
        descriptor = info.descriptor
        refs.relative(descriptor.address)
        refs.relative(descriptor.address + 4)
        refs.name(descriptor.conforming)
        refs.name(descriptor.protocol)
        for index in range(len(descriptor.records)):
            if not index & 255:
                if refs.full:
                    return refs.pairs
                run.check(0)
            at = descriptor.address + 16 + index * descriptor.record_size
            refs.relative(at)
            refs.relative(at + 4)
            refs.name(descriptor.records[index][1])
    return refs.pairs


def _stats(run: _Run) -> Dict[str, int]:
    analysis = run.analysis
    kinds = [t.descriptor.kind for t in analysis.types]
    return {
        "types": len(analysis.types),
        "structs": kinds.count(STRUCT),
        "classes": kinds.count(CLASS),
        "enums": kinds.count(ENUM),
        "external_type_records": sum(1 for r in run.records if r.target.address is None),
        "protocols": len(analysis.protocols),
        "conformances": len(analysis.conformances),
        "associated_type_descriptors": len(analysis.assoc_types),
        "field_descriptors": len(analysis.field_descriptors),
        "other_field_descriptors": len(analysis.orphan_field_descriptors),
        "fields": sum(len(t.fields) for t in analysis.types),
        "static_layouts": sum(1 for t in analysis.types if isinstance(t.layout, Layout)),
        "modules": len(analysis.modules),
        "extensions": len(analysis.extensions),
        "references": len(analysis.references),
        "references_capped": int(len(analysis.references) >= MAX_REFERENCES),
        "warnings": analysis.warning_count,
    }


def pure_names(analysis: SwiftAnalysis, limit: int = MAX_PURE_NAMES,
               tick: Optional[Callable[[], None]] = None,
               warn: Optional[Callable[[str], None]] = None) -> List[str]:
    """The distinct pure-text names this renderer could not render (for Binary Ninja's demangler).

    Types that point at one field descriptor share its records, and the
    records each list holds are looked at once, so the work follows the
    records of the image, not types times records.  ``tick`` (a
    cancellation poll that may raise) is called for every type and every
    256 records.  At most ``limit`` names are returned; when there are
    more, ``warn`` is told so.
    """
    found: Dict[str, None] = {}
    visited: Set[int] = set()
    more = False

    def add(text: TypeText) -> bool:
        nonlocal more
        if text.text is None and text.pure is not None and text.pure not in found:
            if len(found) >= limit:
                more = True
                return False
            found[text.pure] = None
        return True

    def add_all(key: int, texts: Iterable[TypeText]) -> bool:
        if key in visited:
            return True
        visited.add(key)
        for index, text in enumerate(texts):
            if tick is not None and not index & 255:
                tick()
            if not add(text):
                return False
        return True

    for item in analysis.types:
        if tick is not None:
            tick()
        if not add(item.superclass):
            break
        if not add_all(id(item.fields), (info.type for info in item.fields)):
            break
    for other in analysis.orphan_field_descriptors:
        if not (add(other.name) and add_all(id(other.fields), (info.type for info in other.fields))):
            break
    for info in analysis.assoc_types:
        if tick is not None:
            tick()
        if not (add(info.conforming) and add(info.protocol) and
                add_all(id(info.records), (text for _name, text in info.records))):
            break
    if more and warn is not None:
        warn(f"more than {limit} type names need the demangler; only the first {limit} are demangled, the rest are "
             "shown in their escaped mangled form")
    return list(found)
