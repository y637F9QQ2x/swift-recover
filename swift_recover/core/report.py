"""Reports (Markdown and plain text), the type dump, symbol names, comments and the stored summary."""

from __future__ import annotations

import json
import re
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from .conformances import TYPE_REFERENCE_KINDS
from .context import CLASS, ENUM, STRUCT
from .metadata import Layout
from .recover import AssocInfo, ConformanceInfo, OtherFields, SwiftAnalysis, SwiftProtocol, SwiftType
from .structs import TypePlan, plan_types

__all__ = [
    "COMMENT_PREFIX", "MAX_ASSOCIATED_LINES", "MAX_COMMENT_LINES", "MAX_REPORT_CHARS", "MAX_REPORT_ENTRIES",
    "MAX_REPORT_FIELDS", "MAX_REPORT_LINES", "MAX_REPORT_TYPES", "MAX_STATE_NAME", "METADATA_FORMAT",
    "METADATA_VERSION", "TYPE_DUMP_FORMAT", "TYPE_DUMP_VERSION", "declaration_lines", "descriptor_comment",
    "markdown_report", "md_escape", "metadata_summary", "plain", "plaintext_report", "protocol_lines", "read_state",
    "strip_comment", "symbol_name", "type_dump", "type_dump_data", "type_dump_json",
]

COMMENT_PREFIX = "[swift-recover]"
MAX_COMMENT_LINES = 32
MAX_REPORT_TYPES = 2000
#: Most lines and characters the declarations and other sections of one report hold together (Save Type Dump...
#: writes everything to its file).
MAX_REPORT_LINES = 200_000
MAX_REPORT_CHARS = 32 << 20
#: Most entries a report lists in each other section (protocols, conformances of other types, associated types of
#: other types, other field descriptors).
MAX_REPORT_ENTRIES = 2000
#: Most field, case and typealias lines a report lists for one type, and records for one entry of another section.
MAX_REPORT_FIELDS = 256
#: Most ``associatedtype`` lines listed for one protocol.
MAX_ASSOCIATED_LINES = 64
#: Longest declaration header (``struct main.Point : Swift.Equatable {``).
MAX_HEADER = 2048
MAX_SHOWN = 256
#: Most created type names the stored summary keeps: at least the types one analysis reads and plans
#: (``RecoverOptions.max_types``); any past it are counted in ``types_created_truncated``.
MAX_STATE_NAMES = 1 << 20
#: Longest type name the stored summary keeps (longer names are left out, never cut).
MAX_STATE_NAME = 4096
#: Longest fingerprint the stored summary keeps.
MAX_FINGERPRINT = 128
METADATA_FORMAT = "swift-recover"
METADATA_VERSION = 1
#: ``format`` and ``version`` of the JSON type dump (Save Type Dump (JSON)...).
TYPE_DUMP_FORMAT = "swift-recover-types"
TYPE_DUMP_VERSION = 1
_MD_SPECIAL = "\\`*_[]<>|#"
_ALL = "Save Type Dump... writes all of them"
_BACKTICKS = re.compile("`+")
#: Control characters and their escaped form (``str.translate`` does the work in C).
_CONTROLS: Mapping[int, str] = MappingProxyType({code: f"\\x{code:02x}" for code in (*range(0x20), 0x7F)})

Tick = Optional[Callable[[], None]]
_ROLES: Mapping[str, str] = MappingProxyType({
    "descriptor": "nominal type descriptor for {type}",
    "accessor": "type metadata accessor for {type}",
    "metadata": "type metadata for {type}",
    "vwt": "value witness table for {type}",
    "module": "module descriptor {type}",
    "protocol": "protocol descriptor for {type}",
    "fields": "reflection metadata field descriptor {type}",
    "conformance": "protocol conformance descriptor for {type} : {protocol}",
    "witness_table": "protocol witness table for {type} : {protocol}",
    "witness_table_pattern": "protocol witness table pattern for {type} : {protocol}",
    "assoc": "reflection metadata associated type descriptor {type} : {protocol}",
})


def md_escape(text: object) -> str:
    """``text`` (from the binary) as inert Markdown on one line."""
    out = []
    for char in str(text):
        if char in _MD_SPECIAL:
            out.append("\\" + char)
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            out.append(f"\\x{ord(char):02x}")
        else:
            out.append(char)
    return "".join(out)


def _escape_controls(text: str) -> str:
    return text.translate(_CONTROLS)


def _cut(text: object, limit: int = MAX_SHOWN) -> str:
    text = str(text)
    return text if len(text) <= limit else text[:limit] + "..."


def plain(text: object, limit: int = 1024) -> str:
    """``text`` from the binary on one line (control characters escaped), cut to ``limit`` characters."""
    return _cut(_escape_controls(str(text)[:limit + 1]), limit)


def strip_comment(text: Optional[str]) -> str:
    """``text`` without its ``[swift-recover]`` lines."""
    if not text:
        return ""
    return "\n".join(line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX))


def symbol_name(role: str, type_name: str, protocol: str = "") -> str:
    """The symbol name of a record, phrased as swift-demangle phrases the symbol of that record."""
    template = _ROLES.get(role)
    if template is None:
        raise ValueError(f"unknown symbol role {role!r}")
    return plain(template.format(type=type_name, protocol=protocol))


# --------------------------------------------------------------------------- declarations


def _storage(text: str) -> Tuple[str, str]:
    for storage in ("unowned(unsafe) ", "unowned ", "weak "):
        if text.startswith(storage):
            return storage, text[len(storage):]
    return "", text


def _keyword(item: SwiftType) -> str:
    return {CLASS: "class", STRUCT: "struct", ENUM: "enum"}.get(item.descriptor.kind, item.kind)


def _inherits(item: SwiftType, display: Optional[Mapping[str, str]]) -> Iterator[str]:
    """The superclass and the protocols of ``item``, each protocol once."""
    if item.superclass.name is not None:
        yield item.superclass.show(display)
    seen: Set[str] = set()
    for info in item.conformances:
        if info.protocol_name not in seen:
            seen.add(info.protocol_name)
            yield info.protocol_name


def _header(item: SwiftType, display: Optional[Mapping[str, str]]) -> str:
    """``struct main.Point : Swift.Equatable {``, built only as far as :data:`MAX_HEADER` characters keep it (the
    work follows the text shown, not the number of conformances)."""
    text = f"{_keyword(item)} {item.full_name}"
    if item.descriptor.is_generic:
        text += "<...>"
    pieces = [text]
    length = len(text)
    separator = " : "
    for name in _inherits(item, display):
        if length > MAX_HEADER:
            break
        piece = name[:MAX_HEADER + 1]
        pieces += [separator, piece]
        length += len(separator) + len(piece)
        separator = ", "
    return plain("".join(pieces) + " {", MAX_HEADER)


def _facts(item: SwiftType) -> str:
    parts = [f"{item.kind}", f"descriptor {item.address:#x}"]
    layout = item.layout
    if isinstance(layout, Layout):
        parts.append(f"metadata {layout.metadata:#x}")
        parts.append(f"{'instance ' if layout.kind == 'class' else ''}size {layout.size}")
    return ", ".join(parts)


def declaration_lines(item: SwiftType, display: Optional[Mapping[str, str]] = None,
                      reason: Optional[str] = None, shown: Optional[Dict[int, Tuple[int, str]]] = None,
                      limit: Optional[int] = None, fields: Optional[int] = None) -> List[str]:
    """Swift-like declaration of ``item``: fields with types and offsets, cases, associated types.

    ``shown`` (field descriptor address -> the address and name of the type
    it was listed for) collects the field descriptors already listed: a type
    that points at one of them says so in one line instead of listing its
    records again (every type of a compiled program has its own).  With
    ``limit``, at most that many lines are made (:func:`_declaration_size`
    says how many there are in all).  With ``fields`` (a report), at most
    that many field or case lines and typealias lines are listed, each list
    followed by a line that counts the rest.
    """
    lines = [plain(f"// {item.full_name}: {_facts(item)}", 2048)]
    if reason:
        lines.append(plain(f"// no Binary Ninja type: {reason}", 2048))
    lines.append(_header(item, display))
    layout = item.layout
    offsets = layout.offsets if isinstance(layout, Layout) else ()
    descriptor = item.field_descriptor
    if shown is not None and descriptor is not None and descriptor.records:
        owner, owner_name = shown.setdefault(descriptor.address, (item.address, item.full_name))
        if owner != item.address:
            lines.append(plain(f"    // {len(item.fields)} fields or cases: the field descriptor of {owner_name}",
                               2048))
            lines += _assoc_member_lines(item, display, None, fields) + ["}"]
            return lines
    listed = item.fields if fields is None else item.fields[:fields]
    room = len(listed) if limit is None else max(0, limit - len(lines))
    if item.descriptor.kind == ENUM:
        for info in listed[:room]:
            case = "indirect case" if info.record.indirect else "case"
            payload = f"({info.type.show(display)})" if info.type.name is not None else ""
            lines.append(plain(f"    {case} {info.name or '_'}{payload}", 2048))
    else:
        for index, info in enumerate(listed[:room]):
            storage, text = _storage(info.type.show(display) or "?")
            binding = "var" if info.record.var else "let"
            line = f"    {storage}{binding} {info.name or '_'}: {text}"
            if index < len(offsets):
                line += f"  // offset {offsets[index]}"
            lines.append(plain(line, 2048))
    if len(listed) < len(item.fields):
        lines.append(f"    // ... {len(item.fields) - len(listed)} more fields or cases ({_ALL})")
    lines += _assoc_member_lines(item, display, None if limit is None else max(0, limit - len(lines)), fields)
    lines.append("}")
    return lines if limit is None else lines[:limit]


def _declaration_size(item: SwiftType, reason: Optional[str]) -> int:
    """How many lines :func:`declaration_lines` makes for ``item`` without ``shown`` or ``limit``."""
    return 3 + (1 if reason else 0) + len(item.fields) + sum(len(assoc.records) for assoc in item.assoc)


def _assoc_member_lines(item: SwiftType, display: Optional[Mapping[str, str]], room: Optional[int] = None,
                        cap: Optional[int] = None) -> List[str]:
    """The typealias lines of ``item``: at most ``room`` (a comment) or ``cap`` and a line that counts the rest (a
    report); only the lines kept are made."""
    most = cap if room is None else (room if cap is None else min(room, cap))
    lines: List[str] = []
    for assoc in item.assoc:
        for name, text in assoc.records:
            if most is not None and len(lines) >= most:
                break
            lines.append(plain(f"    typealias {name} = {text.show(display)}  // {assoc.protocol.show(display)}",
                               2048))
        if most is not None and len(lines) >= most:
            break
    if cap is not None:
        total = sum(len(assoc.records) for assoc in item.assoc)
        if total > cap:
            lines.append(f"    // ... {total - cap} more typealiases ({_ALL})")
    return lines


def protocol_lines(protocol: SwiftProtocol) -> List[str]:
    """The declaration of a protocol, with at most :data:`MAX_ASSOCIATED_LINES` associated types (and a line that
    counts the rest, those the analysis did not keep included)."""
    descriptor = protocol.descriptor
    lines = [plain(f"// {protocol.full_name}: protocol, descriptor {protocol.address:#x}, "
                   f"{descriptor.num_requirements} requirements", 2048),
             plain(f"protocol {protocol.full_name} {{", 2048)]
    names = descriptor.associated_type_names
    lines += [plain(f"    associatedtype {name}", 2048) for name in names[:MAX_ASSOCIATED_LINES]]
    more = max(0, len(names) - MAX_ASSOCIATED_LINES) + descriptor.more_associated_types
    if more:
        lines.append(f"    // ... {more} more associated types")
    lines.append("}")
    return lines


def _conformance_line(info: ConformanceInfo) -> str:
    conformance = info.conformance
    notes = [TYPE_REFERENCE_KINDS[conformance.type_kind]]
    if conformance.retroactive:
        notes.append("retroactive")
    if conformance.conditional:
        notes.append(f"{conformance.conditional} conditional requirements")
    if conformance.generic_witness_table:
        notes.append("generic witness table")
    return plain(f"extension {info.type_name} : {info.protocol_name} {{}}  // {', '.join(notes)}, descriptor "
                 f"{conformance.address:#x}", 2048)


def _assoc_lines(info: AssocInfo, display: Optional[Mapping[str, str]], cap: Optional[int] = None) -> List[str]:
    lines = [plain(f"extension {info.conforming.show(display)} : {info.protocol.show(display)} {{", 2048)]
    records = info.records if cap is None else info.records[:cap]
    lines += [plain(f"    typealias {name} = {text.show(display)}", 2048) for name, text in records]
    if len(records) < len(info.records):
        lines.append(f"    // ... {len(info.records) - len(records)} more typealiases ({_ALL})")
    return lines + ["}"]


def _orphan_lines(other: OtherFields, display: Optional[Mapping[str, str]], cap: Optional[int] = None) -> List[str]:
    descriptor = other.descriptor
    name = other.name.show(display) or "<unnamed>"
    lines = [plain(f"// {descriptor.kind_name} {name}: field descriptor {descriptor.address:#x}, "
                   f"{len(descriptor.records)} records", 2048)]
    fields = other.fields if cap is None else other.fields[:cap]
    for info in fields:
        field_type = f": {info.type.show(display)}" if info.type.name is not None else ""
        lines.append(plain(f"//     {info.name or '_'}{field_type}", 2048))
    if len(fields) < len(other.fields):
        lines.append(f"//     ... {len(other.fields) - len(fields)} more records ({_ALL})")
    return lines


def descriptor_comment(item: SwiftType, display: Optional[Mapping[str, str]] = None,
                       reason: Optional[str] = None) -> str:
    """The ``[swift-recover]`` comment on a type descriptor: its declaration, at most 32 lines.

    Only the lines that are shown are made, however many fields the type has.
    """
    lines = declaration_lines(item, display, reason, limit=MAX_COMMENT_LINES + 1)[1:]
    total = _declaration_size(item, reason) - 1
    if total > MAX_COMMENT_LINES:
        more = total - MAX_COMMENT_LINES + 1
        lines = lines[:MAX_COMMENT_LINES - 1] + [f"... {more} more lines (see the report)"]
    return "\n".join(f"{COMMENT_PREFIX} {line}" for line in lines)


# --------------------------------------------------------------------------- reports


def _counts(analysis: SwiftAnalysis) -> List[Tuple[str, int]]:
    stats = analysis.stats
    return [
        ("Types", stats.get("types", len(analysis.types))),
        ("Structs", stats.get("structs", 0)),
        ("Classes", stats.get("classes", 0)),
        ("Enums", stats.get("enums", 0)),
        ("Fields and cases", stats.get("fields", 0)),
        ("Static layouts found", stats.get("static_layouts", 0)),
        ("Protocols", stats.get("protocols", len(analysis.protocols))),
        ("Conformances", stats.get("conformances", len(analysis.conformances))),
        ("Associated type descriptors", stats.get("associated_type_descriptors", len(analysis.assoc_types))),
        ("Other field descriptors", stats.get("other_field_descriptors", len(analysis.orphan_field_descriptors))),
        ("Modules", stats.get("modules", len(analysis.modules))),
        ("Type records of other images", stats.get("external_type_records", 0)),
    ]


def _capped_counts(analysis: SwiftAnalysis) -> List[Tuple[str, Any]]:
    """Counts that reached a cap, as "at least N" (kept out of :func:`_counts`, whose values are exact)."""
    stats = analysis.stats
    if stats.get("references_capped"):
        return [("Data references found", f"at least {stats.get('references', len(analysis.references))}")]
    return []


def _summary(analysis: SwiftAnalysis, name: str) -> str:
    if analysis.empty:
        if analysis.legacy:
            return (f"{name} has Swift reflection metadata of a Swift version before 5 "
                    f"({', '.join(analysis.legacy[:4])}); that format is not supported.")
        if analysis.coff and analysis.sections.empty:
            return (f"{name} has Swift metadata in PE/COFF sections ({', '.join(analysis.coff[:4])}); that format "
                    "is not supported.")
        return f"No Swift 5 reflection metadata found in {name}."
    stats = analysis.stats
    fmt = {"mach-o": "Mach-O", "elf": "ELF"}.get(analysis.fmt or "", "unknown format")
    return (f"{stats.get('types', 0)} Swift types, {stats.get('protocols', 0)} protocols and "
            f"{stats.get('conformances', 0)} conformances found in {name} ({fmt}, {analysis.ptrsize * 8}-bit).")


def _fence(lines: Sequence[str], tick: Tick = None) -> str:
    longest = 0
    for index, line in enumerate(lines):
        if tick is not None and not index & 1023:
            tick()
        if "`" in line:  # lines are capped, so one search per line stays short
            longest = max(longest, max(len(run) for run in _BACKTICKS.findall(line)))
    return "`" * max(3, longest + 1)


class _Budget:
    """The lines and characters one report may still hold (:data:`MAX_REPORT_LINES`, :data:`MAX_REPORT_CHARS`),
    shared by its declarations and its other sections."""

    __slots__ = ("lines", "chars")

    def __init__(self) -> None:
        self.lines = MAX_REPORT_LINES
        self.chars = MAX_REPORT_CHARS

    def take(self, block: Sequence[str]) -> bool:
        """Count ``block`` against the budget; ``False`` (nothing counted) when it does not fit."""
        size = sum(len(line) + 1 for line in block)
        if len(block) > self.lines or size > self.chars:
            self.lines = 0
            return False
        self.lines -= len(block)
        self.chars -= size
        return True


def _type_section(analysis: SwiftAnalysis, plan: TypePlan, display: Optional[Mapping[str, str]],
                  limit: Optional[int], tick: Tick = None, budget: Optional[_Budget] = None) -> Tuple[List[str], int]:
    """The declarations of the first ``limit`` types (all without one) and how many are left out.

    With a ``budget`` (a report), each type lists at most
    :data:`MAX_REPORT_FIELDS` fields and typealiases, and the section stops
    at the first type that does not fit.
    """
    lines: List[str] = []
    listed: Dict[int, Tuple[int, str]] = {}
    shown = analysis.types if limit is None else analysis.types[:limit]
    count = 0
    for item in shown:
        if tick is not None:
            tick()
        block = declaration_lines(item, display, plan.reason(item.address), listed,
                                  fields=None if budget is None else MAX_REPORT_FIELDS)
        block.append("")
        if budget is not None and not budget.take(block):
            break
        lines += block
        count += 1
    return lines, len(analysis.types) - count


def _entries(items: Sequence[Any], make: Callable[[Any], List[str]], what: str, tick: Tick,
             budget: Optional[_Budget]) -> List[str]:
    """The lines of ``items``; with a ``budget`` (a report) at most :data:`MAX_REPORT_ENTRIES` of them, as many as
    fit, and a line that counts the rest."""
    lines: List[str] = []
    listed = 0
    for index, entry in enumerate(items):
        if tick is not None and not index & 255:
            tick()
        if budget is not None and index >= MAX_REPORT_ENTRIES:
            break
        block = make(entry)
        if budget is not None and not budget.take(block):
            break
        lines += block
        listed += 1
    if listed < len(items):
        lines.append(f"// ... {len(items) - listed} more {what} ({_ALL})")
    return lines


def _other_sections(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]],
                    tick: Tick = None, budget: Optional[_Budget] = None) -> List[Tuple[str, List[str]]]:
    """Protocols, conformances and associated types of other types, and other field descriptors.

    With a ``budget`` (a report) each section lists at most
    :data:`MAX_REPORT_ENTRIES` entries and each entry at most
    :data:`MAX_REPORT_FIELDS` records, within the budget; without one
    (the type dump) everything is listed.
    """
    cap = None if budget is None else MAX_REPORT_FIELDS
    sections: List[Tuple[str, List[str]]] = []
    if analysis.protocols:
        sections.append(("Protocols", _entries(analysis.protocols, lambda protocol: protocol_lines(protocol) + [""],
                                               "protocols", tick, budget)))
    others = [info for info in analysis.conformances if info.type_descriptor is None]
    if others:
        sections.append(("Conformances of other types", _entries(others, lambda info: [_conformance_line(info)],
                                                                 "conformances", tick, budget)))
    loose = [info for info in analysis.assoc_types if info.type_descriptor is None]
    if loose:
        sections.append(("Associated types of other types",
                         _entries(loose, lambda info: _assoc_lines(info, display, cap),
                                  "associated type descriptors", tick, budget)))
    if analysis.orphan_field_descriptors:
        sections.append(("Other field descriptors",
                         _entries(analysis.orphan_field_descriptors, lambda other: _orphan_lines(other, display, cap),
                                  "field descriptors", tick, budget)))
    return sections


def _plan(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]], plan: Optional[TypePlan],
          tick: Tick = None) -> TypePlan:
    return plan if plan is not None else plan_types(analysis, display, tick=tick)


def type_dump(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]] = None,
              plan: Optional[TypePlan] = None, tick: Tick = None) -> str:
    """Every recovered declaration as plain text (what Save Type Dump... writes).

    ``tick`` (a cancellation poll) is called for every type.
    """
    plan = _plan(analysis, display, plan, tick)
    lines = [f"// Swift types recovered by swift-recover ({len(analysis.types)} types)", ""]
    body, _more = _type_section(analysis, plan, display, None, tick)
    lines += body
    for title, section in _other_sections(analysis, display, tick):
        lines += [f"// {title}", ""] + section + [""]
    return "\n".join(lines).rstrip("\n") + "\n"


def _hex(address: Optional[int]) -> Optional[str]:
    return None if address is None else f"{address:#x}"


def _text(value: TypeText, display: Optional[Mapping[str, str]]) -> Optional[str]:
    return value.show(display) if value.name is not None else None


def _json_type(item: SwiftType, display: Optional[Mapping[str, str]], reason: Optional[str],
               listed: Dict[int, Tuple[int, str]]) -> Dict[str, Any]:
    layout = item.layout
    offsets = layout.offsets if isinstance(layout, Layout) else ()
    entry: Dict[str, Any] = {
        "name": item.full_name,
        "kind": item.kind,
        "descriptor": _hex(item.address),
        "generic": bool(item.descriptor.is_generic),
        "superclass": _text(item.superclass, display),
        "conformances": list(dict.fromkeys(info.protocol_name for info in item.conformances)),
        "layout": None,
        "binary_ninja_type": reason is None,
        "reason": reason,
        "field_descriptor": None,
        "fields_listed_with": None,
        "fields": [],
        "cases": [],
        "typealiases": [{"protocol": assoc.protocol.show(display), "name": name, "type": text.show(display)}
                        for assoc in item.assoc for name, text in assoc.records],
    }
    if isinstance(layout, Layout):
        entry["layout"] = {"metadata": _hex(layout.metadata), "size": layout.size, "align": layout.align,
                           "layout": layout.layout, "offsets": list(layout.offsets)}
    descriptor = item.field_descriptor
    if descriptor is not None:
        entry["field_descriptor"] = _hex(descriptor.address)
        if descriptor.records:
            owner, owner_name = listed.setdefault(descriptor.address, (item.address, item.full_name))
            if owner != item.address:
                entry["fields_listed_with"] = owner_name
                return entry
    if item.descriptor.kind == ENUM:
        entry["cases"] = [{"name": info.name, "payload": _text(info.type, display),
                           "indirect": bool(info.record.indirect)} for info in item.fields]
    else:
        fields = []
        for index, info in enumerate(item.fields):
            text = info.type.show(display) if info.type.name is not None else None
            storage = ""
            if text is not None:
                storage, text = _storage(text)
            fields.append({"name": info.name, "type": text, "storage": storage.strip() or None,
                           "var": bool(info.record.var), "offset": offsets[index] if index < len(offsets) else None})
        entry["fields"] = fields
    return entry


def _json_conformance(info: ConformanceInfo) -> Dict[str, Any]:
    conformance = info.conformance
    return {"type": info.type_name, "protocol": info.protocol_name, "descriptor": _hex(conformance.address),
            "type_reference_kind": TYPE_REFERENCE_KINDS[conformance.type_kind],
            "retroactive": bool(conformance.retroactive), "conditional_requirements": conformance.conditional,
            "generic_witness_table": bool(conformance.generic_witness_table),
            "witness_table": _hex(conformance.witness_table), "type_descriptor": _hex(info.type_descriptor),
            "protocol_descriptor": _hex(info.protocol_descriptor)}


def _json_assoc(info: AssocInfo, display: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    return {"conforming": info.conforming.show(display), "protocol": info.protocol.show(display),
            "descriptor": _hex(info.descriptor.address), "type_descriptor": _hex(info.type_descriptor),
            "records": [{"name": name, "type": text.show(display)} for name, text in info.records]}


def _json_other(other: OtherFields, display: Optional[Mapping[str, str]]) -> Dict[str, Any]:
    descriptor = other.descriptor
    return {"name": _text(other.name, display), "kind": descriptor.kind_name, "descriptor": _hex(descriptor.address),
            "fields": [{"name": info.name, "type": _text(info.type, display)} for info in other.fields]}


def _json_list(items: Sequence[Any], make: Callable[[Any], Dict[str, Any]], tick: Tick) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for index, entry in enumerate(items):
        if tick is not None and not index & 255:
            tick()
        out.append(make(entry))
    return out


def type_dump_data(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]] = None,
                   plan: Optional[TypePlan] = None, tick: Tick = None) -> Dict[str, Any]:
    """Everything the type dump lists, as JSON-ready data (what Save Type Dump (JSON)... writes).

    Uncapped like :func:`type_dump`: every type, protocol, conformance,
    associated type descriptor and other field descriptor.  Addresses are
    hex strings.  A field descriptor that several types point at lists its
    records once; the other types name that type in ``fields_listed_with``.
    The warnings are the first :data:`~.recover.MAX_WARNINGS` kept;
    ``warning_count`` counts all of them.  ``tick`` (a cancellation poll)
    is called for every type.
    """
    plan = _plan(analysis, display, plan, tick)
    listed: Dict[int, Tuple[int, str]] = {}
    types = []
    for item in analysis.types:
        if tick is not None:
            tick()
        types.append(_json_type(item, display, plan.reason(item.address), listed))
    return {
        "format": TYPE_DUMP_FORMAT,
        "version": TYPE_DUMP_VERSION,
        "object_format": analysis.fmt,
        "pointer_size": analysis.ptrsize,
        "counts": {label.lower().replace(" ", "_"): int(value) for label, value in _counts(analysis)},
        "types": types,
        "protocols": _json_list(analysis.protocols, lambda protocol: {
            "name": protocol.full_name, "descriptor": _hex(protocol.address),
            "requirements": protocol.descriptor.num_requirements,
            "associated_types": list(protocol.descriptor.associated_type_names),
            "more_associated_types": protocol.descriptor.more_associated_types}, tick),
        "conformances": _json_list(analysis.conformances, _json_conformance, tick),
        "associated_types": _json_list(analysis.assoc_types, lambda info: _json_assoc(info, display), tick),
        "other_field_descriptors": _json_list(analysis.orphan_field_descriptors,
                                              lambda other: _json_other(other, display), tick),
        "warnings": list(analysis.warnings),
        "warning_count": analysis.warning_count,
    }


def type_dump_json(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]] = None,
                   plan: Optional[TypePlan] = None, tick: Tick = None) -> str:
    """:func:`type_dump_data` as JSON text (ASCII only, indented, one trailing newline)."""
    return json.dumps(type_dump_data(analysis, display, plan, tick), indent=2, ensure_ascii=True) + "\n"


def markdown_report(analysis: SwiftAnalysis, title: str, name: str, applied: Sequence[Tuple[str, str]] = (),
                    display: Optional[Mapping[str, str]] = None, plan: Optional[TypePlan] = None,
                    tick: Tick = None) -> str:
    """The report: summary counts, changes to the view, the first types' declarations and the rest.

    The declarations and the other sections share one budget of
    :data:`MAX_REPORT_LINES` lines and :data:`MAX_REPORT_CHARS` characters,
    and are capped per type and per section (Save Type Dump... writes
    everything).  ``tick`` (a cancellation poll) is called for every type.
    """
    lines = [f"# {md_escape(title)}", "", md_escape(_summary(analysis, name)), ""]
    if analysis.empty:
        return "\n".join(lines + _warnings_md(analysis))
    plan = _plan(analysis, display, plan, tick)
    lines += ["| Count | Value |", "|---|---|"]
    lines += [f"| {md_escape(label)} | {value} |" for label, value in _counts(analysis)]
    lines += [f"| {label} | {value} |" for label, value in _capped_counts(analysis)]
    lines += [f"| Binary Ninja types planned | {len(plan.structs) + len(plan.enums)} |", ""]
    if applied:
        lines += ["## Changes to the view", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {md_escape(label)} | {md_escape(value)} |" for label, value in applied]
        lines.append("")
    budget = _Budget()
    body, more = _type_section(analysis, plan, display, MAX_REPORT_TYPES, tick, budget)
    if body:
        fence = _fence(body, tick)
        lines += ["## Types", "", f"{fence}swift"] + body + [fence, ""]
    if more:
        lines += [f"{more} more types are not shown here; Save Type Dump... writes all of them.", ""]
    for section_title, section in _other_sections(analysis, display, tick, budget):
        fence = _fence(section, tick)
        lines += [f"## {section_title}", "", f"{fence}swift"] + section + [fence, ""]
    return "\n".join(lines + _warnings_md(analysis))


def _warnings_md(analysis: SwiftAnalysis) -> List[str]:
    if not analysis.warning_count:
        return []
    lines = ["## Warnings", ""] + [f"- {md_escape(_cut(text, 512))}" for text in analysis.warnings]
    hidden = analysis.warning_count - len(analysis.warnings)
    if hidden > 0:
        lines.append(f"- ... and {hidden} more")
    return lines + [""]


def plaintext_report(analysis: SwiftAnalysis, title: str, name: str, applied: Sequence[Tuple[str, str]] = (),
                     display: Optional[Mapping[str, str]] = None, plan: Optional[TypePlan] = None,
                     tick: Tick = None) -> str:
    """The report as plain text (for consoles without Markdown), capped as :func:`markdown_report` is."""
    lines = [plain(title), "", plain(_summary(analysis, name), 4096), ""]
    if not analysis.empty:
        plan = _plan(analysis, display, plan, tick)
        lines += [f"{label}: {value}" for label, value in _counts(analysis) + _capped_counts(analysis)] + [""]
        if applied:
            lines += ["Changes to the view:"] + [f"  {plain(label)}: {plain(value)}" for label, value in applied]
            lines.append("")
        budget = _Budget()
        body, more = _type_section(analysis, plan, display, MAX_REPORT_TYPES, tick, budget)
        lines += body
        if more:
            lines += [f"{more} more types are not shown here; Save Type Dump... writes all of them.", ""]
        for section_title, section in _other_sections(analysis, display, tick, budget):
            lines += [f"{section_title}:"] + section + [""]
    if analysis.warning_count:
        lines += ["Warnings:"] + [f"  {plain(text, 512)}" for text in analysis.warnings]
        hidden = analysis.warning_count - len(analysis.warnings)
        if hidden > 0:
            lines.append(f"  ... and {hidden} more")
    return "\n".join(lines).rstrip("\n") + "\n"


# --------------------------------------------------------------------------- stored summary


def metadata_summary(analysis: SwiftAnalysis, created: Iterable[str] = (),
                     fingerprints: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """The versioned summary stored in the view (``swift_recover.state``).

    ``types_created`` holds the names of the types this plugin created, as
    they were created (the planned names contain no control characters; any
    that do are escaped); a name longer than :data:`MAX_STATE_NAME` is left
    out, never cut, so a stored name always equals the type's name.
    ``type_fingerprints`` maps each of them to the fingerprint of the type as
    it was created, so a later run can tell whether the user changed it.
    Names past :data:`MAX_STATE_NAMES` are counted in
    ``types_created_truncated`` (present only when there are any).
    """
    every = list(created)
    names = [_escape_controls(name) for name in every[:MAX_STATE_NAMES]
             if isinstance(name, str) and len(name) <= MAX_STATE_NAME]
    summary: Dict[str, Any] = {"format": METADATA_FORMAT, "version": METADATA_VERSION}
    for label, value in _counts(analysis):
        summary[label.lower().replace(" ", "_")] = int(value)
    summary["types_created"] = names
    if len(every) > MAX_STATE_NAMES:
        summary["types_created_truncated"] = len(every) - MAX_STATE_NAMES
    prints = fingerprints or {}
    summary["type_fingerprints"] = {name: prints[name] for name in names
                                    if isinstance(prints.get(name), str) and len(prints[name]) <= MAX_FINGERPRINT}
    return summary


def read_state(value: Any) -> Optional[Dict[str, Any]]:
    """A stored summary this version can read, with ``types_created`` as a list of names; ``None`` otherwise.

    ``type_fingerprints`` is a ``name -> fingerprint`` mapping (empty when
    absent or unreadable; only names in ``types_created`` are kept).
    """
    if not isinstance(value, dict) or value.get("format") != METADATA_FORMAT:
        return None
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= METADATA_VERSION:
        return None
    created = value.get("types_created")
    if not isinstance(created, (list, tuple)):
        created = []
    names = [name for name in list(created)[:MAX_STATE_NAMES]
             if isinstance(name, str) and len(name) <= MAX_STATE_NAME]
    stored = value.get("type_fingerprints")
    prints: Dict[str, str] = {}
    if isinstance(stored, dict):
        wanted = set(names)
        for key, item in list(stored.items())[:MAX_STATE_NAMES]:
            if key in wanted and isinstance(item, str) and len(item) <= MAX_FINGERPRINT:
                prints[key] = item
    result = dict(value)
    result["types_created"] = names
    result["type_fingerprints"] = prints
    return result
