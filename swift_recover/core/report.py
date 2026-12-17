"""Reports (Markdown and plain text), the type dump, symbol names, comments and the stored summary."""

from __future__ import annotations

import re
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from .conformances import TYPE_REFERENCE_KINDS
from .context import CLASS, ENUM, STRUCT
from .metadata import Layout
from .recover import AssocInfo, ConformanceInfo, OtherFields, SwiftAnalysis, SwiftProtocol, SwiftType
from .structs import TypePlan, plan_types

__all__ = [
    "COMMENT_PREFIX", "MAX_COMMENT_LINES", "MAX_REPORT_TYPES", "MAX_STATE_NAME", "METADATA_FORMAT",
    "METADATA_VERSION", "declaration_lines", "descriptor_comment", "markdown_report", "md_escape",
    "metadata_summary", "plain", "plaintext_report", "protocol_lines", "read_state", "strip_comment", "symbol_name",
    "type_dump",
]

COMMENT_PREFIX = "[swift-recover]"
MAX_COMMENT_LINES = 32
MAX_REPORT_TYPES = 2000
MAX_SHOWN = 256
MAX_STATE_NAMES = 100_000
#: Longest type name the stored summary keeps (longer names are left out, never cut).
MAX_STATE_NAME = 4096
#: Longest fingerprint the stored summary keeps.
MAX_FINGERPRINT = 128
METADATA_FORMAT = "swift-recover"
METADATA_VERSION = 1
_MD_SPECIAL = "\\`*_[]<>|#"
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


def _header(item: SwiftType, display: Optional[Mapping[str, str]]) -> str:
    inherits: List[str] = []
    if item.superclass.name is not None:
        inherits.append(item.superclass.show(display))
    inherits += [info.protocol_name for info in item.conformances]
    text = f"{_keyword(item)} {item.full_name}"
    if item.descriptor.is_generic:
        text += "<...>"
    if inherits:
        text += " : " + ", ".join(inherits)
    return plain(text + " {", 2048)


def _facts(item: SwiftType) -> str:
    parts = [f"{item.kind}", f"descriptor {item.address:#x}"]
    layout = item.layout
    if isinstance(layout, Layout):
        parts.append(f"metadata {layout.metadata:#x}")
        parts.append(f"{'instance ' if layout.kind == 'class' else ''}size {layout.size}")
    return ", ".join(parts)


def declaration_lines(item: SwiftType, display: Optional[Mapping[str, str]] = None,
                      reason: Optional[str] = None, shown: Optional[Dict[int, Tuple[int, str]]] = None,
                      limit: Optional[int] = None) -> List[str]:
    """Swift-like declaration of ``item``: fields with types and offsets, cases, associated types.

    ``shown`` (field descriptor address -> the address and name of the type
    it was listed for) collects the field descriptors already listed: a type
    that points at one of them says so in one line instead of listing its
    records again (every type of a compiled program has its own).  With
    ``limit``, at most that many lines are made (:func:`_declaration_size`
    says how many there are in all).
    """
    lines = [plain(f"// {item.full_name}: {_facts(item)}", 2048)]
    if reason:
        lines.append(plain(f"// no Binary Ninja type: {reason}", 2048))
    lines.append(_header(item, display))
    layout = item.layout
    offsets = layout.offsets if isinstance(layout, Layout) else ()
    fields = item.field_descriptor
    if shown is not None and fields is not None and fields.records:
        owner, owner_name = shown.setdefault(fields.address, (item.address, item.full_name))
        if owner != item.address:
            lines.append(plain(f"    // {len(item.fields)} fields or cases: the field descriptor of {owner_name}",
                               2048))
            lines += _assoc_member_lines(item, display) + ["}"]
            return lines
    room = len(item.fields) if limit is None else max(0, limit - len(lines))
    if item.descriptor.kind == ENUM:
        for info in item.fields[:room]:
            case = "indirect case" if info.record.indirect else "case"
            payload = f"({info.type.show(display)})" if info.type.name is not None else ""
            lines.append(plain(f"    {case} {info.name or '_'}{payload}", 2048))
    else:
        for index, info in enumerate(item.fields[:room]):
            storage, text = _storage(info.type.show(display) or "?")
            binding = "var" if info.record.var else "let"
            line = f"    {storage}{binding} {info.name or '_'}: {text}"
            if index < len(offsets):
                line += f"  // offset {offsets[index]}"
            lines.append(plain(line, 2048))
    lines += _assoc_member_lines(item, display)
    lines.append("}")
    return lines if limit is None else lines[:limit]


def _declaration_size(item: SwiftType, reason: Optional[str]) -> int:
    """How many lines :func:`declaration_lines` makes for ``item`` without ``shown`` or ``limit``."""
    return 3 + (1 if reason else 0) + len(item.fields) + sum(len(assoc.records) for assoc in item.assoc)


def _assoc_member_lines(item: SwiftType, display: Optional[Mapping[str, str]]) -> List[str]:
    return [plain(f"    typealias {name} = {text.show(display)}  // {assoc.protocol.show(display)}", 2048)
            for assoc in item.assoc for name, text in assoc.records]


def protocol_lines(protocol: SwiftProtocol) -> List[str]:
    descriptor = protocol.descriptor
    lines = [plain(f"// {protocol.full_name}: protocol, descriptor {protocol.address:#x}, "
                   f"{descriptor.num_requirements} requirements", 2048),
             plain(f"protocol {protocol.full_name} {{", 2048)]
    lines += [plain(f"    associatedtype {name}", 2048) for name in descriptor.associated_type_names]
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


def _assoc_lines(info: AssocInfo, display: Optional[Mapping[str, str]]) -> List[str]:
    lines = [plain(f"extension {info.conforming.show(display)} : {info.protocol.show(display)} {{", 2048)]
    lines += [plain(f"    typealias {name} = {text.show(display)}", 2048) for name, text in info.records]
    return lines + ["}"]


def _orphan_lines(other: OtherFields, display: Optional[Mapping[str, str]]) -> List[str]:
    descriptor = other.descriptor
    name = other.name.show(display) or "<unnamed>"
    lines = [plain(f"// {descriptor.kind_name} {name}: field descriptor {descriptor.address:#x}, "
                   f"{len(descriptor.records)} records", 2048)]
    for info in other.fields:
        field_type = f": {info.type.show(display)}" if info.type.name is not None else ""
        lines.append(plain(f"//     {info.name or '_'}{field_type}", 2048))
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


def _summary(analysis: SwiftAnalysis, name: str) -> str:
    if analysis.empty:
        if analysis.legacy:
            return (f"{name} has Swift reflection metadata of a Swift version before 5 "
                    f"({', '.join(analysis.legacy[:4])}); that format is not supported.")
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


def _type_section(analysis: SwiftAnalysis, plan: TypePlan, display: Optional[Mapping[str, str]],
                  limit: Optional[int], tick: Tick = None) -> Tuple[List[str], int]:
    lines: List[str] = []
    listed: Dict[int, Tuple[int, str]] = {}
    shown = analysis.types if limit is None else analysis.types[:limit]
    for item in shown:
        if tick is not None:
            tick()
        lines += declaration_lines(item, display, plan.reason(item.address), listed)
        lines.append("")
    return lines, len(analysis.types) - len(shown)


def _other_sections(analysis: SwiftAnalysis, display: Optional[Mapping[str, str]],
                    tick: Tick = None) -> List[Tuple[str, List[str]]]:
    def poll(index: int) -> None:
        if tick is not None and not index & 255:
            tick()

    sections: List[Tuple[str, List[str]]] = []
    if analysis.protocols:
        lines: List[str] = []
        for index, protocol in enumerate(analysis.protocols):
            poll(index)
            lines += protocol_lines(protocol) + [""]
        sections.append(("Protocols", lines))
    others = [info for info in analysis.conformances if info.type_descriptor is None]
    if others:
        lines = []
        for index, info in enumerate(others):
            poll(index)
            lines.append(_conformance_line(info))
        sections.append(("Conformances of other types", lines))
    loose = [info for info in analysis.assoc_types if info.type_descriptor is None]
    if loose:
        lines = []
        for index, info in enumerate(loose):
            poll(index)
            lines += _assoc_lines(info, display)
        sections.append(("Associated types of other types", lines))
    if analysis.orphan_field_descriptors:
        lines = []
        for index, other in enumerate(analysis.orphan_field_descriptors):
            poll(index)
            lines += _orphan_lines(other, display)
        sections.append(("Other field descriptors", lines))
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


def markdown_report(analysis: SwiftAnalysis, title: str, name: str, applied: Sequence[Tuple[str, str]] = (),
                    display: Optional[Mapping[str, str]] = None, plan: Optional[TypePlan] = None,
                    tick: Tick = None) -> str:
    """The report: summary counts, changes to the view, the first types' declarations and the rest.

    ``tick`` (a cancellation poll) is called for every type.
    """
    lines = [f"# {md_escape(title)}", "", md_escape(_summary(analysis, name)), ""]
    if analysis.empty:
        return "\n".join(lines + _warnings_md(analysis))
    plan = _plan(analysis, display, plan, tick)
    lines += ["| Count | Value |", "|---|---|"]
    lines += [f"| {md_escape(label)} | {value} |" for label, value in _counts(analysis)]
    lines += [f"| Binary Ninja types planned | {len(plan.structs) + len(plan.enums)} |", ""]
    if applied:
        lines += ["## Changes to the view", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {md_escape(label)} | {md_escape(value)} |" for label, value in applied]
        lines.append("")
    body, more = _type_section(analysis, plan, display, MAX_REPORT_TYPES, tick)
    if body:
        fence = _fence(body, tick)
        lines += ["## Types", "", f"{fence}swift"] + body + [fence, ""]
        if more:
            lines += [f"{more} more types are not shown here; Save Type Dump... writes all of them.", ""]
    for section_title, section in _other_sections(analysis, display, tick):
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
    """The report as plain text (for consoles without Markdown)."""
    lines = [plain(title), "", plain(_summary(analysis, name), 4096), ""]
    if not analysis.empty:
        plan = _plan(analysis, display, plan, tick)
        lines += [f"{label}: {value}" for label, value in _counts(analysis)] + [""]
        if applied:
            lines += ["Changes to the view:"] + [f"  {plain(label)}: {plain(value)}" for label, value in applied]
            lines.append("")
        body, more = _type_section(analysis, plan, display, MAX_REPORT_TYPES, tick)
        lines += body
        if more:
            lines += [f"{more} more types are not shown here; Save Type Dump... writes all of them.", ""]
        for section_title, section in _other_sections(analysis, display, tick):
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
    """
    names = [_escape_controls(name) for name in list(created)[:MAX_STATE_NAMES]
             if isinstance(name, str) and len(name) <= MAX_STATE_NAME]
    summary: Dict[str, Any] = {"format": METADATA_FORMAT, "version": METADATA_VERSION}
    for label, value in _counts(analysis):
        summary[label.lower().replace(" ", "_")] = int(value)
    summary["types_created"] = names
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
