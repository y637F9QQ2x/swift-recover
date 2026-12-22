"""Binary Ninja glue: turn a view into core inputs and write what was recovered back into the view."""

from __future__ import annotations

import hashlib
import re
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple

import binaryninja as bn

from .core.context import CLASS, ENUM, EXTENSION, MODULE, PROTOCOL, STRUCT, ContextDescriptor
from .core.errors import AnalysisCancelled, cancel_poll
from .core.image import MemoryImage, Region
from .core.metadata import Layout
from .core.recover import SwiftAnalysis, SwiftType
from .core.report import (descriptor_comment, metadata_summary, plain, read_state, strip_comment,
                          symbol_name)
from .core.structs import EnumPlan, StructPlan, TypePlan, plan_types

__all__ = [
    "LOGGER_NAME", "MAX_IMAGE_BYTES", "MAX_SYMBOL_NAME", "METADATA_KEY", "ApplyOptions", "ApplySummary",
    "apply_analysis", "demangle_names", "fingerprint", "image_from_view", "load_state", "log", "objc_interop",
    "record_source", "section_list", "show_message", "show_report", "symbol_names", "ui_enabled", "view_arch",
]

LOGGER_NAME = "Swift Metadata Recover"
#: Where the versioned summary of the last run is stored (``bv.query_metadata``).
METADATA_KEY = "swift_recover.state"
#: Hard cap on the bytes read from a view into the memory image.
MAX_IMAGE_BYTES = 1 << 31
#: Largest single ``bv.read``.
READ_CHUNK = 64 << 20
#: Address span of one ``bv.get_symbols(start, length)`` call (cancellation is polled between calls).
SYMBOL_WINDOW = 64 << 20
#: Longest symbol name passed to the core (longer names are not Swift names this plugin can use).
MAX_SYMBOL_NAME = 4096
MAX_LOGGED_ERRORS = 20
#: Members of a built type between two cancellation polls.
_MEMBER_POLL = 256
#: Consecutive demangler failures after which it is no longer asked.
_DEMANGLER_FAILURES = 100
_AUTO_NAME = re.compile(r"^(?:sub|data|j_sub|byte|word|dword|qword|unk|off|str|jump)_[0-9a-fA-F]+$")
_SWIFT_PREFIXES = ("$s", "_$s", "$S", "_$S", "OBJC_CLASS_$_", "_OBJC_CLASS_$_", "__start_swift5_", "__stop_swift5_")

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]
Tick = Optional[Callable[[], None]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


# --------------------------------------------------------------------------- view -> core inputs


def view_arch(bv) -> Tuple[int, bool]:
    """``(pointer size, big endian)`` of the view (8 / little endian when unknown)."""
    size = getattr(bv, "address_size", None)
    if size not in (4, 8):
        size = getattr(getattr(bv, "arch", None), "address_size", None)
    if size not in (4, 8):
        size = 8
    return int(size), getattr(bv, "endianness", None) == bn.Endianness.BigEndian


def objc_interop(bv) -> Optional[bool]:
    """Which class metadata layout to expect: Objective-C interop on Mach-O, native on ELF, unknown otherwise."""
    view_type = str(getattr(bv, "view_type", "") or "")
    if view_type == "Mach-O":
        return True
    if view_type == "ELF":
        return False
    return None


def _code_ranges(bv) -> List[Tuple[int, int]]:
    spans = []
    for section in (getattr(bv, "sections", None) or {}).values():
        if getattr(section, "semantics", None) == bn.SectionSemantics.ReadOnlyCodeSectionSemantics:
            spans.append((int(section.start), int(section.end)))
    return sorted(spans)


def _without(start: int, end: int, holes: Sequence[Tuple[int, int]]) -> List[Tuple[int, int]]:
    pieces = []
    position = start
    for hole_start, hole_end in holes:
        if hole_end <= position or hole_start >= end:
            continue
        if hole_start > position:
            pieces.append((position, hole_start))
        position = max(position, hole_end)
    if position < end:
        pieces.append((position, end))
    return pieces


def _read_piece(bv, start: int, length: int, cancelled: Cancelled) -> bytearray:
    """``length`` bytes at ``start`` in one buffer filled in place (less when the view ends early)."""
    data = bytearray(length)
    filled = 0
    while filled < length:
        if cancelled is not None and cancelled():
            raise AnalysisCancelled("cancelled while reading the view")
        size = min(READ_CHUNK, length - filled)
        chunk = bv.read(start + filled, size) or b""
        got = min(len(chunk), size)
        data[filled:filled + got] = memoryview(chunk)[:got]
        filled += got
        if got < size:
            break
    if filled < length:
        del data[filled:]
    return data


def image_from_view(bv, names: Optional[Dict[int, str]] = None, *, cancelled: Cancelled = None,
                    max_bytes: int = MAX_IMAGE_BYTES) -> MemoryImage:
    """The file-backed bytes of every readable segment of ``bv`` as a :class:`MemoryImage`.

    Zero-fill (``.bss``, synthetic extern segments) is not read, the bytes
    of code sections are skipped, reads are at most 64 MiB with a
    cancellation poll between them, and the image stops at
    ``max_bytes`` (2 GiB) with a warning.  Each piece is read into one
    preallocated buffer that the image uses as it is (no second copy).
    """
    ptrsize, big_endian = view_arch(bv)
    segments = list(getattr(bv, "segments", None) or [])
    spans = [(int(s.start), int(s.end), int(getattr(s, "data_length", s.end - s.start)),
              bool(getattr(s, "readable", True)), bool(getattr(s, "writable", False)),
              bool(getattr(s, "executable", False))) for s in segments]
    if not spans:
        spans = [(int(bv.start), int(bv.end), int(bv.end - bv.start), True, True, False)]
    holes = _code_ranges(bv)
    regions: List[Region] = []
    total = 0
    for start, end, data_length, readable, writable, executable in spans:
        if not readable:
            continue
        backed_end = start + max(0, min(end - start, data_length))
        for piece_start, piece_end in _without(start, backed_end, holes):
            room = max_bytes - total
            length = min(piece_end - piece_start, max(0, room))
            data = _read_piece(bv, piece_start, length, cancelled) if length else bytearray()
            if data:
                regions.append(Region(piece_start, data, "", writable, executable, not executable))  # type: ignore
                total += len(data)
            if length < piece_end - piece_start:
                log("warn", f"the view has more than {max_bytes:#x} bytes of data; only the first part is analyzed")
                return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, names=names)
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, names=names)


def section_list(bv) -> List[Tuple[str, int, int]]:
    return [(str(name), int(section.start), int(section.end))
            for name, section in sorted((getattr(bv, "sections", None) or {}).items())]


def _symbol_windows(bv) -> List[Tuple[int, int]]:
    """``(start, length)`` windows over the segments and sections of ``bv`` (``[]`` when it lists none).

    Each span includes its end address, where a linker puts ``__stop_<section>``.
    """
    spans = []
    for item in list(getattr(bv, "segments", None) or []) + list((getattr(bv, "sections", None) or {}).values()):
        try:
            start, end = int(item.start), int(item.end) + 1
        except (AttributeError, TypeError, ValueError):
            continue
        if end > start:
            spans.append((start, end))
    merged: List[Tuple[int, int]] = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return [(position, min(SYMBOL_WINDOW, end - position)) for start, end in merged
            for position in range(start, end, SYMBOL_WINDOW)]


def symbol_names(bv, cancelled: Cancelled = None) -> Tuple[Dict[int, str], List[Tuple[str, int]]]:
    """Swift, ObjC class and section-bound symbols: ``address -> raw name`` and the ``(name, address)`` list.

    The symbols are asked for one window of the segments and sections at a
    time (a large program has millions), with a cancellation poll between
    windows and every 4096 symbols; a view that lists no segments or
    sections is asked for all of its symbols at once.  Names longer than
    :data:`MAX_SYMBOL_NAME` characters are skipped.
    """
    getter = getattr(bv, "get_symbols", None)
    names: Dict[int, str] = {}
    listed: List[Tuple[str, int]] = []
    if not callable(getter):
        return names, listed
    windows: List[Optional[Tuple[int, int]]] = list(_symbol_windows(bv)) or [None]
    count = 0
    for window in windows:
        if cancelled is not None and cancelled():
            raise AnalysisCancelled("cancelled while listing symbols")
        try:
            symbols = getter() if window is None else getter(window[0], window[1])
        except Exception as exc:  # an API difference must not break the analysis
            log("debug", f"could not list symbols: {exc}")
            return names, listed
        for symbol in symbols or ():
            count += 1
            if count % 4096 == 0 and cancelled is not None and cancelled():
                raise AnalysisCancelled("cancelled while listing symbols")
            name = str(getattr(symbol, "raw_name", None) or getattr(symbol, "name", "") or "")
            if len(name) > MAX_SYMBOL_NAME or not name.startswith(_SWIFT_PREFIXES):
                continue
            address = int(symbol.address)
            if address in names and names[address] == name:
                continue
            names.setdefault(address, name)
            listed.append((name, address))
    return names, listed


def demangle_names(bv, names: Sequence[str], cancelled: Cancelled = None) -> Dict[str, str]:
    """``pure text -> demangled type`` from Binary Ninja's own ``Swift`` demangler (``{}`` when there is none).

    Each name is passed as the type mangling ``$s<name>D``; failures fall
    back to the escaped raw form in the report.
    """
    if not names:
        return {}
    demangler_class = getattr(bn, "Demangler", None)
    config_class = getattr(bn, "DemanglerConfig", None)
    getter = getattr(demangler_class, "get", None)
    if not callable(getter) or config_class is None:
        log("debug", "this Binary Ninja has no Demangler API; mangled names stay raw")
        return {}
    try:
        demangler = getter("Swift")
        config = config_class.for_binary_view(bv) if demangler is not None else None
    except Exception as exc:
        log("debug", f"the Swift demangler is not available: {exc}")
        return {}
    if demangler is None:
        log("debug", "no Swift demangler is registered; mangled names stay raw")
        return {}
    found: Dict[str, str] = {}
    failures = 0
    for index, name in enumerate(names):
        if index % 1024 == 0 and cancelled is not None and cancelled():
            raise AnalysisCancelled("cancelled while demangling")
        try:
            result = demangler.demangle(f"$s{name}D", config)
            failures = 0
        except Exception as exc:
            failures += 1
            if failures == 1:
                log("debug", f"the Swift demangler failed on {name!r}: {exc}")
            if failures >= _DEMANGLER_FAILURES:
                log("warn", "the Swift demangler keeps failing; the remaining names stay raw")
                break
            continue
        if result is None:
            continue
        text = _demangled_text(result)
        if text and not text.startswith(("$s", "$S")):
            found[name] = text
    return found


#: C keywords a type's text may start with; a Swift-like display name leaves them out.
_TYPE_KEYWORDS = ("struct ", "class ", "enum ", "union ")


def _demangled_text(result) -> str:
    """The text of a demangler result: its name, or the text of its type when the name is empty.

    For a bare type mangling (``$s<name>D``) a demangler may give the type
    and no name; which one Binary Ninja's Swift demangler fills has not been
    checked against a Binary Ninja whose license allows the call, so both are
    read.
    """
    value = getattr(result, "name", None)
    if value is None and isinstance(result, tuple) and len(result) > 1:
        value = result[1]
    text = plain(str(value), 4096) if value is not None else ""
    if not text:
        kind = getattr(result, "type", None)
        if kind is not None:
            text = plain(str(kind), 4096)
            for keyword in _TYPE_KEYWORDS:
                if text.startswith(keyword):
                    text = text[len(keyword):]
                    break
    return text


# --------------------------------------------------------------------------- results -> view


@dataclass(frozen=True)
class ApplyOptions:
    names: bool = True
    records: bool = True
    types: bool = True
    comments: bool = True
    references: bool = True


@dataclass
class ApplySummary:
    symbols: int = 0
    names_kept: int = 0
    names_unchanged: int = 0
    data_vars: int = 0
    data_kept: int = 0
    references: int = 0
    comments: int = 0
    record_types: int = 0
    record_types_kept: int = 0
    structures: int = 0
    enumerations: int = 0
    types_kept: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False

    def rows(self, options: Optional[ApplyOptions] = None) -> List[Tuple[str, str]]:
        on = options or ApplyOptions()
        rows: List[Tuple[str, str]] = []
        if on.names:
            rows += [("Symbols defined", str(self.symbols)), ("Existing names kept", str(self.names_kept)),
                     ("Names already in place", str(self.names_unchanged))]
        if on.records:
            rows += [("Records typed", str(self.data_vars)), ("Data typed differently and kept", str(self.data_kept)),
                     ("swift_* record types defined", str(self.record_types)),
                     ("swift_* record types changed by the user and kept", str(self.record_types_kept))]
        if on.references:
            rows.append(("Data references added", str(self.references)))
        if on.comments:
            rows.append(("Descriptor comments added or updated", str(self.comments)))
        if on.types:
            rows += [("Structures created", str(self.structures)), ("Enumerations created", str(self.enumerations)),
                     ("Existing types kept", str(self.types_kept))]
        rows.append((f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors)))
        return rows


class _UndoState:
    reverted = False


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


@contextmanager
def _bulk_symbols(bv) -> Iterator[None]:
    bulk = getattr(bv, "bulk_modify_symbols", None)
    if callable(bulk):
        with bulk():
            yield
    else:
        yield


def merge_comment(existing: Optional[str], text: str) -> str:
    """Replace earlier ``[swift-recover]`` lines of ``existing`` with ``text``; keep everything else."""
    kept = strip_comment(existing)
    return f"{kept}\n{text}" if kept else text


def record_source(ptrsize: int) -> str:
    """C declarations of the swift_* record types (fields are named as in the Swift ABI headers)."""
    word = "uint64_t" if ptrsize == 8 else "uint32_t"
    return f"""struct swift_context_descriptor {{
    uint32_t flags;
    int32_t parent;
}};

struct swift_module_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t name;
}};

struct swift_extension_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t extended_context;
}};

struct swift_protocol_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t name;
    uint32_t num_requirements_in_signature;
    uint32_t num_requirements;
    int32_t associated_type_names;
}};

struct swift_struct_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t name;
    int32_t access_function;
    int32_t fields;
    uint32_t num_fields;
    uint32_t field_offset_vector_offset;
}};

struct swift_enum_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t name;
    int32_t access_function;
    int32_t fields;
    uint32_t num_payload_cases_and_payload_size_offset;
    uint32_t num_empty_cases;
}};

struct swift_class_descriptor {{
    uint32_t flags;
    int32_t parent;
    int32_t name;
    int32_t access_function;
    int32_t fields;
    int32_t superclass_type;
    uint32_t metadata_negative_size_in_words;
    uint32_t metadata_positive_size_in_words;
    uint32_t num_immediate_members;
    uint32_t num_fields;
    uint32_t field_offset_vector_offset;
}};

struct swift_field_descriptor {{
    int32_t mangled_type_name;
    int32_t superclass;
    uint16_t kind;
    uint16_t field_record_size;
    uint32_t num_fields;
}};

struct swift_field_record {{
    uint32_t flags;
    int32_t mangled_type_name;
    int32_t field_name;
}};

struct swift_protocol_conformance_descriptor {{
    int32_t protocol;
    int32_t type_ref;
    int32_t witness_table_pattern;
    uint32_t flags;
}};

struct swift_associated_type_descriptor {{
    int32_t conforming_type_name;
    int32_t protocol_type_name;
    uint32_t num_associated_types;
    uint32_t associated_type_record_size;
}};

struct swift_associated_type_record {{
    int32_t name;
    int32_t substituted_type_name;
}};

struct swift_value_witness_table {{
    void* initialize_buffer_with_copy_of_buffer;
    void* destroy;
    void* initialize_with_copy;
    void* assign_with_copy;
    void* initialize_with_take;
    void* assign_with_take;
    void* get_enum_tag_single_payload;
    void* store_enum_tag_single_payload;
    {word} size;
    {word} stride;
    uint32_t flags;
    uint32_t extra_inhabitant_count;
}};

struct swift_value_metadata {{
    {word} kind;
    void* description;
}};
"""


_DESCRIPTOR_RECORDS = MappingProxyType({
    MODULE: "swift_module_descriptor", EXTENSION: "swift_extension_descriptor", PROTOCOL: "swift_protocol_descriptor",
    STRUCT: "swift_struct_descriptor", ENUM: "swift_enum_descriptor", CLASS: "swift_class_descriptor",
})


class _Writer:
    """Applies edits and counts what happened; one failing edit never stops the others.

    Cancellation is polled by time (:func:`~.core.errors.cancel_poll`), so a
    few edits that each take long (a type of many members) still poll it.
    """

    def __init__(self, bv, summary: ApplySummary, cancelled: Cancelled, ptrsize: int) -> None:
        self.bv = bv
        self.summary = summary
        self.cancelled = cancelled
        self.ptrsize = ptrsize
        self.edits = 0
        self.tick = cancel_poll(cancelled, "cancelled while applying")
        self.records: Dict[str, Any] = {}
        self.symbols: Dict[int, Tuple[Any, str]] = {}

    def poll(self) -> None:
        """Poll for cancellation (by time); raises :class:`AnalysisCancelled`."""
        if self.tick is not None:
            self.tick()

    def check(self) -> None:
        """Count an edit (statistics only) and poll for cancellation."""
        self.edits += 1
        self.poll()

    def error(self, text: str) -> None:
        self.summary.errors += 1
        if self.summary.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.summary.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")

    # -- record types and data variables
    def define_records(self) -> None:
        """Define the swift_* record types; one the user changed since (it no longer matches) is kept."""
        try:
            parsed = self.bv.parse_types_from_string(record_source(self.ptrsize))
            for name, type_obj in dict(getattr(parsed, "types", None) or {}).items():
                try:
                    existing = self.bv.get_type_by_name(name)
                except Exception:  # an API difference: treat the type as absent
                    existing = None
                if existing is not None and fingerprint(existing) != fingerprint(type_obj):
                    self.records[str(name)] = None
                    self.summary.record_types_kept += 1
                    continue
                self.bv.define_user_type(name, type_obj)
                self.records[str(name)] = None
                self.summary.record_types += 1
        except Exception as exc:
            self.error(f"could not define the swift_* record types: {exc}")

    def record(self, name: str):
        if name not in self.records:
            return None
        if self.records[name] is None:
            try:
                self.records[name] = self.bv.parse_type_string(f"struct {name}")[0]
            except Exception as exc:
                self.error(f"could not use the type {name}: {exc}")
                self.records[name] = False
        return self.records[name] or None

    def data_var(self, address: int, type_obj, what: str) -> None:
        if type_obj is None:
            return
        self.check()
        try:
            existing = self.bv.get_data_var_at(address)
            if existing is not None and not getattr(existing, "auto_discovered", True) and \
                    str(existing.type) != str(type_obj):
                self.summary.data_kept += 1
                return
            self.bv.define_user_data_var(address, type_obj)
            self.summary.data_vars += 1
        except Exception as exc:
            self.error(f"could not type {what} at {address:#x}: {exc}")

    def array(self, address: int, record: str, count: int, what: str) -> None:
        element = self.record(record)
        if element is not None and count > 0:
            self.data_var(address, bn.Type.array(element, count), what)

    # -- symbols
    def symbol(self, address: Optional[int], name: str, function: bool = False) -> None:
        """Queue a name for ``address``: existing user names and meaningful binary names are kept."""
        if address is None or address in self.symbols:
            return
        self.check()
        name = plain(name)
        try:
            existing = self.bv.get_symbol_at(address)
        except Exception as exc:
            self.error(f"could not look up the symbol at {address:#x}: {exc}")
            return
        if existing is not None:
            current = str(getattr(existing, "name", "") or "")
            if current == name:
                self.summary.names_unchanged += 1
                return
            if not getattr(existing, "auto", False) or not _AUTO_NAME.match(current):
                self.summary.names_kept += 1
                return
        kind = bn.SymbolType.FunctionSymbol if function else bn.SymbolType.DataSymbol
        self.symbols[address] = (kind, name)

    def flush_symbols(self) -> None:
        with _bulk_symbols(self.bv):
            for address, (kind, name) in self.symbols.items():
                self.check()
                try:
                    self.bv.define_user_symbol(bn.Symbol(kind, address, name))
                    self.summary.symbols += 1
                except Exception as exc:
                    self.error(f"could not name {address:#x} {name!r}: {exc}")
        self.symbols = {}

    # -- references and comments
    def reference(self, source: int, target: int) -> None:
        """Add a data reference to an address the view has (a reference into code is kept by the analysis without
        a check, since its image leaves the code sections out)."""
        self.check()
        adder = getattr(self.bv, "add_user_data_ref", None)
        if not callable(adder):
            return
        valid = getattr(self.bv, "is_valid_offset", None)
        try:
            if callable(valid) and not valid(target):
                return
            adder(source, target)
            self.summary.references += 1
        except Exception as exc:
            self.error(f"could not add a data reference {source:#x} -> {target:#x}: {exc}")

    def comment(self, address: int, text: str) -> None:
        self.check()
        try:
            existing = self.bv.get_comment_at(address) or ""
            merged = merge_comment(existing, text)
            if merged != existing:
                self.bv.set_comment_at(address, merged)
                self.summary.comments += 1
        except Exception as exc:
            self.error(f"could not comment {address:#x}: {exc}")


def _value_metadata(writer: _Writer, item: SwiftType, layout: Layout) -> None:
    writer.symbol(layout.metadata, symbol_name("metadata", item.full_name))
    if layout.kind != "class":
        writer.data_var(layout.metadata, writer.record("swift_value_metadata"), "type metadata")
    if layout.vwt is not None and layout.vwt_local:
        writer.symbol(layout.vwt, symbol_name("vwt", item.full_name))
        writer.data_var(layout.vwt, writer.record("swift_value_witness_table"), "a value witness table")


def _descriptor_records(writer: _Writer, descriptor: ContextDescriptor, what: str) -> None:
    record = _DESCRIPTOR_RECORDS.get(descriptor.kind)
    if record is not None:
        writer.data_var(descriptor.address, writer.record(record), what)


def _apply_names_and_records(writer: _Writer, analysis: SwiftAnalysis, options: ApplyOptions,
                             progress: Progress) -> None:
    named = options.names
    typed = options.records
    for index, item in enumerate(analysis.types):
        if progress is not None and index % 256 == 0:
            progress(f"Naming types ({index}/{len(analysis.types)})")
        descriptor = item.descriptor
        if named:
            writer.symbol(descriptor.address, symbol_name("descriptor", item.full_name))
            writer.symbol(descriptor.access_function, symbol_name("accessor", item.full_name), function=True)
        if typed:
            _descriptor_records(writer, descriptor, "a type descriptor")
        layout = item.layout
        if named and isinstance(layout, Layout):
            _value_metadata(writer, item, layout)
        elif typed and isinstance(layout, Layout) and layout.kind != "class":
            writer.data_var(layout.metadata, writer.record("swift_value_metadata"), "type metadata")
    for module in analysis.modules:
        if named:
            writer.symbol(module.address, symbol_name("module", module.name or "?"))
        if typed:
            _descriptor_records(writer, module, "a module descriptor")
    if typed:
        for extension in analysis.extensions:
            _descriptor_records(writer, extension, "an extension descriptor")
    for protocol in analysis.protocols:
        if named:
            writer.symbol(protocol.address, symbol_name("protocol", protocol.full_name))
        if typed:
            _descriptor_records(writer, protocol.descriptor, "a protocol descriptor")
    owners = {item.field_descriptor.address: item.full_name for item in analysis.types
              if item.field_descriptor is not None}
    for other in analysis.orphan_field_descriptors:
        owners.setdefault(other.descriptor.address, other.name.show() or f"{other.descriptor.address:#x}")
    for descriptor in analysis.field_descriptors:
        if named:
            writer.symbol(descriptor.address, symbol_name("fields", owners.get(descriptor.address, "?")))
        if typed:
            writer.data_var(descriptor.address, writer.record("swift_field_descriptor"), "a field descriptor")
            if descriptor.record_size == 12:
                writer.array(descriptor.address + 16, "swift_field_record", len(descriptor.records), "field records")
    for info in analysis.conformances:
        conformance = info.conformance
        if named:
            writer.symbol(conformance.address, symbol_name("conformance", info.type_name, info.protocol_name))
            role = "witness_table_pattern" if conformance.generic_witness_table else "witness_table"
            writer.symbol(conformance.witness_table, symbol_name(role, info.type_name, info.protocol_name))
        if typed:
            writer.data_var(conformance.address, writer.record("swift_protocol_conformance_descriptor"),
                            "a conformance descriptor")
    for assoc in analysis.assoc_types:
        descriptor = assoc.descriptor
        if named:
            writer.symbol(descriptor.address, symbol_name("assoc", assoc.conforming.show(), assoc.protocol.show()))
        if typed:
            writer.data_var(descriptor.address, writer.record("swift_associated_type_descriptor"),
                            "an associated type descriptor")
            if descriptor.record_size == 8:
                writer.array(descriptor.address + 16, "swift_associated_type_record", len(descriptor.records),
                             "associated type records")
    if typed:
        for key in ("types", "types2", "protos", "proto"):
            for start, end in analysis.ranges.get(key, []):
                writer.data_var(start, bn.Type.array(bn.Type.int(4, True), (end - start) // 4), f"the {key} list")


# --------------------------------------------------------------------------- Binary Ninja types


def _member_type(bn_spec: Tuple, ptrsize: int):
    kind = bn_spec[0]
    if kind == "int":
        return bn.Type.int(bn_spec[1], bn_spec[2])
    if kind == "float":
        return bn.Type.float(bn_spec[1])
    if kind == "bool":
        return bn.Type.bool()
    if kind == "pointer":
        if bn_spec[1]:
            target = bn.Type.named_type_reference(_reference_class(bn_spec[2]), bn.QualifiedName([bn_spec[1]]),
                                                  width=bn_spec[3])
        else:
            target = bn.Type.void()
        return bn.Type.pointer_of_width(ptrsize, target)
    if kind == "named":
        return bn.Type.named_type_reference(_reference_class(bn_spec[2]), bn.QualifiedName([bn_spec[1]]),
                                            width=bn_spec[3])
    return bn.Type.array(bn.Type.int(1, False), bn_spec[1])


def _reference_class(cls: Optional[str]):
    if cls == "class":
        return bn.NamedTypeReferenceClass.ClassNamedTypeClass
    if cls == "enum":
        return bn.NamedTypeReferenceClass.EnumNamedTypeClass
    return bn.NamedTypeReferenceClass.StructNamedTypeClass


def _polled(items, tick: Tick) -> Iterator[Any]:
    """``items``, calling ``tick`` (a cancellation poll) every :data:`_MEMBER_POLL` items."""
    for index, item in enumerate(items):
        if tick is not None and not index % _MEMBER_POLL:
            tick()
        yield item


def _check_built(built, width: int, members: int, what: str, tick: Tick = None) -> None:
    """Refuse a built type whose width or member count is not what was planned.

    Binary Ninja's builders do not refuse a bad plan: an overlapping member
    replaces the one it overlaps and a member past the end grows the width.
    """
    found_width = int(getattr(built, "width", width))
    found_members = sum(1 for _member in _polled(getattr(built, "members", None) or [], tick))
    if found_width != width or found_members != members:
        raise ValueError(f"the {what} would be {found_width} bytes with {found_members} members, not {width} bytes "
                         f"with {members}")


def _structure(plan: StructPlan, ptrsize: int, tick: Tick = None):
    """The structure of ``plan``; ``tick`` (a cancellation poll) is called every 256 members."""
    variant = bn.StructureVariant.ClassStructureType if plan.kind == "class" else \
        bn.StructureVariant.StructStructureType
    builder = bn.StructureBuilder.create(type=variant, width=plan.width)
    for member in _polled(plan.members, tick):
        builder.add_member_at_offset(member.name, _member_type(member.bn, ptrsize), member.offset)
    built = builder.immutable_copy()
    _check_built(built, plan.width, len(plan.members), "structure", tick)
    return built


def _enumeration(plan: EnumPlan, tick: Tick = None):
    """The enumeration of ``plan``; ``tick`` (a cancellation poll) is called every 256 cases."""
    builder = bn.EnumerationBuilder.create(width=plan.width, sign=False)
    for name, value in _polled(plan.cases, tick):
        builder.append(name, value)
    built = builder.immutable_copy()
    _check_built(built, plan.width, len(plan.cases), "enumeration", tick)
    return built


def _member_key(member) -> str:
    name = getattr(member, "name", None)
    if name is None:  # a plain tuple
        return "|".join(str(part) for part in member)
    position = getattr(member, "offset", getattr(member, "value", ""))
    return f"{name}|{position}|{getattr(member, 'type', '')}"


def _class_spellings(type_class) -> Tuple[str, ...]:
    """How a type class is written into a fingerprint: the stable spelling first, then the ones earlier versions
    stored.

    The stable spelling is the enumeration member's name
    (``StructureTypeClass``).  Version 1.0.0 stored ``str()`` of the member,
    which is ``TypeClass.StructureTypeClass`` on Python 3.10 and ``4`` from
    Python 3.11 on (``IntEnum.__str__`` became ``int.__str__``).
    """
    name = getattr(type_class, "name", None)
    if isinstance(name, str) and isinstance(type_class, int):
        return (name, f"{type(type_class).__name__}.{name}", str(int(type_class)))
    if isinstance(type_class, int):
        return (str(int(type_class)),)
    if isinstance(name, str):
        return (name, str(type_class))
    return (str(type_class),)


def _fingerprints(type_obj, tick: Tick = None) -> Tuple[str, ...]:
    """The fingerprint of ``type_obj`` in every spelling of its type class (the stable one first; ``()`` when the
    type cannot be read).  ``tick`` (a cancellation poll) is called every 256 members."""
    if type_obj is None:
        return ()
    try:
        spellings = _class_spellings(getattr(type_obj, "type_class", ""))
        rest = [str(int(getattr(type_obj, "width", 0) or 0))]
        rest += [_member_key(member) for member in _polled(getattr(type_obj, "members", None) or [], tick)]
    except AnalysisCancelled:
        raise
    except Exception:  # an API difference: no fingerprint
        return ()
    tail = "\x1f".join(rest)
    return tuple(hashlib.sha256(f"{spelling}\x1f{tail}".encode("utf-8", "replace")).hexdigest()[:32]
                 for spelling in spellings)


def fingerprint(type_obj, tick: Tick = None) -> Optional[str]:
    """A short hash of a type's class, width and members (``None`` when it cannot be read).

    It tells whether a type is still as this plugin defined it, so a type
    the user changed is never replaced.  It is the same on every Python
    version (the type class is spelled by its name); ``tick`` (a
    cancellation poll) is called every 256 members.
    """
    found = _fingerprints(type_obj, tick)
    return found[0] if found else None


def _replaceable(existing, previous: Dict[str, Optional[str]], name: str, tick: Tick = None) -> bool:
    """Whether a type of this name may be replaced: absent, an empty placeholder, a void typedef, or a type this
    plugin created that still has the fingerprint it was created with (stored by this version, or by 1.0.0 under
    either Python spelling of the type class)."""
    if existing is None:
        return True
    if name in previous and previous[name] is not None and previous[name] in _fingerprints(existing, tick):
        return True
    type_class = getattr(existing, "type_class", None)
    if type_class == bn.TypeClass.VoidTypeClass:
        return True
    if type_class == bn.TypeClass.StructureTypeClass:
        try:
            return len(list(getattr(existing, "members", None) or [])) == 0
        except Exception:  # an API difference: keep the type
            return False
    return False


def prepare_types(writer: _Writer, plan: TypePlan,
                  previous: Dict[str, Optional[str]]) -> List[Tuple[str, Any, str]]:
    """Build the planned structures and enumerations that may replace what the view has (no change to the view).

    ``previous`` maps the names this plugin created earlier to their
    fingerprints.  Returns ``(name, type, kind)`` for each type to define.
    """
    pending: List[Tuple[str, Any, str]] = []
    for kind, plans in (("struct", plan.structs), ("enum", plan.enums)):
        for item in plans:
            writer.check()
            try:
                existing = writer.bv.get_type_by_name(bn.QualifiedName([item.name]))
            except Exception:
                existing = None
            if not _replaceable(existing, previous, item.name, writer.poll):
                writer.summary.types_kept += 1
                continue
            try:
                built = _structure(item, writer.ptrsize, writer.poll) if kind == "struct" else \
                    _enumeration(item, writer.poll)
            except AnalysisCancelled:
                raise
            except Exception as exc:
                writer.error(f"could not build the type {item.name}: {exc}")
                continue
            pending.append((item.name, built, kind))
    return pending


def _created(writer: _Writer, name: str, built) -> Optional[str]:
    """The fingerprint of a type just defined, as the view now holds it."""
    try:
        stored = writer.bv.get_type_by_name(bn.QualifiedName([name]))
    except Exception:  # an API difference: fingerprint what was built
        stored = None
    return fingerprint(stored if stored is not None else built, writer.poll)


def define_types(writer: _Writer, pending: Sequence[Tuple[str, Any, str]],
                 progress: Progress) -> Dict[str, Optional[str]]:
    """Define the prepared types in one batch; returns ``name -> fingerprint`` of the types now defined here."""
    if not pending:
        return {}
    created: Dict[str, Optional[str]] = {}
    batch = getattr(writer.bv, "define_user_types", None)
    if callable(batch):
        def report(current: int, total: int) -> bool:
            if progress is not None and current % 256 == 0:
                progress(f"Defining types ({current}/{total})")
            return not (writer.cancelled is not None and writer.cancelled())

        try:
            batch([(bn.QualifiedName([name]), built) for name, built, _kind in pending], report)
            for name, built, kind in pending:
                writer.check()
                _count(writer.summary, kind)
                created[name] = _created(writer, name, built)
            return created
        except AnalysisCancelled:
            raise
        except Exception as exc:
            log("debug", f"defining the types in one batch failed ({exc}); defining them one by one")
    for name, built, kind in pending:
        writer.check()
        try:
            writer.bv.define_user_type(bn.QualifiedName([name]), built)
            _count(writer.summary, kind)
            created[name] = _created(writer, name, built)
        except AnalysisCancelled:
            raise
        except Exception as exc:
            writer.error(f"could not define the type {name}: {exc}")
    return created


def _count(summary: ApplySummary, kind: str) -> None:
    if kind == "struct":
        summary.structures += 1
    else:
        summary.enumerations += 1


# --------------------------------------------------------------------------- stored summary


def load_state(bv) -> Optional[Dict[str, Any]]:
    """The summary the last run stored, or ``None`` (nothing stored, unreadable or a newer format)."""
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return None
    try:
        value = getter(METADATA_KEY)
    except Exception:  # KeyError when absent; anything else counts as absent too
        return None
    return read_state(value)


def apply_analysis(bv, analysis: SwiftAnalysis, options: ApplyOptions = ApplyOptions(),
                   display: Optional[Dict[str, str]] = None, *, progress: Progress = None,
                   cancelled: Cancelled = None, plan: Optional[TypePlan] = None) -> ApplySummary:
    """Write names, record types, data references, comments and Binary Ninja types in one undo step.

    Existing user names and meaningful binary names are kept, data the user
    typed differently is left alone, only ``[swift-recover]`` comment lines
    are replaced, and only empty placeholders, void typedefs or types this
    plugin created earlier that nobody changed since are replaced (each
    created type's fingerprint is stored with the summary).  Everything
    that needs no change to the view (the plan, the comments, the built
    types) is worked out before the undo step opens, so it stays short.
    Cancelling reverts the run where the API allows.
    """
    summary = ApplySummary()
    ptrsize, _big = view_arch(bv)
    writer = _Writer(bv, summary, cancelled, ptrsize)
    tick = cancel_poll(cancelled, "cancelled while preparing the changes")
    state = _UndoState()
    created: Dict[str, Optional[str]] = {}
    previous_state = load_state(bv)
    previous: Dict[str, Optional[str]] = {}
    if previous_state:
        prints = previous_state.get("type_fingerprints") or {}
        previous = {name: prints.get(name) for name in previous_state["types_created"]}
    try:
        plan = plan if plan is not None else plan_types(analysis, display, ptrsize, tick)
        comments: List[Tuple[int, str]] = []
        if options.comments:
            for item in analysis.types:
                if tick is not None:
                    tick()
                comments.append((item.address, descriptor_comment(item, display, plan.reason(item.address))))
        pending = prepare_types(writer, plan, previous) if options.types else []
    except AnalysisCancelled:
        summary.cancelled = True
        log("warn", "cancelled before any change was made")
        return summary
    try:
        with _undo_group(bv) as state:
            try:
                if options.records:
                    writer.define_records()
                if options.names or options.records:
                    _apply_names_and_records(writer, analysis, options, progress)
                if options.names:
                    if progress is not None:
                        progress(f"Defining {len(writer.symbols)} symbols")
                    writer.flush_symbols()
                if options.references:
                    if progress is not None:
                        progress(f"Adding {len(analysis.references)} data references")
                    for source, target in analysis.references:
                        writer.reference(source, target)
                for address, text in comments:
                    writer.comment(address, text)
                if options.types:
                    created = define_types(writer, pending, progress)
                    if writer.cancelled is not None and writer.cancelled():
                        raise AnalysisCancelled("cancelled while defining types")
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = state.reverted
        log("warn", "cancelled while applying; every change of this run was undone" if summary.reverted else
            "cancelled while applying; the changes made so far are kept (use Undo to revert them)")
        return summary
    try:
        # Without the types step, the types stored by an earlier run stay ours to replace next time.
        owned = created if options.types else previous
        names = sorted(owned)
        prints = {name: value for name, value in owned.items() if value is not None}
        stored = metadata_summary(analysis, names, prints)
        if stored.get("types_created_truncated"):
            log("warn", f"{stored['types_created_truncated']} created types are past the cap of the stored "
                        "summary; a later run treats them as user types")
        bv.store_metadata(METADATA_KEY, stored)
    except Exception as exc:
        log("debug", f"could not store metadata: {exc}")
    return summary
