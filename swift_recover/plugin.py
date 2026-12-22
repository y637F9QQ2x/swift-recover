"""Plugin registration (commands, settings) and the command implementations.

Every command runs as a cancellable background task.  The analysis of a
view is kept for the session (``bv.session_data``), so a second command does
not read the metadata again; it is dropped when the view's segments or
sections change.  Only one task runs per view at a time.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Optional, Set, Tuple, Union

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled, cancel_poll
from .core.recover import RecoverOptions, SwiftAnalysis, analyze, pure_names
from .core.report import markdown_report, plaintext_report, type_dump, type_dump_json
from .core.sections import locate
from .core.structs import TypePlan, plan_types

__all__ = ["MENU", "SETTINGS", "SETTINGS_GROUP", "DumpTask", "JsonDumpTask", "Options", "RecoverTask", "register"]

MENU = "Swift Metadata Recover"
SETTINGS_GROUP = "swift_recover"
CACHE_KEY = "swift_recover.analysis"

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("nameRecords", {
        "title": "Name metadata records",
        "type": "boolean",
        "default": True,
        "description": ("Name the type descriptors, metadata accessors, module and protocol descriptors, field "
                        "descriptors, conformances, witness tables, associated type descriptors and static metadata "
                        "(existing names are kept)."),
    }),
    ("typeRecords", {
        "title": "Type metadata records",
        "type": "boolean",
        "default": True,
        "description": "Define the swift_* record types and type the metadata records and lists with them.",
    }),
    ("createTypes", {
        "title": "Create Swift types",
        "type": "boolean",
        "default": True,
        "description": ("Create structures for fixed-layout structs and classes and enumerations for native enums "
                        "without payloads, each named with one qualified-name component, module.Type."),
    }),
    ("addComments", {
        "title": "Comment type descriptors",
        "type": "boolean",
        "default": True,
        "description": "Put each type's declaration in a [swift-recover] comment on its descriptor.",
    }),
    ("addReferences", {
        "title": "Add data references",
        "type": "boolean",
        "default": True,
        "description": "Add a data reference for every relative pointer that was followed.",
    }),
    ("useDemangler", {
        "title": "Use the Swift demangler",
        "type": "boolean",
        "default": True,
        "description": ("Show type names this plugin does not render itself through Binary Ninja's Swift "
                        "demangler."),
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after Recover Swift Types.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    name_records: bool = True
    type_records: bool = True
    create_types: bool = True
    add_comments: bool = True
    add_references: bool = True
    use_demangler: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return bool(_DEFAULTS[name])

        return cls(name_records=read("nameRecords"), type_records=read("typeRecords"),
                   create_types=read("createTypes"), add_comments=read("addComments"),
                   add_references=read("addReferences"), use_demangler=read("useDemangler"),
                   show_report=read("showReport"))

    def apply_options(self) -> adapter.ApplyOptions:
        return adapter.ApplyOptions(names=self.name_records, records=self.type_records, types=self.create_types,
                                    comments=self.add_comments, references=self.add_references)


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv) -> str:
    return f"{MENU}: {_file_name(bv)}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


# --------------------------------------------------------------------------- per-view state


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _layout_key(bv) -> Tuple:
    segments = tuple((s.start, s.end, getattr(s, "data_length", 0)) for s in (getattr(bv, "segments", None) or []))
    return (getattr(bv, "start", 0), getattr(bv, "end", 0), segments, tuple(adapter.section_list(bv)),
            getattr(bv, "view_type", ""))


def _session(bv) -> Optional[Dict]:
    data = getattr(bv, "session_data", None)
    return data if isinstance(data, dict) else None


class _Cached:
    """An analysis of one layout of a view, and the demangled names computed for it."""

    def __init__(self, key: Tuple, analysis: SwiftAnalysis) -> None:
        self.key = key
        self.analysis = analysis
        self.display: Optional[Dict[str, str]] = None


def _cached(bv) -> Optional[_Cached]:
    data = _session(bv)
    entry = data.get(CACHE_KEY) if data is not None else None
    if not isinstance(entry, _Cached) or entry.key != _layout_key(bv):
        return None
    return entry


def cached_analysis(bv) -> Optional[SwiftAnalysis]:
    """The analysis of ``bv`` from an earlier command of this session (``None`` if absent or stale)."""
    entry = _cached(bv)
    return entry.analysis if entry is not None else None


def _cache(bv, entry: _Cached) -> None:
    data = _session(bv)
    if data is not None:
        try:
            data[CACHE_KEY] = entry
        except Exception as exc:  # the session store is an optimization only
            adapter.log("debug", f"could not cache the analysis: {exc}")


def _launch(bv, task: Union["_Task", Callable[[], "_Task"]]) -> Optional["_Task"]:
    """Start a task unless another task of this plugin is running on ``bv``.

    ``task`` is best a function that makes the task: it is only called once
    the per-view guard is taken, so a refused command never creates a
    background task (Binary Ninja lists a task in the status bar from the
    moment it is made).  A task made in advance that is refused, or whose
    start fails, is finished so that it leaves the status bar.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        if isinstance(task, _Task):
            task.finish()
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    made: Optional[_Task] = task if isinstance(task, _Task) else None
    try:
        if made is None:
            made = task()  # type: ignore[operator]
        made.guard = key
        made.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        if made is not None:
            made.finish()
        raise
    return made


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        options = options or Options.from_settings(bv)  # before the task exists: nothing below may fail
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options
        self.guard: Optional[object] = None
        self.completed = False
        self.analysis: Optional[SwiftAnalysis] = None
        self.display: Dict[str, str] = {}
        self.plan: Optional[TypePlan] = None

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def _tick(self) -> Optional[Callable[[], None]]:
        """A time-based cancellation poll for the steps after the analysis (plan and reports)."""
        return cancel_poll(self._cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, "The command failed; the details are in the log.", error=True)
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _analyze(self) -> SwiftAnalysis:
        entry = _cached(self.bv)
        if entry is None:
            self._progress("Reading the view")
            # The layout the analysis reads, taken before reading it: when the segments or sections change while
            # the analysis runs, it describes the old layout and is used for this command only, not cached.
            key = _layout_key(self.bv)
            names, symbols = adapter.symbol_names(self.bv, self._cancelled)
            image = adapter.image_from_view(self.bv, names, cancelled=self._cancelled)
            sections = locate(adapter.section_list(self.bv), symbols)
            analysis = analyze(image, sections, objc_interop=adapter.objc_interop(self.bv),
                               options=RecoverOptions(), progress=self._progress, should_cancel=self._cancelled)
            entry = _Cached(key, analysis)
            if _layout_key(self.bv) == key:
                _cache(self.bv, entry)
            else:
                adapter.log("debug", "the segments or sections changed during the analysis; it is not kept")
        analysis = entry.analysis
        if self.options.use_demangler:
            if entry.display is None:
                self._progress("Demangling type names")

                def note(text: str) -> None:
                    shown = len(analysis.warnings)
                    analysis.warn(text)
                    if shown >= 20:  # past the warnings logged below
                        adapter.log("warn", text)

                entry.display = adapter.demangle_names(self.bv, pure_names(analysis, tick=self._tick(), warn=note),
                                                       self._cancelled)
            self.display = dict(entry.display)
        for warning in analysis.warnings[:20]:
            adapter.log("warn", warning)
        if analysis.warning_count > 20:
            adapter.log("warn", f"{analysis.warning_count - 20} more warnings are in the report")
        self.analysis = analysis
        self._progress("Planning Binary Ninja types")
        self.plan = plan_types(analysis, self.display, tick=self._tick())
        return analysis

    def _report(self, analysis: SwiftAnalysis, applied=()) -> None:
        title = _title(self.bv)
        name = _file_name(self.bv)
        self._progress("Writing the report")
        tick = self._tick()
        adapter.show_report(self.bv, title,
                            markdown_report(analysis, title, name, applied, self.display, self.plan, tick),
                            plaintext_report(analysis, title, name, applied, self.display, self.plan, tick))

    def _nothing_found(self, analysis: SwiftAnalysis, report: bool) -> bool:
        if not analysis.empty:
            return False
        if analysis.legacy:
            text = (f"{_file_name(self.bv)} has reflection metadata of a Swift version before 5 "
                    f"({', '.join(analysis.legacy[:4])}), which is not supported; nothing was changed.")
        elif analysis.sections.empty and analysis.coff:
            text = (f"{_file_name(self.bv)} has Swift metadata in PE/COFF sections ({', '.join(analysis.coff[:4])}), "
                    "which is not supported; nothing was changed.")
        elif analysis.sections.empty:
            text = (f"No Swift 5 reflection metadata found in {_file_name(self.bv)}: the view has no __swift5_* "
                    "or swift5_* sections (nor __start_swift5_*/__stop_swift5_* symbols); nothing was changed.")
        else:
            text = f"No Swift 5 reflection metadata found in {_file_name(self.bv)}; nothing was changed."
        _notify(text, level="warn")
        if report:
            self._report(analysis)
        self.completed = True
        return True


class RecoverTask(_Task):
    """Analyze the view; ``apply`` writes the results into it (one undo step), else only reports."""

    def __init__(self, bv, *, apply: bool, options: Optional[Options] = None) -> None:
        super().__init__(bv, "recovering Swift types" if apply else "reading Swift metadata", options)
        self.apply = apply
        self.summary: Optional[adapter.ApplySummary] = None

    def _run(self) -> None:
        analysis = self._analyze()
        if self._nothing_found(analysis, self.options.show_report or not self.apply):
            return
        applied = []
        if self.apply:
            if self._cancelled():
                raise AnalysisCancelled("cancelled before applying")
            apply = self.options.apply_options()
            self.summary = adapter.apply_analysis(self.bv, analysis, apply, self.display, progress=self._progress,
                                                  cancelled=self._cancelled, plan=self.plan)
            if self.summary.cancelled:
                return
            applied = self.summary.rows(apply)
            adapter.log("info", f"{_file_name(self.bv)}: {len(analysis.types)} Swift types; "
                                f"{self.summary.structures} structures and {self.summary.enumerations} "
                                "enumerations created")
        if self.options.show_report or not self.apply:
            self._report(analysis, applied)
        self.completed = True


class DumpTask(_Task):
    """Write the plain-text declarations to ``path``."""

    LABEL = "writing the type dump"
    WHAT = "the declarations"

    def __init__(self, bv, path: str, options: Optional[Options] = None) -> None:
        super().__init__(bv, self.LABEL, options)
        self.path = path

    def _render(self, analysis: SwiftAnalysis) -> str:
        return type_dump(analysis, self.display, self.plan, self._tick())

    def _run(self) -> None:
        analysis = self._analyze()
        if analysis.empty:
            self._nothing_found(analysis, False)
            self.completed = False
            return
        self._progress(self.LABEL[0].upper() + self.LABEL[1:])
        text = self._render(analysis)
        target = Path(self.path)
        try:
            target.write_text(text, encoding="utf-8", newline="\n")
        except OSError as exc:
            _notify(f"Could not write {target}: {exc}", level="error")
            return
        _notify(f"Wrote {self.WHAT} of {len(analysis.types)} Swift types of {_file_name(self.bv)} to {target}.")
        self.completed = True


class JsonDumpTask(DumpTask):
    """Write the recovered types, protocols, conformances and warnings to ``path`` as JSON."""

    LABEL = "writing the JSON type dump"
    WHAT = "the JSON type dump"

    def _render(self, analysis: SwiftAnalysis) -> str:
        return type_dump_json(analysis, self.display, self.plan, self._tick())


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def recover_types(bv) -> Optional[RecoverTask]:
    """Command: apply the Swift metadata to the view and show the report."""
    if bv is None:
        raise ValueError("Recover Swift Types needs a view")
    return _launch(bv, lambda: RecoverTask(bv, apply=True))  # type: ignore[return-value]


def show_report_command(bv) -> Optional[RecoverTask]:
    """Command: report without changing the view."""
    if bv is None:
        raise ValueError("Show Report needs a view")
    options = dataclasses.replace(Options.from_settings(bv), show_report=True)
    return _launch(bv, lambda: RecoverTask(bv, apply=False, options=options))  # type: ignore[return-value]


def save_type_dump(bv) -> Optional[DumpTask]:
    """Command: ask for a file and write the plain-text declarations to it."""
    if bv is None:
        raise ValueError("Save Type Dump needs a view")
    path = bn.get_save_filename_input("Save the Swift type dump to", "Text files (*.txt)",
                                      f"{_file_name(bv)}.swift-types.txt")
    if not path:
        return None
    return _launch(bv, lambda: DumpTask(bv, str(path)))  # type: ignore[return-value]


def save_type_dump_json(bv) -> Optional[JsonDumpTask]:
    """Command: ask for a file and write the recovered types to it as JSON."""
    if bv is None:
        raise ValueError("Save Type Dump (JSON) needs a view")
    path = bn.get_save_filename_input("Save the Swift type dump (JSON) to", "JSON files (*.json)",
                                      f"{_file_name(bv)}.swift-types.json")
    if not path:
        return None
    return _launch(bv, lambda: JsonDumpTask(bv, str(path)))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


COMMANDS = (
    ("register", "Recover Swift Types", "Apply the Swift 5 reflection metadata to the view and report the types",
     recover_types, _has_view),
    ("register", "Show Report (No Changes)", "List the Swift types, fields and conformances without changing the view",
     show_report_command, _has_view),
    ("register", "Save Type Dump...", "Write the recovered Swift declarations to a text file",
     save_type_dump, _has_view),
    ("register", "Save Type Dump (JSON)...", "Write the recovered Swift types and conformances to a JSON file",
     save_type_dump_json, _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
