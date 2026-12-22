from __future__ import annotations

import binaryninja as bn
import pytest

from swift_recover import bn_adapter as adapter
from swift_recover import plugin
from swift_recover.core.errors import AnalysisCancelled

from bnviews import view_from_fixture
from swiftfixtures import SwiftImageBuilder, zoo


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


def set_bool(name, value):
    bn.Settings().set_bool(plugin._key(name), value)


def test_options_from_settings(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()
    set_bool("createTypes", False)
    set_bool("useDemangler", False)
    options = plugin.Options.from_settings()
    assert not options.create_types and not options.use_demangler and options.name_records
    apply = options.apply_options()
    assert (apply.names, apply.records, apply.types, apply.comments, apply.references) == (True, True, False, True,
                                                                                           True)
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    plugin._register_settings()
    monkeypatch.setattr(bn.Settings, "get_bool", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_registration():
    keys = bn.Settings().keys()
    assert keys == sorted(f"swift_recover.{name}" for name, _props in plugin.SETTINGS)
    assert bn.Settings._schema["swift_recover.showReport"]["ignore"] == ["SettingsProjectScope",
                                                                         "SettingsResourceScope"]


def test_settings_registration_failure_is_logged(monkeypatch):
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_recover_swift_types_applies_and_reports():
    fx = zoo()
    view = view_from_fixture(fx)
    task = plugin.recover_types(view)
    assert task.completed and task.summary.structures == 8 and task.summary.errors == 0
    _view, title, markdown, plaintext = bn.REPORTS[-1]
    assert title == "Swift Metadata Recover: zoo" and "## Changes to the view" in markdown
    assert "| Structures created | 8 |" in markdown and "Structures created: 8" in plaintext
    assert view.get_type_by_name("main.Point") is not None
    assert any("12 Swift types; 8 structures and 1 enumerations created" in t for _l, t, _g in bn.LOG)
    assert task.progress_history[0] == "Swift Metadata Recover: recovering Swift types"
    set_bool("showReport", False)
    plugin.recover_types(view)
    assert len(bn.REPORTS) == 1


def test_show_report_changes_nothing_and_always_reports():
    fx = zoo()
    view = view_from_fixture(fx)
    set_bool("showReport", False)
    task = plugin.show_report_command(view)
    assert task.completed and task.summary is None and bn.REPORTS
    assert view.user_types == {} and view._user_symbols == {} and view.comments == {} and view.mutations == []
    assert "main.Point" in bn.REPORTS[-1][2]


def test_save_type_dump(tmp_path):
    fx = zoo()
    view = view_from_fixture(fx)
    target = tmp_path / "zoo.txt"
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.save_type_dump(view)
    assert task.completed and bn.PROMPTS[-1] == ("get_save_filename_input", (
        "Save the Swift type dump to", "Text files (*.txt)", "zoo.swift-types.txt"))
    text = target.read_text(encoding="utf-8")
    assert text.startswith("// Swift types recovered by swift-recover (12 types)") and b"\r" not in target.read_bytes()
    assert any("Wrote the declarations of 12 Swift types" in t for _l, t, _g in bn.LOG)
    bn.queue_response("get_save_filename_input", None)
    assert plugin.save_type_dump(view) is None
    bn.queue_response("get_save_filename_input", str(tmp_path))
    task = plugin.save_type_dump(view)
    assert not task.completed and any(level == "error" and "Could not write" in t for level, t, _g in bn.LOG)


def test_save_type_dump_without_swift(tmp_path):
    view = bn.BinaryView(b"\x00" * 64, start=0x1000)
    bn.queue_response("get_save_filename_input", str(tmp_path / "none.txt"))
    task = plugin.save_type_dump(view)
    assert not task.completed and not (tmp_path / "none.txt").exists()
    assert any("No Swift 5 reflection metadata found" in t for _l, t, _g in bn.LOG)


def test_views_without_swift_metadata():
    view = bn.BinaryView(b"\x00" * 64, start=0x1000)
    task = plugin.recover_types(view)
    assert task.completed and "nor __start_swift5_*" in [t for _l, t, _g in bn.LOG][-1]
    assert "No Swift 5 reflection metadata found" in bn.REPORTS[-1][2] and view.mutations == []
    legacy = bn.BinaryView(b"\x00" * 64, start=0x1000, sections=[bn.Section("__swift3_typeref", 0x1000, 8)])
    plugin.recover_types(legacy)
    assert "before 5 (__swift3_typeref), which is not supported" in [t for _l, t, _g in bn.LOG][-1]
    empty = bn.BinaryView(b"\x00" * 64, start=0x1000, sections=[bn.Section("__swift5_types", 0x1000, 0)])
    plugin.recover_types(empty)
    assert [t for _l, t, _g in bn.LOG][-1].endswith("nothing was changed.")
    set_bool("showReport", False)
    count = len(bn.REPORTS)
    plugin.recover_types(view)
    assert len(bn.REPORTS) == count


def test_analysis_and_demangled_names_are_cached_until_the_layout_changes():
    fx = zoo()
    view = view_from_fixture(fx)
    bn.DEMANGLED["$sxD"] = "T"
    first = plugin.show_report_command(view)
    assert first.display == {"x": "T"} and bn.DEMANGLE_CALLS == ["$sxD"]
    second = plugin.show_report_command(view)
    assert second.analysis is first.analysis and bn.DEMANGLE_CALLS == ["$sxD"]
    assert plugin.cached_analysis(view) is first.analysis
    view._segments.append(bn.Segment(view.end + 0x1000, 0x10))
    assert plugin.cached_analysis(view) is None
    third = plugin.show_report_command(view)
    assert third.analysis is not first.analysis
    set_bool("useDemangler", False)
    fourth = plugin.show_report_command(view)
    assert fourth.display == {} and fourth.analysis is third.analysis


def test_session_cache_problems_are_ignored():
    class NoSession(bn.BinaryView):
        session_data = None

    fx = zoo()
    view = view_from_fixture(fx)
    plain = NoSession(bytes(view._data), start=view.start, segments=view.segments,
                      sections=list(view.sections.values()), view_type="Mach-O")
    task = plugin.show_report_command(plain)
    assert task.completed and plugin.cached_analysis(plain) is None

    class ReadOnly(dict):
        def __setitem__(self, key, value):
            raise RuntimeError("read-only")

    class Locked(bn.BinaryView):
        @property
        def session_data(self):
            return ReadOnly()

    locked = Locked(bytes(view._data), start=view.start, segments=view.segments,
                    sections=list(view.sections.values()), view_type="Mach-O")
    assert plugin.show_report_command(locked).completed
    assert any("could not cache the analysis" in t for _l, t, _g in bn.LOG)


def test_only_one_task_per_view():
    fx = zoo()
    view = view_from_fixture(fx)
    plugin._RUNNING.add(plugin._view_key(view))
    bn.STATE["ui"] = True
    assert plugin.recover_types(view) is None
    assert "already running" in bn.MESSAGES[-1][1]
    assert bn.RUNNING_TASKS == []  # a refused command leaves no task in the status bar
    bn.queue_response("get_save_filename_input", "unused.txt")
    assert plugin.show_report_command(view) is None and plugin.save_type_dump(view) is None
    assert bn.RUNNING_TASKS == []
    plugin._RUNNING.clear()
    assert plugin.recover_types(view).completed and plugin._RUNNING == set() and bn.RUNNING_TASKS == []


def test_a_task_made_in_advance_and_refused_is_finished():
    view = view_from_fixture(zoo())
    plugin._RUNNING.add(plugin._view_key(view))
    task = plugin.RecoverTask(view, apply=True)
    assert bn.RUNNING_TASKS == [task]
    assert plugin._launch(view, task) is None and task.finished and bn.RUNNING_TASKS == []


def test_failures_are_logged_not_raised(monkeypatch):
    view = view_from_fixture(zoo())
    monkeypatch.setattr(plugin, "analyze", lambda *a, **k: 1 / 0)
    bn.STATE["ui"] = True
    task = plugin.recover_types(view)
    assert not task.completed and any(level == "error" and "RecoverTask failed" in t for level, t, _g in bn.LOG)
    assert bn.MESSAGES[-1][1] == "The command failed; the details are in the log."
    assert plugin._RUNNING == set()


def test_cancellation_is_logged(monkeypatch):
    view = view_from_fixture(zoo())

    def cancelled(*args, **kwargs):
        raise AnalysisCancelled("stop")

    monkeypatch.setattr(plugin, "analyze", cancelled)
    task = plugin.recover_types(view)
    assert not task.completed and ("warn", "cancelled", "Swift Metadata Recover") in bn.LOG
    monkeypatch.undo()
    monkeypatch.setattr(plugin.RecoverTask, "_cancelled", lambda self: True)
    assert not plugin.recover_types(view).completed


def test_cancelled_before_applying(monkeypatch):
    view = view_from_fixture(zoo())
    assert plugin.show_report_command(view).completed  # the analysis is cached now
    monkeypatch.setattr(plugin.RecoverTask, "_cancelled", lambda self: True)
    task = plugin.recover_types(view)
    assert not task.completed and task.summary is None and view.mutations == []
    assert ("warn", "cancelled", "Swift Metadata Recover") in bn.LOG


def test_cancel_during_apply_reverts(monkeypatch):
    view = view_from_fixture(zoo())
    real = adapter.apply_analysis

    def apply(*args, **kwargs):
        kwargs["cancelled"] = lambda: True
        return real(*args, **kwargs)

    monkeypatch.setattr(adapter, "apply_analysis", apply)
    task = plugin.recover_types(view)
    assert task.summary.cancelled and not task.completed and view.user_types == {}


def test_launch_releases_the_guard_when_start_fails(monkeypatch):
    view = view_from_fixture(zoo())
    monkeypatch.setattr(plugin.RecoverTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, plugin.RecoverTask(view, apply=True))
    assert plugin._RUNNING == set()
    assert bn.RUNNING_TASKS == []  # the task that never started is finished, not left in the status bar
    with pytest.raises(ZeroDivisionError):
        plugin.recover_types(view)
    assert plugin._RUNNING == set() and bn.RUNNING_TASKS == []


def test_launch_releases_the_guard_when_the_task_cannot_be_made():
    view = view_from_fixture(zoo())

    def broken():
        raise RuntimeError("cannot make the task")

    with pytest.raises(RuntimeError):
        plugin._launch(view, broken)
    assert plugin._RUNNING == set() and bn.RUNNING_TASKS == []


def test_plan_and_reports_poll_for_cancellation(monkeypatch):
    view = view_from_fixture(zoo())
    seen = []

    def tick_factory(should_cancel, message="analysis cancelled", interval=0.0):
        def tick():
            seen.append(1)
            if should_cancel():
                raise AnalysisCancelled(message)
        return tick

    monkeypatch.setattr(plugin, "cancel_poll", tick_factory)
    assert plugin.show_report_command(view).completed and seen
    real = plugin.markdown_report
    state = {"cancel": False}

    def report(*args, **kwargs):
        state["cancel"] = True
        return real(*args, **kwargs)

    monkeypatch.setattr(plugin, "markdown_report", report)
    monkeypatch.setattr(plugin.RecoverTask, "_cancelled", lambda self: state["cancel"])
    task = plugin.show_report_command(view)
    assert not task.completed and ("warn", "cancelled", "Swift Metadata Recover") in bn.LOG


def test_commands_and_wrappers():
    assert [name for _m, name, *_rest in plugin.COMMANDS] == ["Recover Swift Types", "Show Report (No Changes)",
                                                             "Save Type Dump...", "Save Type Dump (JSON)..."]
    for command in (plugin.recover_types, plugin.show_report_command, plugin.save_type_dump,
                    plugin.save_type_dump_json):
        with pytest.raises(ValueError):
            command(None)
    bn.STATE["ui"] = True
    wrapped = plugin._safe(plugin.recover_types)
    assert wrapped(None) is None and bn.MESSAGES[-1][1] == "Recover Swift Types needs a view"
    check = plugin._safe_check(lambda bv: 1 / 0)
    assert check(object()) is False and plugin._safe_check(plugin._has_view)(None) is False


def test_register_survives_a_settings_failure(monkeypatch):
    monkeypatch.setattr(plugin, "_REGISTERED", False)
    monkeypatch.setattr(plugin, "_register_settings", lambda: 1 / 0)
    plugin.register()
    assert len(bn.PluginCommand.registered) == 4
    assert any("the settings could not be registered" in t for _l, t, _g in bn.LOG)


def test_file_names_and_view_keys():
    view = bn.BinaryView(b"", filename="C:\\samples\\app.bin")
    assert plugin._file_name(view) == "app.bin" and plugin._file_name(object()) == "view"
    assert plugin._view_key(view) == ("session", view.file.session_id)
    other = object()
    assert plugin._view_key(other) == ("object", id(other))


def test_32_bit_elf_view_end_to_end():
    fx = zoo(ptrsize=4, fmt="elf")
    view = view_from_fixture(fx)
    task = plugin.recover_types(view)
    assert task.completed and task.analysis.objc_interop is False and task.summary.structures == 8
    assert view.get_type_by_name("main.Animal").width == 24


def test_elf_without_sections_uses_the_start_stop_symbols():
    b = SwiftImageBuilder(fmt="elf")
    main = b.module("m")
    desc = b.struct("m.T", main, [("a", [b"Si"], 0)])
    b.value_metadata("m.T", desc, b.extern("$sBi64_WV"), [0])
    fx = b.build()
    start, end = next((s, e) for n, s, e in fx.sections if n == "swift5_type_metadata")
    fstart, fend = next((s, e) for n, s, e in fx.sections if n == "swift5_fieldmd")
    view = view_from_fixture(fx, sections=False)
    for name, address in (("__start_swift5_type_metadata", start), ("__stop_swift5_type_metadata", end),
                          ("__start_swift5_fieldmd", fstart), ("__stop_swift5_fieldmd", fend)):
        view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, address, name))
    task = plugin.recover_types(view)
    assert task.completed and [t.full_name for t in task.analysis.types] == ["m.T"]
    assert view.get_type_by_name("m.T").width == 8


def test_an_analysis_of_a_layout_that_changed_while_it_ran_is_not_kept(monkeypatch):
    """The cache key is the layout the analysis read: a section added while it runs leaves nothing cached (the
    stale analysis was kept under the new layout before)."""
    fx = zoo()
    view = view_from_fixture(fx)
    real = plugin.analyze

    def analyze(*args, **kwargs):
        progress = kwargs["progress"]

        def changing(text):
            view._sections["__extra"] = bn.Section("__extra", view.end, 0x10)
            progress(text)

        kwargs["progress"] = changing
        return real(*args, **kwargs)

    monkeypatch.setattr(plugin, "analyze", analyze)
    task = plugin.show_report_command(view)
    assert task.completed and task.analysis is not None and plugin.cached_analysis(view) is None
    assert "main.Point" in bn.REPORTS[-1][2]  # the command itself still used its analysis
    monkeypatch.setattr(plugin, "analyze", real)
    again = plugin.show_report_command(view)
    assert again.analysis is not task.analysis and plugin.cached_analysis(view) is again.analysis


def test_names_for_the_demangler_poll_for_cancellation(monkeypatch):
    """The step between the analysis and the demangler polls Cancel (it could run for minutes before)."""
    view = view_from_fixture(zoo())
    state = {"collecting": False}

    def tick_factory(should_cancel, message="analysis cancelled", interval=0.0):
        def tick():
            if state["collecting"]:
                raise AnalysisCancelled(message)
        return tick

    real = plugin.pure_names

    def collecting(analysis, *args, **kwargs):
        state["collecting"] = True
        try:
            return real(analysis, *args, **kwargs)
        finally:
            state["collecting"] = False

    monkeypatch.setattr(plugin, "cancel_poll", tick_factory)
    monkeypatch.setattr(plugin, "pure_names", collecting)
    task = plugin.show_report_command(view)
    assert not task.completed and ("warn", "cancelled", "Swift Metadata Recover") in bn.LOG
    assert bn.DEMANGLE_CALLS == [] and bn.REPORTS == []


def test_names_left_out_of_the_demangler_are_warned_about(monkeypatch):
    view = view_from_fixture(zoo())
    real = plugin.pure_names

    def capped(analysis, *args, **kwargs):
        return real(analysis, 0, **kwargs)   # the zoo has one name for the demangler: it is past this cap

    monkeypatch.setattr(plugin, "pure_names", capped)
    task = plugin.show_report_command(view)
    assert task.completed and any("type names need the demangler" in w for w in task.analysis.warnings)
    assert "type names need the demangler" in bn.REPORTS[-1][2]
    assert any(level == "warn" and "type names need the demangler" in t for level, t, _g in bn.LOG)


def test_pe_coff_swift_sections_are_named_as_unsupported():
    view = bn.BinaryView(b"\x00" * 64, start=0x1000, sections=[bn.Section(".text", 0x1000, 0x10),
                                                               bn.Section(".sw5tymd", 0x1010, 8),
                                                               bn.Section(".sw5flmd", 0x1018, 8)])
    task = plugin.recover_types(view)
    last = [t for _l, t, _g in bn.LOG][-1]
    assert task.completed and view.mutations == []
    assert "has Swift metadata in PE/COFF sections (" in last and "), which is not supported" in last
    assert ".sw5tymd" in last and ".sw5flmd" in last and "nor __start_swift5_*" not in last
    assert "PE/COFF sections (" in bn.REPORTS[-1][3] and "); that format is not supported" in bn.REPORTS[-1][3]


def test_save_type_dump_json(tmp_path):
    import json

    fx = zoo()
    view = view_from_fixture(fx)
    target = tmp_path / "zoo.json"
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.save_type_dump_json(view)
    assert isinstance(task, plugin.JsonDumpTask) and task.completed
    assert bn.PROMPTS[-1] == ("get_save_filename_input", (
        "Save the Swift type dump (JSON) to", "JSON files (*.json)", "zoo.swift-types.json"))
    assert task.progress_history[0] == "Swift Metadata Recover: writing the JSON type dump"
    assert "Swift Metadata Recover: Writing the JSON type dump" in task.progress_history
    raw = target.read_bytes()
    assert b"\r" not in raw and raw.isascii()
    data = json.loads(raw.decode("ascii"))
    assert data["format"] == "swift-recover-types" and len(data["types"]) == 12
    assert any("Wrote the JSON type dump of 12 Swift types" in t for _l, t, _g in bn.LOG)
    assert view.mutations == []
    bn.queue_response("get_save_filename_input", None)
    assert plugin.save_type_dump_json(view) is None
    bn.queue_response("get_save_filename_input", str(tmp_path))
    task = plugin.save_type_dump_json(view)
    assert not task.completed and any(level == "error" and "Could not write" in t for level, t, _g in bn.LOG)


def test_save_type_dump_json_without_swift(tmp_path):
    view = bn.BinaryView(b"\x00" * 64, start=0x1000)
    bn.queue_response("get_save_filename_input", str(tmp_path / "none.json"))
    task = plugin.save_type_dump_json(view)
    assert not task.completed and not (tmp_path / "none.json").exists()
    assert any("No Swift 5 reflection metadata found" in t for _l, t, _g in bn.LOG)


def test_save_type_dump_json_polls_for_cancellation(monkeypatch, tmp_path):
    view = view_from_fixture(zoo())
    assert plugin.show_report_command(view).completed  # the analysis is cached now
    state = {"cancel": False}

    def tick_factory(should_cancel, message="analysis cancelled", interval=0.0):
        def tick():
            if should_cancel():
                raise AnalysisCancelled(message)
        return tick

    real = plugin.type_dump_json

    def rendering(*args, **kwargs):
        state["cancel"] = True
        return real(*args, **kwargs)

    monkeypatch.setattr(plugin, "cancel_poll", tick_factory)
    monkeypatch.setattr(plugin, "type_dump_json", rendering)
    monkeypatch.setattr(plugin.JsonDumpTask, "_cancelled", lambda self: state["cancel"])
    target = tmp_path / "zoo.json"
    bn.queue_response("get_save_filename_input", str(target))
    task = plugin.save_type_dump_json(view)
    assert not task.completed and not target.exists()
    assert ("warn", "cancelled", "Swift Metadata Recover") in bn.LOG
