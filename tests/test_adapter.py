from __future__ import annotations

import hashlib

import binaryninja as bn
import pytest

from swift_recover import bn_adapter as adapter
from swift_recover.core.errors import AnalysisCancelled
from swift_recover.core.recover import analyze
from swift_recover.core.report import COMMENT_PREFIX, symbol_name
from swift_recover.core.sections import locate
from swift_recover.core.structs import EnumPlan, MemberPlan, StructPlan, TypePlan, plan_types

from bnviews import view_from_fixture
from swiftfixtures import SwiftImageBuilder, zoo


def analysis_of(view):
    names, symbols = adapter.symbol_names(view)
    image = adapter.image_from_view(view, names)
    return image, analyze(image, locate(adapter.section_list(view), symbols), objc_interop=adapter.objc_interop(view))


# --------------------------------------------------------------------------- view -> core inputs


def test_image_from_view_reads_file_data_without_code_or_zero_fill():
    fx = zoo()
    view = view_from_fixture(fx)
    image = adapter.image_from_view(view)
    code = next(s for s in fx.sections if s[0] == "__text")
    assert not image.mapped(code[1]) and image.mapped(fx.addr("desc:main.Point"))
    assert not image.mapped(min(fx.externs.values()))
    text = next(r for r in image.regions if r.start <= fx.addr("desc:main.Point") < r.end)
    assert text.executable and not text.scan and not text.writable
    data = next(r for r in image.regions if r.start <= fx.addr("meta:main.Point") < r.end)
    assert data.writable and data.scan
    assert image.ptrsize == 8 and not image.big_endian


def test_image_from_view_chunks_caps_and_cancels(monkeypatch):
    fx = zoo()
    view = view_from_fixture(fx)
    monkeypatch.setattr(adapter, "READ_CHUNK", 64)
    image = adapter.image_from_view(view)
    assert image.size == adapter.image_from_view(view_from_fixture(fx)).size
    assert all(length <= 64 for _addr, length in view.reads)
    exact = adapter.image_from_view(view_from_fixture(fx), max_bytes=image.size)
    assert exact.size == image.size and not any("only the first part" in t for _l, t, _g in bn.LOG)
    capped = adapter.image_from_view(view_from_fixture(fx), max_bytes=100)
    assert capped.size == 100 and any("only the first part" in t for _l, t, _g in bn.LOG)
    calls = []
    with pytest.raises(AnalysisCancelled):
        adapter.image_from_view(view_from_fixture(fx), cancelled=lambda: calls.append(1) or len(calls) > 2)


def test_image_from_view_without_segments_and_with_odd_ones():
    view = bn.BinaryView(b"\x01" * 32, start=0x4000, segments=[])
    image = adapter.image_from_view(view)
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x4000, 32)]
    view = bn.BinaryView(b"\x01" * 64, start=0x4000, segments=[
        bn.Segment(0x4000, 16, bn.SegmentFlag.SegmentWritable),          # not readable
        bn.Segment(0x4010, 16, bn.SegmentFlag.SegmentReadable, data_length=8),
        bn.Segment(0x4030, 0x40, bn.SegmentFlag.SegmentReadable)])        # the view ends early: a short read
    image = adapter.image_from_view(view)
    assert [(r.start, len(r.data)) for r in image.regions] == [(0x4010, 8), (0x4030, 16)]


def test_view_arch_and_objc_interop():
    view = bn.BinaryView(b"", arch=bn.Architecture("ppc", 4, bn.Endianness.BigEndian), view_type="ELF")
    assert adapter.view_arch(view) == (4, True) and adapter.objc_interop(view) is False
    assert adapter.objc_interop(bn.BinaryView(b"", view_type="Mach-O")) is True
    assert adapter.objc_interop(bn.BinaryView(b"", view_type="PE")) is None

    class Odd:
        address_size = 3
        arch = None

    assert adapter.view_arch(Odd()) == (8, False)


def test_symbol_names_filters_and_polls():
    fx = zoo()
    view = view_from_fixture(fx)
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.FunctionSymbol, 0x100000000, "_main"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x100000010, "__start_swift5_fieldmd"))
    names, listed = adapter.symbol_names(view)
    assert names[fx.externs["$sSQMp"]] == "_$sSQMp" and "_main" not in names.values()
    assert ("__start_swift5_fieldmd", 0x100000010) in listed
    assert any(n.startswith("_OBJC_CLASS_$_") for n in names.values())
    with pytest.raises(AnalysisCancelled):
        adapter.symbol_names(view, lambda: True)

    class Broken(bn.BinaryView):
        def get_symbols(self, start=None, length=None, namespace=None):
            raise RuntimeError("no symbols")

    assert adapter.symbol_names(Broken(b"")) == ({}, [])
    assert adapter.symbol_names(object()) == ({}, [])


def test_symbol_names_are_listed_per_window_and_long_names_skipped(monkeypatch):
    fx = zoo()
    view = view_from_fixture(fx)
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, fx.addr("desc:main.Point"),
                                          "$s" + "x" * (adapter.MAX_SYMBOL_NAME + 10)))
    calls = []
    real = bn.BinaryView.get_symbols

    def counting(self, start=None, length=None, namespace=None):
        calls.append((start, length))
        return real(self, start, length, namespace)

    monkeypatch.setattr(bn.BinaryView, "get_symbols", counting)
    monkeypatch.setattr(adapter, "SYMBOL_WINDOW", 0x1000)
    names, listed = adapter.symbol_names(view)
    assert all(start is not None for start, _length in calls) and len(calls) > 3
    assert fx.addr("desc:main.Point") not in names and names[fx.externs["$sSQMp"]] == "_$sSQMp"
    assert len(listed) == len(set(listed))
    asked = []
    with pytest.raises(AnalysisCancelled):
        adapter.symbol_names(view, lambda: asked.append(1) or len(asked) > 2)
    windows = adapter._symbol_windows(view)
    assert windows == sorted(windows) and all(0 < length <= 0x1000 for _start, length in windows)
    empty = bn.BinaryView(b"", segments=[])
    assert adapter._symbol_windows(empty) == [] and adapter.symbol_names(empty) == ({}, [])

    class Odd:
        segments = [object()]
        sections = {}

        def get_symbols(self, start=None, length=None):
            assert start is None
            return [bn.CoreSymbol(bn.SymbolType.DataSymbol, 0x10, "$s4main1TVMn")]

    assert adapter.symbol_names(Odd()) == ({0x10: "$s4main1TVMn"}, [("$s4main1TVMn", 0x10)])


def test_image_regions_use_the_buffer_they_were_read_into():
    fx = zoo()
    view = view_from_fixture(fx)
    image = adapter.image_from_view(view)
    assert all(isinstance(region.data, bytearray) for region in image.regions)
    text = next(r for r in image.regions if r.start <= fx.addr("desc:main.Point") < r.end)
    assert bytes(text.data) == bytes(view.read(text.start, len(text.data)))


def test_section_list():
    fx = zoo()
    assert sorted(adapter.section_list(view_from_fixture(fx))) == sorted(fx.sections)
    assert adapter.section_list(object()) == []


# --------------------------------------------------------------------------- demangler


def test_demangle_names_through_the_swift_demangler():
    view = view_from_fixture(zoo())
    bn.DEMANGLED["$sAA1D"] = "main.Thing"
    bn.DEMANGLED["$sAA2D"] = None
    bn.DEMANGLED["$sAA3D"] = "$sAA3"
    bn.DEMANGLED["$sAA4D"] = lambda name: (None, bn.QualifiedName(["Tuple.Result"]))
    bn.DEMANGLED["$sAA5D"] = lambda name: ("no name",)
    bn.DEMANGLED["$sAA6D"] = ValueError("bad name")
    found = adapter.demangle_names(view, ["AA1", "AA2", "AA3", "AA4", "AA5", "AA6", "AA7"])
    assert found == {"AA1": "main.Thing", "AA4": "Tuple.Result"}
    assert bn.DEMANGLE_CALLS == [f"$sAA{i}D" for i in range(1, 8)]
    assert any("failed on 'AA6'" in t for _l, t, _g in bn.LOG)
    assert adapter.demangle_names(view, []) == {}
    with pytest.raises(AnalysisCancelled):
        adapter.demangle_names(view, ["AA1"], lambda: True)


def test_demangle_names_falls_back_to_the_type_when_the_name_is_empty():
    view = view_from_fixture(zoo())
    string = bn.Type.named_type_reference(bn.NamedTypeReferenceClass.StructNamedTypeClass, "Swift.String")
    bn.DEMANGLED["$sSaySSGD"] = lambda name: bn.DemangleResult(string, bn.QualifiedName([]))
    bn.DEMANGLED["$sAA1D"] = lambda name: bn.DemangleResult(bn.Type.int(8), bn.QualifiedName([]))
    bn.DEMANGLED["$sAA2D"] = lambda name: bn.DemangleResult(None, bn.QualifiedName([]))
    found = adapter.demangle_names(view, ["SaySSG", "AA1", "AA2"])
    assert found == {"SaySSG": "Swift.String", "AA1": "int64_t"}


def test_demangle_names_stops_after_repeated_failures():
    view = view_from_fixture(zoo())
    for index in range(150):
        bn.DEMANGLED[f"$sN{index}D"] = RuntimeError("broken")
    assert adapter.demangle_names(view, [f"N{index}" for index in range(150)]) == {}
    assert len(bn.DEMANGLE_CALLS) == 100 and any("keeps failing" in t for _l, t, _g in bn.LOG)


def test_demangle_names_without_a_demangler(monkeypatch):
    view = view_from_fixture(zoo())
    bn.STATE["demangler"] = False
    assert adapter.demangle_names(view, ["AA1"]) == {}
    bn.STATE["demangler"] = True
    monkeypatch.setattr(bn.DemanglerConfig, "for_binary_view", classmethod(lambda cls, view: 1 / 0))
    assert adapter.demangle_names(view, ["AA1"]) == {}
    monkeypatch.delattr(bn, "Demangler")
    assert adapter.demangle_names(view, ["AA1"]) == {}
    assert any("no Demangler API" in t for _l, t, _g in bn.LOG)


# --------------------------------------------------------------------------- applying


def applied(fx=None, options=adapter.ApplyOptions(), display=None, view=None, **kwargs):
    fx = fx or zoo()
    view = view or view_from_fixture(fx)
    _image, analysis = analysis_of(view)
    summary = adapter.apply_analysis(view, analysis, options, display, **kwargs)
    return fx, view, analysis, summary


def test_apply_everything_in_one_undo_step():
    fx, view, analysis, summary = applied()
    assert view.undo_groups == 1 and summary.errors == 0 and not summary.cancelled
    point = fx.addr("desc:main.Point")
    assert view.get_symbol_at(point).name == "nominal type descriptor for main.Point"
    accessor = view.get_symbol_at(analysis.type_at(point).descriptor.access_function)
    assert accessor.type == bn.SymbolType.FunctionSymbol and accessor.name == "type metadata accessor for main.Point"
    assert view.get_symbol_at(fx.addr("meta:main.Point")).name == "type metadata for main.Point"
    assert view.get_symbol_at(fx.addr("vwt:main.Direction")).name == "value witness table for main.Direction"
    assert view.get_symbol_at(fx.addr("desc:main")).name == "module descriptor main"
    assert view.get_symbol_at(fx.addr("desc:main.Container")).name == "protocol descriptor for main.Container"
    assert view.get_symbol_at(fx.addr("fields:main.Point")).name == "reflection metadata field descriptor main.Point"
    assert view.get_symbol_at(fx.addr("fields:CGPoint")).name == \
        "reflection metadata field descriptor CGPoint"
    conformance = analysis.conformances[0].conformance
    assert view.get_symbol_at(conformance.address).name == \
        "protocol conformance descriptor for main.Point : Swift.Equatable"
    assert view.get_symbol_at(conformance.witness_table).name == \
        "protocol witness table for main.Point : Swift.Equatable"
    box = analysis.conformances[-1].conformance
    assert view.get_symbol_at(box.witness_table).name.startswith("protocol witness table pattern for main.Box")
    assert view.get_symbol_at(analysis.assoc_types[0].descriptor.address).name == \
        "reflection metadata associated type descriptor main.Point : main.Container"
    assert view.bulk_calls == 1 and view.symbols_in_bulk == summary.symbols
    assert str(view.get_data_var_at(point).type) == "struct swift_struct_descriptor"
    assert str(view.get_data_var_at(fx.addr("desc:main.Dog")).type) == "struct swift_class_descriptor"
    assert str(view.get_data_var_at(fx.addr("meta:main.Point")).type) == "struct swift_value_metadata"
    types_start = next(s for n, s, _e in fx.sections if n == "__swift5_types")
    assert str(view.get_data_var_at(types_start).type) == "int32_t[0xd]"
    assert summary.references == len(analysis.references) and len(view.data_refs) == summary.references
    assert view.get_comment_at(point).startswith(f"{COMMENT_PREFIX} struct main.Point")
    point_type = view.get_type_by_name("main.Point")
    assert point_type.width == 16 and point_type.members == [(0, "x", "int64_t"), (8, "y", "int64_t")]
    assert view.get_type_by_name("main.Dog").members[0] == (0, "super", "class main.Animal")
    assert view.get_type_by_name("main.Dog").variant == bn.StructureVariant.ClassStructureType
    assert view.get_type_by_name("main.Direction").members == [(0, "north"), (1, "south"), (2, "east"), (3, "west")]
    assert view.type_batches == [9] and (summary.structures, summary.enumerations) == (8, 1)
    state = adapter.load_state(view)
    assert state["types"] == 12 and "main.Point" in state["types_created"]
    rows = dict(summary.rows())
    assert rows["Structures created"] == "8" and rows["Symbols defined"] == str(summary.symbols)


def test_settings_turn_each_part_off():
    _fx, view, _analysis, summary = applied(options=adapter.ApplyOptions(False, False, False, False, False))
    assert summary.symbols == summary.data_vars == summary.references == summary.comments == 0
    assert view.user_types == {} and view.data_refs == [] and view.comments == {}
    assert adapter.load_state(view)["types_created"] == []
    rows = dict(summary.rows(adapter.ApplyOptions(False, False, False, False, False)))
    assert list(rows) == ["Errors (see the log; the first 20 are listed)"]
    _fx, view, _analysis, summary = applied(options=adapter.ApplyOptions(names=False, types=False))
    assert summary.symbols == 0 and summary.data_vars > 0 and summary.structures == 0


def test_existing_names_and_user_data_are_kept():
    fx = zoo()
    view = view_from_fixture(fx)
    point = fx.addr("desc:main.Point")
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, point, "my_point"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, fx.addr("desc:main.Dog"), "_$s4main3DogCMn"))
    view.define_auto_symbol(bn.CoreSymbol(bn.SymbolType.DataSymbol, fx.addr("desc:main.Animal"), "data_100002028"))
    view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, fx.addr("desc:main.Widget"),
                                      "nominal type descriptor for main.Widget"))
    view.define_user_data_var(fx.addr("desc:main.Outer"), bn.Type.int(4))
    view.comments[point] = f"mine\n{COMMENT_PREFIX} stale line"
    _fx, view, _analysis, summary = applied(fx, view=view)
    assert view.get_symbol_at(point).name == "my_point"
    assert view.get_symbol_at(fx.addr("desc:main.Dog")).name == "_$s4main3DogCMn"
    assert view.get_symbol_at(fx.addr("desc:main.Animal")).name == "nominal type descriptor for main.Animal"
    assert summary.names_kept == 2 and summary.names_unchanged == 1 and summary.data_kept == 1
    assert str(view.get_data_var_at(fx.addr("desc:main.Outer")).type) == "int32_t"
    comment = view.get_comment_at(point)
    assert comment.startswith("mine\n[swift-recover] struct main.Point") and "stale line" not in comment


def test_types_replace_only_placeholders_and_our_own():
    fx = zoo()
    view = view_from_fixture(fx)
    view.user_types[bn.QualifiedName("main.Point")] = bn.Type("struct", 0, "struct")          # empty placeholder
    view.user_types[bn.QualifiedName("main.Animal")] = bn.Type("void", 0, "void")             # void typedef
    view.user_types[bn.QualifiedName("main.Dog")] = bn.Type("struct", 8, "struct", [(0, "mine", "int64_t")])
    view.user_types[bn.QualifiedName("main.Outer")] = bn.Type("primitive", 4, "int32_t")
    _fx, view, _analysis, summary = applied(fx, view=view)
    assert view.get_type_by_name("main.Point").width == 16 and view.get_type_by_name("main.Animal").width == 40
    assert view.get_type_by_name("main.Dog").members == [(0, "mine", "int64_t")]
    assert view.get_type_by_name("main.Outer").kind == "primitive"
    assert summary.types_kept == 2 and summary.structures == 6
    state = adapter.load_state(view)
    assert set(state["type_fingerprints"]) == set(state["types_created"]) and "main.Point" in state["types_created"]
    # A type this plugin created and the user changed since is the user's now: it is kept, not replaced.
    view.user_types[bn.QualifiedName("main.Point")] = bn.Type("struct", 8, "struct", [(0, "edited", "int64_t")])
    _fx, view, _analysis, again = applied(fx, view=view)
    assert view.get_type_by_name("main.Point").members == [(0, "edited", "int64_t")]
    assert again.types_kept == 3 and "main.Point" not in adapter.load_state(view)["types_created"]
    # A type this plugin created and nobody changed is still replaced on the next run.
    assert view.get_type_by_name("main.Animal").width == 40
    _fx, view, _analysis, third = applied(fx, view=view)
    assert third.types_kept == 3 and third.structures == 5


def test_a_type_defined_under_one_of_our_names_after_an_undo_is_kept():
    fx, view, _analysis, _summary = applied()
    stored = adapter.load_state(view)
    # Undo removes the types, but the stored summary (outside the undo step) still names them.
    view.user_types.clear()
    view.user_types[bn.QualifiedName("main.Point")] = bn.Type("struct", 4, "struct", [(0, "mine", "int32_t")])
    assert adapter.load_state(view) == stored
    _fx, view, _analysis, again = applied(fx, view=view)
    assert view.get_type_by_name("main.Point").members == [(0, "mine", "int32_t")] and again.types_kept == 1


def test_state_without_fingerprints_owns_nothing_but_placeholders():
    fx = zoo()
    view = view_from_fixture(fx)
    view.store_metadata(adapter.METADATA_KEY, {"format": "swift-recover", "version": 1,
                                               "types_created": ["main.Point", "main.Animal"]})
    view.user_types[bn.QualifiedName("main.Point")] = bn.Type("struct", 8, "struct", [(0, "old", "int64_t")])
    _fx, view, _analysis, summary = applied(fx, view=view)
    assert view.get_type_by_name("main.Point").members == [(0, "old", "int64_t")] and summary.types_kept == 1
    assert view.get_type_by_name("main.Animal").width == 40


def test_edited_record_types_are_kept():
    fx, view, _analysis, first = applied()
    assert first.record_types > 10 and first.record_types_kept == 0
    edited = bn.Type("struct", 8, "struct", [(0, "mine", "uint64_t")])
    view.user_types[bn.QualifiedName("swift_field_record")] = edited
    _fx, view, _analysis, second = applied(fx, view=view)
    assert view.get_type_by_name("swift_field_record") is edited
    assert second.record_types_kept == 1 and second.record_types == first.record_types - 1
    assert dict(second.rows())["swift_* record types changed by the user and kept"] == "1"


def test_long_type_names_stay_ours():
    """A type name longer than the report's display limit is stored exactly, so a second run still replaces it."""
    b = SwiftImageBuilder()
    main = b.module("m")
    long_name = "L" * 300
    desc = b.struct(f"m.{long_name}", main, [("a", [b"Si"], 0)])
    b.value_metadata("m.long", desc, b.extern("$sBi64_WV"), [0])
    fx = b.build()
    _fx, view, _analysis, first = applied(fx)
    assert first.structures == 1 and adapter.load_state(view)["types_created"] == [f"m.{long_name}"]
    _fx, view, _analysis, second = applied(fx, view=view)
    assert second.structures == 1 and second.types_kept == 0


def test_cancelling_while_preparing_changes_nothing(monkeypatch):
    def tick_factory(should_cancel, message="", interval=0.0):
        def tick():
            raise AnalysisCancelled(message)
        return tick

    monkeypatch.setattr(adapter, "cancel_poll", tick_factory)
    fx, view, _analysis, summary = applied(cancelled=lambda: True)
    assert summary.cancelled and not summary.reverted and view.mutations == [] and view.undo_groups == 0
    assert any("cancelled before any change was made" in t for _l, t, _g in bn.LOG)


def test_built_types_are_checked_against_the_plan(monkeypatch):
    """Binary Ninja's builders do not refuse a bad plan (a member past the end grows the width): the adapter does."""
    bad = StructPlan("m.Bad", 0x1000, "class", 32, (MemberPlan(24, "tail", "x", ("bytes", 24)),))
    with pytest.raises(ValueError, match="48 bytes"):
        adapter._structure(bad, 8)
    overlapping = StructPlan("m.Overlap", 0x1000, "struct", 16, (MemberPlan(0, "a", "x", ("int", 8, True)),
                                                                 MemberPlan(4, "b", "x", ("int", 8, True))))
    with pytest.raises(ValueError, match="1 members"):
        adapter._structure(overlapping, 8)
    good = StructPlan("m.Good", 0x1000, "struct", 16, (MemberPlan(0, "a", "x", ("int", 8, True)),))
    assert adapter._structure(good, 8).width == 16
    builder = bn.StructureBuilder.create(width=8)
    builder.add_member_at_offset("x", bn.Type.int(4), 6)
    assert builder.immutable_copy().width == 10  # what the real builder does, too
    assert adapter._enumeration(EnumPlan("m.E", 0x1000, 1, (("a", 0), ("b", 1)))).width == 1
    with monkeypatch.context() as patch:
        patch.setattr(bn.EnumerationBuilder, "append", lambda self, name, value=None: self)
        with pytest.raises(ValueError, match="enumeration would be 1 bytes with 0 members"):
            adapter._enumeration(EnumPlan("m.E", 0x1000, 1, (("a", 0), ("b", 1))))
    fx = zoo()
    view = view_from_fixture(fx)
    _image, analysis = analysis_of(view)
    plan = plan_types(analysis)
    broken = plan._replace(structs=tuple(s._replace(width=s.width - 1) if s.name == "main.Point" else s
                                         for s in plan.structs))
    summary = adapter.apply_analysis(view, analysis, plan=broken)
    assert summary.errors == 1 and view.get_type_by_name("main.Point") is None and summary.structures == 7


def test_second_run_is_idempotent():
    fx, view, _analysis, first = applied()
    comments = dict(view.comments)
    symbols = {a: s.name for a, s in view._user_symbols.items()}
    _fx, view, _analysis, second = applied(fx, view=view)
    assert dict(view.comments) == comments and {a: s.name for a, s in view._user_symbols.items()} == symbols
    assert second.symbols == 0 and second.names_unchanged == first.symbols and second.comments == 0
    assert second.structures == first.structures and second.types_kept == 0


def test_fallbacks_for_older_apis():
    class OldView(bn.BinaryView):
        undoable_transaction = None
        bulk_modify_symbols = None
        define_user_types = None
        add_user_data_ref = None

    fx = zoo()
    view = view_from_fixture(fx)
    old = OldView(bytes(view._data), start=view.start, arch=view.arch, segments=view.segments,
                  sections=list(view.sections.values()), view_type="Mach-O")
    for symbol in view.get_symbols():
        old.define_auto_symbol(symbol)
    _fx, old, _analysis, summary = applied(fx, view=old)
    assert summary.errors == 0 and summary.structures == 8 and summary.references == 0
    assert old.undo_groups == 1 and old.type_batches == [] and old.bulk_calls == 0


def test_define_user_types_failure_falls_back_to_one_by_one(monkeypatch):
    def broken(self, types, progress_func):
        raise RuntimeError("batch failed")

    monkeypatch.setattr(bn.BinaryView, "define_user_types", broken)
    _fx, view, _analysis, summary = applied()
    assert summary.structures == 8 and any("one by one" in t for _l, t, _g in bn.LOG)


def test_errors_are_counted_and_capped(monkeypatch):
    def failing(self, addr, comment):
        raise RuntimeError("read-only")

    monkeypatch.setattr(bn.BinaryView, "set_comment_at", failing)
    monkeypatch.setattr(bn.BinaryView, "add_user_data_ref", failing)
    monkeypatch.setattr(bn.BinaryView, "define_user_type", lambda self, name, t: 1 / 0)
    monkeypatch.setattr(bn.BinaryView, "define_user_types", lambda self, types, progress: 1 / 0)
    monkeypatch.setattr(bn.BinaryView, "parse_types_from_string", lambda self, text: 1 / 0)
    monkeypatch.setattr(bn.BinaryView, "get_type_by_name", lambda self, name: 1 / 0)
    _fx, view, _analysis, summary = applied()
    assert summary.errors > 20 and summary.comments == 0 and summary.references == 0 and summary.structures == 0
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert sum(1 for t in warnings if t.startswith("could not")) == 20
    assert any("more errors follow" in t for t in warnings)


def test_single_edit_failures_do_not_stop_the_batch(monkeypatch):
    real_symbol = bn.BinaryView.define_user_symbol
    calls = []

    def flaky(self, sym):
        calls.append(sym)
        if len(calls) == 1:
            raise RuntimeError("busy")
        return real_symbol(self, sym)

    monkeypatch.setattr(bn.BinaryView, "define_user_symbol", flaky)
    monkeypatch.setattr(bn.BinaryView, "get_data_var_at", lambda self, addr: 1 / 0)
    monkeypatch.setattr(bn.BinaryView, "parse_type_string", lambda self, text: 1 / 0)
    _fx, view, _analysis, summary = applied()
    assert summary.symbols == len(calls) - 1 and summary.errors > 1
    monkeypatch.setattr(bn.BinaryView, "get_symbol_at", lambda self, addr, namespace=None: 1 / 0)
    _fx, view, _analysis, summary = applied()
    assert summary.symbols == 0


def test_type_build_errors_are_counted(monkeypatch):
    monkeypatch.setattr(bn.StructureBuilder, "add_member_at_offset", lambda self, *a, **k: 1 / 0)
    _fx, _view, _analysis, summary = applied()
    assert summary.structures == 0 and summary.enumerations == 1 and summary.errors == 8


def test_cancelling_reverts_the_run():
    calls = []

    def cancel_later():
        calls.append(1)
        return len(calls) > 2

    fx, view, _analysis, summary = applied(cancelled=cancel_later)
    assert summary.cancelled and summary.reverted and view.reverted == 1
    assert view._user_symbols == {} and view.comments == {} and view.user_types == {}
    assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)
    assert adapter.load_state(view) is None


def test_cancelling_inside_the_type_batch():
    fx = zoo()
    view = view_from_fixture(fx)
    _image, analysis = analysis_of(view)
    state = {"cancel": False}

    def progress_cancel(self, types, progress_func):
        state["cancel"] = True
        progress_func(0, len(types))
        return bn.BinaryView.__dict__["_real_define_user_types"](self, types, progress_func)

    bn.BinaryView._real_define_user_types = bn.BinaryView.define_user_types
    try:
        bn.BinaryView.define_user_types = progress_cancel
        summary = adapter.apply_analysis(view, analysis, cancelled=lambda: state["cancel"],
                                         progress=lambda text: None)
    finally:
        bn.BinaryView.define_user_types = bn.BinaryView._real_define_user_types
        del bn.BinaryView._real_define_user_types
    assert summary.cancelled and summary.reverted and view.user_types == {}


def test_undo_fallback_reverts_or_commits():
    class Begin(bn.BinaryView):
        undoable_transaction = None

    class NoRevert(Begin):
        revert_undo_actions = None

    for cls, reverted in ((Begin, True), (NoRevert, False)):
        view = cls(b"\x00" * 16)
        with pytest.raises(RuntimeError):
            with adapter._undo_group(view) as state:
                view.set_comment_at(0, "x")
                raise RuntimeError("stop")
        assert state.reverted is reverted and (view.comments == {}) is reverted


def test_load_state_tolerates_missing_and_broken_metadata():
    view = bn.BinaryView(b"")
    assert adapter.load_state(view) is None
    view.store_metadata(adapter.METADATA_KEY, {"format": "swift-recover", "version": 99})
    assert adapter.load_state(view) is None
    assert adapter.load_state(object()) is None

    class Broken(bn.BinaryView):
        def query_metadata(self, key):
            raise RuntimeError("corrupt")

    assert adapter.load_state(Broken(b"")) is None


def test_store_failures_are_logged(monkeypatch):
    monkeypatch.setattr(bn.BinaryView, "store_metadata", lambda self, key, value: 1 / 0)
    _fx, _view, _analysis, summary = applied()
    assert summary.errors == 0 and any("could not store metadata" in t for _l, t, _g in bn.LOG)


def test_display_names_reach_comments_and_types():
    fx = zoo()
    _fx, view, _analysis, _summary = applied(fx, display={"x": "T"})
    assert "var value: T" in view.get_comment_at(fx.addr("desc:main.Box"))


def test_member_types_built_from_plans():
    p = 8
    assert str(adapter._member_type(("int", 4, False), p)) == "uint32_t"
    assert str(adapter._member_type(("float", 8), p)) == "double"
    assert str(adapter._member_type(("bool",), p)) == "bool"
    assert str(adapter._member_type(("pointer", None, None, 0), p)) == "void*"
    assert str(adapter._member_type(("pointer", "m.C", "class", 16), p)) == "class m.C*"
    assert str(adapter._member_type(("named", "m.E", "enum", 1), p)) == "enum m.E"
    assert str(adapter._member_type(("named", "m.S", "struct", 4), p)) == "struct m.S"
    assert str(adapter._member_type(("bytes", 3), p)) == "uint8_t[0x3]"


def test_logging_and_ui_helpers(monkeypatch):
    adapter.log("info", "hello")
    assert bn.LOG[-1] == ("info", "hello", "Swift Metadata Recover")
    assert adapter.ui_enabled() is False
    bn.STATE["ui"] = True
    assert adapter.ui_enabled() is True
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    monkeypatch.delattr(bn, "core_ui_enabled")
    assert adapter.ui_enabled() is False
    adapter.show_message("T", "error", error=True)
    adapter.show_message("T", "warning", warning=True)
    adapter.show_message("T", "info")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    adapter.show_report(None, "T", "md", "txt")
    view = bn.BinaryView(b"")
    adapter.show_report(view, "T", "md", "txt")
    assert bn.REPORTS == [(None, "T", "md", "txt"), (view, "T", "md", "txt")]


def test_record_source_parses_for_both_pointer_sizes():
    for ptrsize in (4, 8):
        view = bn.BinaryView(b"", arch=bn.Architecture("x", ptrsize))
        parsed = view.parse_types_from_string(adapter.record_source(ptrsize))
        widths = {str(name): t.width for name, t in parsed.types.items()}
        assert widths["swift_class_descriptor"] == 44 and widths["swift_field_descriptor"] == 16
        assert widths["swift_value_witness_table"] == 10 * ptrsize + 8
        assert widths["swift_value_metadata"] == 2 * ptrsize


def test_symbol_names_match_the_report_phrasing():
    assert symbol_name("descriptor", "main.Point") == "nominal type descriptor for main.Point"


def test_building_types_of_many_members_polls_for_cancellation(monkeypatch):
    """Two structures of 4096 members: Cancel is asked while their members are built (before, it was asked once
    per 1024 edits, so never for fewer than 1024 types however many members they had)."""
    def tick_factory(should_cancel, message="", interval=0.0):
        def tick():
            if should_cancel():
                raise AnalysisCancelled(message)
        return tick

    monkeypatch.setattr(adapter, "cancel_poll", tick_factory)
    members = tuple(MemberPlan(8 * index, f"m{index}", "Swift.Int", ("int", 8, True)) for index in range(4096))
    plan = TypePlan(tuple(StructPlan(f"m.S{index}", 0x1000 + index, "struct", 8 * 4096, members)
                          for index in range(2)), (), {})
    view = view_from_fixture(zoo())
    _image, analysis = analysis_of(view)
    asked = []
    options = adapter.ApplyOptions(names=False, records=False, comments=False, references=False)
    summary = adapter.apply_analysis(view, analysis, options, plan=plan,
                                     cancelled=lambda: asked.append(1) or len(asked) > 2)
    # Asked for the first type, at its first member and at its 257th member, which cancels.
    assert summary.cancelled and not summary.reverted and len(asked) == 3
    assert view.user_types == {} and view.mutations == []


def test_type_checks_and_fingerprints_poll_every_256_members():
    ticks = []
    members = tuple(MemberPlan(8 * index, f"m{index}", "Swift.Int", ("int", 8, True)) for index in range(1024))
    built = adapter._structure(StructPlan("m.S", 0x1000, "struct", 8 * 1024, members), 8, lambda: ticks.append(1))
    assert len(ticks) == 2 * 1024 // 256  # building, then checking the members
    ticks.clear()
    assert adapter.fingerprint(built, lambda: ticks.append(1)) == adapter.fingerprint(built)
    assert len(ticks) == 1024 // 256
    ticks.clear()
    adapter._enumeration(EnumPlan("m.E", 0x1000, 2, tuple((f"c{index}", index) for index in range(600))),
                         lambda: ticks.append(1))
    assert len(ticks) == 2 * 3


def _legacy_fingerprint(type_obj, spell):
    """The fingerprint version 1.0.0 stored, with the type class spelled as ``str()`` gave it on one Python."""
    parts = [spell(type_obj.type_class), str(int(type_obj.width))]
    parts += [adapter._member_key(member) for member in type_obj.members]
    return hashlib.sha256("\x1f".join(parts).encode("utf-8", "replace")).hexdigest()[:32]


SPELLINGS = {"python 3.10": lambda tc: f"TypeClass.{tc.name}", "python 3.11 and later": lambda tc: str(int(tc))}


def test_fingerprints_do_not_depend_on_the_python_version(monkeypatch):
    built = bn.Type("struct", 16, "struct", [(0, "x", "int64_t"), (8, "y", "int64_t")])
    stable = adapter.fingerprint(built)
    assert stable == _legacy_fingerprint(built, lambda tc: tc.name)
    assert all(stable != _legacy_fingerprint(built, spell) for spell in SPELLINGS.values())
    monkeypatch.setattr(bn.TypeClass, "__str__", lambda self: "changed")
    assert adapter.fingerprint(built) == stable
    monkeypatch.setattr(bn.TypeClass, "__str__", lambda self: f"TypeClass.{self.name}")
    assert adapter.fingerprint(built) == stable
    assert adapter.fingerprint(None) is None


@pytest.mark.parametrize("python", sorted(SPELLINGS))
def test_types_stored_by_version_1_0_0_stay_ours(python):
    """A .bndb saved by 1.0.0 (on either Python) still owns its types: they are replaced, and the stable
    fingerprint is stored from then on."""
    fx, view, _analysis, first = applied()
    state = adapter.load_state(view)
    legacy = {name: _legacy_fingerprint(view.get_type_by_name(name), SPELLINGS[python])
              for name in state["types_created"]}
    view.store_metadata(adapter.METADATA_KEY, dict(state, type_fingerprints=legacy))
    _fx, view, _analysis, second = applied(fx, view=view)
    assert second.types_kept == 0 and (second.structures, second.enumerations) == (first.structures,
                                                                                    first.enumerations)
    stored = adapter.load_state(view)
    assert stored["types_created"] == state["types_created"]
    point = view.get_type_by_name("main.Point")
    assert stored["type_fingerprints"]["main.Point"] == adapter.fingerprint(point) != legacy["main.Point"]


def test_accessor_references_reach_the_view():
    """The image read from a view leaves the code sections out; the descriptor-to-accessor references are still
    added (the view has those addresses)."""
    fx = zoo()
    view = view_from_fixture(fx)
    image, analysis = analysis_of(view)
    point = analysis.type_at(fx.addr("desc:main.Point")).descriptor
    pair = (point.address + 12, point.access_function)
    assert not image.mapped(point.access_function) and pair in analysis.references
    summary = adapter.apply_analysis(view, analysis)
    assert pair in view.data_refs and summary.references == len(analysis.references)


def test_references_to_addresses_the_view_does_not_have_are_dropped():
    fx = zoo()
    view = view_from_fixture(fx)
    _image, analysis = analysis_of(view)
    outside = view.start - 0x1000
    analysis.references.append((fx.addr("desc:main.Point") + 12, outside))
    summary = adapter.apply_analysis(view, analysis)
    assert summary.references == len(analysis.references) - 1 and summary.errors == 0
    assert all(target != outside for _source, target in view.data_refs)


def test_created_types_past_the_stored_cap_are_warned_about(monkeypatch):
    from swift_recover.core import report

    monkeypatch.setattr(report, "MAX_STATE_NAMES", 2)
    _fx, view, _analysis, summary = applied()
    assert summary.structures + summary.enumerations > 2
    stored = view.query_metadata(adapter.METADATA_KEY)
    assert len(stored["types_created"]) == 2 and stored["types_created_truncated"] > 0
    assert any(level == "warn" and "past the cap of the stored summary" in t for level, t, _g in bn.LOG)
