from __future__ import annotations

import dataclasses
import os
import time

import pytest

from swift_recover.core.mangled import MangledName, render_shape
from swift_recover.core.metadata import Layout
from swift_recover.core.recover import analyze
from swift_recover.core.sections import locate
from swift_recover.core.structs import (REASON_INCOMPLETE_NAME, REASON_OBJC_ENUM, _Planned, member_type, plan_types,
                                        primitive)

from swiftfixtures import SwiftImageBuilder, ref, zoo

#: Opt-in (SWIFT_RECOVER_PERF=1): the CPU-time bounds below are machine-dependent, so they are asserted only
#: when this is set; every functional assertion runs regardless.
PERF = bool(os.environ.get("SWIFT_RECOVER_PERF"))


def shape(raw: bytes):
    return render_shape(MangledName(0, raw))


PLANNED = {"main.Point": _Planned("main.Point", "struct", 16), "main.Animal": _Planned("main.Animal", "class", 40),
           "main.Color": _Planned("main.Color", "enum", 1)}


@pytest.mark.parametrize("raw, ptrsize, expected", [
    (b"Si", 8, ("int", 8, True)), (b"Si", 4, ("int", 4, True)), (b"Su", 8, ("int", 8, False)),
    (b"s4Int8V", 8, ("int", 1, True)), (b"s6UInt16V", 8, ("int", 2, False)), (b"s5Int64V", 4, ("int", 8, True)),
    (b"Sf", 8, ("float", 4)), (b"Sd", 8, ("float", 8)), (b"Sb", 8, ("bool",)), (b"Bi32_", 8, ("int", 4, False)),
    (b"Bw", 4, ("int", 4, False)), (b"Bo", 8, ("pointer", None, None, 0)), (b"BO", 8, ("pointer", None, None, 0)),
    (b"SV", 8, ("pointer", None, None, 0)), (b"Sv", 8, ("pointer", None, None, 0)),
    (b"s13OpaquePointerV", 8, ("pointer", None, None, 0)), (b"SPySiG", 8, ("pointer", None, None, 0)),
    (b"SpySiGSg", 8, ("pointer", None, None, 0)), (b"SVSg", 8, ("pointer", None, None, 0)),
    (b"4main5PointV", 8, ("named", "main.Point", "struct", 16)),
    (b"4main5ColorO", 8, ("named", "main.Color", "enum", 1)),
    (b"4main6AnimalC", 8, ("pointer", "main.Animal", "class", 40)), (b"4main6OtherCC", 8, ("pointer", None, None, 0)),
    (b"4main6AnimalCSg", 8, ("pointer", "main.Animal", "class", 40)),
    (b"4main6AnimalCSgXw", 8, ("pointer", None, None, 0)),  # weak: a side table reference, not the object
    (b"4main6AnimalCXw", 8, ("pointer", None, None, 0)), (b"4main6AnimalCSgXu", 8, ("pointer", "main.Animal",
                                                                                     "class", 40)),
    (b"4main6AnimalCXo", 8, ("pointer", "main.Animal", "class", 40)), (b"yXlSgXw", 8, ("pointer", None, None, 0)),
    (b"So8NSObjectC", 8, ("pointer", None, None, 0)), (b"SaySiG", 8, ("pointer", None, None, 0)),
    (b"SDySSSiG", 8, ("pointer", None, None, 0)), (b"ShySiG", 8, ("pointer", None, None, 0)),
    (b"SaySiGSg", 8, ("pointer", None, None, 0)), (b"yXl", 8, ("pointer", None, None, 0)),
    (b"yXlSg", 8, ("pointer", None, None, 0)), (b"4main3BoxCySiG", 8, ("pointer", None, None, 0)),
    (b"yt", 8, ("bytes", 0)),
])
def test_member_types(raw, ptrsize, expected):
    assert member_type(shape(raw), ptrsize, PLANNED) == expected


@pytest.mark.parametrize("raw", [b"SS", b"SiSg", b"4main5PointVSg", b"4main3BoxVySiG", b"yp", b"SH_p", b"Sim",
                                 b"4main6OtherVXw", b"SH_Xl", b"4main5OtherV", b"SQ", b"SbXw"])
def test_member_types_that_stay_bytes(raw):
    assert member_type(shape(raw), 8, PLANNED) is None


def test_member_type_of_nothing_and_primitive_names():
    assert member_type(None, 8) is None
    assert primitive("Swift.Int", 4) == ("int", 4, True) and primitive("Swift.String", 8) is None


def zoo_analysis(**kwargs):
    fx = zoo(**kwargs)
    return fx, analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)


def test_plans_of_the_zoo():
    fx, analysis = zoo_analysis()
    plan = plan_types(analysis)
    structs = {p.name: p for p in plan.structs}
    enums = {p.name: p for p in plan.enums}
    assert set(structs) == {"main.Point", "main.Animal", "main.Dog", "main.Widget", "main.Outer", "main.Outer.Inner",
                            "Swift.Int.Helper", "main.(private).Secret"}
    assert set(enums) == {"main.Direction"}
    assert enums["main.Direction"].cases == (("north", 0), ("south", 1), ("east", 2), ("west", 3))
    assert enums["main.Direction"].width == 1 and enums["main.Direction"].descriptor == fx.addr("desc:main.Direction")
    point = structs["main.Point"]
    assert (point.kind, point.width) == ("struct", 16)
    assert [(m.offset, m.name, m.swift_type, m.bn) for m in point.members] == [
        (0, "x", "Swift.Int", ("int", 8, True)), (8, "y", "Swift.Int", ("int", 8, True))]
    animal = structs["main.Animal"]
    assert animal.kind == "class" and [(m.offset, m.name, m.bn) for m in animal.members] == [
        (0, "metadata", ("pointer", None, None, 0)), (8, "refCounts", ("int", 8, False)), (16, "name", ("bytes", 16)),
        (32, "age", ("int", 8, True))]
    dog = structs["main.Dog"]
    assert [(m.offset, m.name, m.bn) for m in dog.members] == [
        (0, "super", ("named", "main.Animal", "class", 40)), (40, "friend", ("pointer", None, None, 0)),
        (48, "tag", ("bytes", 16))]  # friend is weak: it holds a side table reference, not a main.Animal
    widget = structs["main.Widget"]
    assert [(m.name, m.bn) for m in widget.members] == [("super", ("bytes", 8)), ("count", ("int", 8, True))]
    assert structs["main.Outer"].members[0].bn == ("named", "main.Outer.Inner", "struct", 4)
    assert structs["main.(private).Secret"].members[0].bn == ("int", 1, False)
    assert plan.reason(fx.addr("desc:main.Box")).startswith("generic type")
    assert plan.reason(fx.addr("desc:main.Resilient")) == "layout needs runtime metadata initialization"
    assert plan.reason(fx.addr("desc:main.Shape")) == "enum with payload cases: no enumeration is made"
    assert plan.reason(fx.addr("desc:main.Point")) is None


def test_32_bit_plans():
    _fx, analysis = zoo_analysis(ptrsize=4, fmt="elf")
    structs = {p.name: p for p in plan_types(analysis).structs}
    animal = structs["main.Animal"]
    assert animal.width == 24 and [(m.offset, m.name, m.bn) for m in animal.members] == [
        (0, "metadata", ("pointer", None, None, 0)), (4, "refCounts", ("int", 4, False)), (8, "name", ("bytes", 12)),
        (20, "age", ("int", 4, True))]


def build(fields, metadata, kind="struct", **struct_args):
    b = SwiftImageBuilder(objc=False)
    main = b.module("m")
    if kind == "struct":
        desc = b.struct("m.T", main, fields, **struct_args)
    else:
        desc = b.klass("m.T", main, fields, **struct_args)
    metadata(b, desc)
    fx = b.build()
    return fx, analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=False)


def test_zero_width_fields_padding_and_wide_primitives():
    fields = [("a", [b"Sb"], 0), ("empty", [b"yt"], 0), ("b", [b"Si"], 0), ("tail", [b"yt"], 0)]
    _fx, analysis = build(fields, lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 16), [0, 1, 8, 16]))
    (plan,) = plan_types(analysis).structs
    assert [(m.offset, m.name, m.bn) for m in plan.members] == [(0, "a", ("bool",)), (8, "b", ("int", 8, True))]
    fields = [("small", [b"Si"], 0), ("rest", [b"Sb"], 0)]
    _fx, analysis = build(fields, lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 6), [0, 4]))
    (plan,) = plan_types(analysis).structs
    assert [(m.name, m.bn) for m in plan.members] == [("small", ("bytes", 4)), ("rest", ("bool",))]


def test_member_names_are_cleaned_and_unique():
    fields = [("", [b"Sb"], 0), ("dup", [b"Sb"], 0), ("dup", [b"Sb"], 0), ("we`ird\x01", [b"Sb"], 0)]
    _fx, analysis = build(fields, lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 4), [0, 1, 2, 3]))
    (plan,) = plan_types(analysis).structs
    assert [m.name for m in plan.members] == ["field_0", "dup", "dup_2", "we_ird_"]


def test_struct_reasons():
    fx, analysis = build([("a", [b"Si"], 0)], lambda b, d: None)
    assert plan_types(analysis).reason(fx.addr("desc:m.T")) == "no static type metadata points at the descriptor"
    fx, analysis = build([], lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 0)))
    assert plan_types(analysis).reason(fx.addr("desc:m.T")) == "empty type (size 0)"
    fx, analysis = build([("a", [b"Si"], 0)], lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 8), [0]))
    item = analysis.types[0]
    item.layout = None
    assert plan_types(analysis).reason(item.address) == "no static type metadata was found"
    item.layout = Layout("struct", 0, 8, (), None)
    assert plan_types(analysis).reason(item.address) == "the metadata has no field offset for every field"
    item.fields = ()
    assert plan_types(analysis).reason(item.address).startswith("the field descriptor lists 0 fields")
    item.field_descriptor = None
    assert plan_types(analysis).reason(item.address) == "the field descriptor is missing"


def test_enum_reasons():
    b = SwiftImageBuilder()
    main = b.module("m")
    one = b.enum("m.One", main, [("only", None, 0)])
    b.value_metadata("m.One", one, b.vwt("m.One", 0), kind=0x201)
    wide = b.enum("m.Wide", main, [("a", None, 0), ("b", None, 0)])
    b.value_metadata("m.Wide", wide, b.vwt("m.Wide", 3), kind=0x201)
    b.enum("m.NoMeta", main, [("a", None, 0), ("b", None, 0)])
    two = b.enum("m.Two", main, [("a", None, 0), ("b", None, 0)])
    b.value_metadata("m.Two", two, b.enum_vwt("m.Two", 2), kind=0x201)
    many = b.enum("m.Many", main, [(f"c{index}", None, 0) for index in range(300)])
    b.value_metadata("m.Many", many, b.enum_vwt("m.Many", 300), kind=0x201)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    plan = plan_types(analysis)
    assert plan.reason(fx.addr("desc:m.One")) == "enum with fewer than two cases (size 0)"
    assert plan.reason(fx.addr("desc:m.Wide")) == "unexpected enum size 3"
    assert plan.reason(fx.addr("desc:m.NoMeta")) == "no static type metadata points at the descriptor"
    assert [(e.name, e.width) for e in plan.enums] == [("m.Two", 1), ("m.Many", 2)]
    assert plan.enums[1].cases[299] == ("c299", 299)
    item = analysis.type_at(fx.addr("desc:m.Two"))
    item.fields = item.fields[:1]
    assert plan_types(analysis).reason(item.address).startswith("the field descriptor lists 1 cases")
    item.layout = None
    assert plan_types(analysis).reason(item.address) == "no static type metadata was found"


@pytest.mark.parametrize("vwt", ["builtin64", "builtin8", "local_no_inhabitants", "local_wide", "local_wrong_count"])
def test_objc_enums_get_no_enumeration(vwt):
    """A C-compatible (@objc) enum stores its raw values: numbering its cases 0 to n-1 would be wrong."""
    b = SwiftImageBuilder()
    main = b.module("m")
    status = b.enum("m.Status", main, [("ok", None, 0), ("notFound", None, 0)])
    table = {"builtin64": lambda: b.extern("$sBi64_WV"), "builtin8": lambda: b.extern("$sBi8_WV"),
             "local_no_inhabitants": lambda: b.vwt("m.Status", 1, 1, 0),
             "local_wide": lambda: b.vwt("m.Status", 8, 8, 0x7FFFFFFF),
             "local_wrong_count": lambda: b.vwt("m.Status", 1, 1, 255)}[vwt]
    b.value_metadata("m.Status", status, table(), kind=0x201)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    plan = plan_types(analysis)
    assert plan.enums == () and plan.reason(fx.addr("desc:m.Status")) == REASON_OBJC_ENUM


def test_many_duplicate_case_and_field_names_stay_linear():
    b = SwiftImageBuilder()
    main = b.module("m")
    cases = 1 << 16
    e = b.enum("m.E", main, [("a", None, 0)] * cases)
    b.value_metadata("m.E", e, b.enum_vwt("m.E", cases), kind=0x201)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    ticks = []
    # CPU-time algorithmic-regression guard (time.process_time), not a benchmark: load from other processes does
    # not count against it.
    start = time.process_time()
    plan = plan_types(analysis, tick=lambda: ticks.append(1))
    if PERF:
        assert time.process_time() - start < 60  # about 265 s with the old quadratic renaming
    (enum,) = plan.enums
    assert len(enum.cases) == cases and enum.cases[:3] == (("a", 0), ("a_2", 1), ("a_3", 2))
    assert enum.cases[-1] == (f"a_{cases}", cases - 1) and len(ticks) >= cases // 256
    fields = [("x", [b"Sb"], 0), ("x_2", [b"Sb"], 0), ("x", [b"Sb"], 0), ("x", [b"Sb"], 0)]
    _fx, analysis = build(fields, lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 4), [0, 1, 2, 3]))
    (plan,) = plan_types(analysis).structs
    assert [m.name for m in plan.members] == ["x", "x_2", "x_3", "x_4"]


def test_types_with_incomplete_or_odd_names():
    b = SwiftImageBuilder()
    main = b.module("m")
    extension = b.extension(main, [b"x"], "ext:generic")          # its type cannot be rendered
    hidden = b.struct("m.Hidden", extension, [("a", [b"Sb"], 0)])
    b.value_metadata("m.Hidden", hidden, b.vwt("m.Hidden", 1), [0])
    odd = b._context("desc:m.Odd", 17 | 0x40, main, 28)
    b.rel(odd, 8, b.cstring("Tab\tName`x"))
    b.list_entry("types", "desc:m.Odd")
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    item = analysis.type_at(fx.addr("desc:m.Odd"))
    item.layout = Layout("struct", 0, 4, (), None)
    plan = plan_types(analysis)
    assert plan.reason(fx.addr("desc:m.Hidden")) == REASON_INCOMPLETE_NAME
    assert [p.name for p in plan.structs] == ["m.Tab_Name_x"] and plan.structs[0].full_name == "m.Tab\tName`x"


def test_duplicate_full_names_get_address_suffixes():
    b = SwiftImageBuilder()
    main = b.module("m")
    first = b.struct("m.Same", main, [("a", [b"Sb"], 0)])
    b.value_metadata("m.Same", first, b.vwt("m.Same", 1), [0])
    second = b._context("desc:m.Same2", 17 | 0x40, main, 28)
    b.rel(second, 8, b.cstring("Same"))
    b.list_entry("types", "desc:m.Same2")
    holder = b.struct("m.Holder", main, [("s", [ref("desc:m.Same")], 0)])
    b.value_metadata("m.Holder", holder, b.vwt("m.Holder", 1), [0])
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    analysis.types[1].layout = analysis.types[0].layout._replace(offsets=())
    analysis.types[1].fields = ()
    plan = plan_types(analysis)
    names = sorted(p.name for p in plan.structs)
    assert names == ["m.Holder", f"m.Same_{fx.addr('desc:m.Same'):x}", f"m.Same_{fx.addr('desc:m.Same2'):x}"]
    holder_plan = next(p for p in plan.structs if p.name == "m.Holder")
    assert holder_plan.members[0].bn == ("bytes", 1)  # an ambiguous name is not referenced


def test_class_headers():
    fx, analysis = build([], lambda b, d: b.class_metadata("m.T", d, 16, []), kind="class")
    (plan,) = plan_types(analysis).structs
    assert [m.name for m in plan.members] == ["metadata", "refCounts"] and plan.width == 16
    fx, analysis = build([("a", [b"Sb"], 0)], lambda b, d: b.class_metadata("m.T", d, 8, [4]),
                         kind="class")
    (plan,) = plan_types(analysis).structs
    assert [(m.name, m.offset) for m in plan.members] == [("a", 4)]  # no room for the header
    fx, analysis = build([("a", [b"Sb"], 0)], lambda b, d: b.class_metadata("m.T", d, 8, [0]),
                         kind="class", superclass=[b"So8NSObjectC"])
    (plan,) = plan_types(analysis).structs
    assert [m.name for m in plan.members] == ["a"]


def test_display_names_type_members():
    fields = [("n", [b"4mainAA3FooV"], 0), ("p", [b"4mainAA3BarV"], 0), ("q", [b"4mainAA3BazV"], 0)]
    _fx, analysis = build(fields, lambda b, d: b.value_metadata("m.T", d, b.vwt("m.T", 24), [0, 8, 16]))
    display = {"4mainAA3FooV": "Swift.Int", "4mainAA3BarV": "Swift.UnsafeRawPointer", "4mainAA3BazV": "main.Baz"}
    (plan,) = plan_types(analysis, display).structs
    assert [(m.swift_type, m.bn) for m in plan.members] == [("Swift.Int", ("int", 8, True)),
                                                            ("Swift.UnsafeRawPointer", ("pointer", None, None, 0)),
                                                            ("main.Baz", ("bytes", 8))]
    (plan,) = plan_types(analysis).structs
    assert [m.bn for m in plan.members] == [("bytes", 8)] * 3


def test_plan_reason_lookup_is_read_only():
    _fx, analysis = zoo_analysis()
    plan = plan_types(analysis, ptrsize=8)
    with pytest.raises(TypeError):
        plan.skipped[1] = "x"
    assert dataclasses.is_dataclass(analysis)


def test_the_plan_has_a_member_budget(monkeypatch):
    from swift_recover.core import structs

    _fx, analysis = zoo_analysis()
    monkeypatch.setattr(structs, "MAX_PLANNED_MEMBERS", 3)
    plan = plan_types(analysis)
    planned = [p.name for p in plan.structs] + [p.name for p in plan.enums]
    assert planned and sum(len(p.members) for p in plan.structs) <= 3 + 2 * len(plan.structs)
    assert list(plan.skipped.values()).count(structs.REASON_TOO_MANY) >= 3
