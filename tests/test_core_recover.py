from __future__ import annotations

import pytest

from swift_recover.core import recover
from swift_recover.core.errors import AnalysisCancelled
from swift_recover.core.image import MemoryImage, Region
from swift_recover.core.metadata import Layout
from swift_recover.core.recover import (MAX_WARNINGS, REASON_FOREIGN, REASON_NO_SCAN, REASON_RESILIENT, RecoverOptions,
                                        SwiftAnalysis, TypeText, analyze, pure_names)
from swift_recover.core.report import type_dump
from swift_recover.core.sections import SwiftSections, locate

from swiftfixtures import SwiftImageBuilder, got_ref, ref, zoo

VARIANTS = [
    dict(ptrsize=8, big_endian=False, fmt="mach-o"), dict(ptrsize=8, big_endian=False, fmt="elf"),
    dict(ptrsize=4, big_endian=False, fmt="mach-o"), dict(ptrsize=4, big_endian=False, fmt="elf"),
    dict(ptrsize=8, big_endian=True, fmt="elf"), dict(ptrsize=8, big_endian=False, fmt="mach-o", section_style="dot"),
    dict(ptrsize=8, big_endian=False, fmt="mach-o", section_style="comma"),
]


def run(fx, **kwargs):
    return analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc, **kwargs)


@pytest.mark.parametrize("variant", VARIANTS, ids=lambda v: "-".join(str(x) for x in v.values()))
def test_end_to_end_on_every_variant(variant):
    fx = zoo(**variant)
    analysis = run(fx)
    assert analysis.fmt == variant["fmt"] and analysis.ptrsize == variant["ptrsize"]
    assert analysis.big_endian == variant["big_endian"] and analysis.warnings == [] and not analysis.empty
    assert [t.full_name for t in analysis.types] == [
        "main.Point", "main.Animal", "main.Dog", "main.Widget", "main.Direction", "main.Shape", "main.Outer",
        "main.Outer.Inner", "Swift.Int.Helper", "main.(private).Secret", "main.Box", "main.Resilient"]
    stats = analysis.stats
    assert (stats["types"], stats["structs"], stats["classes"], stats["enums"]) == (12, 7, 3, 2)
    assert (stats["protocols"], stats["conformances"], stats["associated_type_descriptors"]) == (1, 6, 2)
    assert (stats["field_descriptors"], stats["other_field_descriptors"], stats["static_layouts"]) == (13, 1, 10)
    assert (stats["external_type_records"], stats["modules"], stats["extensions"], stats["fields"]) == (1, 1, 1, 20)
    point = analysis.type_at(fx.addr("desc:main.Point"))
    assert [c.protocol_name for c in point.conformances] == ["Swift.Equatable", "main.Container"]
    assert point.assoc[0].records[0][1].text == "Swift.Int" and point.kind == "struct"
    dog = analysis.type_at(fx.addr("desc:main.Dog"))
    assert dog.superclass.text == "main.Animal" and [f.type.text for f in dog.fields] == ["weak main.Animal?",
                                                                                         "Swift.String"]
    assert [f.name for f in dog.fields] == ["friend", "tag"]
    box = analysis.type_at(fx.addr("desc:main.Box"))
    assert box.fields[0].type.text is None and box.fields[0].type.pure == "x" and box.fields[0].type.raw == "x"
    assert box.conformances[0].conformance.generic_witness_table
    others = [c for c in analysis.conformances if c.type_descriptor is None]
    assert [(c.type_name, c.protocol_name) for c in others] == [("NSString", "main.Container"),
                                                                ("NSArray", "main.Container"),
                                                                ("Swift.Int", "main.Container")]
    assert [a.conforming.text for a in analysis.assoc_types] == ["main.Point", "Swift.Int"]
    assert analysis.assoc_types[1].type_descriptor is None
    (orphan,) = analysis.orphan_field_descriptors
    assert orphan.name.text == "CGPoint" and [f.type.text for f in orphan.fields] == ["CoreGraphics.CGFloat"] * 2
    assert [m.name for m in analysis.modules] == ["main"] and analysis.legacy == ()
    assert analysis.references and all(fx.image.mapped(t) for _s, t in analysis.references)
    assert analysis.type_at(0x1) is None


def test_reasons_and_metadata_search_off():
    fx = zoo()
    analysis = run(fx, options=RecoverOptions(scan_metadata=False))
    assert analysis.type_at(fx.addr("desc:main.Point")).layout == REASON_NO_SCAN
    assert analysis.stats["static_layouts"] == 0
    assert analysis.type_at(fx.addr("desc:main.Resilient")).layout == "layout needs runtime metadata initialization"


def test_foreign_and_resilient_superclass_reasons():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.Foreign", main, [], init=2)
    b.klass("m.Sub", main, [], resilient_superclass=True, superclass=[b"3Lib4BaseC"])
    fx = b.build()
    analysis = run(fx)
    assert analysis.type_at(fx.addr("desc:m.Foreign")).layout == REASON_FOREIGN
    assert analysis.type_at(fx.addr("desc:m.Sub")).layout == REASON_RESILIENT


def test_progress_and_cancellation():
    fx = zoo()
    progress = []
    run(fx, progress=progress.append)
    assert progress[0] == "Reading the record lists" and any("Searching static metadata" in p for p in progress)
    with pytest.raises(AnalysisCancelled):
        run(fx, should_cancel=lambda: True)
    calls = []

    def cancel_later():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(AnalysisCancelled):
        run(fx, should_cancel=cancel_later)


def test_max_types_gives_a_partial_result():
    fx = zoo()
    analysis = run(fx, options=RecoverOptions(max_types=3))
    assert len(analysis.types) == 3 and "more than 3; only the first 3 are read" in analysis.warnings[0]


def test_partial_results_with_warnings():
    b = SwiftImageBuilder()
    main = b.module("m")
    good = b.struct("m.Good", main, [("a", [b"Si"], 0)])
    b.list_entry("types", good)                  # a duplicate entry
    b.list_entry("types2", good)                 # and one in the second list
    b.list_entry("types", "desc:m")              # a module in the type list
    bad = b.add("desc", "bad:desc", b"\x1f" + bytes(27))
    b.list_entry("types", "bad:desc")
    broken_fields = b.struct("m.BrokenFields", main, [("a", [b"Si"], 0)])
    b.items["fields:m.BrokenFields"].data[10:12] = (5).to_bytes(2, "little")
    bad_field = b.struct("m.BadField", main, [("x", [b"Si"], 0)])
    item = b.items["fields:m.BadField"]
    item.fixups = [f for f in item.fixups if f[0] != 20]
    item.data[20:24] = (0x7FFFFF00).to_bytes(4, "little")
    b.list_entry("protos", "desc:m.Good")        # a protocol list entry that is no protocol
    b.add("conf", "bad:conformance", b"\x00" * 12 + (7 << 3).to_bytes(4, "little"))
    b.list_entry("proto", "bad:conformance")
    conformance = b.conformance("desc:m.Good", 0, "desc:m.Good")
    fx = b.build()
    analysis = run(fx)
    text = "\n".join(analysis.warnings)
    assert [t.full_name for t in analysis.types] == ["m.Good", "m.BrokenFields", "m.BadField"]
    assert "points at a module descriptor" in text and "could not be read: unknown context descriptor kind" in text
    assert "field descriptor of m.BrokenFields" in text and "field x of m.BadField" in text
    assert "points at <invalid protocol" in text and "conformance descriptor at" in text
    assert analysis.conformances[0].protocol_name.startswith("<invalid protocol")
    assert analysis.type_at(fx.addr("desc:m.BrokenFields")).field_descriptor is None
    assert bad is not None and broken_fields and bad_field and conformance


def test_conformances_to_unusual_targets():
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.T", main, [])
    b.conformance(b.got("desc:m"), 0, target, protocol_via_got=False)       # a "protocol" that is a GOT slot
    b.conformance(target, 0, "desc:m")                                        # a type that is a module
    b.conformance(target, 3, b.extern("OBJC_CLASS_$_Local"))
    local_class = b.add("data", "objc:local", bytes(16), 8)
    b.conformance(target, 3, "objc:local")
    b.conformance(target, 1, target)                                          # indirect to a local descriptor
    fx = b.build()
    names = dict(fx.names)
    names[fx.addr("objc:local")] = "OBJC_CLASS_$_Named"
    image = MemoryImage(fx.image.regions, ptrsize=8, names=names)
    analysis = analyze(image, locate(fx.sections, fx.symbols))
    found = [(c.type_name, c.protocol_name) for c in analysis.conformances]
    assert found[1][0].startswith("<invalid type descriptor") and found[2][0] == "Local"
    assert found[3][0] == "Named" and found[4][0] == "m.T"  # a local class is named as an imported one is
    assert local_class is not None
    unnamed = analyze(MemoryImage(fx.image.regions, ptrsize=8), locate(fx.sections, fx.symbols))
    assert unnamed.conformances[3].type_name.startswith("<ObjC class 0x")


def test_assoc_attached_by_name():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.T", main, [])
    b.assoc([b"1m1TV"], [b"1m1PP"], [("Item", [b"Si"])])
    b.assoc([ref("desc:m.T"), b"Sg"], [b"1m1PP"], [("Item", [b"x"])])
    fx = b.build()
    analysis = run(fx)
    owner = analysis.types[0]
    assert len(owner.assoc) == 1 and owner.assoc[0].type_descriptor == owner.address
    assert analysis.assoc_types[1].type_descriptor is None
    assert pure_names(analysis) == ["x"]


def test_unmapped_and_overlong_sections_are_clipped():
    fx = zoo()
    sections = list(fx.sections) + [("__swift5_assocty", 0x9000000000, 0x9000000010)]
    fieldmd = next(s for s in fx.sections if s[0] == "__swift5_fieldmd")
    region = fx.image.region_at(fieldmd[1])
    sections.append(("__swift5_types2", region.end - 8, region.end + 0x100))
    analysis = analyze(fx.image, locate(sections, ()))
    text = "\n".join(analysis.warnings)
    assert "not mapped" in text and "runs past its mapped data" in text
    assert analysis.ranges["types2"] == [(region.end - 8, region.end)]


def test_section_warnings_are_carried_and_capped():
    sections = SwiftSections({"types": ()}, "elf", (), tuple(f"w{i}" for i in range(MAX_WARNINGS + 5)))
    analysis = analyze(MemoryImage([Region(0, b"\x00")]), sections)
    assert len(analysis.warnings) == MAX_WARNINGS and analysis.warning_count == MAX_WARNINGS + 5
    assert analysis.empty and analysis.stats["types"] == 0


def test_pure_names_collects_unrendered_text_once_and_caps():
    fx = zoo()
    analysis = run(fx)
    assert pure_names(analysis) == ["x"]
    item = analysis.types[0]
    item.superclass = TypeText(None, None, None, "AA1", "AA1")
    analysis.assoc_types[0].records = (("Item", TypeText(None, None, None, "AA2", "AA2")),)
    analysis.orphan_field_descriptors[0] = analysis.orphan_field_descriptors[0].__class__(
        analysis.orphan_field_descriptors[0].descriptor, TypeText(None, None, None, "AA3", "AA3"), ())
    assert pure_names(analysis) == ["AA1", "x", "AA3", "AA2"]
    assert pure_names(analysis, limit=1) == ["AA1"]
    assert pure_names(analysis, limit=2) == ["AA1", "x"]
    assert pure_names(analysis, limit=3) == ["AA1", "x", "AA3"]


def test_type_text_show():
    text = TypeText(None, None, None, "AAB", "raw")
    assert text.show() == "raw" and text.show({"AAB": "demangled"}) == "demangled" and text.show({}) == "raw"
    assert TypeText(None, "Swift.Int").show({"x": "y"}) == "Swift.Int"


def test_empty_analysis():
    analysis = SwiftAnalysis(8, False, None, SwiftSections({}, None))
    assert analysis.empty and analysis.legacy == () and analysis.type_at(0) is None


def test_layouts_are_attached():
    fx = zoo()
    analysis = run(fx)
    layouts = {t.full_name: t.layout for t in analysis.types}
    assert isinstance(layouts["main.Point"], Layout) and layouts["main.Box"].startswith("generic")


def test_types_sharing_a_field_descriptor_share_its_records():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("x", [b"Si"], 0), ("bad", [b"Si"], 0)])
    item = b.items["fields:m.A"]
    item.fixups = [f for f in item.fixups if f[0] != 16 + 12 + 4]
    item.data[16 + 12 + 4:16 + 12 + 8] = (0x7FFFFFF0).to_bytes(4, "little")   # a type far outside: an error
    for index in range(5):
        other = b.struct(f"m.B{index}", main, [], with_fields=False)
        b.rel(b.items[other], 16, "fields:m.A")
        b.items[other].data[20:24] = (2).to_bytes(4, "little")
    fx = b.build()
    analysis = run(fx)
    first = analysis.types[0]
    assert all(t.fields is first.fields and t.field_descriptor is first.field_descriptor for t in analysis.types)
    assert sum("field bad of m.A" in w for w in analysis.warnings) == 1  # warned once, not once per type
    assert analysis.stats["field_descriptors"] == 1


def test_a_field_pointer_into_the_middle_of_a_descriptor_is_refused():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [(f"f{i}", [b"Si"], 0) for i in range(4)])
    inner = b.struct("m.Inner", main, [], with_fields=False)
    b.rel(b.items[inner], 16, "fields:m.A", 16)   # points at the first record, inside m.A's descriptor
    fx = b.build()
    analysis = run(fx)
    assert analysis.type_at(fx.addr("desc:m.Inner")).field_descriptor is None
    assert any("points inside the field descriptor at" in w for w in analysis.warnings)


def test_field_descriptors_outside_the_sections_are_read_within_a_budget(monkeypatch):
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [(f"f{i}", [b"Si"], 0) for i in range(30)])
    b.struct("m.B", main, [(f"g{i}", [b"Si"], 0) for i in range(30)])
    fx = b.build()
    sections = [s for s in fx.sections if s[0] != "__swift5_fieldmd"]   # no walk: every descriptor is read alone
    monkeypatch.setattr(recover, "MAX_FIELD_RECORDS", 40)
    analysis = analyze(fx.image, locate(sections, fx.symbols))
    a, b_type = analysis.types
    assert len(a.fields) == 30 and b_type.field_descriptor is None
    assert any("30 field records are more than the 10 this analysis still reads" in w for w in analysis.warnings)


def test_overlapping_sections_are_read_once():
    fx = zoo()
    fieldmd = next(s for s in fx.sections if s[0] == "__swift5_fieldmd")
    doubled = list(fx.sections) + [fieldmd, (fieldmd[0], fieldmd[1] + 16, fieldmd[2] - 16)]
    analysis = analyze(fx.image, locate(doubled * 50, fx.symbols), objc_interop=True)
    assert analysis.ranges["fieldmd"] == [(fieldmd[1], fieldmd[2])]
    assert analysis.stats == run(fx).stats


def test_references_stop_at_the_cap(monkeypatch):
    fx = zoo()
    full = len(run(fx).references)
    for cap in range(full + 1):  # every place the collection can stop at
        monkeypatch.setattr(recover, "MAX_REFERENCES", cap)
        assert len(run(fx).references) == cap


def test_warnings_past_the_cap_are_counted_without_being_made():
    analysis = SwiftAnalysis(8, False, None, SwiftSections({}, None))
    made = []
    for index in range(MAX_WARNINGS + 50):
        analysis.warn(lambda index=index: made.append(index) or f"w{index}")
    assert analysis.warning_count == MAX_WARNINGS + 50 and len(made) == MAX_WARNINGS
    assert analysis.warnings[-1] == f"w{MAX_WARNINGS - 1}"


def test_each_name_is_rendered_once():
    fx = zoo()
    analysis = run(fx)
    texts = {}
    for item in analysis.types:
        for info in item.fields:
            if info.type.name is not None:
                texts.setdefault(info.type.name.address, info.type)
                assert texts[info.type.name.address] is info.type


def test_a_local_objc_class_is_named_like_an_imported_one():
    """An indirect Objective-C class implemented in this image keeps its class name, not the linker symbol."""
    b = SwiftImageBuilder()
    main = b.module("main")
    protocol = b.protocol("main.P", main)
    b.add("data", "objc:local", bytes(16), 8)
    b.conformance(protocol, 3, "objc:local")
    b.conformance(protocol, 3, b.extern("_OBJC_CLASS_$_NSArray"))
    fx = b.build()
    names = dict(fx.names)
    names[fx.addr("objc:local")] = "_OBJC_CLASS_$_MyObjCView"
    image = MemoryImage(fx.image.regions, ptrsize=8, names=names)
    analysis = analyze(image, locate(fx.sections, fx.symbols))
    assert [(c.type_name, c.protocol_name) for c in analysis.conformances] == [("MyObjCView", "main.P"),
                                                                               ("NSArray", "main.P")]
    assert "extension MyObjCView : main.P {}" in type_dump(analysis)


def test_protocols_named_as_the_compiler_names_them():
    """``$ss5ErrorMp`` (no ``P`` after the name) and ``s5Error_p`` in field types, with and without a symbolic
    reference beside them."""
    b = SwiftImageBuilder()
    main = b.module("main")
    foo = b.struct("main.Foo", main, [])
    error = got_ref(b.got(b.extern("$ss5ErrorMp")))
    item = b.struct("main.E", main, [("error", [error, b"_pSg"], 2),
                                     ("result", [b"s6ResultOy", ref(foo), b"s5Error_pG"], 2),
                                     ("coding", [b"So8NSCoding_p"], 2)])
    b.conformance(b.extern("$ss5ErrorMp"), 0, item, protocol_via_got=True)
    fx = b.build()
    analysis = run(fx)
    e = analysis.type_at(fx.addr(item))
    assert [f.type.text for f in e.fields] == ["(any Swift.Error)?", "Swift.Result<main.Foo, any Swift.Error>",
                                              "any NSCoding"]
    assert [(c.type_name, c.protocol_name) for c in e.conformances] == [("main.E", "Swift.Error")]
    assert "struct main.E : Swift.Error {" in type_dump(analysis) and pure_names(analysis) == []


def test_accessor_references_without_the_code_in_the_image():
    """The image a view gives leaves the code sections out; the descriptor-to-accessor references are still made."""
    fx = zoo()
    image = MemoryImage([r for r in fx.image.regions if r.name != "code"], ptrsize=8, names=fx.names)
    analysis = analyze(image, locate(fx.sections, fx.symbols), objc_interop=True)
    point = analysis.type_at(fx.addr("desc:main.Point")).descriptor
    assert not image.mapped(point.access_function)
    assert (point.address + 12, point.access_function) in analysis.references
    accessors = {t.descriptor.access_function for t in analysis.types}
    assert all(target in accessors or image.mapped(target) for _source, target in analysis.references)


def test_pure_names_poll_for_every_type():
    fx = zoo()
    analysis = run(fx)
    ticks = []
    assert pure_names(analysis, tick=lambda: ticks.append(1)) == ["x"]
    assert len(ticks) >= len(analysis.types) + len(analysis.assoc_types)


def _unreadable(item, offset):
    """Point the relative pointer at ``offset`` of ``item`` far outside the image (its target cannot be read)."""
    item.fixups = [f for f in item.fixups if f[0] != offset]
    item.data[offset:offset + 4] = (0x7FFFFFF0).to_bytes(4, "little")


def test_a_type_whose_name_cannot_be_read_is_kept_unnamed():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("x", [b"Si"], 0)])
    b.struct("m.B", main, [("y", [b"Si"], 0)])
    protocol = b.protocol("m.P", main)
    b.conformance(protocol, 0, "desc:m.A")
    _unreadable(b.items["desc:m.A"], 8)
    _unreadable(b.items[protocol], 8)
    fx = b.build()
    analysis = run(fx)
    a = analysis.type_at(fx.addr("desc:m.A"))
    assert a is not None and a.descriptor.name == "" and a.descriptor.bad_name and len(a.fields) == 1
    assert a.full_name == f"m.<unnamed {fx.addr('desc:m.A'):#x}>"
    assert [t.full_name for t in analysis.types][1] == "m.B" and len(analysis.protocols) == 1
    assert len(a.conformances) == 1
    assert sum("the name could not be read" in w for w in analysis.warnings) == 2
    assert sum("is kept unnamed" in w for w in analysis.warnings) == 1


def test_types_past_the_string_budget_are_kept(monkeypatch):
    from swift_recover.core import context

    fx = zoo()
    full = run(fx)
    monkeypatch.setattr(context, "MAX_STRING_CHARS", 0)   # no name can be read
    analysis = run(fx)
    assert len(analysis.types) == len(full.types) and len(analysis.protocols) == len(full.protocols)
    assert len(analysis.conformances) == len(full.conformances)
    assert all(t.descriptor.name == "" for t in analysis.types)
    assert all(p.descriptor.name == "" and "associated type names" in p.descriptor.name_error
               for p in analysis.protocols)
    assert sum("kept unnamed" in w for w in analysis.warnings) == len(full.types)


def test_an_unreadable_objc_class_name_keeps_the_conformance_in_the_analysis():
    b = SwiftImageBuilder()
    main = b.module("m")
    protocol = b.protocol("m.P", main)
    label = b.conformance(protocol, 2, "NSThing")
    _unreadable(b.items[label], 4)
    fx = b.build()
    analysis = run(fx)
    assert [info.type_name for info in analysis.conformances] == ["<unnamed ObjC class>"]
    assert any("Objective-C class name could not be read" in w for w in analysis.warnings)


def test_an_unreadable_field_descriptor_type_name_is_warned_about():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("x", [b"Si"], 0)])
    b.orphan_fields("Other", [b"So8NSObjectC"], 7, [("y", [b"Si"], 0)])
    _unreadable(b.items["fields:m.A"], 0)
    _unreadable(b.items["fields:Other"], 0)
    fx = b.build()
    analysis = run(fx)
    a = analysis.types[0]
    assert a.field_descriptor is not None and a.field_descriptor.type_name is None and len(a.fields) == 1
    assert "type name:" in a.field_descriptor.error
    assert len(analysis.orphan_field_descriptors) == 1
    assert sum("the field descriptor at" in w and "type name:" in w for w in analysis.warnings) == 2


def test_reaching_the_reference_cap_is_warned_and_counted(monkeypatch):
    from swift_recover.core.report import markdown_report, plaintext_report

    fx = zoo()
    full = run(fx)
    assert full.stats["references_capped"] == 0 and not any("data references" in w for w in full.warnings)
    assert "at least" not in markdown_report(full, "t", "n")
    monkeypatch.setattr(recover, "MAX_REFERENCES", 5)
    analysis = run(fx)
    assert len(analysis.references) == 5 and analysis.stats["references_capped"] == 1
    assert any("at least 5 data references were found" in w for w in analysis.warnings)
    assert "| Data references found | at least 5 |" in markdown_report(analysis, "t", "n")
    assert "Data references found: at least 5" in plaintext_report(analysis, "t", "n")


def test_pure_names_warns_when_names_are_left_out():
    fx = zoo()
    analysis = run(fx)
    item = analysis.types[0]
    item.superclass = TypeText(None, None, None, "AA1", "AA1")
    told = []
    assert pure_names(analysis, limit=1, warn=told.append) == ["AA1"]
    assert len(told) == 1 and "more than 1 type names" in told[0]
    told.clear()
    assert pure_names(analysis, limit=2, warn=told.append) == ["AA1", "x"] and told == []
    assert pure_names(analysis, limit=1) == ["AA1"]   # no callback: nothing to tell
    assert pure_names(analysis, limit=0, warn=told.append) == [] and len(told) == 1   # stops at the superclass


def test_a_reference_field_that_cannot_be_read_is_skipped():
    refs = recover._References(MemoryImage([Region(0x1000, bytes(8))]))
    refs.relative(0x9000)
    assert refs.pairs == []
