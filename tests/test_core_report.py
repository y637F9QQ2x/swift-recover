from __future__ import annotations

import dataclasses

import pytest

from swift_recover.core import report
from swift_recover.core.recover import FieldInfo, SwiftAnalysis, TypeText, analyze
from swift_recover.core.report import (COMMENT_PREFIX, MAX_COMMENT_LINES, declaration_lines, descriptor_comment,
                                       markdown_report, md_escape, metadata_summary, plain, plaintext_report,
                                       read_state, strip_comment, symbol_name, type_dump)
from swift_recover.core.sections import SwiftSections, locate

from swiftfixtures import SwiftImageBuilder, zoo


def zoo_analysis():
    fx = zoo()
    return fx, analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=True)


def test_escaping_helpers():
    assert md_escape("a*b_c|d<e>[f]`g\\#\x01\x7f") == "a\\*b\\_c\\|d\\<e\\>\\[f\\]\\`g\\\\\\#\\x01\\x7f"
    assert plain("line\nbreak\x7f") == "line\\x0abreak\\x7f"
    assert plain("x" * 2000, 10) == "x" * 10 + "..."
    assert strip_comment(None) == "" and strip_comment("") == ""
    assert strip_comment(f"mine\n{COMMENT_PREFIX} old\nkeep") == "mine\nkeep"


@pytest.mark.parametrize("role, expected", [
    ("descriptor", "nominal type descriptor for main.Point"),
    ("accessor", "type metadata accessor for main.Point"),
    ("metadata", "type metadata for main.Point"),
    ("vwt", "value witness table for main.Point"),
    ("module", "module descriptor main.Point"),
    ("protocol", "protocol descriptor for main.Point"),
    ("fields", "reflection metadata field descriptor main.Point"),
    ("conformance", "protocol conformance descriptor for main.Point : Swift.Equatable"),
    ("witness_table", "protocol witness table for main.Point : Swift.Equatable"),
    ("witness_table_pattern", "protocol witness table pattern for main.Point : Swift.Equatable"),
    ("assoc", "reflection metadata associated type descriptor main.Point : Swift.Equatable"),
])
def test_symbol_names(role, expected):
    assert symbol_name(role, "main.Point", "Swift.Equatable") == expected


def test_symbol_name_rejects_unknown_roles_and_controls():
    with pytest.raises(ValueError):
        symbol_name("other", "x")
    assert symbol_name("metadata", "a\nb") == "type metadata for a\\x0ab"


def test_declarations_of_the_zoo():
    fx, analysis = zoo_analysis()
    point = analysis.type_at(fx.addr("desc:main.Point"))
    lines = declaration_lines(point)
    assert lines[0].startswith("// main.Point: struct, descriptor 0x") and "size 16" in lines[0]
    assert lines[1:] == ["struct main.Point : Swift.Equatable, main.Container {",
                         "    var x: Swift.Int  // offset 0", "    var y: Swift.Int  // offset 8",
                         "    typealias Item = Swift.Int  // main.Container", "}"]
    dog = declaration_lines(analysis.type_at(fx.addr("desc:main.Dog")))
    assert "instance size 64" in dog[0] and dog[1] == "class main.Dog : main.Animal {"
    assert dog[2:4] == ["    weak var friend: main.Animal?  // offset 40", "    let tag: Swift.String  // offset 48"]
    shape = declaration_lines(analysis.type_at(fx.addr("desc:main.Shape")), reason="payload")
    assert shape[1] == "// no Binary Ninja type: payload"
    assert shape[3:6] == ["    case circle(Swift.Double)", "    indirect case node(main.Shape)", "    case none"]
    box = declaration_lines(analysis.type_at(fx.addr("desc:main.Box")))
    assert box[1] == "struct main.Box<...> : Swift.Equatable {" and box[2] == "    var value: x"
    assert "metadata" not in box[0]


def test_display_names_and_storage_in_declarations():
    fx, analysis = zoo_analysis()
    item = analysis.type_at(fx.addr("desc:main.Box"))
    record = item.fields[0].record
    item.fields = (FieldInfo(record, TypeText(None, None, None, "x", "x")),
                   FieldInfo(dataclasses.replace(record, name=""), TypeText(None, "unowned main.Animal")))
    lines = declaration_lines(item, {"x": "T"})
    assert lines[2:4] == ["    var value: T", "    unowned var _: main.Animal"]


def test_descriptor_comment_is_capped():
    fx, analysis = zoo_analysis()
    point = analysis.type_at(fx.addr("desc:main.Point"))
    comment = descriptor_comment(point)
    assert comment.split("\n")[0] == f"{COMMENT_PREFIX} struct main.Point : Swift.Equatable, main.Container {{"
    assert all(line.startswith(COMMENT_PREFIX) for line in comment.split("\n"))
    record = point.fields[0].record
    point.fields = tuple(FieldInfo(dataclasses.replace(record, name=f"f{i}"), TypeText(None, "Swift.Int"))
                         for i in range(100))
    lines = descriptor_comment(point, reason="r").split("\n")
    assert len(lines) == MAX_COMMENT_LINES and lines[-1].endswith("more lines (see the report)")
    assert lines[0] == f"{COMMENT_PREFIX} // no Binary Ninja type: r"


def test_type_dump_of_the_zoo():
    fx, analysis = zoo_analysis()
    dump = type_dump(analysis)
    assert dump.startswith("// Swift types recovered by swift-recover (12 types)\n") and dump.endswith("CGFloat\n")
    for text in ("struct main.Point : Swift.Equatable, main.Container {", "// Protocols", "protocol main.Container {",
                 "    associatedtype Item", "// Conformances of other types",
                 "extension NSString : main.Container {}  // ObjC class name, descriptor 0x",
                 "extension Swift.Int : main.Container {}  // indirect type descriptor, retroactive",
                 "// Associated types of other types", "extension Swift.Int : main.Container {",
                 "    typealias Item = Swift.String", "// Other field descriptors",
                 "// struct CGPoint: field descriptor 0x", "//     x: CoreGraphics.CGFloat",
                 "// no Binary Ninja type: generic type"):
        assert text in dump, text
    assert dump.count("\n// main.") == 12  # 11 types and the protocol


def test_markdown_and_plain_reports():
    fx, analysis = zoo_analysis()
    markdown = markdown_report(analysis, "Swift Metadata Recover: zoo", "zoo", [("Symbols defined", "5")])
    assert markdown.startswith("# Swift Metadata Recover: zoo\n\n12 Swift types, 1 protocols and 6 conformances "
                               "found in zoo (Mach-O, 64-bit).")
    assert "| Types | 12 |" in markdown and "| Binary Ninja types planned | 9 |" in markdown
    assert "## Changes to the view" in markdown and "| Symbols defined | 5 |" in markdown
    assert "## Types\n\n```swift\n" in markdown and "## Protocols" in markdown and "## Warnings" not in markdown
    plain_text = plaintext_report(analysis, "Title", "zoo", [("Symbols defined", "5")])
    assert "Types: 12" in plain_text and "Changes to the view:\n  Symbols defined: 5" in plain_text
    assert "Protocols:" in plain_text and plain_text.endswith("\n")


def test_reports_cap_the_types_and_list_warnings(monkeypatch):
    fx, analysis = zoo_analysis()
    monkeypatch.setattr(report, "MAX_REPORT_TYPES", 2)
    for index in range(203):
        analysis.warn(f"warning {index}")
    markdown = markdown_report(analysis, "T", "zoo")
    assert "10 more types are not shown here; Save Type Dump... writes all of them." in markdown
    assert "## Warnings" in markdown and "- ... and 3 more" in markdown
    plain_text = plaintext_report(analysis, "T", "zoo")
    assert "10 more types are not shown here" in plain_text and "  ... and 3 more" in plain_text


def test_reports_without_metadata():
    analysis = SwiftAnalysis(8, False, None, SwiftSections({}, None))
    assert "No Swift 5 reflection metadata found in app." in markdown_report(analysis, "T", "app")
    assert plaintext_report(analysis, "T", "app") == "T\n\nNo Swift 5 reflection metadata found in app.\n"
    legacy = SwiftAnalysis(8, False, None, SwiftSections({}, None, ("__swift3_typeref",)))
    assert "that format is not supported" in markdown_report(legacy, "T", "app")
    assert "before 5 (__swift3_typeref); that format is not supported" in plaintext_report(legacy, "T", "app")
    legacy.warn("w")
    assert "## Warnings" in markdown_report(legacy, "T", "app") and "Warnings:\n  w" in plaintext_report(
        legacy, "T", "app")
    elf = SwiftAnalysis(4, False, "elf", SwiftSections({}, "elf"))
    elf.protocols.append(object())
    elf.stats = {"types": 0, "protocols": 1, "conformances": 0}
    assert "(ELF, 32-bit)" in report._summary(elf, "x")


def test_backticks_in_names_lengthen_the_fence():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.Odd", main, [("a```b", [b"Si"], 0)])
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    markdown = markdown_report(analysis, "T", "x")
    assert "````swift" in markdown
    assert "unknown format" in report._summary(dataclasses.replace(analysis, fmt="pe"), "x")


def test_metadata_summary_and_read_state():
    fx, analysis = zoo_analysis()
    summary = metadata_summary(analysis, ["main.Point", "a\nb"])
    assert summary["format"] == "swift-recover" and summary["version"] == 1 and summary["types"] == 12
    assert summary["types_created"] == ["main.Point", "a\\x0ab"] and summary["fields_and_cases"] == 20
    assert read_state(summary)["types_created"] == ["main.Point", "a\\x0ab"]
    assert read_state(None) is None and read_state([]) is None and read_state({"format": "other"}) is None
    assert read_state({"format": "swift-recover", "version": 2}) is None
    assert read_state({"format": "swift-recover", "version": True}) is None
    assert read_state({"format": "swift-recover", "version": "1"}) is None
    tolerant = read_state({"format": "swift-recover", "version": 1, "types_created": "main.Point"})
    assert tolerant["types_created"] == []
    mixed = read_state({"format": "swift-recover", "version": 1, "types_created": ["a", 5, None, "x" * 5000, "b"]})
    assert mixed["types_created"] == ["a", "b"]


def test_stored_names_are_exact_and_carry_fingerprints():
    fx, analysis = zoo_analysis()
    long_name = "main." + "A" * 300
    too_long = "main." + "B" * 5000
    summary = metadata_summary(analysis, [long_name, too_long, "main.Point"], {long_name: "f" * 32,
                                                                               "main.Point": "e" * 32,
                                                                               "other": "d" * 32})
    assert summary["types_created"] == [long_name, "main.Point"]
    assert summary["type_fingerprints"] == {long_name: "f" * 32, "main.Point": "e" * 32}
    state = read_state(summary)
    assert state["types_created"] == [long_name, "main.Point"] and state["type_fingerprints"] == {
        long_name: "f" * 32, "main.Point": "e" * 32}
    odd = read_state({"format": "swift-recover", "version": 1, "types_created": ["a", "b", "c"],
                      "type_fingerprints": {"a": "1", "b": 5, "c": "x" * 500, "z": "2"}})
    assert odd["type_fingerprints"] == {"a": "1"}
    assert read_state({"format": "swift-recover", "version": 1, "type_fingerprints": ["a"]})["type_fingerprints"] == {}
    assert metadata_summary(analysis, ["a"])["type_fingerprints"] == {}


def test_reports_poll_for_cancellation():
    fx, analysis = zoo_analysis()
    ticks = []
    markdown_report(analysis, "T", "zoo", tick=lambda: ticks.append(1))
    after_markdown = len(ticks)
    plaintext_report(analysis, "T", "zoo", tick=lambda: ticks.append(1))
    type_dump(analysis, tick=lambda: ticks.append(1))
    assert after_markdown >= 2 * len(analysis.types) and len(ticks) >= 3 * after_markdown // 2
    lines = ["a`b", "``x```y", "plain"] * 2000
    assert report._fence(lines, lambda: ticks.append(1)) == "````"


def test_headers_name_each_protocol_once():
    fx, analysis = zoo_analysis()
    point = analysis.type_at(fx.addr("desc:main.Point"))
    point.conformances = point.conformances * 500
    assert declaration_lines(point)[1] == "struct main.Point : Swift.Equatable, main.Container {"
    long = dataclasses.replace(point.conformances[0], protocol_name="m." + "Q" * 5000)
    point.conformances = [long] * 3 + point.conformances
    header = declaration_lines(point)[1]
    assert header == "struct main.Point : m." + "Q" * (report.MAX_HEADER - 22) + "..."


def test_protocols_list_at_most_64_associated_types():
    fx, analysis = zoo_analysis()
    (protocol,) = analysis.protocols
    names = tuple(f"A{index}" for index in range(100))
    protocol.descriptor = dataclasses.replace(protocol.descriptor, associated_type_names=names)
    lines = report.protocol_lines(protocol)
    assert lines[2:2 + report.MAX_ASSOCIATED_LINES] == [f"    associatedtype A{index}" for index in range(64)]
    assert lines[-2:] == ["    // ... 36 more associated types", "}"]
    protocol.descriptor = dataclasses.replace(protocol.descriptor, associated_type_names=names[:3],
                                              more_associated_types=5)
    assert report.protocol_lines(protocol)[-2:] == ["    // ... 5 more associated types", "}"]


def test_reports_cap_the_fields_and_typealiases_of_a_type():
    fx, analysis = zoo_analysis()
    point = analysis.type_at(fx.addr("desc:main.Point"))
    record = point.fields[0].record
    point.fields = tuple(FieldInfo(dataclasses.replace(record, name=f"f{i}"), TypeText(None, "Swift.Int"))
                         for i in range(300))
    assoc = point.assoc[0]
    assoc.records = tuple((f"T{i}", TypeText(None, "Swift.Int")) for i in range(300))
    lines = declaration_lines(point, fields=report.MAX_REPORT_FIELDS)
    assert sum(line.startswith("    var f") for line in lines) == 256
    assert sum(line.startswith("    typealias T") for line in lines) == 256
    assert "    // ... 44 more fields or cases (Save Type Dump... writes all of them)" in lines
    assert "    // ... 44 more typealiases (Save Type Dump... writes all of them)" in lines
    markdown = markdown_report(analysis, "T", "zoo")
    assert "    var f255: Swift.Int" in markdown and "    var f256: Swift.Int" not in markdown
    assert "44 more fields or cases" in markdown and "44 more typealiases" in markdown
    dump = type_dump(analysis)
    assert "    var f299: Swift.Int" in dump and "more fields or cases" not in dump
    comment = descriptor_comment(point).split("\n")
    assert len(comment) == MAX_COMMENT_LINES and comment[-1].endswith("more lines (see the report)")


def test_reports_cap_the_records_of_associated_types_of_other_types():
    fx, analysis = zoo_analysis()
    loose = analysis.assoc_types[1]  # Swift.Int : main.Container, of no type of the image
    assert loose.type_descriptor is None
    loose.records = tuple((f"T{i}", TypeText(None, "Swift.Int")) for i in range(300))
    for text in (markdown_report(analysis, "T", "zoo"), plaintext_report(analysis, "T", "zoo")):
        assert "    typealias T255 = Swift.Int" in text and "    typealias T256 = Swift.Int" not in text
        assert "    // ... 44 more typealiases (Save Type Dump... writes all of them)" in text
    assert "    typealias T299 = Swift.Int" in type_dump(analysis)


def test_reports_stop_at_the_line_budget(monkeypatch):
    fx, analysis = zoo_analysis()
    monkeypatch.setattr(report, "MAX_REPORT_LINES", 12)
    for text in (markdown_report(analysis, "T", "zoo"), plaintext_report(analysis, "T", "zoo")):
        assert "struct main.Point : Swift.Equatable, main.Container {" in text and "class main.Animal" not in text
        assert "11 more types are not shown here; Save Type Dump... writes all of them." in text
        assert "// ... 1 more protocols (Save Type Dump... writes all of them)" in text
        assert "// ... 3 more conformances (Save Type Dump... writes all of them)" in text
    assert "class main.Animal {" in type_dump(analysis)


def test_the_stored_summary_keeps_every_type_one_analysis_can_create(monkeypatch):
    from swift_recover.core.recover import RecoverOptions

    assert report.MAX_STATE_NAMES >= RecoverOptions().max_types
    analysis = SwiftAnalysis(8, False, None, SwiftSections({}, None))
    names = [f"m.T{index}" for index in range(5)]
    assert "types_created_truncated" not in metadata_summary(analysis, names)
    monkeypatch.setattr(report, "MAX_STATE_NAMES", 3)
    summary = metadata_summary(analysis, names)
    assert summary["types_created"] == names[:3] and summary["types_created_truncated"] == 2


def test_summary_of_a_pe_coff_image():
    coff = SwiftAnalysis(8, False, None, SwiftSections({}, None, (), (), (".sw5tymd", ".sw5flmd")))
    assert coff.coff == (".sw5tymd", ".sw5flmd") and coff.empty
    text = "app has Swift metadata in PE/COFF sections (.sw5tymd, .sw5flmd); that format is not supported."
    assert text in plaintext_report(coff, "T", "app")
    assert md_escape(text) in markdown_report(coff, "T", "app")
    legacy_first = SwiftAnalysis(8, False, None, SwiftSections({}, None, ("__swift3_typeref",), (), (".sw5tymd",)))
    assert "before 5 (__swift3_typeref)" in plaintext_report(legacy_first, "T", "app")
    assert "No Swift 5 reflection metadata found" in plaintext_report(
        SwiftAnalysis(8, False, None, SwiftSections({}, None)), "T", "app")


def test_json_type_dump_of_the_zoo():
    import json

    fx, analysis = zoo_analysis()
    text = report.type_dump_json(analysis)
    assert text.endswith("}\n") and text.isascii()
    data = json.loads(text)
    assert data == report.type_dump_data(analysis)
    assert (data["format"], data["version"]) == (report.TYPE_DUMP_FORMAT, report.TYPE_DUMP_VERSION) == (
        "swift-recover-types", 1)
    assert data["object_format"] == "mach-o" and data["pointer_size"] == 8
    assert data["counts"]["types"] == len(analysis.types) == len(data["types"])
    # the same types in the same order as the plain-text dump
    dump = type_dump(analysis)
    assert [t["name"] for t in data["types"]] == [t.full_name for t in analysis.types]
    for entry in data["types"]:
        assert f"// {entry['name']}: " in dump
    by_name = {t["name"]: t for t in data["types"]}
    point = by_name["main.Point"]
    assert point["kind"] == "struct" and point["descriptor"] == f"{fx.addr('desc:main.Point'):#x}"
    assert point["fields"] == [{"name": "x", "type": "Swift.Int", "storage": None, "var": True, "offset": 0},
                               {"name": "y", "type": "Swift.Int", "storage": None, "var": True, "offset": 8}]
    assert point["cases"] == [] and point["layout"]["size"] == 16 and point["layout"]["offsets"] == [0, 8]
    assert point["conformances"] == ["Swift.Equatable", "main.Container"]
    assert point["typealiases"] == [{"protocol": "main.Container", "name": "Item", "type": "Swift.Int"}]
    assert point["binary_ninja_type"] is True and point["reason"] is None and point["generic"] is False
    dog = by_name["main.Dog"]
    assert dog["superclass"] == "main.Animal"
    assert dog["fields"][0]["storage"] == "weak" and dog["fields"][1]["var"] is False
    shape = by_name["main.Shape"]
    assert shape["fields"] == [] and [c["name"] for c in shape["cases"]] == ["circle", "node", "none"]
    assert shape["cases"][1]["indirect"] is True and shape["cases"][2]["payload"] is None
    box = by_name["main.Box"]
    assert box["generic"] is True and box["binary_ninja_type"] is False and "generic" in box["reason"]
    assert box["layout"] is None
    assert [p["name"] for p in data["protocols"]] == [p.full_name for p in analysis.protocols]
    assert data["protocols"][0]["associated_types"] == ["Item"]
    assert len(data["conformances"]) == len(analysis.conformances)
    assert any(c["type"] == "main.Point" and c["protocol"] == "Swift.Equatable" for c in data["conformances"])
    assert len(data["associated_types"]) == len(analysis.assoc_types)
    assert [o["kind"] for o in data["other_field_descriptors"]] == [
        o.descriptor.kind_name for o in analysis.orphan_field_descriptors]
    assert data["warnings"] == analysis.warnings and data["warning_count"] == analysis.warning_count


def test_json_type_dump_lists_a_shared_field_descriptor_once_and_polls():
    import json

    b = SwiftImageBuilder()
    main = b.module("m")
    first = b.struct("m.A", main, [("x", [b"Si"], 2)])
    for name in ("m.B", "m.C"):
        desc = b.struct(name, main, [], with_fields=False)
        b.rel(b.items[desc], 16, f"fields:{first.split(':', 1)[-1]}")
        b.items[desc].data[20:24] = (1).to_bytes(4, "little")
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols))
    calls = []
    data = json.loads(report.type_dump_json(analysis, tick=lambda: calls.append(1)))
    entries = {t["name"]: t for t in data["types"]}
    assert [f["name"] for f in entries["m.A"]["fields"]] == ["x"] and entries["m.A"]["fields_listed_with"] is None
    for name in ("m.B", "m.C"):
        assert entries[name]["fields"] == [] and entries[name]["fields_listed_with"] == "m.A"
        assert entries[name]["field_descriptor"] == entries["m.A"]["field_descriptor"]
    assert len(calls) >= len(analysis.types)


def test_json_type_dump_escapes_and_handles_missing_names():
    import json

    fx, analysis = zoo_analysis()
    point = analysis.types[0]
    weird = dataclasses.replace(point, full_name="m.\x01\u00e9\udcff")
    analysis.types[0] = weird
    analysis.warn("bad \x00 byte")
    text = report.type_dump_json(analysis)
    assert text.isascii() and json.loads(text)["types"][0]["name"] == "m.\x01\u00e9\udcff"
    assert json.loads(text)["warnings"][-1] == "bad \x00 byte"
