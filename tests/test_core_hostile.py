"""Hand-written adversarial inputs: each ends as warnings and partial results, never a crash or a hang."""

from __future__ import annotations

import os
import time
import tracemalloc

import pytest

from swift_recover.core.context import ContextTable
from swift_recover.core.image import MemoryImage, Region
from swift_recover.core.metadata import Layout
from swift_recover.core import recover
from swift_recover.core.recover import analyze
from swift_recover.core.report import descriptor_comment, markdown_report, plaintext_report, type_dump
from swift_recover.core.sections import locate
from swift_recover.core.structs import plan_types

from swiftfixtures import STRUCT, SwiftImageBuilder, ref

#: Opt-in (SWIFT_RECOVER_PERF=1): the CPU-time bounds below are machine-dependent, so they are asserted only
#: when this is set; every functional assertion runs regardless.
PERF = bool(os.environ.get("SWIFT_RECOVER_PERF"))


def run(fx):
    # CPU-time algorithmic-regression guard (time.process_time), not a benchmark: load from other processes does
    # not count against it.
    start = time.process_time()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    plan = plan_types(analysis)
    markdown_report(analysis, "T", "x", plan=plan)
    type_dump(analysis, plan=plan)
    if PERF:
        assert time.process_time() - start < 30
    return analysis


def test_parent_cycle_in_listed_types():
    b = SwiftImageBuilder()
    item = b._context("desc:A", STRUCT | 0x40, "desc:B", 28)
    b.rel(item, 8, b.cstring("A"))
    item = b._context("desc:B", STRUCT | 0x40, "desc:A", 28)
    b.rel(item, 8, b.cstring("B"))
    b.list_entry("types", "desc:A")
    b.list_entry("types", "desc:B")
    self_parent = b._context("desc:Self", STRUCT, "desc:Self", 28)
    b.rel(self_parent, 8, b.cstring("Self"))
    b.list_entry("types", "desc:Self")
    analysis = run(b.build())
    assert [t.full_name for t in analysis.types] == ["(cycle).B.A", "(cycle).A.B", "(cycle).Self"]


def test_extension_symbolic_reference_loop():
    b = SwiftImageBuilder()
    main = b.module("m")
    first = b.extension(main, [ref("desc:m.Second")], "ext:first")
    second_ext = b.extension(main, [ref("desc:m.First")], "ext:second")
    b.struct("m.First", first, [("x", [ref("desc:m.Second"), b"Sg"], 0)])
    b.struct("m.Second", second_ext, [("y", [ref("desc:m.First")], 0)])
    analysis = run(b.build())
    names = [t.full_name for t in analysis.types]
    assert all("(cycle)" in name for name in names), names
    assert analysis.types[0].fields[0].type.text.endswith("?")


def test_a_field_count_past_the_cap():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.Many", main, [("a", [b"Si"], 0)])
    b.items["fields:m.Many"].data[12:16] = (65537).to_bytes(4, "little")
    b.items["desc:m.Many"].data[20:24] = (65537).to_bytes(4, "little")
    analysis = run(b.build())
    assert any("65537 fields is more than 65536" in w for w in analysis.warnings)
    assert analysis.types[0].field_descriptor is None


def test_a_name_longer_than_the_cap():
    b = SwiftImageBuilder()
    main = b.module("m")
    long_name = b.struct("m.Long", main, [("field", [b"4main" + b"5000" + b"a" * 5000 + b"V"], 0)])
    b.items[long_name].fixups = [f for f in b.items[long_name].fixups if f[0] != 8]
    b.rel(b.items[long_name], 8, b.cstring("L" * 5000))
    b.struct("m.Fine", main, [])
    analysis = run(b.build())
    assert [t.full_name for t in analysis.types] == ["m.Fine"]
    assert any("longer than 4096 bytes" in w for w in analysis.warnings)


def test_a_huge_field_type_name():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.T", main, [("field", [b"a" * 5000], 0)])
    analysis = run(b.build())
    (item,) = analysis.types
    assert item.fields[0].type.name is None and "longer than" in item.fields[0].record.error


def test_a_nested_generic_bomb():
    b = SwiftImageBuilder()
    main = b.module("m")
    bomb = b"Say" * 300 + b"Si" + b"G" * 300
    wide = b"SDy" + b"Si" * 400 + b"G"
    b.struct("m.T", main, [("deep", [bomb], 0), ("wide", [wide], 0), ("ok", [b"SaySiG"], 0)])
    analysis = run(b.build())
    deep, wide_field, ok = analysis.types[0].fields
    assert deep.type.text is None and deep.type.pure is not None and deep.type.raw.startswith("SaySay")
    assert wide_field.type.text is None and ok.type.text == "[Swift.Int]"


def test_a_self_referential_conformance_and_self_references():
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.T", main, [("loop", [ref("self:name")], 0)])
    label = b.conformance(target, 0, "self:conformance")
    b.alias("self:conformance", label, 0)
    name = b.mangled([b"Say", ("ref", 1, "self:name"), b"G"])
    b.alias("self:name", name, 0)
    b.items["fields:m.T"].fixups = [f if f[0] != 20 else (20, "rel32", name, 0)
                                    for f in b.items["fields:m.T"].fixups]
    fx = b.build()
    analysis = run(fx)
    assert analysis.conformances[0].type_name.startswith("<invalid type descriptor")
    loop = analysis.types[0].fields[0].type
    assert loop.text is None and loop.raw.startswith("Say{<ref 0x01")


def test_descriptors_straddling_the_end_of_a_region():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("a", [b"Si"], 0)])
    b.list_entry("types2", "desc:m.A")
    fx = b.build()
    text = fx.image.region_at(fx.addr("desc:m.A"))
    sections = list(fx.sections) + [("__swift5_types2", text.end - 4, text.end), ("__swift5_fieldmd", text.end - 8,
                                                                                    text.end + 8)]
    data = bytearray(text.data)
    data[-4:] = (-2).to_bytes(4, "little", signed=True)  # a type record pointing two bytes back: mid-entry
    from swift_recover.core.image import MemoryImage, Region
    regions = [r if r is not text else Region(r.start, bytes(data), r.name, r.writable, r.executable, r.scan)
               for r in fx.image.regions]
    image = MemoryImage(regions, ptrsize=8, names=fx.names)
    analysis = analyze(image, locate(sections, ()), objc_interop=True)
    assert [t.full_name for t in analysis.types] == ["m.A"] and analysis.warning_count >= 1


def test_odd_and_inflated_lists():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [])
    for _ in range(50):
        b.list_entry("types", "desc:m.A")
    for value in (0, 0x7FFFFFFF, -0x80000000):
        entry = b.add("types", b.label("raw"), value.to_bytes(4, "little", signed=True))
        assert entry is not None
    fx = b.build()
    start, end = next((s, e) for n, s, e in fx.sections if n == "__swift5_types")
    analysis = analyze(fx.image, locate([("__swift5_types", start, end + 3)] + fx.sections[1:], ()))
    assert [t.full_name for t in analysis.types] == ["m.A"]
    assert any("not a multiple of 4" in w for w in analysis.warnings)
    assert any("skipped the list entry" in w for w in analysis.warnings)


def test_many_types_and_a_long_parent_chain_stay_fast():
    b = SwiftImageBuilder()
    parent = b.module("m")
    for index in range(3000):
        label = f"desc:m.T{index}"
        item = b._context(label, STRUCT | 0x40, parent, 28)
        b.rel(item, 8, b.cstring(f"T{index}"))
        b.list_entry("types", label)
        parent = label if index < 2000 else "desc:m"
    analysis = run(b.build())
    assert len(analysis.types) == 3000
    assert analysis.types[1999].full_name.startswith("(cycle).") and analysis.types[2500].full_name == "m.T2500"


#: CPU-time bound (time.process_time) of one hostile case. The cases take seconds (under coverage); before the
#: fixes each took minutes to hours, so this is an algorithmic-regression guard, not a benchmark, and load from
#: other processes does not count against it. The memory bounds are tighter.
CASE_SECONDS = 120


def bounded(case, seconds: float, megabytes: float):
    """Run ``case`` and check that it stayed within ``seconds`` of CPU time and ``megabytes`` of new Python
    allocations.

    The bounds are far above what the case needs once the work is bounded; each case took minutes or hours (or
    gigabytes) before.
    """
    tracemalloc.start()
    try:
        start = time.process_time()
        result = case()
        elapsed = time.process_time() - start
        _current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    if PERF:
        assert elapsed < seconds, f"{elapsed:.2f} s of CPU time"
    assert peak < megabytes * (1 << 20), f"{peak / (1 << 20):.1f} MiB"
    return result


def full_run(fx):
    """The analysis, the plan and every report, as the plugin runs them."""
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    plan = plan_types(analysis)
    markdown_report(analysis, "T", "x", plan=plan)
    plaintext_report(analysis, "T", "x", plan=plan)
    type_dump(analysis, plan=plan)
    for item in analysis.types:
        descriptor_comment(item, reason=plan.reason(item.address))
    return analysis, plan


@pytest.mark.parametrize("refs, levels", [(2, 30), (16, 8), (256, 3)])
def test_extension_names_that_fan_out_stay_linear(refs, levels):
    """Each extension's name refers to the next type several times: every name is incomplete (2**31 walks before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct(f"m.T{levels}", main, [])
    for index in range(levels - 1, -1, -1):
        extension = b.extension(main, [ref(f"desc:m.T{index + 1}")] * refs, f"ext:{index}")
        b.struct(f"m.T{index}", extension, [])
    fx = b.build()
    analysis, plan = bounded(lambda: full_run(fx), CASE_SECONDS, 16)
    assert len(analysis.types) == levels + 1
    assert all(t.full_name == f"(extension).T{t.full_name.rsplit('T', 1)[1]}" for t in analysis.types[1:])
    assert plan.reason(analysis.types[1].address) == "the full name of the type could not be recovered"


def test_one_padded_name_shared_by_many_records():
    """1 MiB of 0xFF padding before a name that 2000 field records share (17 s for 100 records before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    shared = b.mangled([b"\xff" * (1 << 20) + b"Si"])
    count = 2000
    b.struct("m.T", main, [(f"f{index}", None, 0) for index in range(count)])
    item = b.items["fields:m.T"]
    for index in range(count):
        b.rel(item, 16 + 12 * index + 4, shared)
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 32)
    (only,) = analysis.types
    assert len(only.fields) == count and all(info.type.name is None for info in only.fields)
    assert "longer than 4096 bytes" in only.fields[0].record.error


def big_field_descriptor(b: SwiftImageBuilder, label: str, count: int, record_size: int = 12) -> None:
    """A field descriptor of ``count`` records that have no names and no types (cheap to build, all valid)."""
    item = b.add("fieldmd", label, bytes(16 + record_size * count), 4)
    item.data[8:10] = (0).to_bytes(2, "little")
    item.data[10:12] = record_size.to_bytes(2, "little")
    item.data[12:16] = count.to_bytes(4, "little")


def test_many_types_sharing_one_huge_field_descriptor():
    """1000 types point at one descriptor of 16,384 records (with 65,536 records: 65 million field objects and
    about 23 GB before; 16 million objects here would blow the memory bound)."""
    count = 1 << 14
    b = SwiftImageBuilder()
    main = b.module("m")
    big_field_descriptor(b, "fields:big", count)
    for index in range(1000):
        desc = b.struct(f"m.T{index}", main, [], with_fields=False)
        b.rel(b.items[desc], 16, "fields:big")
        b.items[desc].data[20:24] = count.to_bytes(4, "little")
    fx = b.build()
    analysis, plan = bounded(lambda: full_run(fx), CASE_SECONDS, 48)
    first = analysis.types[0]
    assert len(first.fields) == count and all(t.fields is first.fields for t in analysis.types)
    assert plan.reason(analysis.types[5].address) == "its field descriptor is the one of m.T0"
    dump = type_dump(analysis, plan=plan)
    assert dump.count("fields or cases: the field descriptor of m.T0") == 999


def test_overlapping_field_descriptors_in_a_repeated_block(monkeypatch):
    """Every 16-byte block starts a valid descriptor of 16,384 records; 40 types point at 40 of them (with
    65,536-record blocks, 20 types gave 1.3 million records and 7 s before)."""
    count = 1 << 14
    b = SwiftImageBuilder()
    main = b.module("m")
    block = (0).to_bytes(8, "little") + (0).to_bytes(2, "little") + (16).to_bytes(2, "little") + \
        count.to_bytes(4, "little")
    b.add("fieldmd", "blocks", block * (2 * count), 4)
    for index in range(40):
        desc = b.struct(f"m.T{index}", main, [], with_fields=False)
        b.rel(b.items[desc], 16, "blocks", 16 * index)
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 64)
    assert len(analysis.types[0].fields) == count
    assert all(t.field_descriptor is None for t in analysis.types[1:])  # each points inside the walked one
    # Without the section the descriptors are read one by one, within the record budget of the analysis.
    monkeypatch.setattr(recover, "MAX_FIELD_RECORDS", 3 * count + 100)
    sections = [s for s in fx.sections if s[0] != "__swift5_fieldmd"]
    alone = bounded(lambda: analyze(fx.image, locate(sections, fx.symbols)), CASE_SECONDS, 64)
    assert sum(len(t.fields) for t in alone.types) == 3 * count
    assert sum(1 for t in alone.types if t.field_descriptor is not None) == 3


def test_an_enum_with_65536_cases_of_one_name():
    """Duplicate case names were renamed from scratch each time (265 s for one enum before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    cases = 1 << 16
    names = b.cstring("a", "reflstr")
    item = b.add("fieldmd", "fields:E", bytes(16 + 12 * cases), 4)
    item.data[8:10] = (2).to_bytes(2, "little")
    item.data[10:12] = (12).to_bytes(2, "little")
    item.data[12:16] = cases.to_bytes(4, "little")
    for index in range(cases):
        b.rel(item, 16 + 12 * index + 8, names)
    for index in range(10):
        desc, _item = b._type(18, f"m.E{index}", main, 28, False, 0, 0, True, True)
        b.rel(b.items[desc], 16, "fields:E")
        b.items[desc].data[24:28] = cases.to_bytes(4, "little")
        b.value_metadata(f"m.E{index}", desc, b.enum_vwt(f"m.E{index}", cases), kind=0x201)
    fx = b.build()
    analysis, plan = bounded(lambda: full_run(fx), CASE_SECONDS, 160)
    (enum,) = plan.enums
    assert len(enum.cases) == cases and enum.cases[-1] == (f"a_{cases}", cases - 1)


def test_one_huge_external_symbol_on_a_shared_parent():
    """A 1 MiB '$s...' symbol names the slot of a parent that 200 types share (1 MB per type name before)."""
    b = SwiftImageBuilder()
    slot = b.got(b.extern("$s" + "x" * (1 << 20)))
    for index in range(200):
        item = b._context(f"desc:T{index}", STRUCT | 0x40, slot, 28)
        item.fixups[-1] = (4, "rel32", slot, 1)
        b.rel(item, 8, b.cstring(f"T{index}"))
        b.list_entry("types", f"desc:T{index}")
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 16)
    assert len(analysis.types) == 200 and all(len(t.full_name) < 64 for t in analysis.types)
    assert analysis.types[0].full_name.startswith("<external 0x")


def test_offset_vectors_of_many_types_in_one_zero_area():
    """300 types with 16,384 fields each put their offset vectors in one zero area (with 65,536 fields: 4 s and
    150 MB before; one vector per type here would blow the memory bound)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    fields = 1 << 14
    big_field_descriptor(b, "fields:big", fields)
    for index in range(300):
        desc = b.struct(f"m.T{index}", main, [], with_fields=False)
        b.rel(b.items[desc], 16, "fields:big")
        b.items[desc].data[20:24] = fields.to_bytes(4, "little")
        b.value_metadata(f"m.T{index}", desc, b.extern("$sBi64_WV"))
    b.add("data", "zero", bytes(4 * fields), 8)
    fx = b.build()
    for index in range(300):
        vector = (fx.addr("zero") - fx.addr(f"meta:m.T{index}")) // 8
        address = fx.addr(f"desc:m.T{index}") + 24
        region = fx.image.region_at(address)
        data = bytearray(region.data)
        data[address - region.start:address - region.start + 4] = vector.to_bytes(4, "little")
        fx.image = MemoryImage([Region(r.start, bytes(data), r.name, r.writable, r.executable, r.scan)
                                if r is region else r for r in fx.image.regions], ptrsize=8, names=fx.names)
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 48)
    layouts = [t.layout for t in analysis.types]
    assert all(isinstance(layout, Layout) and len(layout.offsets) == fields for layout in layouts)
    assert all(layout.offsets is layouts[0].offsets for layout in layouts)


def test_context_table_survives_a_deep_mutual_extension_chain():
    b = SwiftImageBuilder()
    main = b.module("m")
    previous = None
    for index in range(100):
        extended = [ref(f"desc:m.N{index - 1}")] if previous else [b"Si"]
        extension = b.extension(main, extended, f"ext:{index}")
        previous = b.struct(f"m.N{index}", extension, [])
    fx = b.build()
    table = ContextTable(fx.image)
    name = table.full_name(fx.addr("desc:m.N99"))
    assert isinstance(name, str) and name.endswith(".N99")
