"""Hand-written adversarial inputs: each ends as warnings and partial results, never a crash or a hang."""

from __future__ import annotations

import os
import time
import tracemalloc

import pytest

from swift_recover.core import context as ctx
from swift_recover.core.context import ContextTable
from swift_recover.core.errors import AnalysisCancelled
from swift_recover.core.image import MemoryImage, Region
from swift_recover.core.metadata import Layout
from swift_recover.core import recover
from swift_recover.core import report
from swift_recover.core.recover import FieldInfo, analyze, pure_names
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
    fx = b.build()
    analysis = run(fx)
    # the type is kept, unnamed, with its field; only its name is lost (and warned about)
    assert [t.full_name for t in analysis.types] == [f"m.<unnamed {fx.addr(long_name):#x}>", "m.Fine"]
    assert len(analysis.types[0].fields) == 1 and analysis.types[0].descriptor.bad_name
    assert any("kept unnamed" in w and "longer than 4096 bytes" in w for w in analysis.warnings)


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
    """The analysis, the names for the demangler, the plan and every report, as the plugin runs them."""
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    pure_names(analysis, tick=lambda: None)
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
    # The names for the demangler look at the shared records once, not once per type (16 million times before).
    visits = []

    class Probe:
        pure = None

        @property
        def text(self):
            visits.append(1)
            return None

    shared = tuple(FieldInfo(info.record, Probe()) for info in first.fields)
    for item in analysis.types:
        item.fields = shared
    ticks = []
    assert pure_names(analysis, tick=lambda: ticks.append(1)) == []
    assert len(visits) == count and len(ticks) <= len(analysis.types) + count // 256 + 1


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


# --------------------------------------------------------------------------- shared names, extensions and reports

#: A 3.9 KB mangled name that renders (``Swift.a.a...a``, 1301 levels of one-letter structs in one stack entry).
LONG = b"s1aV" + b"1aV" * 1300
LONG_TEXT = "Swift" + ".a" * 1301


def counting_render(monkeypatch):
    """Count the renderings of extension names (the byte length of each name rendered)."""
    calls = []
    real = ctx.render

    def counting(name, resolve=None):
        calls.append(len(name.raw))
        return real(name, resolve)

    monkeypatch.setattr(ctx, "render", counting)
    return calls


def test_a_shared_long_extension_parent_is_rendered_once(monkeypatch):
    """2000 types live in one extension of a 3.9 KB type name (rendered again for each type before: 4.7 s)."""
    calls = counting_render(monkeypatch)
    b = SwiftImageBuilder()
    main = b.module("m")
    extension = b.extension(main, [LONG], "ext:E")
    for index in range(2000):
        label = f"desc:C{index}"
        item = b._context(label, STRUCT | 0x40, extension, 28)
        b.rel(item, 8, b.cstring(f"C{index}"))
        b.list_entry("types", label)
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 96)
    assert [t.full_name for t in analysis.types] == [f"{LONG_TEXT}.C{index}" for index in range(2000)]
    assert calls == [len(LONG)]


def test_an_unrenderable_extension_under_a_fan_out_is_rendered_once(monkeypatch):
    """64 types live in extension F (3.9 KB, cannot be rendered); extension E names all of them and 100 listed types
    live in E.  Every request named the 64 types again and rendered F for each of them (6,500 renderings and 15 s
    before; 66,000 and 183 s with 256 and 300)."""
    calls = counting_render(monkeypatch)
    b = SwiftImageBuilder()
    main = b.module("m")
    unrenderable = b.extension(main, [LONG + b"Z"], "ext:F")
    for index in range(64):
        item = b._context(f"desc:U{index}", STRUCT | 0x40, unrenderable, 28)
        b.rel(item, 8, b.cstring(f"U{index}"))
    fan = b.extension(main, [ref(f"desc:U{index}") for index in range(64)], "ext:E")
    for index in range(100):
        label = f"desc:T{index}"
        item = b._context(label, STRUCT | 0x40, fan, 28)
        b.rel(item, 8, b.cstring(f"T{index}"))
        b.list_entry("types", label)
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 32)
    assert [t.full_name for t in analysis.types] == [f"(extension).T{index}" for index in range(100)]
    # F (no references, so it renders the same everywhere) once for good; E (its references are names that are not
    # complete) once per request, and one request per listed type.
    assert calls.count(len(LONG) + 1) == 1 and len(calls) <= 2 + len(analysis.types)
    assert sum(calls) <= len(LONG) + 1 + 5 * 64 * len(analysis.types) <= ctx.MAX_RENDER_BYTES


def test_extension_names_past_the_render_budget(monkeypatch):
    """Rendering stops at the budget: the extensions past it are named (extension), with one warning."""
    monkeypatch.setattr(ctx, "MAX_RENDER_BYTES", 2 * len(LONG))
    b = SwiftImageBuilder()
    main = b.module("m")
    for index in range(5):
        extension = b.extension(main, [LONG], f"ext:{index}")
        b.struct(f"m.C{index}", extension, [])
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    names = [t.full_name for t in analysis.types]
    assert names == [f"{LONG_TEXT}.C0", f"{LONG_TEXT}.C1"] + [f"(extension).C{index}" for index in range(2, 5)]
    assert sum("mangled names of extensions are longer than" in w for w in analysis.warnings) == 1


def test_protocols_sharing_one_associated_type_list():
    """2000 protocols point at one list of 1365 associated type names (135 MiB kept, 57 MiB reports before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    shared = b.cstring(" ".join(["ab"] * 1365))
    for index in range(2000):
        label = b.protocol(f"m.P{index}", main, requirements=4096)
        b.rel(b.items[label], 20, shared)
    fx = b.build()
    analysis, _plan = bounded(lambda: full_run(fx), CASE_SECONDS, 64)
    kept = [p.descriptor.associated_type_names for p in analysis.protocols]
    assert len(kept) == 2000 and all(names is kept[0] for names in kept)
    assert len(kept[0]) == ctx.MAX_ASSOCIATED_TYPE_NAMES
    assert all(p.descriptor.more_associated_types == 1365 - 256 for p in analysis.protocols)
    assert any("associated types more than the 256 kept" in w for w in analysis.warnings)
    for text in (markdown_report(analysis, "T", "x"), plaintext_report(analysis, "T", "x"), type_dump(analysis)):
        assert text.count("    associatedtype ab") == 2000 * report.MAX_ASSOCIATED_LINES
        assert text.count("    // ... 1301 more associated types") == 2000


def test_requirements_cap_the_associated_type_names():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.protocol("m.P", main, ["A", "B", "C"], requirements=2)
    b.protocol("m.Q", main, ["A"], requirements=0)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    p, q = (proto.descriptor for proto in analysis.protocols)
    assert (p.associated_type_names, p.more_associated_types) == (("A", "B"), 1)
    assert (q.associated_type_names, q.more_associated_types) == ((), 1)


def orphan_records_naming_one_string(records: int, length: int = 4095):
    """One field descriptor that no type points at, whose ``records`` records all name one ``length``-byte string."""
    b = SwiftImageBuilder()
    shared = b.cstring("N" * length, "reflstr")
    item = b.add("fieldmd", "fields:big", bytes(16 + 12 * records), 4)
    item.data[10:12] = (12).to_bytes(2, "little")
    item.data[12:16] = records.to_bytes(4, "little")
    for index in range(records):
        b.rel(item, 16 + 12 * index + 8, shared)
    return b.build()


def test_records_sharing_one_plain_name_share_one_string():
    """16,384 field records name one 4095-byte string (70.8 MiB kept before, 378 times the section)."""
    fx = orphan_records_naming_one_string(1 << 14)
    analysis = bounded(lambda: analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc),
                       CASE_SECONDS, 24)
    (orphan,) = analysis.orphan_field_descriptors
    assert len(orphan.descriptor.records) == 1 << 14
    assert len({id(record.name) for record in orphan.descriptor.records}) == 1


def test_type_descriptors_sharing_one_name_share_one_string():
    """2000 struct descriptors name one 4000-byte string (each kept its own copy before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    shared = b.cstring("L" * 4000)
    for index in range(2000):
        label = f"desc:T{index}"
        item = b._context(label, STRUCT | 0x40, main, 28)
        b.rel(item, 8, shared)
        b.list_entry("types", label)
    fx = b.build()
    analysis = bounded(lambda: analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc),
                       CASE_SECONDS, 24)
    assert len(analysis.types) == 2000 and len({id(t.descriptor.name) for t in analysis.types}) == 1


def test_overlapping_names_are_kept_within_a_character_budget(monkeypatch):
    """Records that point one byte apart into one long string name distinct strings: the characters kept in all
    are capped, and the records past the cap carry the error."""
    monkeypatch.setattr(ctx, "MAX_STRING_CHARS", 64 * 1000)
    records = 1000
    b = SwiftImageBuilder()
    shared = b.cstring("N" * 2000, "reflstr")
    item = b.add("fieldmd", "fields:big", bytes(16 + 12 * records), 4)
    item.data[10:12] = (12).to_bytes(2, "little")
    item.data[12:16] = records.to_bytes(4, "little")
    for index in range(records):
        b.rel(item, 16 + 12 * index + 8, shared, index)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    (orphan,) = analysis.orphan_field_descriptors
    named = [record for record in orphan.descriptor.records if record.name]
    assert sum(len(record.name) for record in named) <= 64 * 1000 and 0 < len(named) < records
    assert "characters in all" in orphan.descriptor.records[-1].error


def test_reports_of_one_huge_orphan_descriptor_are_capped():
    """4096 records that name one 4095-byte string: the report lists 256 of them (8.4 MB reports before)."""
    records = 1 << 12
    fx = orphan_records_naming_one_string(records)
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    line = "//     " + "N" * 2041 + "..."
    for text in (markdown_report(analysis, "T", "x"), plaintext_report(analysis, "T", "x")):
        assert text.count(line) == report.MAX_REPORT_FIELDS and len(text) < (report.MAX_REPORT_FIELDS + 64) * 2100
        assert f"//     ... {records - 256} more records (Save Type Dump... writes all of them)" in text
    assert type_dump(analysis).count(line) == records


def many_conformances(b: SwiftImageBuilder, count: int, protocol: str, kind: int, target: str) -> None:
    """``count`` conformance descriptors of ``target`` (a type descriptor for kind 0, a string for kind 2) to
    ``protocol``, laid out back to back, and their list entries."""
    confs = b.label("confs")
    item = b.add("conf", confs, bytes(16 * count), 4)
    entries = b.add("proto", b.label("entries"), bytes(4 * count), 4)
    flags = (kind << 3).to_bytes(4, "little")
    for index in range(count):
        at = 16 * index
        b.rel(item, at, protocol)
        b.rel(item, at + 4, target)
        item.data[at + 12:at + 16] = flags
        b.rel(entries, 4 * index, confs, at)


def test_reports_list_at_most_2000_conformances_of_other_types():
    """50,000 conformances of an Objective-C class: the reports list 2000 and count the rest."""
    b = SwiftImageBuilder()
    main = b.module("m")
    protocol = b.protocol("m.P", main)
    many_conformances(b, 50_000, protocol, 2, b.cstring("NSThing"))
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    assert len(analysis.conformances) == 50_000
    assert len({id(info.type_name) for info in analysis.conformances}) == 1  # one shared class name
    for text in (markdown_report(analysis, "T", "x"), plaintext_report(analysis, "T", "x")):
        assert text.count("extension NSThing : m.P {}") == report.MAX_REPORT_ENTRIES
        assert "// ... 48000 more conformances (Save Type Dump... writes all of them)" in text
        assert text.count("\n") < report.MAX_REPORT_ENTRIES + 200
    assert type_dump(analysis).count("extension NSThing : m.P {}") == 50_000


def test_the_report_budget_is_shared_by_every_section(monkeypatch):
    monkeypatch.setattr(report, "MAX_REPORT_LINES", 300)
    b = SwiftImageBuilder()
    main = b.module("m")
    for index in range(20):
        b.struct(f"m.T{index}", main, [("a", [b"Si"], 0)])
    protocol = b.protocol("m.P", main)
    many_conformances(b, 500, protocol, 2, b.cstring("NSThing"))
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    for text in (markdown_report(analysis, "T", "x"), plaintext_report(analysis, "T", "x")):
        listed = text.count("extension NSThing : m.P {}")
        assert 0 < listed < 300 and f"// ... {500 - listed} more conformances" in text
        assert text.count("\n// m.T") == 20 and listed + 20 * 4 < 300


def test_a_header_of_many_conformances_to_one_long_protocol():
    """20,000 conformances of one type to one protocol of a 4002-character name: the declaration header joined all
    of them before cutting it (153 MiB for one comment before)."""
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.T", main, [])
    protocol = b.protocol("m." + "P" * 4000, main)
    many_conformances(b, 20_000, protocol, 0, target)
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    (item,) = analysis.types
    assert len(item.conformances) == 20_000
    comment = bounded(lambda: descriptor_comment(item), CASE_SECONDS, 2)
    header = comment.split("\n")[0]
    assert header == f"{report.COMMENT_PREFIX} struct m.T : m." + "P" * (report.MAX_HEADER - 15) + "..."


def records_sharing_one_name_of_references(kind: str, count: int):
    """``count`` field (or associated type) records whose type is one name of 256 symbolic references."""
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.A", main, [])
    name = b.mangled([ref(target)] * 256)
    if kind == "fields":
        item = b.add("fieldmd", "fields:big", bytes(16 + 12 * count), 4)
        item.data[10:12] = (12).to_bytes(2, "little")
        item.data[12:16] = count.to_bytes(4, "little")
        for index in range(count):
            b.rel(item, 16 + 12 * index + 4, name)
    else:
        item = b.add("assocty", "assoc:big", bytes(16 + 8 * count), 4)
        b.rel(item, 0, b.mangled([b"Si"]))
        b.rel(item, 4, b.mangled([b"SQ"]))
        item.data[8:12] = count.to_bytes(4, "little")
        item.data[12:16] = (8).to_bytes(4, "little")
        label = b.cstring("Item", "reflstr")
        for index in range(count):
            b.rel(item, 16 + 8 * index, label)
            b.rel(item, 20 + 8 * index, name)
    return b.build(), name


@pytest.mark.parametrize("kind, count", [("fields", 1 << 12), ("assoc", 4096)])
def test_a_shared_name_has_its_references_collected_once(monkeypatch, kind, count):
    """Records that share a name of 256 references walked them again for each record (9 s for 65,536 records,
    with Cancel asked 3 times, before)."""
    fx, name = records_sharing_one_name_of_references(kind, count)
    walked = []
    real_target = recover._References.target

    def counting(self, source, target):
        walked.append(source)
        return real_target(self, source, target)

    monkeypatch.setattr(recover._References, "target", counting)
    asks = []
    real = recover._references

    def polled(run):
        run.tick = None
        run.should_cancel = lambda: asks.append(1) or False
        return real(run)

    monkeypatch.setattr(recover, "_references", polled)
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    assert len(walked) < 300  # the 256 references of the shared name once, and a few parents and type names
    assert len(asks) >= count // 256
    start = fx.addr(name)
    assert sum(1 for source, _target in analysis.references if start < source < start + 5 * 256) == 256


@pytest.mark.parametrize("kind", ["fields", "assoc"])
def test_collecting_references_can_be_cancelled_inside_the_record_loops(monkeypatch, kind):
    fx, _name = records_sharing_one_name_of_references(kind, 4096)
    asks = []
    real = recover._references

    def cancelling(run):
        run.tick = None
        run.should_cancel = lambda: asks.append(1) or len(asks) > 8
        return real(run)

    monkeypatch.setattr(recover, "_references", cancelling)
    with pytest.raises(AnalysisCancelled):
        analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    assert len(asks) == 9


def test_names_for_the_demangler_can_be_cancelled():
    b = SwiftImageBuilder()
    main = b.module("m")
    big_field_descriptor(b, "fields:big", 4096)
    for index in range(10):
        desc = b.struct(f"m.T{index}", main, [], with_fields=False)
        b.rel(b.items[desc], 16, "fields:big")
    fx = b.build()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
    ticks = []

    def tick():
        ticks.append(1)
        if len(ticks) > 3:
            raise AnalysisCancelled("stop")

    with pytest.raises(AnalysisCancelled):
        pure_names(analysis, tick=tick)
    assert len(ticks) == 4
