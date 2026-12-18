"""Opt-in checks that need something outside the repository (skipped unless asked for).

``SWIFT_RECOVER_SAMPLES=<dir>`` analyzes every ELF and Mach-O file below a
directory with the test loader in ``realbin.py``: the analysis must finish
with no exception, read every type record, and give every type a name.  A
``<file>.expected.json`` next to a sample (made from ``swift-reflection-dump``
or ``ipsw swift-dump`` output, or from the program's own ``MemoryLayout``
printout) is compared with what was recovered::

    {"types": {"main.Point": {"fields": ["x", "y"], "field_types": ["Swift.Int", "Swift.Int"],
                              "size": 16, "offsets": [0, 8], "conformances": ["Swift.Equatable"],
                              "associated_types": 0},
               "main.Big": {"reason": "layout needs runtime metadata initialization"}},
     "counts": {"types": 2, "conformances": 1, "associated_type_descriptors": 0}}

A type whose ``size`` or ``offsets`` are expected must have a static layout
(a missing layout fails the test); a type expected without one names the
``reason`` instead.  Field types are compared as this plugin renders them
(``None`` in the list skips a field).  The test loader does not apply Mach-O
chained fixups, so static metadata (sizes and offsets) of Mach-O samples is
not found and only their records are checked; ELF samples check both.

``SWIFT_RECOVER_PERF=1`` analyzes a synthetic image of 50,000 types under a
CPU-time limit here, and it also turns on every CPU-time bound in
``tests/test_core_fuzz.py``, ``tests/test_core_hostile.py`` and
``tests/test_core_structs.py``; all of them are off by default because they
depend on the machine (the functional checks of those tests always run).
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from swift_recover.core.metadata import Layout
from swift_recover.core.recover import analyze
from swift_recover.core.report import type_dump
from swift_recover.core.sections import locate
from swift_recover.core.structs import plan_types

from realbin import load
from swiftfixtures import SwiftImageBuilder

MAX_SAMPLE = 512 * 1024 * 1024
_MAGICS = (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce")


def _samples():
    root = os.environ.get("SWIFT_RECOVER_SAMPLES")
    if not root or not Path(root).is_dir():
        return []
    found = []
    for path in sorted(Path(root).rglob("*")):
        if path.is_file() and 0 < path.stat().st_size <= MAX_SAMPLE:
            with path.open("rb") as handle:
                if handle.read(4) in _MAGICS:
                    found.append(path)
    return found


SAMPLES = _samples()


@pytest.mark.skipif(not SAMPLES, reason="opt-in: set SWIFT_RECOVER_SAMPLES=<dir> with Swift ELF/Mach-O samples")
@pytest.mark.parametrize("path", SAMPLES, ids=lambda p: p.name)
def test_real_binary(path):
    sample = load(path.read_bytes())
    if sample is None:
        pytest.skip(f"{path.name}: not a thin ELF or Mach-O file this loader maps")
    analysis = analyze(sample.image, locate(sample.sections, sample.symbols), objc_interop=sample.objc)
    assert not [w for w in analysis.warnings if "type descriptor at" in w], analysis.warnings
    assert all(t.full_name and "<invalid" not in t.full_name for t in analysis.types)
    plan_types(analysis)
    assert type_dump(analysis).endswith("\n")
    expected_path = path.with_name(path.name + ".expected.json")
    if not expected_path.is_file():
        return
    expected = json.loads(expected_path.read_text(encoding="utf-8"))
    check_expected(analysis, expected, sample.fmt)


def check_expected(analysis, expected, fmt: str) -> None:
    """Compare ``analysis`` with the facts of an ``.expected.json`` (see the module docstring)."""
    found = {t.full_name: t for t in analysis.types}
    for name, facts in expected.get("types", {}).items():
        assert name in found, name
        item = found[name]
        if "fields" in facts:
            assert [f.name for f in item.fields] == facts["fields"], name
        if "field_types" in facts:
            rendered = [f.type.show() for f in item.fields]
            assert len(rendered) == len(facts["field_types"]), name
            for text, wanted in zip(rendered, facts["field_types"]):
                assert wanted is None or text == wanted, (name, text, wanted)
        if "conformances" in facts:
            assert sorted(c.protocol_name for c in item.conformances) == sorted(facts["conformances"]), name
        if "associated_types" in facts:
            assert sum(len(a.records) for a in item.assoc) == facts["associated_types"], name
        if "reason" in facts:
            assert not isinstance(item.layout, Layout) and item.layout == facts["reason"], (name, item.layout)
        if ("size" in facts or "offsets" in facts) and fmt != "mach-o":
            assert isinstance(item.layout, Layout), (name, item.layout)
            if "size" in facts:
                assert item.layout.size == facts["size"], name
            if "offsets" in facts:
                assert list(item.layout.offsets) == facts["offsets"], name
    for key, value in expected.get("counts", {}).items():
        assert analysis.stats.get(key) == value, (key, analysis.stats.get(key), value)


def test_expected_facts_are_checked():
    """The comparison itself, on the synthetic zoo (it runs without samples)."""
    from swiftfixtures import zoo

    fx = zoo(fmt="elf", objc=False)
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=False)
    good = {"types": {"main.Point": {"fields": ["x", "y"], "field_types": ["Swift.Int", None], "size": 16,
                                     "offsets": [0, 8], "conformances": ["main.Container", "Swift.Equatable"],
                                     "associated_types": 1},
                      "main.Resilient": {"reason": "layout needs runtime metadata initialization"}},
            "counts": {"types": 12, "conformances": 6}}
    check_expected(analysis, good, "elf")
    for bad in ({"types": {"main.Box": {"size": 8}}}, {"types": {"main.Point": {"field_types": ["Swift.Int", "Swift.String"]}}},
                {"types": {"main.Point": {"conformances": []}}}, {"counts": {"types": 11}},
                {"types": {"main.Point": {"reason": "x"}}}, {"types": {"main.Nope": {}}}):
        with pytest.raises(AssertionError):
            check_expected(analysis, bad, "elf")
    check_expected(analysis, {"types": {"main.Box": {"size": 8}}}, "mach-o")


@pytest.mark.skipif(not os.environ.get("SWIFT_RECOVER_PERF"), reason="opt-in: set SWIFT_RECOVER_PERF=1")
def test_fifty_thousand_types_in_time():
    b = SwiftImageBuilder()
    main = b.module("perf")
    for index in range(50_000):
        descriptor = b.struct(f"perf.T{index}", main, [("a", [b"Si"], 2), ("b", [b"Sb"], 0)])
        b.value_metadata(f"perf.T{index}", descriptor, b.extern("$sBi128_WV"), [0, 8])
    fx = b.build()
    # CPU time (time.process_time), so load from other processes does not count against the limit.
    start = time.process_time()
    analysis = analyze(fx.image, locate(fx.sections, fx.symbols), objc_interop=True)
    plan = plan_types(analysis)
    elapsed = time.process_time() - start
    assert len(analysis.types) == 50_000 and len(plan.structs) == 50_000
    assert elapsed < 120, f"{elapsed:.1f} s of CPU time"
