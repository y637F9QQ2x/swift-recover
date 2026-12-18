"""Mutation fuzzing: malformed input only ever raises ParseError (or LimitError), and never hangs.

Each parser gets at least :data:`ITERATIONS` mutated inputs from one seeded
generator: bit flips, bytes forced to 0x00/0xFF/0x7F/0x80, truncation,
count fields inflated to 0xFFFFFFFF/0x7FFFFFFF and relative pointers turned
to point at themselves, out of range or back at their neighbors.  The time
bounds are CPU time (``time.process_time``), so other processes competing for
the CPU cannot trip them; they only catch algorithmic regressions (they are far
above what a case needs) and are not benchmarks.
"""

from __future__ import annotations

import os
import random
import time

import pytest

from swift_recover.core.conformances import (decode_conformance_record, decode_protocol_record, decode_type_record,
                                             parse_assoc, parse_conformance, walk_assocty, walk_records)
from swift_recover.core.context import ContextTable, CStringCache, parse_context
from swift_recover.core.errors import ParseError
from swift_recover.core.fields import parse_field_descriptor, walk_fieldmd
from swift_recover.core.image import MemoryImage, Region
from swift_recover.core.mangled import MangledName, NameCache, SymRef, raw_text, read_mangled, render, symbol_type
from swift_recover.core.metadata import find_layouts
from swift_recover.core.recover import analyze
from swift_recover.core.report import (descriptor_comment, markdown_report, metadata_summary, plaintext_report,
                                       read_state, type_dump)
from swift_recover.core.sections import locate
from swift_recover.core.structs import plan_types
from swift_recover.core.image import Target

from swiftfixtures import zoo

#: Opt-in (SWIFT_RECOVER_PERF=1): the CPU-time bounds below are machine-dependent, so they are asserted only
#: when this is set; every functional assertion runs regardless.
PERF = bool(os.environ.get("SWIFT_RECOVER_PERF"))
ITERATIONS = 2000
SEED = 0x5717
#: CPU-time algorithmic-regression guards (``time.process_time``), not benchmarks: seconds of CPU time one case
#: and one whole test may use.
CASE_SECONDS = 0.5
TOTAL_SECONDS = 60.0
#: Values above every cap, and values exactly at and just under the caps (fields 65,536, associated types 4,096,
#: symbolic references 256, list entries 1,048,576), so the accepted at-cap paths run too.
INFLATED = (0xFFFFFFFF, 0x7FFFFFFF, 0x80000000, 0x10000, 65537, 65535, 4096, 4095, 4097, 256, 255, 1 << 20,
            (1 << 20) - 1)
POINTERS = (0, 1, -4, -8, 4, 0x7FFFFFFF, -0x80000000, 2, 3)


def mutate(rng: random.Random, data: bytes, big_endian: bool = False) -> bytes:
    buf = bytearray(data)
    if not buf:
        return bytes(buf)
    order = "big" if big_endian else "little"
    for _ in range(rng.randint(1, 8)):
        choice = rng.random()
        position = rng.randrange(len(buf))
        if choice < 0.35:
            buf[position] ^= 1 << rng.randrange(8)
        elif choice < 0.55:
            buf[position] = rng.choice((0x00, 0xFF, 0x7F, 0x80))
        elif choice < 0.7:
            aligned = position - position % 4
            if aligned + 4 <= len(buf):
                buf[aligned:aligned + 4] = rng.choice(INFLATED).to_bytes(4, order)
        elif choice < 0.9:
            aligned = position - position % 4
            if aligned + 4 <= len(buf):
                buf[aligned:aligned + 4] = rng.choice(POINTERS).to_bytes(4, order, signed=True)
        elif choice < 0.95:
            del buf[rng.randrange(len(buf)):]
            if not buf:
                buf = bytearray(b"\x00")
        else:
            buf[position:position + 1] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 3)))
    return bytes(buf)


class Fuzz:
    """A seeded stream of mutated zoo images (64-bit Mach-O, 32-bit ELF, big-endian ELF and 32-bit big-endian
    ELF in turn)."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)
        self.bases = [zoo(), zoo(ptrsize=4, fmt="elf"), zoo(big_endian=True, fmt="elf"),
                      zoo(ptrsize=4, big_endian=True, fmt="elf")]
        self.started = time.process_time()

    def image(self, index: int, regions=("text", "data")):
        fx = self.bases[index % len(self.bases)]
        mutated = [Region(r.start, mutate(self.rng, r.data, fx.big_endian) if r.name in regions else r.data, r.name,
                          r.writable, r.executable, r.scan) for r in fx.image.regions]
        return fx, MemoryImage(mutated, ptrsize=fx.ptrsize, big_endian=fx.big_endian, names=fx.names)

    def run(self, case) -> None:
        # CPU-time algorithmic-regression guard, not a benchmark: load from other processes does not count.
        start = time.process_time()
        try:
            case()
        except ParseError:
            pass
        elapsed = time.process_time() - start
        if PERF:
            assert elapsed < CASE_SECONDS, f"one case took {elapsed:.2f} s of CPU time"
            assert time.process_time() - self.started < TOTAL_SECONDS


def labels(fx, prefix):
    return [address for label, address in fx.labels.items() if label.startswith(prefix)]


def section(fx, key):
    names = {"types": ("__swift5_types", "swift5_type_metadata"), "fieldmd": ("__swift5_fieldmd", "swift5_fieldmd"),
             "protos": ("__swift5_protos", "swift5_protocols"), "proto": ("__swift5_proto",
                                                                         "swift5_protocol_conformances"),
             "assocty": ("__swift5_assocty", "swift5_assocty")}[key]
    return next((start, end) for name, start, end in fx.sections if name in names)


def test_fuzz_sections_locate():
    rng = random.Random(SEED)
    names = ["__swift5_types", "__TEXT.__swift5_fieldmd", "swift5_protocols", ".swift5_assocty", "__swift3_typeref",
             "__TEXT,__swift5_proto", "x", "", ".text", "swift5_type_metadata", "__start_swift5_fieldmd"]
    fuzz = Fuzz(SEED)
    for _ in range(ITERATIONS):
        sections = []
        for _ in range(rng.randint(0, 12)):
            name = rng.choice(names)
            if rng.random() < 0.2:
                name = mutate(rng, name.encode()).decode("latin-1")
            start = rng.choice((0, 1, -5, 0x1000, rng.randrange(1 << 40)))
            entry = (name, start, start + rng.choice((0, 3, 4, -8, 0x10, 1 << 33)))
            sections.append(entry if rng.random() > 0.05 else rng.choice((None, (name,), (name, "a", "b"))))
        symbols = [(rng.choice(("__start_swift5_fieldmd", "__stop_swift5_fieldmd", "__start_swift5_assocty", "x")),
                    rng.randrange(1 << 20)) for _ in range(rng.randint(0, 4))]
        fuzz.run(lambda: locate(sections, symbols))


def test_fuzz_context_descriptors_and_names():
    fuzz = Fuzz(SEED + 1)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("text",))

        def case():
            table = ContextTable(image)
            for address in labels(fx, "desc:") + labels(fx, "ext:") + labels(fx, "anon:"):
                try:
                    table.get(address)
                except ParseError:
                    pass
                assert isinstance(table.full_name(address), str)
        fuzz.run(case)


def test_fuzz_field_descriptors():
    fuzz = Fuzz(SEED + 2)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("text",))

        def case():
            for address in labels(fx, "fields:"):
                try:
                    descriptor = parse_field_descriptor(image, address)
                    assert len(descriptor.records) <= 65536
                except ParseError:
                    pass
            start, end = section(fx, "fieldmd")
            found, warnings = walk_fieldmd(image, start, end)
            assert len(found) <= (end - start) // 16 + 1 and len(warnings) <= 2
        fuzz.run(case)


def test_fuzz_conformances_lists_and_associated_types():
    fuzz = Fuzz(SEED + 3)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("text",))

        def case():
            for key, decode in (("types", decode_type_record), ("protos", decode_protocol_record),
                                ("proto", decode_conformance_record)):
                start, end = section(fx, key)
                items, _warnings = walk_records(image, start, end, decode)
                if key == "proto":
                    for address in items:
                        try:
                            parse_conformance(image, address)
                        except ParseError:
                            pass
            for address in labels(fx, "assoc#"):
                try:
                    parse_assoc(image, address)
                except ParseError:
                    pass
            start, end = section(fx, "assocty")
            walk_assocty(image, start, end)
        fuzz.run(case)


def test_fuzz_mangled_names_from_images():
    fuzz = Fuzz(SEED + 4)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("text",))
        table = ContextTable(image)

        def case():
            for address in labels(fx, "mangled"):
                try:
                    name = read_mangled(image, address)
                except ParseError:
                    continue
                text = render(name, table.resolve)
                assert text is None or (isinstance(text, str) and len(text) <= 4096)
                assert isinstance(raw_text(name, table.resolve), str)
        fuzz.run(case)


ALPHABET = b"SsiybGgXwloputmBVCOP_0123456789aAqxdfhD" + bytes(range(1, 0x20)) + b"\xff\x7f "


def test_fuzz_renderer_with_random_names():
    rng = random.Random(SEED + 5)
    fuzz = Fuzz(SEED + 5)

    def resolve(ref):
        choice = ref.target.address % 4 if ref.target.address is not None else 3
        return [("main.Point", "struct"), ("main.P", "protocol"), ("main.C", "class"), None][choice]

    for _ in range(ITERATIONS):
        raw = bytes(rng.choice(ALPHABET) for _ in range(rng.randint(0, 64)))
        refs = tuple(SymRef(1, offset, Target(rng.randrange(8), None), 5) for offset in
                     sorted(rng.sample(range(max(1, len(raw))), min(len(raw), rng.randint(0, 3)))))
        name = MangledName(0, raw, refs)

        def case():
            text = render(name, resolve)
            assert text is None or len(text) <= 4096
            assert isinstance(raw_text(name, resolve), str)
            symbol_type("$s" + raw.decode("latin-1") + "Mn")
        fuzz.run(case)


def test_fuzz_static_metadata_search():
    fuzz = Fuzz(SEED + 6)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("data",))
        clean = ContextTable(fx.image)
        descriptors = [clean.get(a) for a in labels(fx, "desc:") if clean.try_get(a) is not None]

        def case():
            for objc in (fx.objc, None):
                result = find_layouts(image, descriptors, objc)
                assert set(result) <= {d.address for d in descriptors}
        fuzz.run(case)


def test_fuzz_end_to_end():
    fuzz = Fuzz(SEED + 7)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index)
        sections = locate(fx.sections, fx.symbols)

        def case():
            analysis = analyze(image, sections, objc_interop=fx.objc)
            plan = plan_types(analysis)
            if index % 50 == 0:
                assert markdown_report(analysis, "T", "x", plan=plan) and type_dump(analysis, plan=plan)
        start = time.process_time()  # CPU-time algorithmic-regression guard, not a benchmark
        case()  # analyze itself never raises for bad data
        if PERF:
            assert time.process_time() - start < CASE_SECONDS


@pytest.mark.parametrize("seed", range(3))
def test_fuzz_mutation_is_deterministic(seed):
    data = bytes(range(64))
    assert mutate(random.Random(seed), data) == mutate(random.Random(seed), data)


# --------------------------------------------------------------------------- structural mutations

#: CPU-time bounds (``time.process_time``) of the structural fuzz: one case takes milliseconds (a few seconds for
#: an at-cap descriptor under coverage); these are algorithmic-regression guards, not benchmarks, and load from
#: other processes does not count against them.
STRUCTURAL_SECONDS = 30.0
STRUCTURAL_TOTAL = 400.0
ODD_NAMES = ("", "$s", "$sBi64_WV", "_$sBi8_WV", "\x00\x01junk", "OBJC_CLASS_$_" + "\n" * 100, "$s" + "1" * 100 + "Mn",
             "café$s4main1TVMn", "__start_swift5_fieldmd", "$s4main5PointVMn", "$sSo8NSObjectCMn")


class Patcher:
    """A writable copy of a fixture's image, with a scratch region after it for new names and descriptors."""

    def __init__(self, fx) -> None:
        self.fx = fx
        self.order = "big" if fx.big_endian else "little"
        self.regions = fx.image.regions
        self.datas = [bytearray(region.data) for region in self.regions]
        end = max(region.end for region in self.regions)
        self.scratch_start = (end + 0xFFFF) // 0x10000 * 0x10000
        self.scratch = bytearray()

    def _where(self, addr: int):
        for data, region in zip(self.datas, self.regions):
            if region.start <= addr < region.end:
                return data, addr - region.start
        if self.scratch_start <= addr < self.scratch_start + len(self.scratch):
            return self.scratch, addr - self.scratch_start
        return None, 0

    def write(self, addr: int, data: bytes) -> None:
        buffer, offset = self._where(addr)
        if buffer is not None and offset + len(data) <= len(buffer):
            buffer[offset:offset + len(data)] = data

    def u32(self, addr: int, value: int) -> None:
        self.write(addr, (value & 0xFFFFFFFF).to_bytes(4, self.order))

    def u16(self, addr: int, value: int) -> None:
        self.write(addr, (value & 0xFFFF).to_bytes(2, self.order))

    def rel(self, field: int, target: int) -> None:
        self.u32(field, target - field)

    def add(self, data: bytes, align: int = 16) -> int:
        self.scratch += bytes((-len(self.scratch)) % align)
        at = self.scratch_start + len(self.scratch)
        self.scratch += data
        return at

    def image(self, names) -> MemoryImage:
        regions = [Region(r.start, bytes(d), r.name, r.writable, r.executable, r.scan)
                   for r, d in zip(self.regions, self.datas)]
        if self.scratch:
            regions.append(Region(self.scratch_start, bytes(self.scratch), "scratch", False, False, True))
        return MemoryImage(regions, ptrsize=self.fx.ptrsize, big_endian=self.fx.big_endian, names=names)


def _layout_of(fx):
    """The kinds of the zoo's descriptors and the records of its field descriptors (read once per base)."""
    table = ContextTable(fx.image)
    kinds = {}
    for label, address in fx.labels.items():
        if label.startswith(("desc:", "ext:", "anon:")):
            found = table.try_get(address)
            if found is not None:
                kinds[address] = found.kind
    fields = {address: parse_field_descriptor(fx.image, address) for label, address in fx.labels.items()
              if label.startswith("fields:")}
    return kinds, fields


def structural(rng: random.Random, fx, layout):
    """``fx`` with 1 to 4 structural changes: counts at their caps, padding runs, shared or overlapping pointers,
    duplicate names, names that fan out, parent cycles and hostile symbol names."""
    kinds, fields = layout
    p = Patcher(fx)
    names = dict(fx.names)
    types = [a for a, k in kinds.items() if k in (16, 17, 18)]
    extensions = [a for a, k in kinds.items() if k == 1]
    descriptors = list(fields)
    for _ in range(rng.randint(1, 4)):
        choice = rng.randrange(8)
        if choice == 0:  # a count at, just under or just over its cap
            if rng.random() < 0.5:
                p.u32(rng.choice(descriptors) + 12, rng.choice((65536, 65535, 65537, 4096, 1, 0)))
            else:
                target = rng.choice(types)
                p.u32(target + {16: 36, 17: 20, 18: 24}[kinds[target]], rng.choice((65536, 65535, 256, 257, 0, 1)))
            for label, address in fx.labels.items():
                if label.startswith("assoc#") and rng.random() < 0.3:
                    p.u32(address + 8, rng.choice((4096, 4095, 4097)))
        elif choice == 1:  # a run of 0xFF padding before a name that many records share
            name = p.add(b"\xff" * rng.choice((64, 4095, 4096, 5000, 1 << 16)) + b"Si\x00", 2)
            for descriptor in rng.sample(descriptors, rng.randint(1, len(descriptors))):
                for record in fields[descriptor].records:
                    p.rel(record.address + 4, name)
        elif choice == 2:  # types that share one field descriptor, or point into the middle of one
            shared = rng.choice(descriptors)
            for target in rng.sample(types, rng.randint(1, len(types))):
                p.rel(target + 16, shared + rng.choice((0, 0, 4, 8, 12, 16, 28)))
        elif choice == 3:  # every record of a descriptor named like its first record
            descriptor = fields[rng.choice(descriptors)]
            first = fx.image.rel_direct(descriptor.records[0].address + 8) if descriptor.records else None
            if first is not None:
                for record in descriptor.records:
                    p.rel(record.address + 8, first)
        elif choice == 4 and extensions:  # an extension whose name refers to a type many times
            refs = rng.choice((2, 16, 255, 256, 257))
            target = rng.choice(types)
            at = p.add(bytes(5 * refs + 1), 2)
            for index in range(refs):
                p.write(at + 5 * index, b"\x01")
                p.rel(at + 5 * index + 1, target)
            p.rel(rng.choice(extensions) + 8, at)
        elif choice == 5:  # a large field descriptor of empty records, at or just under the caps
            count = 65535 if rng.random() < 0.01 else rng.choice((255, 256, 4095, 4096))
            big = p.add(bytes(16 + 12 * count), 4)
            p.u16(big + 10, 12)
            p.u32(big + 12, count)
            for target in rng.sample(types, rng.randint(1, 3)):
                p.rel(target + 16, big)
                if kinds[target] == 17:
                    p.u32(target + 20, count)
        elif choice == 6:  # long or odd symbol names, also at the descriptors themselves
            for address in rng.sample(sorted(names), rng.randint(1, len(names))):
                names[address] = rng.choice(ODD_NAMES + ("$s" + "a" * rng.choice((10, 5000, 1 << 16)),))
            names[rng.choice(types)] = rng.choice(ODD_NAMES)
        else:  # a parent pointer to another context, which may close a cycle
            p.rel(rng.choice(list(kinds)) + 4, rng.choice(list(kinds)))
    return p.image(names)


def test_fuzz_structural_mutations_end_to_end():
    rng = random.Random(SEED + 8)
    bases = [zoo(), zoo(ptrsize=4, fmt="elf"), zoo(big_endian=True, fmt="elf"),
             zoo(ptrsize=4, big_endian=True, fmt="elf")]
    layouts = [_layout_of(fx) for fx in bases]
    started = time.process_time()  # CPU-time algorithmic-regression guards, not benchmarks
    for index in range(ITERATIONS):
        fx = bases[index % len(bases)]
        image = structural(rng, fx, layouts[index % len(bases)])
        start = time.process_time()
        analysis = analyze(image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)
        plan = plan_types(analysis)
        assert markdown_report(analysis, "T", "x", plan=plan) and type_dump(analysis, plan=plan)
        for item in analysis.types[:4]:
            descriptor_comment(item, reason=plan.reason(item.address))
        elapsed = time.process_time() - start
        if PERF:
            assert elapsed < STRUCTURAL_SECONDS, f"case {index} took {elapsed:.2f} s of CPU time"
            assert time.process_time() - started < STRUCTURAL_TOTAL


def test_fuzz_plans_and_reports():
    fuzz = Fuzz(SEED + 9)
    display = {"x": "T", "Si": "\x00\n`|#" * 10}
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index)
        analysis = analyze(image, locate(fx.sections, fx.symbols), objc_interop=fx.objc)

        def case():
            plan = plan_types(analysis, display, ptrsize=fx.ptrsize)
            markdown = markdown_report(analysis, "T", "x", [("a|b", "c\nd")], display, plan)
            plaintext = plaintext_report(analysis, "T", "x", [("a", "b")], display, plan)
            dump = type_dump(analysis, display, plan)
            assert markdown and plaintext.endswith("\n") and dump.endswith("\n")
            for item in analysis.types:
                comment = descriptor_comment(item, display, plan.reason(item.address))
                assert len(comment.split("\n")) <= 32
            summary = metadata_summary(analysis, [p.name for p in plan.structs] + [p.name for p in plan.enums])
            assert read_state(summary)["types_created"] == summary["types_created"]
        fuzz.run(case)


def _random_value(rng: random.Random, depth: int = 0):
    choice = rng.randrange(9 if depth < 4 else 6)
    if choice == 0:
        return rng.choice((None, True, False))
    if choice == 1:
        return rng.choice((0, 1, -1, 2, 1 << 70, 99))
    if choice == 2:
        return rng.random()
    if choice == 3:
        return rng.choice(("", "swift-recover", "x" * rng.choice((1, 4096, 4097, 10000)), "\x00\n", "m.T"))
    if choice == 4:
        return b"\x00\xff"
    if choice == 5:
        return ("tuple", 1)
    if choice == 6:
        return [_random_value(rng, depth + 1) for _ in range(rng.randint(0, 6))]
    if choice == 7:
        return {rng.choice(("format", "version", "types_created", "type_fingerprints", "x", 5)):
                _random_value(rng, depth + 1) for _ in range(rng.randint(0, 6))}
    return {"format": "swift-recover", "version": rng.choice((1, 1, 0, 2, True, "1")),
            "types_created": _random_value(rng, depth + 1), "type_fingerprints": _random_value(rng, depth + 1)}


def test_fuzz_read_state():
    rng = random.Random(SEED + 10)
    fuzz = Fuzz(SEED + 10)
    accepted = 0
    for _ in range(ITERATIONS):
        value = _random_value(rng)
        if rng.random() < 0.6:  # mostly a summary of the right format with odd contents
            value = {"format": "swift-recover", "version": 1, "types_created": _random_value(rng, 1),
                     "type_fingerprints": _random_value(rng, 1), "types": value}
            if rng.random() < 0.5:
                names = [rng.choice(("a", "m.T", "x" * 4097, 5)) for _ in range(rng.randint(0, 5))]
                value["types_created"] = names
                value["type_fingerprints"] = {str(n): rng.choice(("f" * 32, "f" * 129, 3)) for n in names}
        state = read_state(value)
        if state is not None:
            accepted += 1
            assert all(isinstance(n, str) and len(n) <= 4096 for n in state["types_created"])
            prints = state["type_fingerprints"]
            assert all(isinstance(v, str) and k in state["types_created"] for k, v in prints.items())
        fuzz.run(lambda: read_state(value))
    assert accepted > 800


PROTOCOL_SEEDS = (b"s5Error_pSg", b"So8NSCoding_p", b"s5Error_So8NSCodingp", b"SaySo8NSCoding_pG", b"s5Error_Xl",
                  b"4main5OuterV5Inner_p", b"s6ResultOySis5Error_pG")
PROTOCOL_ALPHABET = b"sSo_pXlyGg0123456789aEVCOPrRiq"


def test_fuzz_protocol_lists_and_protocol_descriptor_symbols():
    """Protocol lists in the ``context decl-name`` form and ``Mp`` symbols, mutated: text or ``None``, never an
    exception."""
    rng = random.Random(SEED + 12)
    fuzz = Fuzz(SEED + 12)
    for _ in range(ITERATIONS):
        raw = bytearray(rng.choice(PROTOCOL_SEEDS))
        for _step in range(rng.randint(1, 4)):
            position = rng.randrange(len(raw) + 1)
            choice = rng.random()
            if choice < 0.4 and raw:
                raw[min(position, len(raw) - 1)] = rng.choice(PROTOCOL_ALPHABET)
            elif choice < 0.7:
                raw.insert(position, rng.choice(PROTOCOL_ALPHABET))
            elif raw:
                del raw[min(position, len(raw) - 1)]
        data = bytes(raw)

        def case():
            text = render(MangledName(0, data))
            assert text is None or (isinstance(text, str) and len(text) <= 4096)
            info = symbol_type("$s" + data.decode("latin-1") + "Mp")
            assert info is None or (info.suffix == "Mp" and (info.text is None or len(info.text) <= 4096))
        fuzz.run(case)


def _outcome(parse):
    try:
        return parse()
    except ParseError:
        return "error"


def test_fuzz_parsers_give_the_same_records_through_the_name_caches():
    """On mutated images, every parser gives the same result (or an error) through the shared name
    caches, asked twice, as without them."""
    fuzz = Fuzz(SEED + 13)
    for index in range(ITERATIONS):
        fx, image = fuzz.image(index, ("text",))

        def case():
            names, strings = NameCache(image), CStringCache(image)
            table = ContextTable(image, names, strings=strings)
            for address in labels(fx, "desc:") + labels(fx, "ext:") + labels(fx, "anon:"):
                expected = _outcome(lambda: parse_context(image, address))
                for _ in range(2):
                    assert _outcome(lambda: table.get(address)) == expected
            for address in labels(fx, "fields:"):
                expected = _outcome(lambda: parse_field_descriptor(image, address))
                for _ in range(2):
                    assert _outcome(lambda: parse_field_descriptor(image, address, names, strings=strings)) == expected
            for address in labels(fx, "conformance#"):
                expected = _outcome(lambda: parse_conformance(image, address))
                for _ in range(2):
                    assert _outcome(lambda: parse_conformance(image, address, strings)) == expected
            for address in labels(fx, "assoc#"):
                expected = _outcome(lambda: parse_assoc(image, address))
                for _ in range(2):
                    assert _outcome(lambda: parse_assoc(image, address, names, None, strings)) == expected
        fuzz.run(case)
