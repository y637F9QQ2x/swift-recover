from __future__ import annotations

import pytest

from swift_recover.core.context import CStringCache
from swift_recover.core.errors import LimitError, ParseError
from swift_recover.core.fields import FIELD_KINDS, parse_field_descriptor, walk_fieldmd
from swift_recover.core.image import MemoryImage, Region

from swiftfixtures import SwiftImageBuilder, ref, zoo


def test_struct_class_and_enum_descriptors_of_the_zoo():
    fx = zoo()
    point = parse_field_descriptor(fx.image, fx.addr("fields:main.Point"))
    assert point.kind == 0 and point.kind_name == "struct" and point.record_size == 12 and point.size == 40
    assert [(r.name, r.type.raw, r.var, r.indirect, r.artificial, r.error) for r in point.records] == [
        ("x", b"Si", True, False, False, ""), ("y", b"Si", True, False, False, "")]
    assert point.type_name.refs[0].target.address == fx.addr("desc:main.Point") and point.superclass is None
    dog = parse_field_descriptor(fx.image, fx.addr("fields:main.Dog"))
    assert dog.kind_name == "class" and dog.superclass.refs[0].target.address == fx.addr("desc:main.Animal")
    assert [r.var for r in dog.records] == [True, False]
    shape = parse_field_descriptor(fx.image, fx.addr("fields:main.Shape"))
    assert shape.kind_name == "multi-payload enum"
    assert [(r.name, r.indirect, r.type is None) for r in shape.records] == [
        ("circle", False, False), ("node", True, False), ("none", False, True)]
    direction = parse_field_descriptor(fx.image, fx.addr("fields:main.Direction"))
    assert direction.kind_name == "enum" and all(r.type is None for r in direction.records)
    assert FIELD_KINDS[8] == "COM protocol"


def build_fields(record_size=12, count=None, kind=0, extra=b"", records=None):
    b = SwiftImageBuilder()
    main = b.module("m")
    records = records if records is not None else [("a", [b"Si"], 2), ("b", [b"Sb"], 0)]
    label = b._fields("desc:m.T", kind, records, record_size=record_size)
    item = b.items[label]
    if count is not None:
        item.data[12:16] = count.to_bytes(4, "little")
    item.data += extra
    b.struct("m.T", main, [], with_fields=False)
    return b.build(), label


@pytest.mark.parametrize("record_size", [12, 16, 64])
def test_record_size_steps(record_size):
    fx, label = build_fields(record_size)
    descriptor = parse_field_descriptor(fx.image, fx.addr(label))
    assert [r.name for r in descriptor.records] == ["a", "b"] and descriptor.record_size == record_size
    assert descriptor.records[1].address - descriptor.records[0].address == record_size
    assert descriptor.size == 16 + 2 * record_size


@pytest.mark.parametrize("record_size", [0, 8, 11, 13, 68, 1000])
def test_bad_record_sizes(record_size):
    fx, label = build_fields()
    data = bytearray(fx.image.regions[1].data)
    offset = fx.addr(label) - fx.image.regions[1].start
    data[offset + 10:offset + 12] = record_size.to_bytes(2, "little")
    image = MemoryImage([fx.image.regions[0], Region(fx.image.regions[1].start, bytes(data))] +
                        list(fx.image.regions[2:]))
    with pytest.raises(ParseError, match="record size"):
        parse_field_descriptor(image, fx.addr(label))


def test_counts_are_capped_and_must_fit():
    fx, label = build_fields(count=65537)
    with pytest.raises(LimitError):
        parse_field_descriptor(fx.image, fx.addr(label))
    fx, label = build_fields(count=1000)
    with pytest.raises(ParseError, match="do not fit"):
        parse_field_descriptor(fx.image, fx.addr(label))


def test_unknown_kind_alignment_and_truncation():
    fx, label = build_fields(kind=9)
    with pytest.raises(ParseError, match="kind 9"):
        parse_field_descriptor(fx.image, fx.addr(label))
    with pytest.raises(ParseError, match="aligned"):
        parse_field_descriptor(fx.image, fx.addr(label) + 2)
    region = fx.image.regions[1]
    with pytest.raises(ParseError, match="truncated"):
        parse_field_descriptor(fx.image, region.end - 8)
    with pytest.raises(ParseError):
        parse_field_descriptor(fx.image, 0x10)


def test_records_with_unreadable_names_or_types_keep_their_place():
    b = SwiftImageBuilder()
    main = b.module("m")
    label = b._fields("desc:m.T", 0, [("ok", [b"Si"], 0), ("bad", [b"Si"], 0), (b"\xff", None, 0),
                                       ("noname", [b"Si"], 0)])
    item = b.items[label]
    item.fixups = [f for f in item.fixups if f[0] not in (16 + 12 + 4, 16 + 12 + 8)]
    item.data[16 + 12 + 4:16 + 12 + 8] = (0x7FFFFFF0).to_bytes(4, "little")   # type far outside
    item.data[16 + 12 + 8:16 + 12 + 12] = (0x7FFFFFF0).to_bytes(4, "little")  # name far outside
    item.fixups = [f for f in item.fixups if f[0] != 16 + 36 + 8]                # the last name is null
    b.struct("m.T", main, [], with_fields=False)
    fx = b.build()
    records = parse_field_descriptor(fx.image, fx.addr(label)).records
    assert records[0].name == "ok" and records[0].error == ""
    assert records[1].type is None and records[1].name == "" and "unmapped" in records[1].error
    assert records[2].name == "�" and records[2].error == "field name is not valid UTF-8"
    assert records[3].name == "" and records[3].error == ""


def test_walk_fieldmd():
    fx = zoo()
    start, end = next((s, e) for name, s, e in fx.sections if name == "__swift5_fieldmd")
    found, warnings = walk_fieldmd(fx.image, start, end, tick=lambda: None)
    assert len(found) == 13 and warnings == []
    assert [d.address for d in found] == sorted(d.address for d in found)
    found, warnings = walk_fieldmd(fx.image, start, end - 4)
    assert len(found) == 13 and "runs past the end" in warnings[0]


def test_walk_fieldmd_stops_at_bad_data():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("a", [b"Si"], 0)])
    bad = b.add("fieldmd", "fields:bad", b"\x00" * 8 + b"\x00\x00\x05\x00" + b"\x00" * 4)
    b.struct("m.B", main, [("b", [ref("desc:m.A")], 0)])
    fx = b.build()
    start, end = next((s, e) for name, s, e in fx.sections if name == "__swift5_fieldmd")
    found, warnings = walk_fieldmd(fx.image, start, end)
    assert len(found) == 1 and "could not be read past" in warnings[0] and bad is not None


def test_the_walk_steps_over_a_descriptor_of_an_unknown_kind():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("a", [b"Si"], 0)])
    b.items["fields:m.A"].data[8:10] = (42).to_bytes(2, "little")   # a kind no compiler emits today
    b.struct("m.B", main, [("b", [b"Sb"], 0)])
    fx = b.build()
    start, end = next((s, e) for name, s, e in fx.sections if name == "__swift5_fieldmd")
    found, warnings = walk_fieldmd(fx.image, start, end)
    assert warnings == [] and [d.kind_name for d in found] == ["kind 42", "struct"]
    assert [r.name for r in found[1].records] == ["b"]
    with pytest.raises(ParseError, match="kind 42"):
        parse_field_descriptor(fx.image, fx.addr("fields:m.A"))


def test_record_budget_names_cache_and_polling():
    from swift_recover.core.mangled import NameCache

    records = [(f"f{i}", [b"Si"], 0) for i in range(200)]
    fx, label = build_fields(records=records)
    with pytest.raises(LimitError, match="200 field records are more than the 199"):
        parse_field_descriptor(fx.image, fx.addr(label), max_records=199)
    with pytest.raises(LimitError, match="more than the 0 this analysis"):
        parse_field_descriptor(fx.image, fx.addr(label), max_records=-5)
    names = NameCache(fx.image)
    ticks = []
    descriptor = parse_field_descriptor(fx.image, fx.addr(label), names, lambda: ticks.append(1), max_records=200)
    assert len(descriptor.records) == 200 and len(ticks) == 4
    again = parse_field_descriptor(fx.image, fx.addr(label), names)
    assert all(a.type is b.type for a, b in zip(descriptor.records, again.records))


def test_records_that_share_a_name_share_one_string():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.A", main, [("a", [b"Si"], 0), ("b", [b"Si"], 0), ("c", [b"Si"], 0)])
    b.struct("m.B", main, [("z", [b"Si"], 0)])
    shared = next(target for offset, _kind, target, _addend in b.items["fields:m.A"].fixups if offset == 24)
    for label in ("fields:m.A", "fields:m.B"):  # every record names the first one's string
        item = b.items[label]
        item.fixups = [(offset, kind, shared if offset >= 24 and (offset - 24) % 12 == 0 else target, addend)
                       for offset, kind, target, addend in item.fixups]
    fx = b.build()
    strings = CStringCache(fx.image)
    a = parse_field_descriptor(fx.image, fx.addr("fields:m.A"), strings=strings)
    again = parse_field_descriptor(fx.image, fx.addr("fields:m.B"), strings=strings)
    names = [record.name for record in a.records + again.records]
    assert names == ["a"] * 4 and len({id(name) for name in names}) == 1 and len(strings) == 1
    start, end = next((s, e) for n, s, e in fx.sections if n == "__swift5_fieldmd")
    walked, _warnings = walk_fieldmd(fx.image, start, end, strings=strings)
    assert all(record.name is names[0] for descriptor in walked for record in descriptor.records)
    plain = parse_field_descriptor(fx.image, fx.addr("fields:m.A"))  # without a cache: equal, not shared
    assert [record.name for record in plain.records] == ["a"] * 3
