from __future__ import annotations

import pytest

from swift_recover.core.conformances import (DIRECT_OBJC_CLASS_NAME, DIRECT_TYPE_DESCRIPTOR, INDIRECT_OBJC_CLASS,
                                             INDIRECT_TYPE_DESCRIPTOR, decode_conformance_record,
                                             decode_protocol_record, decode_type_record, parse_assoc,
                                             parse_conformance, walk_assocty, walk_records)
from swift_recover.core.context import CStringCache
from swift_recover.core.errors import LimitError, ParseError
from swift_recover.core.image import MemoryImage, Region, Target

from swiftfixtures import SwiftImageBuilder, ref, zoo


def section(fx, key_name):
    return next((s, e) for name, s, e in fx.sections if name == key_name)


def test_type_records_of_the_zoo():
    fx = zoo()
    start, end = section(fx, "__swift5_types")
    records, warnings = walk_records(fx.image, start, end, decode_type_record, tick=lambda: None)
    assert warnings == [] and len(records) == 13
    assert records[0].kind == DIRECT_TYPE_DESCRIPTOR and records[0].target == Target(fx.addr("desc:main.Point"))
    external = records[-1]
    assert external.kind == INDIRECT_TYPE_DESCRIPTOR and external.target.address is None
    assert fx.image.target_name(external.target) == "$s3Lib3FooVMn"


def test_protocol_records_of_the_zoo():
    fx = zoo()
    start, end = section(fx, "__swift5_protos")
    targets, warnings = walk_records(fx.image, start, end, decode_protocol_record)
    assert targets[0] == Target(fx.addr("desc:main.Container")) and targets[1].address is None and not warnings


def test_conformances_of_the_zoo():
    fx = zoo()
    start, end = section(fx, "__swift5_proto")
    addresses, _ = walk_records(fx.image, start, end, decode_conformance_record)
    found = [parse_conformance(fx.image, address) for address in addresses]
    equatable, container, nsstring, nsarray, int_container, box = found
    assert equatable.type_kind == DIRECT_TYPE_DESCRIPTOR and equatable.type_target == Target(fx.addr("desc:main.Point"))
    assert equatable.protocol.address is None and fx.image.target_name(equatable.protocol) == "$sSQMp"
    assert equatable.witness_table is not None and not equatable.retroactive and equatable.conditional == 0
    assert container.protocol == Target(fx.addr("desc:main.Container"))
    assert nsstring.type_kind == DIRECT_OBJC_CLASS_NAME and nsstring.objc_name == "NSString"
    assert nsstring.type_target is None
    assert nsarray.type_kind == INDIRECT_OBJC_CLASS and nsarray.type_target.address is None
    assert fx.image.target_name(nsarray.type_target) == "OBJC_CLASS_$_NSArray"
    assert int_container.type_kind == INDIRECT_TYPE_DESCRIPTOR and int_container.retroactive
    assert box.generic_witness_table and box.conditional == 1 and not box.resilient_witnesses


def conformance_image(flags, protocol=0x40, reference=0x20, witness=0, big_endian=False):
    order = "big" if big_endian else "little"
    data = bytearray(0x80)
    data[0:4] = protocol.to_bytes(4, order, signed=True)
    data[4:8] = (reference - 4).to_bytes(4, order, signed=True)
    data[8:12] = witness.to_bytes(4, order, signed=True)
    data[12:16] = flags.to_bytes(4, order)
    data[0x20:0x28] = (0x1060).to_bytes(8, order)
    data[0x30:0x34] = b"Cls\x00"
    return MemoryImage([Region(0x1000, bytes(data))], big_endian=big_endian)


@pytest.mark.parametrize("big_endian", [False, True])
def test_parse_conformance_flags_and_kinds(big_endian):
    flags = (1 << 3) | (1 << 6) | (3 << 8) | (1 << 16) | (1 << 17)
    conformance = parse_conformance(conformance_image(flags, witness=0x44, big_endian=big_endian), 0x1000)
    assert conformance.type_kind == INDIRECT_TYPE_DESCRIPTOR and conformance.type_target == Target(0x1060, 0x1020)
    assert conformance.retroactive and conformance.conditional == 3 and conformance.resilient_witnesses
    assert conformance.generic_witness_table and conformance.witness_table == 0x1008 + 0x44
    assert conformance.protocol == Target(0x1040)
    name = parse_conformance(conformance_image(2 << 3, reference=0x30), 0x1000)
    assert name.objc_name == "Cls" and name.witness_table is None
    with pytest.raises(ParseError, match="kind 5"):
        parse_conformance(conformance_image(5 << 3), 0x1000)
    with pytest.raises(ParseError, match="null"):
        parse_conformance(conformance_image(0, reference=4), 0x1000)
    with pytest.raises(ParseError, match="aligned"):
        parse_conformance(conformance_image(0), 0x1002)
    assert parse_conformance(conformance_image(0, protocol=0), 0x1000).protocol is None


def test_decoders_reject_bad_entries():
    image = MemoryImage([Region(0x1000, (0).to_bytes(4, "little") + (6).to_bytes(4, "little") +
                                (0x7FFF0001).to_bytes(4, "little") + bytes(4))])
    with pytest.raises(ParseError, match="null type record"):
        decode_type_record(image, 0x1000)
    with pytest.raises(ParseError, match="kind 2"):
        decode_type_record(image, 0x1004)
    with pytest.raises(ParseError):
        decode_type_record(image, 0x1008)  # indirect through an unmapped slot
    with pytest.raises(ParseError, match="null protocol record"):
        decode_protocol_record(image, 0x1000)
    with pytest.raises(ParseError):
        decode_protocol_record(image, 0x1008)
    assert decode_protocol_record(image, 0x1004) == Target(0x1008)
    with pytest.raises(ParseError, match="null"):
        decode_conformance_record(image, 0x1000)


def test_walk_records_limits_and_skips():
    entries = b"".join(value.to_bytes(4, "little") for value in [0, 0x10, 0, 0x10] + [0] * 40)
    image = MemoryImage([Region(0x1000, entries)])
    items, warnings = walk_records(image, 0x1000, 0x1000 + len(entries), decode_conformance_record, limit=3)
    assert items == [0x1014] and "only the first 3" in warnings[0] and len(warnings) == 3
    items, warnings = walk_records(image, 0x1000, 0x1000 + len(entries), decode_conformance_record)
    assert items == [0x1014, 0x101C] and warnings[-1].endswith("were skipped") and len(warnings) == 33
    assert walk_records(image, 0x1010, 0x1000, decode_conformance_record) == ([], [])


def test_assoc_of_the_zoo():
    fx = zoo()
    start, end = section(fx, "__swift5_assocty")
    found, warnings = walk_assocty(fx.image, start, end, tick=lambda: None)
    assert not warnings and len(found) == 2
    first, second = found
    assert first.conforming.refs[0].target.address == fx.addr("desc:main.Point")
    assert first.protocol.refs[0].target.address == fx.addr("desc:main.Container")
    assert [(name, mangled.raw) for name, mangled in first.records] == [("Item", b"Si")]
    assert second.conforming.raw == b"Si" and second.protocol.raw == b"4main9ContainerP" and first.size == 24
    found, warnings = walk_assocty(fx.image, start, end - 4)
    assert len(found) == 2 and "runs past" in warnings[0]


def assoc_builder(count=1, record_size=8, substituted=True):
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.T", main, [])
    label = b.assoc([ref("desc:m.T")], [b"4main1PP"], [("Item", [b"Si"] if substituted else None)])
    item = b.items[label]
    item.data[8:12] = count.to_bytes(4, "little")
    item.data[12:16] = record_size.to_bytes(4, "little")
    return b.build(), label


def test_parse_assoc_limits():
    fx, label = assoc_builder(substituted=False)
    assert parse_assoc(fx.image, fx.addr(label)).records == (("Item", None),)
    fx, label = assoc_builder(count=4097)
    with pytest.raises(LimitError):
        parse_assoc(fx.image, fx.addr(label))
    for size in (0, 4, 9, 68):
        fx, label = assoc_builder(record_size=size)
        with pytest.raises(ParseError, match="record size"):
            parse_assoc(fx.image, fx.addr(label))
    fx, label = assoc_builder(count=4000)
    with pytest.raises(ParseError, match="do not fit"):
        parse_assoc(fx.image, fx.addr(label))
    with pytest.raises(ParseError, match="aligned"):
        parse_assoc(fx.image, fx.addr(label) + 1)
    region = fx.image.region_at(fx.addr(label))
    with pytest.raises(ParseError, match="truncated"):
        parse_assoc(fx.image, region.end - 8)


def test_walk_assocty_stops_at_bad_data():
    fx, label = assoc_builder(record_size=3)
    start = fx.addr(label)
    found, warnings = walk_assocty(fx.image, start, start + 24)
    assert found == [] and "could not be read past" in warnings[0]


def test_parse_assoc_reads_names_through_the_cache_and_polls():
    from swift_recover.core.mangled import NameCache

    fx = zoo()
    start, end = section(fx, "__swift5_assocty")
    names = NameCache(fx.image)
    ticks = []
    found, warnings = walk_assocty(fx.image, start, end, lambda: ticks.append(1), names)
    assert warnings == [] and len(found) == 2 and ticks and len(names) >= 4
    again = parse_assoc(fx.image, found[0].address, names, lambda: None)
    assert again.conforming is found[0].conforming and again.records[0][1] is found[0].records[0][1]


def test_class_names_and_associated_type_names_are_read_through_the_cache():
    b = SwiftImageBuilder()
    main = b.module("m")
    protocol = b.protocol("m.P", main)
    first = b.conformance(protocol, 2, "NSThing")
    second = b.conformance(protocol, 2, "NSOther")
    name = next(target for offset, _kind, target, _addend in b.items[first].fixups if offset == 4)
    b.items[second].fixups = [(offset, kind, name if offset == 4 else target, addend)
                              for offset, kind, target, addend in b.items[second].fixups]
    one = b.assoc([b"Si"], [b"SQ"], [("Item", [b"Si"]), ("Other", [b"Si"])])
    two = b.assoc([b"SS"], [b"SQ"], [("Item", [b"Si"])])
    label = next(target for offset, _kind, target, _addend in b.items[one].fixups if offset == 16)
    for assoc in (one, two):
        b.items[assoc].fixups = [(offset, kind, label if offset >= 16 and offset % 8 == 0 else target, addend)
                                 for offset, kind, target, addend in b.items[assoc].fixups]
    fx = b.build()
    strings = CStringCache(fx.image)
    a = parse_conformance(fx.image, fx.addr(first), strings)
    c = parse_conformance(fx.image, fx.addr(second), strings)
    assert a.objc_name == c.objc_name == "NSThing" and a.objc_name is c.objc_name
    assert parse_conformance(fx.image, fx.addr(second)).objc_name == "NSThing"  # without a cache
    start, end = section(fx, "__swift5_assocty")
    found, _warnings = walk_assocty(fx.image, start, end, strings=strings)
    names = [record_name for descriptor in found for record_name, _type in descriptor.records]
    assert names == ["Item"] * 3 and len({id(text) for text in names}) == 1
    assert parse_assoc(fx.image, fx.addr(one), None, None, strings).records[1][0] is names[0]


def _unreadable(item, offset):
    """Point the relative pointer at ``offset`` of ``item`` far outside the image (its target cannot be read)."""
    item.fixups = [f for f in item.fixups if f[0] != offset]
    item.data[offset:offset + 4] = (0x7FFFFFF0).to_bytes(4, "little")


def _null(item, offset):
    item.fixups = [f for f in item.fixups if f[0] != offset]
    item.data[offset:offset + 4] = bytes(4)


def test_a_bad_associated_type_name_keeps_the_descriptor_and_the_walk_goes_on():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.T", main, [])
    first = b.assoc([b"Si"], [b"SQ"], [("Item", [b"Si"]), ("Other", [b"SS"]), ("Third", [b"Sb"])])
    b.assoc([b"SS"], [b"SQ"], [("Next", [b"Si"])])
    item = b.items[first]
    _null(item, 0)            # the conforming type name: a null pointer
    _null(item, 16)           # the first record's name: a null pointer
    _unreadable(item, 28)     # the second record's type: outside the image
    _unreadable(item, 32)     # the third record's name: outside the image
    fx = b.build()
    start, end = section(fx, "__swift5_assocty")
    found, warnings = walk_assocty(fx.image, start, end, strings=CStringCache(fx.image))
    assert warnings == [] and len(found) == 2
    bad, good = found
    assert bad.conforming is None and bad.protocol.raw == b"SQ" and len(bad.records) == 3 and bad.size == 16 + 3 * 8
    assert bad.records[0][0] == "" and bad.records[0][1].raw == b"Si"
    assert bad.records[1][0] == "Other" and bad.records[1][1] is None
    assert bad.records[2][0] == "" and bad.records[2][1].raw == b"Sb"
    assert len(bad.errors) == 4 and bad.errors[0].startswith("conforming type")
    assert [(name, mangled.raw) for name, mangled in good.records] == [("Next", b"Si")] and good.errors == ()


def test_a_name_past_the_mangled_name_cap_keeps_the_record(monkeypatch):
    from swift_recover.core import mangled

    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct("m.T", main, [])
    label = b.assoc([ref("desc:m.T")], [b"SQ"], [("Item", [ref("desc:m.T")])])
    fx = b.build()
    monkeypatch.setattr(mangled, "MAX_REFS", 0)   # every name with a symbolic reference is past the cap
    descriptor = parse_assoc(fx.image, fx.addr(label))
    assert descriptor.conforming is None and descriptor.protocol.raw == b"SQ"
    assert descriptor.records == (("Item", None),) and len(descriptor.errors) == 2
    assert all("symbolic references" in error for error in descriptor.errors)


def test_an_unreadable_objc_class_name_keeps_the_conformance():
    conformance = parse_conformance(conformance_image(2 << 3, reference=0x7000), 0x1000)
    assert conformance.type_kind == DIRECT_OBJC_CLASS_NAME and conformance.objc_name is None
    assert "Objective-C class name could not be read" in conformance.error
    assert parse_conformance(conformance_image(2 << 3, reference=0x30), 0x1000).error == ""
