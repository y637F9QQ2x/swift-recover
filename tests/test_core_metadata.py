from __future__ import annotations

import dataclasses

import pytest

from swift_recover.core.context import ContextTable
from swift_recover.core.metadata import MAX_TYPE_SIZE, Layout, find_layouts, known_vwt_size

from swiftfixtures import SwiftImageBuilder, string_size, zoo

LABELS = ("desc:main.Point", "desc:main.Animal", "desc:main.Dog", "desc:main.Widget", "desc:main.Direction",
          "desc:main.Shape", "desc:main.Outer", "desc:main.Outer.Inner", "desc:Swift.Int.Helper",
          "desc:main.(private).Secret")


def layouts_of(fx, labels=LABELS, objc="fixture"):
    table = ContextTable(fx.image)
    descriptors = [table.get(fx.addr(label)) for label in labels]
    ticks = []
    result = find_layouts(fx.image, descriptors, fx.objc if objc == "fixture" else objc, tick=lambda: ticks.append(1))
    assert ticks
    return {label: result[fx.addr(label)] for label in labels}


@pytest.mark.parametrize("ptrsize, big_endian, fmt, objc", [
    (8, False, "mach-o", True), (8, False, "elf", False), (4, False, "mach-o", True), (4, False, "elf", False),
    (8, True, "elf", False), (8, True, "mach-o", True), (4, True, "elf", True)])
def test_layouts_of_the_zoo(ptrsize, big_endian, fmt, objc):
    fx = zoo(ptrsize, big_endian, fmt, objc)
    found = layouts_of(fx)
    p = ptrsize
    s = string_size(p)
    animal = 2 * p + s + p
    assert all(isinstance(layout, Layout) for layout in found.values()), found
    point = found["desc:main.Point"]
    assert (point.kind, point.size, point.offsets, point.vwt_name, point.vwt_local) == ("struct", 16, (0, 8),
                                                                                        "$sBi128_WV", False)
    assert point.metadata == fx.addr("meta:main.Point") and point.layout == "value"
    assert found["desc:main.Animal"].offsets == (2 * p, 2 * p + s) and found["desc:main.Animal"].size == animal
    dog = found["desc:main.Dog"]
    assert (dog.kind, dog.size, dog.offsets, dog.align) == ("class", animal + p + s, (animal, animal + p), 8)
    assert dog.layout == ("objc" if objc else "native") and dog.metadata == fx.addr("meta:main.Dog")
    assert found["desc:main.Widget"].offsets == (p,)
    direction = found["desc:main.Direction"]
    assert (direction.kind, direction.size, direction.offsets, direction.vwt_local, direction.align) == (
        "enum", 1, (), True, 1)
    assert found["desc:main.Shape"].size == 9 and found["desc:main.Outer"].offsets == (0,)
    assert found["desc:Swift.Int.Helper"].vwt_name == "$sBi8_WV" and found["desc:Swift.Int.Helper"].size == 1


def test_unknown_objc_interop_tries_both_layouts():
    fx = zoo(8, False, "mach-o", True)
    found = layouts_of(fx, ("desc:main.Animal", "desc:main.Dog", "desc:main.Widget"), objc=None)
    assert all(isinstance(layout, Layout) and layout.layout == "objc" for layout in found.values()), found
    fx = zoo(8, False, "elf", False)
    found = layouts_of(fx, ("desc:main.Animal", "desc:main.Dog"), objc=None)
    assert all(isinstance(layout, Layout) and layout.layout == "native" for layout in found.values()), found


def single(build, label="desc:m.T", objc=False):
    b = SwiftImageBuilder(objc=objc)
    main = b.module("m")
    build(b, main)
    fx = b.build()
    table = ContextTable(fx.image)
    return find_layouts(fx.image, [table.get(fx.addr(label))], objc)[fx.addr(label)]


def test_missing_and_unknown_external_value_witness_tables():
    assert single(lambda b, m: b.struct("m.T", m, [("a", [b"Si"], 0)])) == \
        "no static type metadata points at the descriptor"

    def unknown(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.extern("$s3Lib3FooVWV"), [0])
    assert single(unknown) == "its value witness table ($s3Lib3FooVWV) is external and its size is not known"

    def unnamed(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, "ext:nowhere", [0])
        b.externs["nowhere"] = 0x7E000000
    b = SwiftImageBuilder()
    main = b.module("m")
    unnamed(b, main)
    b.slot_names = False
    fx = b.build()
    names = {a: n for a, n in fx.names.items() if n != "nowhere"}
    from swift_recover.core.image import MemoryImage
    image = MemoryImage(fx.image.regions, ptrsize=8, names=names)
    table = ContextTable(image)
    reason = find_layouts(image, [table.get(fx.addr("desc:m.T"))], False)[fx.addr("desc:m.T")]
    assert reason == "its value witness table (0x7e000000) is external and its size is not known"


@pytest.mark.parametrize("offsets, size", [((8, 0), 16), ((0, 24), 16)])
def test_offsets_must_increase_within_the_size(offsets, size):
    def build(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0), ("b", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", size), list(offsets))
    assert single(build) == "no valid static metadata among the 1 pointers to the descriptor"


def test_oversized_wrong_kind_and_overlapping_vector_are_rejected():
    def huge(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", MAX_TYPE_SIZE + 1), [0])
    assert single(huge).startswith("no valid static metadata")

    def enum_kind(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", 8), [0], kind=0x201)
    assert single(enum_kind).startswith("no valid static metadata")

    def overlap(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)], vector=1)
        b.value_metadata("m.T", desc, b.vwt("m.T", 8), [0], vector=2)
    assert single(overlap).startswith("no valid static metadata")


def test_ambiguous_candidates_and_identical_duplicates():
    def two(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", 8), [0])
        b.value_metadata("m.T2", desc, b.vwt("m.T2", 16), [0])
    assert single(two) == "ambiguous: 2 static metadata candidates disagree"

    def same(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", 8), [0])
        b.value_metadata("m.T2", desc, b.vwt("m.T2", 8), [0])
    layout = single(same)
    assert isinstance(layout, Layout) and layout.size == 8


def class_case(objc=False, **changes):
    def build(b, m):
        desc = b.klass("m.T", m, [("a", [b"Si"], 0)])
        label = b.class_metadata("m.T", desc, changes.get("instance_size", 24), changes.get("offsets", [16]),
                                 align_mask=changes.get("align_mask", 7))
        item = b.items[label + "@full"]
        description = b.class_description_offset() + 2 * b.ptrsize
        if "class_size" in changes:
            item.data[description - 8:description - 4] = changes["class_size"].to_bytes(4, "little")
        if "address_point" in changes:
            item.data[description - 4:description] = changes["address_point"].to_bytes(4, "little")
        if "vector" in changes:
            b.items["desc:m.T"].data[40:44] = changes["vector"].to_bytes(4, "little")
    return single(build, objc=objc)


@pytest.mark.parametrize("objc", [False, True])
def test_class_checks(objc):
    assert isinstance(class_case(objc), Layout)
    assert class_case(objc, instance_size=MAX_TYPE_SIZE + 1).startswith("no valid")
    assert class_case(objc, align_mask=5).startswith("no valid")
    assert class_case(objc, align_mask=255).startswith("no valid")
    assert class_case(objc, address_point=0x1000).startswith("no valid")
    assert class_case(objc, class_size=0x20).startswith("no valid")
    assert class_case(objc, vector=2).startswith("no valid")
    assert class_case(objc, vector=200).startswith("no valid")
    assert class_case(objc, offsets=[40]).startswith("no valid")


def test_a_class_whose_metadata_fits_both_layouts_differently_is_ambiguous():
    b = SwiftImageBuilder(objc=True)
    main = b.module("m")
    desc = b.klass("m.T", main, [("a", [b"Si"], 0)], vector=10)
    label = b.class_metadata("m.T", desc, 64, [16], vector=13)  # room for both readings
    item = b.items[label + "@full"]
    prefix = 16
    item.data[prefix + 10 * 8:prefix + 11 * 8] = (16).to_bytes(8, "little")  # what the ObjC layout reads
    item.data[prefix + 0x18 + 10 * 8:prefix + 0x18 + 11 * 8] = (32).to_bytes(8, "little")  # the native one
    fx = b.build()
    table = ContextTable(fx.image)
    result = find_layouts(fx.image, [table.get(fx.addr("desc:m.T"))], None)[fx.addr("desc:m.T")]
    assert result == "ambiguous: 2 static metadata candidates disagree"


def test_known_vwt_sizes():
    assert known_vwt_size("$sBi64_WV", 8) == 8 and known_vwt_size("_$sBi128_WV", 4) == 16
    assert known_vwt_size("$sBoWV", 4) == 4 and known_vwt_size("_$sBpWV", 8) == 8
    assert known_vwt_size("$sytWV", 8) == 0
    assert known_vwt_size("$sSiWV", 8) is None and known_vwt_size("", 8) is None and known_vwt_size(None, 8) is None


def test_other_kinds_are_ignored_and_empty_input():
    fx = zoo()
    table = ContextTable(fx.image)
    module = table.get(fx.addr("desc:main"))
    assert find_layouts(fx.image, [module], True) == {}
    assert find_layouts(fx.image, [], True) == {}


def test_extra_inhabitants_of_a_local_value_witness_table():
    fx = zoo()
    found = layouts_of(fx, ("desc:main.Direction", "desc:main.Shape", "desc:main.Point"))
    assert found["desc:main.Direction"].extra_inhabitants == 252
    assert found["desc:main.Shape"].extra_inhabitants == 0 and found["desc:main.Point"].extra_inhabitants == 0


def shared_vector_image(types: int, fields: int):
    """``types`` structs of ``fields`` fields whose metadata all put their offset vectors at one zero area."""
    b = SwiftImageBuilder()
    main = b.module("m")
    for index in range(types):
        desc = b.struct(f"m.T{index}", main, [("a", [b"Si"], 0)], with_fields=False)
        b.items[desc].data[20:24] = fields.to_bytes(4, "little")
        b.value_metadata(f"m.T{index}", desc, b.extern("$sBi64_WV"))
    b.add("data", "zero", bytes(4 * fields), 8)
    fx = b.build()
    table = ContextTable(fx.image)
    descriptors = []
    for index in range(types):
        vector = (fx.addr("zero") - fx.addr(f"meta:m.T{index}")) // 8
        descriptors.append(dataclasses.replace(table.get(fx.addr(f"desc:m.T{index}")),
                                               field_offset_vector_offset=vector))
    return fx, descriptors


def test_offset_vectors_are_read_once_per_place_and_within_a_budget(monkeypatch):
    fx, descriptors = shared_vector_image(20, 1000)
    reads = []
    real = type(fx.image).words

    def counting(self, addr, count, size):
        reads.append(count)
        return real(self, addr, count, size)

    monkeypatch.setattr(type(fx.image), "words", counting)
    ticks = []
    found = find_layouts(fx.image, descriptors, False, tick=lambda: ticks.append(1))
    assert all(isinstance(layout, Layout) and len(layout.offsets) == 1000 for layout in found.values())
    assert reads.count(1000) == 1 and len(ticks) >= 40
    layouts = list(found.values())
    assert all(layout.offsets is layouts[0].offsets for layout in layouts)
    reads.clear()
    limited = find_layouts(fx.image, descriptors, False, max_offsets=999)
    assert set(limited.values()) == {f"the field offsets of this analysis are more than it reads "
                                     f"(at {fx.addr('zero'):#x})"}


def test_offsets_are_only_read_when_the_field_descriptor_lists_every_field():
    fx, descriptors = shared_vector_image(3, 1000)
    counts = {descriptors[0].address: 1000, descriptors[1].address: 999}
    found = find_layouts(fx.image, descriptors, False, field_counts=counts)
    assert len(found[descriptors[0].address].offsets) == 1000
    assert found[descriptors[1].address].offsets == () and found[descriptors[2].address].offsets == ()
    assert found[descriptors[1].address].size == 8


def test_offset_limits_become_reasons():
    def many(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0)])
        b.items[desc].data[20:24] = (65537).to_bytes(4, "little")
        b.value_metadata("m.T", desc, b.vwt("m.T", 8), [0])
    assert single(many).startswith("65537 field offsets is more than 65536 (at 0x")
    b = SwiftImageBuilder(objc=False)
    main = b.module("m")
    desc = b.klass("m.T", main, [("a", [b"Si"], 0), ("b", [b"Si"], 0)])
    b.class_metadata("m.T", desc, 32, [16, 24])
    fx = b.build()
    table = ContextTable(fx.image)
    found = find_layouts(fx.image, [table.get(fx.addr("desc:m.T"))], False, max_offsets=1)
    assert found[fx.addr("desc:m.T")].startswith("the field offsets of this analysis are more than it reads")


def test_a_capped_pointer_search_says_so(monkeypatch):
    from swift_recover.core import metadata

    def build(b, m):
        desc = b.struct("m.T", m, [("a", [b"Si"], 0), ("b", [b"Si"], 0)])
        b.value_metadata("m.T", desc, b.vwt("m.T", 16), [8, 0])
    monkeypatch.setattr(metadata, "MAX_HITS", 1)
    assert single(build) == ("no valid static metadata among the first 1 pointers to the descriptor (there are at "
                             "least 1; only the first 1 were checked)")
