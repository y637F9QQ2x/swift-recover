from __future__ import annotations

import struct

import pytest

from swift_recover.core import image as image_module
from swift_recover.core.errors import LimitError, ParseError
from swift_recover.core.image import ByteReader, MemoryImage, Region, Target


def test_byte_reader_reads_in_both_byte_orders():
    data = bytes(range(16))
    little = ByteReader(data, 0x1000)
    big = ByteReader(memoryview(data), 0x1000, big_endian=True)
    assert little.u8(0x1000) == 0 and little.u16(0x1001) == 0x0201 and big.u16(0x1001) == 0x0102
    assert little.u32(0x1000) == 0x03020100 and big.u32(0x1000) == 0x00010203
    assert little.u64(0x1008) == struct.unpack("<Q", data[8:16])[0]
    assert little.ptr(0x1000, 4) == little.u32(0x1000) and little.ptr(0x1008, 8) == little.u64(0x1008)
    assert ByteReader(b"\xff\xff\xff\xff").i32(0) == -1 and ByteReader(b"\x01\x00\x00\x00").i32(0) == 1
    assert bytes(little.bytes(0x100E, 2)) == b"\x0e\x0f" and little.remaining(0x1010) == 0
    with pytest.raises(ValueError):
        little.ptr(0x1000, 2)


def test_byte_reader_accepts_a_typed_memoryview():
    view = memoryview(struct.pack("<2I", 1, 2)).cast("I")
    assert ByteReader(view).u32(4) == 2


@pytest.mark.parametrize("addr, size", [(0x1010, 1), (0x100F, 2), (0x0FFF, 1), (0x1000, -1), (0x1000, 17)])
def test_byte_reader_bounds(addr, size):
    reader = ByteReader(bytes(16), 0x1000)
    with pytest.raises(ParseError) as info:
        reader.bytes(addr, size)
    assert info.value.offset == addr
    assert not reader.contains(addr, size)


def test_byte_reader_remaining_outside():
    reader = ByteReader(bytes(4), 0x10)
    with pytest.raises(ParseError):
        reader.remaining(0x0F)
    with pytest.raises(ParseError):
        reader.remaining(0x15)


def test_cstring_limits():
    reader = ByteReader(b"abc\x00defg", 0)
    assert reader.cstring(0) == b"abc" and reader.cstring(3) == b""
    with pytest.raises(ParseError, match="unterminated"):
        reader.cstring(4)
    with pytest.raises(LimitError):
        ByteReader(b"a" * 20 + b"\x00").cstring(0, limit=8)
    assert ByteReader(b"a" * 8 + b"\x00").cstring(0, limit=8) == b"a" * 8


def test_words_in_both_byte_orders_and_limits():
    data = struct.pack(">3I", 1, 2, 0xFFFFFFFF)
    assert ByteReader(data, 0, True).words(0, 3, 4) == (1, 2, 0xFFFFFFFF)
    assert ByteReader(struct.pack("<2Q", 5, 6), 0).words(0, 2, 8) == (5, 6)
    with pytest.raises(ValueError):
        ByteReader(data).words(0, 1, 2)
    with pytest.raises(LimitError):
        ByteReader(data).words(0, image_module.MAX_ARRAY + 1, 4)
    with pytest.raises(ParseError):
        ByteReader(data).words(0, 4, 4)
    with pytest.raises(LimitError):
        ByteReader(data).words(0, -1, 4)


def make_image(big_endian=False, ptrsize=8, names=None):
    fmt = (">" if big_endian else "<") + ("Q" if ptrsize == 8 else "I")
    data = bytearray(0x40)
    data[0:4] = (0x10).to_bytes(4, "big" if big_endian else "little", signed=True)   # rel -> 0x1010
    data[4:8] = (0x0D).to_bytes(4, "big" if big_endian else "little", signed=True)   # indirect -> slot 0x1010
    data[8:12] = (0).to_bytes(4, "big")
    data[12:16] = (-12).to_bytes(4, "big" if big_endian else "little", signed=True)  # -> 0x1000
    data[0x10:0x10 + ptrsize] = struct.pack(fmt, 0x1020)          # slot: in the image
    data[0x18:0x18 + ptrsize] = struct.pack(fmt, 0x7F000000)      # slot: external
    data[0x20:0x24] = (0x18 - 0x24 + 1 + 4).to_bytes(4, "big" if big_endian else "little", signed=True)
    regions = [Region(0x1000, bytes(data), "data"), Region(0x2000, b"\x00" * 8, "more", True, True, False),
               Region(0x1004, b"overlap", "skipped"), Region(0x3000, b"", "empty")]
    return MemoryImage(regions, ptrsize=ptrsize, big_endian=big_endian, names=names)


def test_memory_image_regions_and_reads():
    image = make_image(names={0x7F000000: "$sSiMn", 0x1018: "$sSiMn_slot"})
    assert [r.name for r in image.regions] == ["data", "more"] and image.size == 0x48
    assert image.region_at(0x1000).name == "data" and image.region_at(0x1040) is None
    assert image.region_at(0x0FFF) is None and image.region_at(0x2007).name == "more"
    assert image.mapped(0x103F) and not image.mapped(0x103F, 2) and not image.mapped(0x5000)
    assert bytes(image.read(0x1000, 2)) == b"\x10\x00" and image.u8(0x1000) == 0x10
    assert image.u16(0x1000) == 0x10 and image.u32(0x1000) == 0x10 and image.i32(0x100C) == -12
    assert image.ptr(0x1010) == 0x1020 and image.remaining(0x1030) == 0x10
    assert image.words(0x1010, 0, 8) == () and image.words(0x1010, 2, 8) == (0x1020, 0x7F000000)
    with pytest.raises(ParseError):
        image.u32(0x103E)
    with pytest.raises(ParseError, match="unmapped"):
        image.reader_at(0x1500)
    assert image.cstring(0x2000) == b""
    with pytest.raises(ValueError):
        MemoryImage([], ptrsize=2)


def test_relative_pointers():
    image = make_image(names={0x7F000000: "$sSiMn", 0x1018: "slotname"})
    assert image.rel_direct(0x1000) == 0x1010
    assert image.rel_direct(0x1008) is None
    with pytest.raises(ParseError, match="null"):
        image.rel_direct(0x1008, nullable=False)
    assert image.rel_direct(0x100C) == 0x1000
    assert image.rel_indirectable(0x1008) is None
    assert image.rel_indirectable(0x1000) == Target(0x1010, None)
    assert image.rel_indirectable(0x1004) == Target(0x1020, 0x1010)  # 0x1004 + 0x0C, low bit set
    assert image.rel_indirectable(0x1020) == Target(None, 0x1018)     # the slot holds an external address
    assert image.slot_value(0x1018) == 0x7F000000 and image.slot_value(0x5000) is None


def test_names():
    image = make_image(names={0x7F000000: "$sSiMn", 0x1010: "local"})
    assert image.name_at(None) is None and image.name_at(0x7F000000) == "$sSiMn"
    assert image.target_name(None) is None
    assert image.target_name(Target(0x1010)) == "local"
    assert image.target_name(Target(None, None)) is None
    assert image.target_name(Target(None, 0x1018)) == "$sSiMn"     # through the value in the slot
    named = make_image(names={0x1018: "slot symbol"})
    assert named.target_name(Target(None, 0x1018)) == "slot symbol"
    assert named.target_name(Target(None, 0x5000)) is None
    with pytest.raises(TypeError):
        image.names[1] = "x"  # read-only


@pytest.mark.parametrize("big_endian", [False, True])
@pytest.mark.parametrize("ptrsize", [4, 8])
def test_pointer_index(big_endian, ptrsize):
    order = "big" if big_endian else "little"
    words = [0x1000, 0x2000, 0x1000, 7, 0x1000, 0x3000]
    data = b"".join(w.to_bytes(ptrsize, order) for w in words)
    image = MemoryImage([Region(0x8000 + ptrsize, data)], ptrsize=ptrsize, big_endian=big_endian)
    index = image.pointer_index([0x1000, 0x3000, 0x9999, -1, 1 << 70], limit=2)
    p = ptrsize
    assert index == {0x1000: [0x8000 + p, 0x8000 + 3 * p], 0x3000: [0x8000 + 6 * p], 0x9999: []}
    assert image.pointer_index([0x1000], limit=0) == {0x1000: []}
    assert image.pointer_index([]) == {}


def test_pointer_index_is_aligned_chunked_and_ticks(monkeypatch):
    monkeypatch.setattr(image_module, "_INDEX_CHUNK", 2)
    data = b"\x00" * 4 + (0x1000).to_bytes(8, "little") * 5
    image = MemoryImage([Region(0x8004, data), Region(0x9000, (0x1000).to_bytes(8, "little"), scan=False)])
    ticks = []
    index = image.pointer_index([0x1000], [image.regions[0]], limit=3, tick=lambda: ticks.append(1))
    assert index == {0x1000: [0x8008, 0x8010, 0x8018]} and len(ticks) >= 2
    assert image.pointer_index([0x1000], limit=10)[0x1000][-1] == 0x9000
    missing = image.pointer_index([0x2000], tick=lambda: ticks.append(2))
    assert missing == {0x2000: []}
