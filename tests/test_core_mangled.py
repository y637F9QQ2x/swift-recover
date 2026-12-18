"""The mangled-name reader and renderer, against golden strings re-derived from docs/ABI/Mangling.rst."""

from __future__ import annotations

import pytest

from swift_recover.core import mangled
from swift_recover.core.errors import LimitError, ParseError
from swift_recover.core.image import MemoryImage, Region, Target
from swift_recover.core.mangled import (KNOWN_TYPES, KNOWN_TYPES_2, MangledName, SymRef, pure_text, raw_text,
                                        read_mangled, render, render_shape, symbol_type)


def text(raw: bytes) -> str:
    return render(MangledName(0, raw))


GOLDEN = [
    (b"Si", "Swift.Int"), (b"Su", "Swift.UInt"), (b"Sb", "Swift.Bool"), (b"SS", "Swift.String"),
    (b"Sd", "Swift.Double"), (b"Sf", "Swift.Float"), (b"SJ", "Swift.Character"),
    (b"s5Int32V", "Swift.Int32"), (b"s5UInt8V", "Swift.UInt8"), (b"s4VoidV", "Swift.Void"),
    (b"SiSg", "Swift.Int?"), (b"SqySiG", "Swift.Int?"), (b"SSSgSg", "Swift.String??"),
    (b"SaySiG", "[Swift.Int]"), (b"SDySSSiG", "[Swift.String : Swift.Int]"), (b"ShySSG", "Swift.Set<Swift.String>"),
    (b"SaySaySiGG", "[[Swift.Int]]"), (b"SaySiGSg", "[Swift.Int]?"), (b"SnySiG", "Swift.Range<Swift.Int>"),
    (b"4main5PointV", "main.Point"), (b"4main6AnimalC", "main.Animal"), (b"4main5ShapeO", "main.Shape"),
    (b"4main5OuterV5InnerV", "main.Outer.Inner"), (b"4main9ContainerP", "main.Container"),
    (b"So8NSObjectC", "NSObject"), (b"So7CGPointV", "CGPoint"), (b"SC3FooV", "__C_Synthesized.Foo"),
    (b"10Foundation4DataV", "Foundation.Data"), (b"4main3BoxVySiG", "main.Box<Swift.Int>"),
    (b"yp", "Any"), (b"ypSg", "Any?"), (b"yXl", "AnyObject"), (b"yXlSg", "AnyObject?"),
    (b"SH_p", "any Swift.Hashable"), (b"SHSQ_p", "any Swift.Hashable"),
    (b"SH_SQp", "any Swift.Hashable & Swift.Equatable"),
    (b"SH_pSg", "(any Swift.Hashable)?"), (b"SH_Xl", "any Swift.Hashable & AnyObject"),
    (b"yt", "()"), (b"Bi64_", "Builtin.Int64"), (b"Bo", "Builtin.NativeObject"), (b"Bp", "Builtin.RawPointer"),
    (b"Bw", "Builtin.Word"), (b"BO", "Builtin.UnknownObject"), (b"Bb", "Builtin.BridgeObject"),
    (b"4main6AnimalCSgXw", "weak main.Animal?"), (b"4main6AnimalCXo", "unowned main.Animal"),
    (b"4main6AnimalCXu", "unowned(unsafe) main.Animal"), (b"Sim", "Swift.Int.Type"),
    (b"ScM", "Swift.MainActor"), (b"ScT", "Swift.Task"), (b"SQ", "Swift.Equatable"),
]


@pytest.mark.parametrize("raw, expected", GOLDEN)
def test_golden_renderings(raw, expected):
    if raw == b"SHSQ_p":
        assert text(raw) is None  # a list needs its first-element marker right after the first protocol
        return
    assert text(raw) == expected


UNSUPPORTED = [
    b"", b"S", b"Sc", b"ScZ", b"S0i", b"S2i", b"SZZ", b"x", b"q_", b"qd__", b"AA", b"4mainAA5PointV",
    b"Si_SSt", b"SiSSt", b"SiIegd_", b"Sayq_G", b"4main5OuterV5InnerVySi_SSG", b"SayG", b"SaG",
    b"SaySiGySiG", b"05Point", b"00xyz", b"4ma", b"4mai\x01", b"5Point", b"V", b"4mainV", b"Sip", b"SiXl",
    b"Xw", b"SiXz", b"X", b"m", b"t", b"G", b"p", b"_", b"y", b"Bi_", b"Bi64", b"Bi0_", b"Bz", b"B",
    b"Si Si", b"4main5PointVSg5OtherV", b"SH_pXw", b"1234567aV", b"S12345i",
    b"SgSi", b"4main5PointV5InnerVySiGV",
]


@pytest.mark.parametrize("raw", UNSUPPORTED)
def test_unsupported_tokens_render_as_none(raw):
    result = text(raw)
    if raw == b"SH_pXw":
        assert result == "weak any Swift.Hashable"
        return
    assert result is None, (raw, result)


def test_known_type_tables_are_pinned():
    assert len(KNOWN_TYPES) == 48 and len(KNOWN_TYPES_2) == 18
    assert set(KNOWN_TYPES) == set("AaBbDdEeFfGHhIiJjKkLlMmNnOPpQqRrSsTtUuVvWwXxYyZz")
    assert set(KNOWN_TYPES_2) == set("ACcEeFfGgIiJMPSsTt")
    assert {k for k, (_n, kind) in KNOWN_TYPES.items() if kind == "protocol"} == set("BEeFGHjKkLlMmQTtUXxYyZz")
    assert KNOWN_TYPES["q"] == ("Swift.Optional", "enum") and KNOWN_TYPES_2["M"] == ("Swift.MainActor", "class")


def test_repeated_standard_substitutions_need_a_consumer():
    shape = render_shape(MangledName(0, b"S2i"))
    assert shape is None
    assert text(b"SDyS2iG") == "[Swift.Int : Swift.Int]"


def test_shapes_describe_the_kind():
    weak = render_shape(MangledName(0, b"4main6AnimalCSgXw"))
    assert weak.kind == "reference" and weak.storage == "weak" and weak.inner.kind == "optional"
    assert weak.inner.inner.kind == "class" and weak.inner.inner.nominal == "main.Animal" and weak.depth == 3
    array = render_shape(MangledName(0, b"SaySiG"))
    assert (array.kind, array.nominal, array.generic, array.depth) == ("array", "Swift.Array", True, 2)
    assert render_shape(MangledName(0, b"ShySiG")).kind == "set"
    assert render_shape(MangledName(0, b"SDySSSiG")).kind == "dictionary"
    assert render_shape(MangledName(0, b"4main3BoxCySiG")).kind == "class"
    assert render_shape(MangledName(0, b"yXl")).kind == "anyobject"
    assert render_shape(MangledName(0, b"Bi8_")).nominal == "Builtin.Int8"
    assert render_shape(MangledName(0, b"SQ")).kind == "protocol"


def test_caps():
    deep = b"Si" + b"Sg" * (mangled.MAX_DEPTH - 1)
    assert text(deep) is not None and text(deep + b"Sg") is None
    assert text(b"4main1024" + b"a" * 1024 + b"V") == "main." + "a" * 1024
    assert text(b"4main1025" + b"a" * 1025 + b"V") is None
    wide = b"SDy" + b"SS" * 300 + b"G"
    assert text(wide) is None  # more stack entries than the cap
    long_text = b"4main" + b"".join(b"200" + bytes([0x41 + i % 26]) * 200 + b"V" for i in range(25))
    assert text(long_text) is None  # more than MAX_OUTPUT characters


def resolver(ref):
    if ref.target.address == 0x100:
        return ("main.Point", "struct")
    if ref.target.address == 0x200:
        return ("main.Container", "protocol")
    if ref.target.address == 0x300:
        raise ParseError("broken")
    return None


def with_refs(parts):
    raw = bytearray()
    refs = []
    for part in parts:
        if isinstance(part, int):
            refs.append(SymRef(1, len(raw), Target(part, None), 5, 0x5000 + len(raw) + 1))
            raw += b"\x01\x00\x00\x00\x00"
        else:
            raw += part
    return MangledName(0x5000, bytes(raw), tuple(refs))


def test_symbolic_references_render_through_the_resolver():
    assert render(with_refs([0x100]), resolver) == "main.Point"
    assert render(with_refs([b"Say", 0x100, b"G"]), resolver) == "[main.Point]"
    assert render(with_refs([0x100, b"Sg"]), resolver) == "main.Point?"
    assert render(with_refs([0x200, b"_p"]), resolver) == "any main.Container"
    assert render(with_refs([0x100, b"5InnerV"]), resolver) == "main.Point.Inner"
    assert render(with_refs([0x100]), None) is None
    assert render(with_refs([0x999]), resolver) is None
    assert render(with_refs([0x300]), resolver) is None
    assert render(with_refs([b"Say", 0x100]), resolver) is None


def test_raw_text_and_pure_text():
    assert raw_text(with_refs([b"Say", 0x100, b"G"]), resolver) == "Say{main.Point}G"
    assert raw_text(with_refs([b"Say", 0x999, b"G"]), resolver) == "Say{<ref 0x01 0x999>}G"
    assert raw_text(with_refs([0x300]), resolver) == "{<ref 0x01 0x300>}"
    external = MangledName(0, b"\x02\x00\x00\x00\x00", (SymRef(2, 0, Target(None, 0x40), 5),))
    assert raw_text(external) == "{<external 0x40>}"
    assert raw_text(MangledName(0, b"a{b}\\c \x7f")) == "a\\x7bb\\x7d\\x5cc\\x20\\x7f"
    long = raw_text(MangledName(0, b"x" * 3000), limit=100)
    assert long.endswith("...") and len(long) == 103
    assert pure_text(MangledName(0, b"SaySiG")) == "SaySiG"
    assert pure_text(with_refs([0x100])) is None
    assert pure_text(MangledName(0, b"")) is None and pure_text(MangledName(0, b"a b")) is None


@pytest.mark.parametrize("symbol, expected", [
    ("$s4main5PointVMn", ("main.Point", "Mn", "struct")),
    ("_$s4main5PointVMn", ("main.Point", "Mn", "struct")),
    ("$sSQMp", ("Swift.Equatable", "Mp", "protocol")),
    ("$sSiN", ("Swift.Int", "N", "struct")),
    ("$sBi64_WV", ("Builtin.Int64", "WV", "builtin")),
    ("$s4mainMXM", ("main", "MXM", "module")),
    ("$ssMXM", ("Swift", "MXM", "module")),
    ("$sSoMXM", ("__C", "MXM", "module")),
    ("$sxxMXM", (None, "MXM", "module")),
    ("$s4main3BoxVyxGMn", (None, "Mn", "type")),
    ("$s3Lib7HelpersMp", ("Lib.Helpers", "Mp", "protocol")),
    ("$s3Lib7HelpersPMp", ("Lib.Helpers", "Mp", "protocol")),  # the P form, accepted as well
    ("$sAAMp", (None, "Mp", "protocol")),
    ("$S4main5PointVMn", ("main.Point", "Mn", "struct")),
])
def test_symbol_type(symbol, expected):
    assert tuple(symbol_type(symbol)) == expected


@pytest.mark.parametrize("symbol", ["main", "$s4main5PointVMa", "$sMn", "_main", "$séMn", None, 5,
                                    "$s" + "a" * 5000 + "Mn"])
def test_symbol_type_rejects_other_names(symbol):
    assert symbol_type(symbol) is None


def image_with(data: bytes, base: int = 0x1000, ptrsize: int = 8, big_endian: bool = False, extra=()):
    return MemoryImage([Region(base, data)] + list(extra), ptrsize=ptrsize, big_endian=big_endian)


def test_read_mangled_with_relative_references_and_padding():
    data = bytearray(64)
    data[0:3] = b"Say"
    data[3] = 0x01
    data[4:8] = (0x20 - 4).to_bytes(4, "little", signed=True)   # -> 0x1020 (relative to the offset itself)
    data[8] = 0xFF
    data[9] = 0x02
    data[10:14] = (0x30 - 10).to_bytes(4, "little", signed=True)  # -> slot 0x1030
    data[14:16] = b"G\x00"
    data[0x30:0x38] = (0x1020).to_bytes(8, "little")
    name = read_mangled(image_with(bytes(data)), 0x1000)
    assert name.raw == b"Say\x01" + data[4:8] + b"\x02" + data[10:14] + b"G"
    assert [(r.kind, r.offset, r.target, r.size, r.at) for r in name.refs] == [
        (1, 3, Target(0x1020, None), 5, 0x1004), (2, 8, Target(0x1020, 0x1030), 5, 0x100A)]


def test_read_mangled_indirect_to_an_external_or_unmapped_slot():
    data = bytearray(32)
    data[0] = 0x02
    data[1:5] = (0x10 - 1).to_bytes(4, "little", signed=True)
    data[0x10:0x18] = (0x7F000000).to_bytes(8, "little")
    data[0x18] = 0x02
    data[0x19:0x1D] = (0x4000).to_bytes(4, "little", signed=True)
    image = image_with(bytes(data))
    assert read_mangled(image, 0x1000).refs[0].target == Target(None, 0x1010)
    assert read_mangled(image, 0x1018).refs[0].target == Target(None, 0x1019 + 0x4000)


@pytest.mark.parametrize("ptrsize, big_endian", [(4, False), (8, False), (4, True), (8, True)])
def test_read_mangled_absolute_references(ptrsize, big_endian):
    order = "big" if big_endian else "little"
    data = b"\xff\xff\x18" + (0x2000).to_bytes(ptrsize, order) + b"Sg\x00"
    name = read_mangled(image_with(data, ptrsize=ptrsize, big_endian=big_endian), 0x1000)
    assert name.raw == b"\x18" + (0x2000).to_bytes(ptrsize, order) + b"Sg"
    assert name.refs == (SymRef(0x18, 0, Target(0x2000, None), 1 + ptrsize, 0x1003),)
    assert render(name, lambda ref: ("main.Point", "struct")) == "main.Point?"


def test_read_mangled_bounds_and_limits():
    with pytest.raises(ParseError):
        read_mangled(image_with(b"Si"), 0x1000)                      # no terminator
    with pytest.raises(ParseError):
        read_mangled(image_with(b"Sa\x01\x00\x00"), 0x1000)          # truncated payload
    with pytest.raises(ParseError):
        read_mangled(image_with(b"Sa\x18\x00\x00\x00"), 0x1000)      # truncated absolute payload
    with pytest.raises(LimitError):
        read_mangled(image_with(b"a" * 5000 + b"\x00"), 0x1000)
    with pytest.raises(LimitError):
        read_mangled(image_with(b"a" * 20 + b"\x00"), 0x1000, limit=10)
    many = b"\x09\x00\x00\x00\x00" * 300 + b"\x00"
    with pytest.raises(LimitError):
        read_mangled(image_with(many), 0x1000)
    many_abs = (b"\x18" + bytes(8)) * 300 + b"\x00"
    with pytest.raises(LimitError):
        read_mangled(image_with(many_abs), 0x1000)
    with pytest.raises(ParseError):
        read_mangled(image_with(b"Si\x00"), 0x5000)
    assert read_mangled(image_with(b"\xff\xffSi\x00"), 0x1000).raw == b"Si"
    assert read_mangled(image_with(b"a" * 10 + b"\x00"), 0x1000, limit=10).raw == b"a" * 10


def test_padding_counts_toward_the_limit():
    """A run of 0xFF padding is bounded like any other byte: one read never scans a whole region."""
    padded = b"\xff" * 5000 + b"Si\x00"
    with pytest.raises(LimitError):
        read_mangled(image_with(padded), 0x1000)
    assert read_mangled(image_with(b"\xff" * 4000 + b"Si\x00"), 0x1000).raw == b"Si"
    with pytest.raises(LimitError):
        read_mangled(image_with(b"\xff" * 9 + b"a\x00"), 0x1000, limit=8)


def test_name_cache_reads_each_address_once_and_remembers_failures(monkeypatch):
    image = image_with(b"Si\x00" + b"a" * 5000 + b"\x00" + b"Sb")
    cache = mangled.NameCache(image)
    first = cache.read(0x1000)
    assert cache.read(0x1000) is first and first.raw == b"Si" and len(cache) == 1
    calls = []
    real = mangled.read_mangled

    def counting(*args, **kwargs):
        calls.append(args[1])
        return real(*args, **kwargs)

    monkeypatch.setattr(mangled, "read_mangled", counting)
    for _ in range(3):
        with pytest.raises(LimitError, match="longer than 4096"):
            cache.read(0x1003)
        with pytest.raises(ParseError, match="outside") as info:
            cache.read(0x1000 + 3 + 5001)
        assert not isinstance(info.value, LimitError)
    assert calls == [0x1003, 0x1000 + 3 + 5001]
    assert mangled.read_name(image, 0x1000, cache) is first and mangled.read_name(image, 0x1000).raw == b"Si"


#: Protocols in a protocol list as the compiler mangles them (``protocol ::= context decl-name``, no ``P``), with
#: the ``P`` form kept as an accepted extra.
PROTOCOL_FORMS = [
    (b"s5Error_p", "any Swift.Error"), (b"s5Error_pSg", "(any Swift.Error)?"),
    (b"So8NSCoding_p", "any NSCoding"), (b"So8NSCoding_pSg", "(any NSCoding)?"),
    (b"s5Error_Xl", "any Swift.Error & AnyObject"), (b"7SwiftUI4View_p", "any SwiftUI.View"),
    (b"s5Error_So8NSCodingp", "any Swift.Error & NSCoding"), (b"SaySo8NSCoding_pG", "[any NSCoding]"),
    (b"4main5OuterV5Inner_p", "any main.Outer.Inner"), (b"SDySSs5Error_pG", "[Swift.String : any Swift.Error]"),
    (b"s5ErrorP_p", "any Swift.Error"),
]


@pytest.mark.parametrize("raw, expected", PROTOCOL_FORMS)
def test_protocols_without_the_p_suffix_in_existentials(raw, expected):
    assert text(raw) == expected


@pytest.mark.parametrize("raw", [b"5Error_p", b"Si_p", b"SaySiG_p", b"_s5Errorp", b"s5Error_", b"y5Error_p",
                                 b"4main3BoxVySiG5Inner_p"])
def test_protocol_lists_that_are_not_protocols(raw):
    assert text(raw) is None


def test_a_symbolic_reference_beside_a_protocol_without_p():
    assert render(with_refs([b"s6ResultOy", 0x100, b"s5Error_pG"]), resolver) == \
        "Swift.Result<main.Point, any Swift.Error>"
    assert render(with_refs([0x200, b"_s5Errorp"]), resolver) == "any main.Container & Swift.Error"


@pytest.mark.parametrize("symbol, expected", [
    ("$ss5ErrorMp", ("Swift.Error", "Mp", "protocol")),
    ("_$ss5ErrorMp", ("Swift.Error", "Mp", "protocol")),
    ("$s7SwiftUI4ViewMp", ("SwiftUI.View", "Mp", "protocol")),
    ("$ss9CodingKeyMp", ("Swift.CodingKey", "Mp", "protocol")),
    ("$s3Lib7HelpersMp", ("Lib.Helpers", "Mp", "protocol")),
    ("$sSo8NSCodingMp", ("NSCoding", "Mp", "protocol")),
    ("$s4main5OuterV5InnerMp", ("main.Outer.Inner", "Mp", "protocol")),
    ("$s5ErrorMp", (None, "Mp", "protocol")),
    ("$ss5ErrorMn", (None, "Mn", "type")),
])
def test_symbol_type_of_protocol_descriptors(symbol, expected):
    """``protocol Mp``: the descriptor symbol of a protocol has no ``P`` after its name (the ``P`` form above is an
    accepted extra)."""
    assert tuple(symbol_type(symbol)) == expected
