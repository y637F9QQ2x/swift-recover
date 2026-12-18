from __future__ import annotations

import pytest

from swift_recover.core import context as ctx
from swift_recover.core.context import ContextTable, decode_name, parse_context
from swift_recover.core.errors import LimitError, ParseError
from swift_recover.core.image import MemoryImage, Region, Target
from swift_recover.core.mangled import MangledName, SymRef

from swiftfixtures import ANONYMOUS, STRUCT, SwiftImageBuilder, got_ref, ref, zoo


def test_every_kind_of_the_zoo():
    fx = zoo()
    table = ContextTable(fx.image)
    module = table.get(fx.addr("desc:main"))
    assert (module.kind, module.name, module.parent, module.kind_name, module.size) == (ctx.MODULE, "main", None,
                                                                                       "module", 12)
    point = table.get(fx.addr("desc:main.Point"))
    assert point.kind == ctx.STRUCT and point.name == "Point" and point.is_type and not point.is_generic
    assert point.parent == Target(fx.addr("desc:main"), None) and point.num_fields == 2
    assert point.field_offset_vector_offset == 2 and point.fields == fx.addr("fields:main.Point")
    assert point.access_function is not None and point.metadata_init == 0 and point.kind_flags == 0
    direction = table.get(fx.addr("desc:main.Direction"))
    assert (direction.kind, direction.num_payload_cases, direction.num_empty_cases) == (ctx.ENUM, 0, 4)
    shape = table.get(fx.addr("desc:main.Shape"))
    assert (shape.num_payload_cases, shape.num_empty_cases, shape.payload_size_offset) == (2, 1, 0)
    dog = table.get(fx.addr("desc:main.Dog"))
    assert dog.kind == ctx.CLASS and dog.superclass is not None and dog.superclass.refs[0].kind == 1
    assert dog.num_fields == 2 and not dog.resilient_superclass
    animal = table.get(fx.addr("desc:main.Animal"))
    assert animal.superclass is None
    box = table.get(fx.addr("desc:main.Box"))
    assert box.is_generic and table.full_name(box.address) == "main.Box"
    resilient = table.get(fx.addr("desc:main.Resilient"))
    assert resilient.metadata_init == 1 and resilient.kind_flags == 1
    protocol = table.get(fx.addr("desc:main.Container"))
    assert protocol.kind == ctx.PROTOCOL and protocol.associated_type_names == ("Item",)
    assert protocol.num_requirements == 2 and protocol.num_requirements_in_signature == 0 and protocol.size == 24
    extension = table.get(fx.addr("ext:Int"))
    assert extension.kind == ctx.EXTENSION and extension.extended.raw == b"Si"
    anonymous = table.get(fx.addr("anon:main"))
    assert anonymous.kind == ctx.ANONYMOUS and anonymous.kind_name == "anonymous"


def test_full_names_of_the_zoo():
    fx = zoo()
    table = ContextTable(fx.image)
    names = {label: table.full_name(fx.addr(label)) for label in (
        "desc:main", "desc:main.Point", "desc:main.Outer.Inner", "desc:Swift.Int.Helper",
        "desc:main.(private).Secret", "anon:main", "ext:Int", "desc:main.Container")}
    assert names == {"desc:main": "main", "desc:main.Point": "main.Point",
                     "desc:main.Outer.Inner": "main.Outer.Inner", "desc:Swift.Int.Helper": "Swift.Int.Helper",
                     "desc:main.(private).Secret": "main.(private).Secret", "anon:main": "main.(private)",
                     "ext:Int": "Swift.Int", "desc:main.Container": "main.Container"}
    assert table.full_name(fx.addr("desc:main.Point")) == "main.Point"  # memoized
    assert len(table) >= 8 and all(d.address for d in table.descriptors())


def test_resilient_superclass_and_opaque_and_generic_flags():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.klass("m.C", main, [], resilient_superclass=True, superclass=[b"So8NSObjectC"])
    opaque = b.opaque(main)
    b.struct("m.Inside", opaque, [])
    fx = b.build()
    table = ContextTable(fx.image)
    klass = table.get(fx.addr("desc:m.C"))
    assert klass.resilient_superclass and klass.kind_flags == 1 << 13
    assert table.get(fx.addr(opaque)).kind_name == "opaque type"
    assert table.full_name(fx.addr("desc:m.Inside")) == "m.(opaque type).Inside"


def test_external_parents_by_symbol():
    b = SwiftImageBuilder()
    item = b._context("desc:T", STRUCT, b.extern("$s3Lib5OuterVMn"), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("T"))
    item = b._context("desc:U", STRUCT, b.extern("OBJC_CLASS_$_NSView"), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("U"))
    item = b._context("desc:V", STRUCT, b.extern("some_symbol"), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("V"))
    item = b._context("desc:W", STRUCT, b.extern("$sGarbage"), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("W"))
    b.slot_names = False
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:T")) == "Lib.Outer.T"
    assert table.full_name(fx.addr("desc:U")) == "NSView.U"
    assert table.full_name(fx.addr("desc:V")) == "some_symbol.V"
    assert table.full_name(fx.addr("desc:W")) == "$sGarbage.W"
    anonymous = MemoryImage(fx.image.regions, ptrsize=8)  # no symbol names at all
    assert ContextTable(anonymous).full_name(fx.addr("desc:T")).startswith("<external 0x")
    assert table.external_name(None) == "<external 0x0>"


def test_parent_cycles_and_depth():
    b = SwiftImageBuilder()
    item_a = b._context("desc:A", STRUCT, "desc:B", 28)
    b.rel(item_a, 8, b.cstring("A"))
    item_b = b._context("desc:B", STRUCT, "desc:A", 28)
    b.rel(item_b, 8, b.cstring("B"))
    parent = b.module("deep")
    for index in range(80):
        item = b._context(f"desc:D{index}", STRUCT, parent, 28)
        b.rel(item, 8, b.cstring(f"D{index}"))
        parent = f"desc:D{index}"
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:A")) == "(cycle).B.A"
    assert table.full_name(fx.addr("desc:B")) == "(cycle).A.B"
    deep = table.full_name(fx.addr("desc:D79"))
    assert deep.startswith("(cycle).") and deep.endswith(".D79") and deep.count(".") == 64


def test_extension_reference_back_into_its_own_chain():
    b = SwiftImageBuilder()
    main = b.module("m")
    extension = b.extension(main, [ref("desc:m.Loop")], "ext:loop")
    b.struct("m.Loop", extension, [])
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:m.Loop")) == "(cycle).Loop"
    assert table.full_name(fx.addr("ext:loop")) == "(cycle).Loop"


def test_extension_of_an_unrenderable_type_and_invalid_parents():
    b = SwiftImageBuilder()
    main = b.module("m")
    extension = b.extension(main, [b"x"], "ext:generic")
    b.struct("m.InGeneric", extension, [])
    item = b._context("desc:Orphan", STRUCT, "bad:parent", 28)
    b.rel(item, 8, b.cstring("Orphan"))
    b.add("desc", "bad:parent", b"\x1f\x00\x00\x00" + bytes(8))
    unnamed = b._context("desc:Unnamed", STRUCT, main, 28)
    nameless_module = b._context("desc:nameless", 0, None, 12)
    b._context("desc:child", STRUCT, "desc:nameless", 28)
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:m.InGeneric")) == "(extension).InGeneric"
    assert table.full_name(fx.addr("desc:Orphan")) == f"<invalid context {fx.addr('bad:parent'):#x}>.Orphan"
    assert table.full_name(fx.addr("desc:Unnamed")) == f"m.<unnamed {fx.addr('desc:Unnamed'):#x}>"
    assert table.full_name(fx.addr("desc:child")).startswith("<module>.")
    assert unnamed is not None and nameless_module is not None


def test_parse_errors_are_remembered():
    b = SwiftImageBuilder()
    b.add("desc", "kind", b"\x07\x00\x00\x00" + bytes(8))
    b.add("desc", "short", b"\x00\x00")
    protocol = b._context("desc:P", 3, None, 24)
    protocol.data[16:20] = (1 << 20).to_bytes(4, "little")
    fx = b.build()
    table = ContextTable(fx.image)
    with pytest.raises(ParseError, match="unknown context descriptor kind 7"):
        table.get(fx.addr("kind"))
    with pytest.raises(ParseError, match="unknown context descriptor kind 7"):
        table.get(fx.addr("kind"))  # the failure is remembered
    with pytest.raises(ParseError, match="aligned"):
        parse_context(fx.image, fx.addr("kind") + 1)
    with pytest.raises(LimitError):
        table.get(fx.addr("desc:P"))
    assert table.try_get(None) is None and table.try_get(fx.addr("kind")) is None
    assert table.descriptors() == []


def test_decode_name():
    assert decode_name(b"Point") == ("Point", False)
    text, bad = decode_name(b"Po\xffint")
    assert bad and "�" in text


def test_resolve():
    fx = zoo()
    table = ContextTable(fx.image)
    point = fx.addr("desc:main.Point")
    assert table.resolve(SymRef(1, 0, Target(point, None))) == ("main.Point", "struct")
    assert table.resolve(SymRef(1, 0, Target(fx.addr("desc:main.Container"), None))) == ("main.Container",
                                                                                          "protocol")
    assert table.resolve(SymRef(9, 0, Target(point, None))) is None
    assert table.resolve(SymRef(1, 0, Target(fx.addr("desc:main"), None))) is None  # a module is no type
    assert table.resolve(SymRef(1, 0, Target(0x10, None))) is None
    slot_mn = next(a for a, n in fx.names.items() if n == "$sSiMn" and a not in fx.externs.values())
    slot_mp = next(a for a, n in fx.names.items() if n == "$sSQMp" and a not in fx.externs.values())
    assert table.resolve(SymRef(2, 0, Target(None, slot_mn))) == ("Swift.Int", "struct")
    assert table.resolve(SymRef(2, 0, Target(None, slot_mp))) == ("Swift.Equatable", "protocol")
    assert table.resolve(SymRef(2, 0, Target(None, 0x10))) is None
    slot_objc = next(a for a, n in fx.names.items() if n.startswith("OBJC_CLASS") and a not in fx.externs.values())
    assert table.resolve(SymRef(2, 0, Target(None, slot_objc))) is None
    table._active.add(point)
    assert table.resolve(SymRef(1, 0, Target(point, None))) == ("(cycle)", "struct")
    assert table.full_name(point) == "main.Point"  # cached before the guard was set


def test_render_name_guard():
    fx = zoo()
    table = ContextTable(fx.image)
    assert table.render_name(None) is None
    name = MangledName(0, b"Si")
    table._depth = ctx.MAX_PARENT_DEPTH
    assert table.render_name(name) is None
    table._depth = 0
    assert table.render_name(name, active=5) == "Swift.Int" and 5 not in table._active
    table._active.add(5)
    assert table.render_name(name, active=5) == "Swift.Int" and 5 in table._active


def test_absolute_and_indirect_references_in_extension_names():
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.Target", main, [])
    extension = b.extension(main, [got_ref(b.got(target))], "ext:indirect")
    b.struct("m.Nested", extension, [])
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:m.Nested")) == "m.Target.Nested"
    assert table.get(fx.addr("ext:indirect")).extended.refs[0].kind == 2


def test_anonymous_constant_is_unique_flagged():
    assert ANONYMOUS == ctx.ANONYMOUS
    image = MemoryImage([Region(0x1000, (0x42).to_bytes(4, "little") + bytes(4))])
    assert parse_context(image, 0x1000).kind == ctx.ANONYMOUS


def fan_out_chain(levels: int, refs: int = 2):
    """Types T0..T<levels>: each Ti (i < levels) lives in an extension whose name holds ``refs`` references to
    T(i+1), which no renderer can turn into one type, so every name is incomplete."""
    b = SwiftImageBuilder()
    main = b.module("m")
    b.struct(f"m.T{levels}", main, [])
    for index in range(levels - 1, -1, -1):
        extension = b.extension(main, [ref(f"desc:m.T{index + 1}")] * refs, f"ext:{index}")
        b.struct(f"m.T{index}", extension, [])
    return b.build()


def test_incomplete_names_are_worked_out_once_per_request():
    fx = fan_out_chain(30)
    ticks = []
    table = ContextTable(fx.image, tick=lambda: ticks.append(1))
    walks = []
    real = table._walk

    def counting(addr):
        walks.append(addr)
        return real(addr)

    table._walk = counting
    assert table.full_name(fx.addr("desc:m.T0")) == "(extension).T0"
    assert len(walks) == 31 and len(ticks) == 31 and table.renames == 0
    assert table.full_name(fx.addr("desc:m.T0")) == "(extension).T0" and len(walks) == 31  # kept for the outermost
    assert table.full_name(fx.addr("desc:m.T1")) == "(extension).T1"
    assert table.renames == 29 and len(walks) == 60  # T1..T29 again; the complete T30 is kept for good
    for index in range(31):
        table.full_name(fx.addr(f"desc:m.T{index}"))
    assert table.renames < 31 * 31


def test_renames_are_bounded(monkeypatch):
    monkeypatch.setattr(ctx, "MAX_RENAMES", 5)
    fx = fan_out_chain(20)
    table = ContextTable(fx.image)
    for index in range(21):
        assert table.full_name(fx.addr(f"desc:m.T{index}")).endswith(f".T{index}") or index == 20
    assert table.renames == 5
    assert table.render_name(table.get(fx.addr("ext:3")).extended) is None


def test_long_names_are_capped():
    b = SwiftImageBuilder()
    parent = b.module("m" * 3000)
    item = b._context("desc:T", STRUCT, parent, 28)
    b.rel(item, 8, b.cstring("T" * 3000))
    fx = b.build()
    name = ContextTable(fx.image).full_name(fx.addr("desc:T"))
    assert len(name) == ctx.MAX_NAME and name.endswith("...")


def test_external_symbol_names_are_capped():
    b = SwiftImageBuilder()
    item = b._context("desc:T", STRUCT, b.extern("$s" + "a" * 5000), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("T"))
    item = b._context("desc:U", STRUCT, b.extern("x" * (ctx.MAX_EXTERNAL_NAME + 1)), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("U"))
    item = b._context("desc:V", STRUCT, b.extern("y" * ctx.MAX_EXTERNAL_NAME), 28, parent_via_got=True)
    b.rel(item, 8, b.cstring("V"))
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:T")).startswith("<external 0x")
    assert table.full_name(fx.addr("desc:U")).startswith("<external 0x")
    assert table.full_name(fx.addr("desc:V")) == "y" * ctx.MAX_EXTERNAL_NAME + ".V"


def test_plain_names_are_read_once_and_shared():
    image = MemoryImage([Region(0x1000, b"Point\x00" + b"a" * 5000 + b"\x00" + b"x y  z\x00" + b"ab")])
    strings = ctx.CStringCache(image)
    first = strings.read(0x1000)
    assert first == ("Point", False) and strings.read(0x1000) is first and len(strings) == 1
    assert strings.chars == 5
    for _ in range(2):
        with pytest.raises(LimitError, match="longer than 4096"):
            strings.read(0x1006)
        with pytest.raises(ParseError, match="unterminated") as info:
            strings.read(0x1000 + 6 + 5001 + 7)
        assert not isinstance(info.value, LimitError)
    words, more = strings.words(0x1000 + 6 + 5001, 2)
    assert (words, more) == (("x", "y"), 1) and strings.words(0x1000 + 6 + 5001, 2)[0] is words
    everything, none = strings.words(0x1000 + 6 + 5001, 5)
    assert everything == ("x", "y", "z") and none == 0 and strings.words(0x1000 + 6 + 5001, 9)[0] is everything
    assert ctx.read_cstring(image, 0x1000) == ("Point", False) and ctx.read_cstring(image, 0x1000, strings) is first


def test_plain_names_past_the_character_budget(monkeypatch):
    monkeypatch.setattr(ctx, "MAX_STRING_CHARS", 8)
    image = MemoryImage([Region(0x1000, b"abcde\x00fghij\x00k\x00")])
    strings = ctx.CStringCache(image)
    assert strings.read(0x1000)[0] == "abcde"
    for _ in range(2):  # remembered
        with pytest.raises(LimitError, match="longer than 8 characters in all"):
            strings.read(0x1006)
    assert strings.read(0x100C)[0] == "k" and strings.chars == 6


def test_objc_class_names():
    assert ctx.objc_class_name("_OBJC_CLASS_$_NSView") == "NSView"
    assert ctx.objc_class_name("OBJC_CLASS_$_NSView") == "NSView"
    assert ctx.objc_class_name("NSView") == "NSView" and ctx.objc_class_name("$s4main1TVMn") == "$s4main1TVMn"


def test_the_table_reads_plain_names_through_its_cache():
    b = SwiftImageBuilder()
    main = b.module("m")
    shared = b.cstring("Shared")
    for index in range(3):
        item = b._context(f"desc:T{index}", STRUCT, main, 28)
        b.rel(item, 8, shared)
    fx = b.build()
    strings = ctx.CStringCache(fx.image)
    table = ContextTable(fx.image, strings=strings)
    names = [table.get(fx.addr(f"desc:T{index}")).name for index in range(3)]
    assert names == ["Shared"] * 3 and names[0] is names[1] is names[2] and table.strings is strings
    assert [table.full_name(fx.addr(f"desc:T{index}")) for index in range(3)] == ["m.Shared"] * 3
    assert len(parse_context(fx.image, fx.addr("desc:T0")).name) == 6  # without a cache too


def test_associated_type_names_are_capped_by_the_requirements():
    b = SwiftImageBuilder()
    main = b.module("m")
    b.protocol("m.P", main, [f"A{index}" for index in range(300)], requirements=1000)
    b.protocol("m.Q", main, ["A", "B"], requirements=1)
    fx = b.build()
    table = ContextTable(fx.image)
    p = table.get(fx.addr("desc:m.P"))
    assert len(p.associated_type_names) == ctx.MAX_ASSOCIATED_TYPE_NAMES and p.more_associated_types == 44
    q = parse_context(fx.image, fx.addr("desc:m.Q"))  # without a cache
    assert q.associated_type_names == ("A",) and q.more_associated_types == 1


def test_an_extension_is_rendered_once_for_every_type_in_it(monkeypatch):
    rendered = []
    real = ctx.render

    def counting(name, resolve=None):
        rendered.append(name.address)
        return real(name, resolve)

    monkeypatch.setattr(ctx, "render", counting)
    b = SwiftImageBuilder()
    main = b.module("m")
    target = b.struct("m.Target", main, [])
    extension = b.extension(main, [ref(target)], "ext:target")
    for index in range(5):
        b.struct(f"m.C{index}", extension, [])
    fx = b.build()
    table = ContextTable(fx.image)
    names = [table.full_name(fx.addr(f"desc:m.C{index}")) for index in range(5)]
    assert names == [f"m.Target.C{index}" for index in range(5)] and len(rendered) == 1
    assert table.rendered == 5  # one direct reference: five bytes


def test_extension_text_that_depends_on_the_request_is_kept_for_that_request_only(monkeypatch):
    """A reference back into the chain renders as (cycle) only while that chain is being named."""
    rendered = []
    real = ctx.render

    def counting(name, resolve=None):
        rendered.append(name.address)
        return real(name, resolve)

    monkeypatch.setattr(ctx, "render", counting)
    b = SwiftImageBuilder()
    main = b.module("m")
    extension = b.extension(main, [ref("desc:m.Loop")], "ext:loop")
    b.struct("m.Loop", extension, [])
    b.struct("m.Other", extension, [])
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:m.Loop")) == "(cycle).Loop"
    assert table.full_name(fx.addr("desc:m.Other")) == "(cycle).Loop.Other"  # rendered again: not settled before
    assert table.full_name(fx.addr("ext:loop")) == "(cycle).Loop"
    assert len(rendered) == 2  # the second rendering resolved Loop to its kept name, so it is kept for good


def test_long_parent_chains_are_joined_only_as_far_as_the_cap():
    b = SwiftImageBuilder()
    parent = b.module("m")
    shared = b.cstring("L" * 4000)
    for depth in range(60):
        label = f"desc:P{depth}"
        item = b._context(label, STRUCT, parent, 28)
        b.rel(item, 8, shared)
        parent = label
    item = b._context("desc:T", STRUCT, parent, 28)
    b.rel(item, 8, b.cstring("T"))
    fx = b.build()
    name = ContextTable(fx.image).full_name(fx.addr("desc:T"))
    whole = ".".join(["m"] + ["L" * 4000] * 60 + ["T"])
    assert name == whole[:ctx.MAX_NAME - 3] + "..."
    assert ctx._join(["T", "b", "a"]) == "a.b.T" and ctx._join([]) == ""


def test_an_extension_that_depends_on_the_request_is_rendered_once_in_it(monkeypatch):
    """X extends a type whose name is not complete, so its text is kept for one request only; within that request
    every type in X reuses it."""
    rendered = []
    real = ctx.render

    def counting(name, resolve=None):
        rendered.append(name.address)
        return real(name, resolve)

    monkeypatch.setattr(ctx, "render", counting)
    b = SwiftImageBuilder()
    main = b.module("m")
    unrenderable = b.extension(main, [b"x"], "ext:F")
    b.struct("m.U", unrenderable, [])
    extension = b.extension(main, [ref("desc:m.U")], "ext:X")
    b.struct("m.C1", extension, [])
    b.struct("m.C2", extension, [])
    outer = b.extension(main, [ref("desc:m.C1"), ref("desc:m.C2")], "ext:Y")
    b.struct("m.T", outer, [])
    fx = b.build()
    table = ContextTable(fx.image)
    assert table.full_name(fx.addr("desc:m.T")) == "(extension).T"
    x = table.get(fx.addr("ext:X")).extended.address
    assert rendered.count(x) == 1 and len(rendered) == 3  # Y, X once for both of its types, and F
    assert table.full_name(fx.addr("desc:m.C2")) == "(extension).U.C2"  # kept for good: its text rendered


def test_the_render_budget_without_a_warning_callback(monkeypatch):
    monkeypatch.setattr(ctx, "MAX_RENDER_BYTES", 3)
    fx = zoo()
    table = ContextTable(fx.image)
    assert table.render_name(MangledName(0, b"Si")) == "Swift.Int" and table.rendered == 2
    assert table.render_name(MangledName(0, b"Si")) is None and table.rendered == 2
    assert table.full_name(fx.addr("desc:Swift.Int.Helper")) == "(extension).Helper"
