"""Statically emitted type metadata: where it is, and the field offsets and size it records.

Non-generic structs, enums and classes whose metadata needs no runtime
initialization have their metadata in the binary's data, with a pointer to
the nominal type descriptor in it.  One pass over the non-executable data
finds those pointers; each hit is checked against the metadata layout of
``include/swift/ABI/Metadata.h`` before its numbers are used:

* struct and enum metadata: the kind word (0x200 or 0x201) one pointer
  before the descriptor pointer, the value witness table pointer before the
  kind, the size from that table (or from a known builtin table such as
  ``$sBi64_WV``) and, for structs, the ``uint32_t`` field offset vector;
* class metadata: the descriptor pointer at +0x40 (64-bit with Objective-C
  interoperability), +0x28 (64-bit native), +0x2C or +0x20 (32-bit), the
  instance size and alignment mask in front of it, and the pointer-sized
  field offset vector, which must fit inside the class object.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Callable, Dict, List, Mapping, NamedTuple, Optional, Sequence, Tuple, Union

from .context import CLASS, ENUM, STRUCT, ContextDescriptor
from .errors import LimitError, ParseError
from .image import MemoryImage

__all__ = ["KNOWN_VWT", "MAX_HITS", "MAX_OFFSET_WORDS", "MAX_TYPE_SIZE", "Layout", "find_layouts", "known_vwt_size"]

#: Largest size or instance size believed (16 MiB).
MAX_TYPE_SIZE = 16 << 20
#: Most pointers to one descriptor that are checked.
MAX_HITS = 8
#: Most field offsets one :func:`find_layouts` call reads (a vector read again from the same place is free).
MAX_OFFSET_WORDS = 1 << 21
STRUCT_KIND = 0x200
ENUM_KIND = 0x201
_MAX_OFFSETS = 65536
_BUDGET_SPENT = "the field offsets of this analysis are more than it reads"
#: Sizes of the builtin value witness tables the compiler reuses for trivial types; -1 means pointer size.
KNOWN_VWT: Mapping[str, int] = MappingProxyType({
    "$sBi8_WV": 1, "$sBi16_WV": 2, "$sBi32_WV": 4, "$sBi64_WV": 8, "$sBi128_WV": 16, "$sBi256_WV": 32,
    "$sBi512_WV": 64, "$sBwWV": -1, "$sBoWV": -1, "$sBbWV": -1, "$sBpWV": -1, "$sBOWV": -1, "$sytWV": 0,
})
#: Offset of the Description field from the class metadata address point: (pointer size, ObjC interop).
_CLASS_DESCRIPTION: Mapping[Tuple[int, bool], int] = MappingProxyType({
    (8, True): 0x40, (8, False): 0x28, (4, True): 0x2C, (4, False): 0x20,
})


class Layout(NamedTuple):
    """Static metadata of one type.

    ``metadata`` is the address point, ``size`` the size (instance size for
    a class), ``offsets`` the field offsets (empty when they were not read
    because the field descriptor does not list every field), ``vwt`` the
    value witness table (``vwt_local`` when it is in the image, ``vwt_name``
    when a known external one gave the size), ``align`` the alignment,
    ``layout`` ``value``, ``objc`` or ``native`` and ``extra_inhabitants``
    the extra inhabitant count of a local value witness table.
    """

    kind: str
    metadata: int
    size: int
    offsets: Tuple[int, ...]
    vwt: Optional[int] = None
    vwt_name: str = ""
    vwt_local: bool = False
    align: int = 1
    layout: str = "value"
    extra_inhabitants: int = 0


def known_vwt_size(name: Optional[str], ptrsize: int) -> Optional[int]:
    """The size a known builtin value witness table gives (``None`` for any other name)."""
    if not name:
        return None
    size = KNOWN_VWT.get(name[1:] if name.startswith("_") else name)
    if size is None:
        return None
    return ptrsize if size < 0 else size


class _OffsetReader:
    """Field offset vectors of one :func:`find_layouts` call: each place read once, all of them within a budget."""

    __slots__ = ("image", "left", "_found")

    def __init__(self, image: MemoryImage, budget: int) -> None:
        self.image = image
        self.left = budget
        self._found: Dict[Tuple[int, int, int, int], Union[Tuple[int, ...], Tuple[bool, str]]] = {}

    def read(self, start: int, count: int, size: int, total: int) -> Tuple[int, ...]:
        """``count`` increasing offsets of ``size`` bytes at ``start``, none past ``total``."""
        key = (start, count, size, total)
        found = self._found.get(key)
        if found is None:
            try:
                found = self._read(start, count, size, total)
            except ParseError as exc:
                found = (isinstance(exc, LimitError), str(exc))
            self._found[key] = found
        if found and isinstance(found[0], bool):
            if found[0]:
                raise LimitError(str(found[1]))
            raise ParseError(str(found[1]))
        return found  # type: ignore[return-value]

    def _read(self, start: int, count: int, size: int, total: int) -> Tuple[int, ...]:
        if count > _MAX_OFFSETS:
            raise LimitError(f"{count} field offsets is more than {_MAX_OFFSETS}", start)
        if count > self.left:
            raise LimitError(_BUDGET_SPENT, start)
        self.left -= count
        offsets = self.image.words(start, count, size)
        previous = 0
        for offset in offsets:
            if offset < previous or offset > total:
                raise ParseError("field offsets are not increasing within the size", start)
            previous = offset
        return offsets


def _value_layout(image: MemoryImage, descriptor: ContextDescriptor, hit: int,
                  offsets_of: Optional[_OffsetReader]) -> Union[Layout, str]:
    p = image.ptrsize
    metadata = hit - p
    expected = STRUCT_KIND if descriptor.kind == STRUCT else ENUM_KIND
    if image.ptr(metadata) != expected:
        raise ParseError("not value metadata", metadata)
    vwt = image.ptr(metadata - p)
    name = image.name_at(vwt) or ""
    size = known_vwt_size(name, p)
    local = False
    if size is None:
        if not image.mapped(vwt, 10 * p + 8):
            return f"its value witness table ({name or hex(vwt)}) is external and its size is not known"
        size = image.ptr(vwt + 8 * p)
        local = True
    if size > MAX_TYPE_SIZE:
        raise ParseError(f"implausible size {size}", vwt)
    offsets: Tuple[int, ...] = ()
    if descriptor.kind == STRUCT and descriptor.num_fields:
        vector = descriptor.field_offset_vector_offset
        if vector < 2:
            raise ParseError("field offset vector overlaps the metadata header", metadata)
        if offsets_of is not None:
            offsets = offsets_of.read(metadata + vector * p, descriptor.num_fields, 4, size)
    align = 1
    extra = 0
    if local:
        flags = image.u32(vwt + 10 * p)
        align = (flags & 0xFF) + 1
        extra = image.u32(vwt + 10 * p + 4)
    return Layout("struct" if descriptor.kind == STRUCT else "enum", metadata, size, offsets, vwt,
                  "" if local else name, local, align, "value", extra)


def _class_layout(image: MemoryImage, descriptor: ContextDescriptor, hit: int, objc: bool,
                  offsets_of: Optional[_OffsetReader]) -> Layout:
    p = image.ptrsize
    description = _CLASS_DESCRIPTION[(p, objc)]
    metadata = hit - description
    instance_size = image.u32(hit - 0x10)
    align_mask = image.u16(hit - 0xC)
    class_size = image.u32(hit - 0x8)
    address_point = image.u32(hit - 0x4)
    if instance_size > MAX_TYPE_SIZE:
        raise ParseError(f"implausible instance size {instance_size}", hit)
    if align_mask > 127 or align_mask & (align_mask + 1):
        raise ParseError(f"implausible alignment mask {align_mask:#x}", hit)
    if address_point > class_size or class_size - address_point < description + p:
        raise ParseError("the class object does not reach the descriptor pointer", hit)
    offsets: Tuple[int, ...] = ()
    count = descriptor.num_fields
    if count:
        vector = descriptor.field_offset_vector_offset
        if vector * p < description + p:
            raise ParseError("field offset vector overlaps the class metadata header", hit)
        if (vector + count) * p > class_size - address_point:
            raise ParseError("field offset vector lies outside the class object", hit)
        if offsets_of is not None:
            offsets = offsets_of.read(metadata + vector * p, count, p, instance_size)
    return Layout("class", metadata, instance_size, offsets, None, "", False, align_mask + 1,
                  "objc" if objc else "native")


def _prefer_by_kind_word(image: MemoryImage, fits: List[Layout]) -> List[Layout]:
    """When both class layouts fit one pointer, keep the one whose first word fits it.

    Native class metadata starts with the kind 0 (``MetadataKind::Class``),
    Objective-C interoperable metadata with the isa pointer to its metaclass.
    When neither or both fit, both stay (and are reported as ambiguous if they
    disagree).
    """
    if len(fits) < 2:
        return fits
    matching = []
    for layout in fits:
        try:
            word = image.ptr(layout.metadata)
        except ParseError:
            continue
        if (layout.layout == "native" and word == 0) or (layout.layout == "objc" and word > 0x7FF):
            matching.append(layout)
    return matching if len(matching) == 1 else fits


def find_layouts(image: MemoryImage, types: Sequence[ContextDescriptor], objc_interop: Optional[bool] = None,
                 tick: Optional[Callable[[], None]] = None, field_counts: Optional[Mapping[int, int]] = None,
                 max_offsets: int = MAX_OFFSET_WORDS) -> Dict[int, Union[Layout, str]]:
    """``descriptor address -> Layout`` (or the reason there is none) for each of ``types``.

    ``objc_interop`` selects the class metadata layout (``None`` tries both;
    a class whose metadata fits both differently is reported as ambiguous).
    Several valid but different candidates are reported, never guessed.
    ``field_counts`` (descriptor address -> records in its field
    descriptor), when given, limits the offset reads to the types whose
    field descriptor lists every field: other layouts cannot be used for a
    type, so their offsets are left empty.  At most ``max_offsets`` offsets
    are read in all, and a vector read again from the same place is not
    read twice.  ``tick`` is called for every candidate.
    """
    wanted = [d for d in types if d.kind in (CLASS, STRUCT, ENUM)]
    scan = [region for region in image.regions if region.scan]
    index = image.pointer_index([d.address for d in wanted], scan, limit=MAX_HITS, tick=tick)
    reader = _OffsetReader(image, max_offsets)
    layouts: Dict[int, Union[Layout, str]] = {}
    for descriptor in wanted:
        if tick is not None:
            tick()
        hits = index.get(descriptor.address, [])
        usable = field_counts is None or field_counts.get(descriptor.address) == descriptor.num_fields
        offsets_of = reader if usable else None
        found: List[Layout] = []
        reasons: List[str] = []
        for hit in hits:
            if tick is not None:
                tick()
            if descriptor.kind == CLASS:
                variants = (True, False) if objc_interop is None else (bool(objc_interop),)
                fits = []
                for objc in variants:
                    try:
                        fits.append(_class_layout(image, descriptor, hit, objc, offsets_of))
                    except LimitError as exc:
                        reasons.append(exc.message)
                    except ParseError:
                        continue
                found += _prefer_by_kind_word(image, fits)
            else:
                try:
                    result = _value_layout(image, descriptor, hit, offsets_of)
                except LimitError as exc:
                    reasons.append(exc.message)
                    continue
                except ParseError:
                    continue
                if isinstance(result, str):
                    reasons.append(result)
                else:
                    found.append(result)
        distinct = {(layout.size, layout.offsets) for layout in found}
        if len(distinct) == 1:
            layouts[descriptor.address] = found[0]
        elif len(distinct) > 1:
            layouts[descriptor.address] = f"ambiguous: {len(found)} static metadata candidates disagree"
        elif reasons:
            layouts[descriptor.address] = reasons[0]
        elif len(hits) >= MAX_HITS:
            layouts[descriptor.address] = (f"no valid static metadata among the first {len(hits)} pointers to the "
                                           f"descriptor (there are at least {len(hits)}; only the first {MAX_HITS} "
                                           "were checked)")
        elif hits:
            layouts[descriptor.address] = (f"no valid static metadata among the {len(hits)} pointers to the "
                                           "descriptor")
        else:
            layouts[descriptor.address] = "no static type metadata points at the descriptor"
    return layouts
