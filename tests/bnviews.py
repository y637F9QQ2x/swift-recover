"""Fake Binary Ninja views built from the synthetic Swift images (as a loader would map them)."""

from __future__ import annotations

from typing import Optional

import binaryninja as bn

from swiftfixtures import SwiftFixture


def view_from_fixture(fx: SwiftFixture, *, symbols: bool = True, sections: bool = True,
                      view_type: Optional[str] = None, filename: str = "/samples/zoo",
                      underscore: Optional[bool] = None, extern_segment: bool = True) -> bn.BinaryView:
    """A fake view of ``fx``: one segment per region, zeros between them, an extern segment without file data.

    Mach-O symbol names get their leading underscore (``underscore``), the
    code sections have code semantics, and the imported symbols are defined
    as a loader defines them (at the extern address and at the GOT slot).
    """
    image = fx.image
    lo = min(r.start for r in image.regions)
    hi = max(r.end for r in image.regions)
    data = bytearray(hi - lo)
    segments = []
    for region in image.regions:
        data[region.start - lo:region.end - lo] = region.data
        flags = bn.SegmentFlag.SegmentReadable
        if region.writable:
            flags |= bn.SegmentFlag.SegmentWritable
        if region.executable:
            flags |= bn.SegmentFlag.SegmentExecutable
        segments.append(bn.Segment(region.start, len(region.data), flags))
    if extern_segment and fx.externs:
        start = min(fx.externs.values())
        end = max(fx.externs.values()) + 0x10
        segments.append(bn.Segment(start, end - start, bn.SegmentFlag.SegmentReadable, data_length=0))
    big = bn.Endianness.BigEndian if fx.big_endian else bn.Endianness.LittleEndian
    arch = bn.Architecture("aarch64" if fx.ptrsize == 8 else "armv7", fx.ptrsize, big)
    section_objects = []
    if sections:
        for name, start, end in fx.sections:
            semantics = bn.SectionSemantics.ReadOnlyCodeSectionSemantics if name in fx.code_sections else \
                bn.SectionSemantics.DefaultSectionSemantics
            section_objects.append(bn.Section(name, start, end - start, semantics))
    if view_type is None:
        view_type = "Mach-O" if fx.fmt == "mach-o" else "ELF"
    view = bn.BinaryView(bytes(data), start=lo, arch=arch, segments=segments, sections=section_objects,
                         view_type=view_type, filename=filename)
    if symbols:
        prefix = "_" if (fx.fmt == "mach-o" if underscore is None else underscore) else ""
        slots = {address for address, name in fx.names.items() if address not in fx.externs.values()}
        for name, address in fx.symbols:
            raw = name if name.startswith(("__start_", "__stop_")) else prefix + name
            kind = bn.SymbolType.ImportAddressSymbol if address in slots else bn.SymbolType.ExternalSymbol
            view.define_auto_symbol(bn.CoreSymbol(kind, address, raw))
    return view
