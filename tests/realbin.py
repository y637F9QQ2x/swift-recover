"""A small loader for the opt-in real-binary tests: maps a thin ELF or Mach-O file as a loader would.

Test-only (the plugin reads everything through the Binary Ninja view and
never imports this).  ELF: PT_LOAD segments, section headers, symbol tables
and the RELATIVE/GLOB_DAT/ABS relocations of x86-64 and AArch64 (so GOT
slots name the imported symbols).  Mach-O: segments, sections and the
symbol table; chained fixups are not applied, so pointers in Mach-O data stay
encoded and static metadata is not found there (the record lists, which are
relative, are read in full).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from swift_recover.core.image import MemoryImage, Region

ELF_RELATIVE = {62: 8, 183: 1027}
ELF_SYMBOLIC = {62: (1, 6), 183: (257, 1025)}


@dataclass
class Sample:
    image: MemoryImage
    sections: List[Tuple[str, int, int]]
    symbols: List[Tuple[str, int]]
    objc: Optional[bool]
    fmt: str


def load(data: bytes) -> Optional[Sample]:
    """The sample mapped from ``data``, or ``None`` for a format this loader does not handle."""
    try:
        if data[:4] == b"\x7fELF":
            return _elf(data)
        if data[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce"):
            return _macho(data)
    except (struct.error, IndexError, ValueError):
        return None
    return None


def _cstr(data: bytes, offset: int) -> str:
    end = data.find(b"\x00", offset)
    return data[offset:end if end >= 0 else len(data)].decode("utf-8", "replace")


def _elf(data: bytes) -> Sample:
    wide = data[4] == 2
    order = ">" if data[5] == 2 else "<"
    ptr = 8 if wide else 4
    if wide:
        (machine,) = struct.unpack_from(order + "H", data, 18)
        phoff, shoff = struct.unpack_from(order + "QQ", data, 32)
        phentsize, phnum, shentsize, shnum, shstrndx = struct.unpack_from(order + "HHHHH", data, 54)
    else:
        (machine,) = struct.unpack_from(order + "H", data, 18)
        phoff, shoff = struct.unpack_from(order + "II", data, 28)
        phentsize, phnum, shentsize, shnum, shstrndx = struct.unpack_from(order + "HHHHH", data, 42)
    segments = []
    for index in range(phnum):
        at = phoff + index * phentsize
        if wide:
            ptype, flags, offset, vaddr, _paddr, filesz = struct.unpack_from(order + "IIQQQQ", data, at)
        else:
            ptype, offset, vaddr, _paddr, filesz, _memsz, flags = struct.unpack_from(order + "IIIIIII", data, at)
        if ptype == 1 and filesz:
            segments.append([vaddr, bytearray(data[offset:offset + filesz]), flags])
    headers = []
    for index in range(shnum):
        at = shoff + index * shentsize
        if wide:
            name, stype, _flags, addr, offset, size, link, _info, _align, entsize = struct.unpack_from(
                order + "IIQQQQIIQQ", data, at)
        else:
            name, stype, _flags, addr, offset, size, link, _info, _align, entsize = struct.unpack_from(
                order + "IIIIIIIIII", data, at)
        headers.append((name, stype, addr, offset, size, link, entsize))
    names_at = headers[shstrndx][3] if headers and shstrndx < len(headers) else 0
    sections = [(_cstr(data, names_at + h[0]), h[2], h[2] + h[4]) for h in headers if h[2] and h[1] != 8]
    symbols: List[Tuple[str, int]] = []
    symbol_names: Dict[int, List[str]] = {}
    for index, (_n, stype, _addr, offset, size, link, entsize) in enumerate(headers):
        if stype not in (2, 11) or not entsize:
            continue
        strings = headers[link][3]
        table = []
        for at in range(offset, offset + size, entsize):
            if wide:
                sname, _info, _other, _shndx, value, _size = struct.unpack_from(order + "IBBHQQ", data, at)
            else:
                sname, value, _size, _info, _other, _shndx = struct.unpack_from(order + "IIIBBH", data, at)
            text = _cstr(data, strings + sname)
            table.append(text)
            if text and value:
                symbols.append((text, value))
        symbol_names[index] = table
    names: Dict[int, str] = {}
    for _n, stype, _addr, offset, size, link, entsize in headers:
        if stype != 4 or not entsize or not wide:
            continue
        for at in range(offset, offset + size, entsize):
            r_offset, r_info, r_addend = struct.unpack_from(order + "QQq", data, at)
            kind, symbol = r_info & 0xFFFFFFFF, r_info >> 32
            if kind == ELF_RELATIVE.get(machine):
                _write(segments, r_offset, r_addend, ptr, order)
            elif kind in ELF_SYMBOLIC.get(machine, ()) and symbol:
                symbol_name = symbol_names.get(link, [])[symbol] if symbol < len(symbol_names.get(link, [])) else ""
                if symbol_name:
                    names[r_offset] = symbol_name
    for name, value in symbols:
        names.setdefault(value, name)
    regions = [Region(start, bytes(body), "", bool(flags & 2), bool(flags & 1), not flags & 1)
               for start, body, flags in segments]
    image = MemoryImage(regions, ptrsize=ptr, big_endian=order == ">", names=names)
    return Sample(image, sections, symbols, False, "elf")


def _write(segments, address: int, value: int, ptr: int, order: str) -> None:
    for start, body, _flags in segments:
        if start <= address and address + ptr <= start + len(body):
            body[address - start:address - start + ptr] = (value & ((1 << (8 * ptr)) - 1)).to_bytes(
                ptr, "big" if order == ">" else "little")
            return


def _macho(data: bytes) -> Sample:
    order = "<" if data[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe") else ">"
    wide = data[:4] in (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf")
    ncmds = struct.unpack_from(order + "I", data, 16)[0]
    at = 32 if wide else 28
    regions: List[Region] = []
    sections: List[Tuple[str, int, int]] = []
    symbols: List[Tuple[str, int]] = []
    for _ in range(ncmds):
        cmd, size = struct.unpack_from(order + "II", data, at)
        if cmd in (0x19, 0x1):
            if cmd == 0x19:
                segname, vmaddr, _vmsize, fileoff, filesize, _maxprot, initprot, nsects, _flags = struct.unpack_from(
                    order + "16sQQQQiiII", data, at + 8)
                section_at, section_size = at + 72, 80
            else:
                segname, vmaddr, _vmsize, fileoff, filesize, _maxprot, initprot, nsects, _flags = struct.unpack_from(
                    order + "16sIIIIiiII", data, at + 8)
                section_at, section_size = at + 56, 68
            segment = segname.rstrip(b"\x00").decode("ascii", "replace")
            if filesize and segment != "__LINKEDIT":
                regions.append(Region(vmaddr, data[fileoff:fileoff + filesize], segment, bool(initprot & 2),
                                      bool(initprot & 4), not initprot & 4))
            for index in range(nsects):
                base = section_at + index * section_size
                sectname = data[base:base + 16].rstrip(b"\x00").decode("ascii", "replace")
                if cmd == 0x19:
                    addr, ssize = struct.unpack_from(order + "QQ", data, base + 32)
                else:
                    addr, ssize = struct.unpack_from(order + "II", data, base + 32)
                sections.append((f"{segment}.{sectname}", addr, addr + ssize))
        elif cmd == 0x2:
            symoff, nsyms, stroff, _strsize = struct.unpack_from(order + "IIII", data, at + 8)
            entry = 16 if wide else 12
            for index in range(nsyms):
                base = symoff + index * entry
                strx, ntype = struct.unpack_from(order + "IB", data, base)
                value = struct.unpack_from(order + ("Q" if wide else "I"), data, base + 8)[0]
                if ntype & 0x0E == 0x0E and value:
                    symbols.append((_cstr(data, stroff + strx), value))
        at += size
    names = {value: name for name, value in symbols}
    image = MemoryImage(regions, ptrsize=8 if wide else 4, big_endian=order == ">", names=names)
    return Sample(image, sections, symbols, True, "mach-o")
