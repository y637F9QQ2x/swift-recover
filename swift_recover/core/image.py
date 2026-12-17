"""A sparse, read-only memory image of a binary, read through bounds-checked readers.

Every read the parsers make goes through :class:`ByteReader` (one per mapped
region, over a ``memoryview``), so a size, offset or pointer taken from the
file can never index outside the data it names: it raises
:class:`~.errors.ParseError` with the address instead.
"""

from __future__ import annotations

import bisect
import sys
from array import array
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Dict, Iterable, List, Mapping, NamedTuple, Optional, Sequence, Tuple

from .errors import LimitError, ParseError

__all__ = ["MAX_ARRAY", "MAX_CSTRING", "ByteReader", "MemoryImage", "Region", "Target"]

#: Longest NUL-terminated string a reader returns (names in Swift metadata are far shorter).
MAX_CSTRING = 4096
#: Most items one array read returns.
MAX_ARRAY = 1 << 20
#: Pointer-sized words one step of :meth:`MemoryImage.pointer_index` looks at.
_INDEX_CHUNK = 1 << 18
_WORD_CODES = MappingProxyType({4: "I", 8: "Q"})


class ByteReader:
    """Bounds-checked little- or big-endian reads of a ``memoryview`` mapped at ``base``."""

    __slots__ = ("view", "base", "end", "big_endian", "_order")

    def __init__(self, view, base: int = 0, big_endian: bool = False) -> None:
        if not isinstance(view, memoryview):
            view = memoryview(view)
        if view.ndim != 1 or view.itemsize != 1 or view.format != "B":
            view = view.cast("B")
        self.view = view
        self.base = base
        self.end = base + len(view)
        self.big_endian = big_endian
        self._order = "big" if big_endian else "little"

    def _index(self, addr: int, size: int) -> int:
        if size < 0 or addr < self.base or addr + size > self.end:
            raise ParseError(f"read of {size} bytes outside {self.base:#x}..{self.end:#x}", addr)
        return addr - self.base

    def contains(self, addr: int, size: int = 1) -> bool:
        return size >= 0 and self.base <= addr and addr + size <= self.end

    def remaining(self, addr: int) -> int:
        """Bytes from ``addr`` to the end of the data (``ParseError`` when ``addr`` is outside)."""
        if addr < self.base or addr > self.end:
            raise ParseError("address outside the data", addr)
        return self.end - addr

    def bytes(self, addr: int, size: int) -> memoryview:
        index = self._index(addr, size)
        return self.view[index:index + size]

    def uint(self, addr: int, size: int) -> int:
        index = self._index(addr, size)
        return int.from_bytes(self.view[index:index + size], self._order)

    def u8(self, addr: int) -> int:
        return self.view[self._index(addr, 1)]

    def u16(self, addr: int) -> int:
        return self.uint(addr, 2)

    def u32(self, addr: int) -> int:
        return self.uint(addr, 4)

    def i32(self, addr: int) -> int:
        value = self.uint(addr, 4)
        return value - (1 << 32) if value & 0x80000000 else value

    def u64(self, addr: int) -> int:
        return self.uint(addr, 8)

    def ptr(self, addr: int, size: int) -> int:
        if size not in (4, 8):
            raise ValueError("pointer size must be 4 or 8")
        return self.uint(addr, size)

    def cstring(self, addr: int, limit: int = MAX_CSTRING) -> bytes:
        """The NUL-terminated bytes at ``addr``: ``LimitError`` past ``limit`` bytes, ``ParseError`` at the end."""
        index = self._index(addr, 0)
        window = bytes(self.view[index:index + limit + 1])
        stop = window.find(b"\x00")
        if stop < 0:
            if len(window) > limit:
                raise LimitError(f"string longer than {limit} bytes", addr)
            raise ParseError("unterminated string", addr)
        return window[:stop]

    def words(self, addr: int, count: int, size: int) -> Tuple[int, ...]:
        """``count`` unsigned integers of ``size`` (4 or 8) bytes from ``addr``."""
        if size not in _WORD_CODES:
            raise ValueError("word size must be 4 or 8")
        if count < 0 or count > MAX_ARRAY:
            raise LimitError(f"{count} items is more than {MAX_ARRAY}", addr)
        index = self._index(addr, count * size)
        values = array(_WORD_CODES[size])
        if values.itemsize != size:  # pragma: no cover - every supported platform has 4-byte I and 8-byte Q
            return tuple(int.from_bytes(self.view[index + i * size:index + (i + 1) * size], self._order)
                         for i in range(count))
        values.frombytes(self.view[index:index + count * size])
        if (sys.byteorder == "big") != self.big_endian:
            values.byteswap()
        return tuple(values)


@dataclass(frozen=True)
class Region:
    """``data`` mapped at ``start``; ``scan`` marks non-executable data searched for static metadata.

    ``data`` is ``bytes`` or a ``bytearray`` that nobody changes while the image is used (the reader reads it
    through a ``memoryview``, so a large buffer is never copied).
    """

    start: int
    data: bytes
    name: str = ""
    writable: bool = False
    executable: bool = False
    scan: bool = True

    @property
    def end(self) -> int:
        return self.start + len(self.data)


class Target(NamedTuple):
    """Where a relative pointer leads: ``address`` in the image (``None`` when external or unmapped) and,
    for an indirect pointer, the ``slot`` that holds the address."""

    address: Optional[int]
    slot: Optional[int] = None


class MemoryImage:
    """Regions sorted by address (overlapping regions keep the first one given).

    ``ptrsize`` and ``big_endian`` describe the pointers stored in the image;
    ``names`` maps addresses to symbol names (imports, externals and Swift
    symbols) that the caller knows.
    """

    def __init__(self, regions: Iterable[Region], *, ptrsize: int = 8, big_endian: bool = False,
                 names: Optional[Mapping[int, str]] = None) -> None:
        if ptrsize not in (4, 8):
            raise ValueError("pointer size must be 4 or 8")
        kept: List[Region] = []
        for region in sorted((r for r in regions if r.data), key=lambda r: r.start):
            if kept and region.start < kept[-1].end:
                continue
            kept.append(region)
        self.regions: Tuple[Region, ...] = tuple(kept)
        self._starts = [r.start for r in self.regions]
        self._readers = [ByteReader(memoryview(r.data), r.start, big_endian) for r in self.regions]
        self.ptrsize = ptrsize
        self.big_endian = big_endian
        self.names: Mapping[int, str] = MappingProxyType(dict(names or {}))

    @property
    def size(self) -> int:
        return sum(len(r.data) for r in self.regions)

    def _slot(self, addr: int) -> int:
        index = bisect.bisect_right(self._starts, addr) - 1
        if index >= 0 and addr < self.regions[index].end:
            return index
        return -1

    def region_at(self, addr: int) -> Optional[Region]:
        index = self._slot(addr)
        return self.regions[index] if index >= 0 else None

    def reader_at(self, addr: int) -> ByteReader:
        """The reader of the region that holds ``addr`` (``ParseError`` when unmapped)."""
        index = self._slot(addr)
        if index < 0:
            raise ParseError("unmapped address", addr)
        return self._readers[index]

    def mapped(self, addr: int, size: int = 1) -> bool:
        index = self._slot(addr)
        return index >= 0 and self._readers[index].contains(addr, size)

    def read(self, addr: int, size: int) -> memoryview:
        return self.reader_at(addr).bytes(addr, size)

    def u8(self, addr: int) -> int:
        return self.reader_at(addr).u8(addr)

    def u16(self, addr: int) -> int:
        return self.reader_at(addr).u16(addr)

    def u32(self, addr: int) -> int:
        return self.reader_at(addr).u32(addr)

    def i32(self, addr: int) -> int:
        return self.reader_at(addr).i32(addr)

    def ptr(self, addr: int) -> int:
        return self.reader_at(addr).ptr(addr, self.ptrsize)

    def words(self, addr: int, count: int, size: int) -> Tuple[int, ...]:
        if count == 0:
            return ()
        return self.reader_at(addr).words(addr, count, size)

    def cstring(self, addr: int, limit: int = MAX_CSTRING) -> bytes:
        return self.reader_at(addr).cstring(addr, limit)

    def remaining(self, addr: int) -> int:
        return self.reader_at(addr).remaining(addr)

    # -- relative pointers ------------------------------------------------------------------------

    def rel_direct(self, field: int, nullable: bool = True) -> Optional[int]:
        """The target of the 32-bit relative pointer at ``field`` (``None`` for a null nullable one)."""
        offset = self.i32(field)
        if offset == 0:
            if nullable:
                return None
            raise ParseError("null relative pointer", field)
        return field + offset

    def slot_value(self, slot: int) -> Optional[int]:
        """The pointer stored at ``slot``, or ``None`` when the slot is not mapped."""
        if not self.mapped(slot, self.ptrsize):
            return None
        return self.ptr(slot)

    def rel_indirectable(self, field: int) -> Optional[Target]:
        """An indirectable relative pointer: low bit 1 means the target is a pointer-sized slot.

        ``None`` for a null pointer.  An indirect pointer whose slot holds an
        address outside the image (an imported symbol) gives
        ``Target(None, slot)``; an unmapped slot is a ``ParseError``.
        """
        offset = self.i32(field)
        if offset == 0:
            return None
        target = field + (offset & ~1)
        if not offset & 1:
            return Target(target, None)
        value = self.ptr(target)
        return Target(value if value and self.mapped(value) else None, target)

    def name_at(self, addr: Optional[int]) -> Optional[str]:
        if addr is None:
            return None
        return self.names.get(addr)

    def target_name(self, target: Optional[Target]) -> Optional[str]:
        """The symbol name of an external target: the name at its slot, else at the address the slot holds."""
        if target is None:
            return None
        if target.address is not None:
            return self.name_at(target.address)
        if target.slot is None:
            return None
        return self.name_at(target.slot) or self.name_at(self.slot_value(target.slot))

    # -- pointer search ---------------------------------------------------------------------------

    def pack_pointer(self, value: int) -> bytes:
        return value.to_bytes(self.ptrsize, "big" if self.big_endian else "little")

    def pointer_index(self, targets: Iterable[int], regions: Optional[Sequence[Region]] = None, *, limit: int = 8,
                      tick: Optional[Callable[[], None]] = None) -> Dict[int, List[int]]:
        """``target -> pointer-aligned addresses that hold it`` (at most ``limit`` each), in one pass.

        Every pointer-aligned word of ``regions`` (all regions by default) is
        read once, in chunks of 2^18 words: a chunk that holds no wanted
        pointer is skipped by one set test, a chunk that does is walked once,
        and a target with ``limit`` hits is no longer looked for.  ``tick``
        is called before each chunk (a cancellation poll that may raise).
        Words are compared as this machine reads them, so the image's byte
        order does not matter.
        """
        p = self.ptrsize
        wanted: Dict[int, int] = {}
        for target in targets:
            if 0 <= target < (1 << (8 * p)):
                wanted[int.from_bytes(self.pack_pointer(target), sys.byteorder)] = target
        index: Dict[int, List[int]] = {target: [] for target in wanted.values()}
        open_words = set(wanted) if limit > 0 else set()
        if not open_words:
            return index
        code = _WORD_CODES[p]
        for region in (self.regions if regions is None else regions):
            skip = (-region.start) % p
            count = max(0, (len(region.data) - skip) // p)
            words = memoryview(region.data)[skip:skip + count * p].cast(code)
            for base in range(0, count, _INDEX_CHUNK):
                if not open_words:
                    return index
                if tick is not None:
                    tick()
                chunk = words[base:base + _INDEX_CHUNK].tolist()
                if open_words.isdisjoint(chunk):
                    continue
                first = region.start + skip + base * p
                for pos in [i for i, word in enumerate(chunk) if word in open_words]:
                    word = chunk[pos]
                    if word in open_words:
                        hits = index[wanted[word]]
                        hits.append(first + pos * p)
                        if len(hits) >= limit:
                            open_words.discard(word)
        return index
