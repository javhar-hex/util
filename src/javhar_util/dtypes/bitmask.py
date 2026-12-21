"""
Sets of small non-negative integers, represented as the bits of an int.

Two layers over the same representation. The BitMask class is the checked, immutable
value object: use it wherever a mask is returned, stored or passed around. The
module-level functions work on raw ints and check nothing beyond what they say: they
are several times faster than BitMask, for hot loops that keep the ints to themselves.
Call them through the module (`bitmask.of_item(3)`), so they are not mistaken for the
BitMask methods of the same name.
"""

from __future__ import annotations

import dataclasses as dc
import operator
from collections.abc import Iterator, Sequence
from typing import SupportsIndex


def num_masks(num_items: int) -> int:
    return 1 << num_items


def of_item(item_idx: int) -> int:
    """The raw bitset containing only item_idx."""
    if item_idx < 0:
        raise _negative_index_error(item_idx)
    return 1 << item_idx


def contains(bits: int, item_idx: int) -> bool:
    """Whether the raw bitset contains item_idx."""
    if item_idx < 0:
        raise _negative_index_error(item_idx)
    return bool((bits >> item_idx) & 1)


def _negative_index_error(item_idx: int) -> ValueError:
    return ValueError(f"item index must be non-negative, got {item_idx}")


def _lowest_bit(value: int) -> int:
    return value & -value


@dc.dataclass(frozen=True, slots=True)
class BitMask:
    """
    Wraps a plain integer to convey that it represents a set of items by their indices,
    via bitmask. Bit i is set iff item i is in the set.
    """

    bits: int

    def __post_init__(self) -> None:
        if type(self.bits) is not int:
            raise TypeError(f"BitMask bits must be an int, got {type(self.bits)}")
        if self.bits < 0:
            raise ValueError(f"BitMask must be non-negative, got {self.bits}")

    @classmethod
    def of(cls, bits: SupportsIndex) -> BitMask:
        """
        Mask from anything usable as an int, such as a numpy integer. The constructor
        itself accepts only an exact `int`.
        """
        return cls(operator.index(bits))

    @classmethod
    def universe(cls, num_items: int) -> BitMask:
        """All items in {0..num_items-1}."""
        return cls(num_masks(num_items) - 1)

    def __iter__(self) -> Iterator[int]:
        """Iterate over the indices of all set bits, lowest first."""
        m = self.bits
        while m:
            lsb = _lowest_bit(m)
            yield lsb.bit_length() - 1
            m ^= lsb

    def __len__(self) -> int:
        """Number of set bits (popcount)."""
        return self.bits.bit_count()

    def __bool__(self) -> bool:
        return self.bits != 0

    def __contains__(self, item_idx: int) -> bool:
        """item_idx in mask."""
        return contains(self.bits, item_idx)

    def __or__(self, other: BitMask) -> BitMask:
        """Union."""
        if not isinstance(other, BitMask):
            return NotImplemented
        return BitMask(self.bits | other.bits)

    def __and__(self, other: BitMask) -> BitMask:
        """Intersection."""
        if not isinstance(other, BitMask):
            return NotImplemented
        return BitMask(self.bits & other.bits)

    def __xor__(self, other: BitMask) -> BitMask:
        """Symmetric difference."""
        if not isinstance(other, BitMask):
            return NotImplemented
        return BitMask(self.bits ^ other.bits)

    def __sub__(self, other: BitMask) -> BitMask:
        """Set difference: bits in self but not in other."""
        if not isinstance(other, BitMask):
            return NotImplemented
        return BitMask(self.bits & ~other.bits)

    def __invert__(self) -> BitMask:
        raise TypeError(
            "Cannot invert a BitMask without knowing the universe size. "
            "Use BitMask.universe(num_items) - mask instead."
        )

    def __index__(self) -> int:
        """Allows BitMask to be used directly as a numpy array index."""
        return self.bits

    def __repr__(self) -> str:
        return f"BitMask(0b{self.bits:b})"

    @property
    def lsb(self) -> BitMask:
        """Isolate the lowest set bit."""
        return BitMask(self._lsb_bits())

    @property
    def lsb_index(self) -> int:
        """Index of the lowest set bit."""
        return self._lsb_bits().bit_length() - 1

    @property
    def without_lsb(self) -> BitMask:
        """Return mask with the lowest set bit cleared."""
        return BitMask(self.bits ^ self._lsb_bits())

    def select[Item](self, items: Sequence[Item]) -> Iterator[Item]:
        """The items at the indices of the set bits, lowest index first."""
        for idx in self:
            yield items[idx]

    def with_item(self, item_idx: int) -> BitMask:
        """Return a new BitMask with item_idx added."""
        return BitMask(self.bits | of_item(item_idx))

    def without_item(self, item_idx: int) -> BitMask:
        """Return a new BitMask with item_idx removed."""
        return BitMask(self.bits & ~of_item(item_idx))

    def _lsb_bits(self) -> int:
        if self.bits == 0:
            raise ValueError("Empty mask has no LSB")
        return _lowest_bit(self.bits)
