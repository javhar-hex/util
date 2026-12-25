from __future__ import annotations

import dataclasses as dc
import enum
from typing import Self

from javhar_util.dtypes.scalars.floatable import Floatable


@dc.dataclass(frozen=True, order=True, slots=True)
class Length(Floatable):
    """
    A distance, possibly negative. `float(length)` is in metres, its SI unit.

    Subclasses are distinct quantities: adding, subtracting or ordering two different ones
    raises a `TypeError`.
    """

    _metres: float

    @classmethod
    def of(cls, value: float, unit: LengthUnit) -> Self:
        return cls(value * unit.value)

    @classmethod
    def of_raw(cls, raw: float) -> Self:
        return cls(raw)

    def __add__(self, other: Self) -> Self:
        if type(self) is not type(other):
            return NotImplemented
        return self.of_raw(self._metres + other._metres)

    def __sub__(self, other: Self) -> Self:
        if type(self) is not type(other):
            return NotImplemented
        return self.of_raw(self._metres - other._metres)

    def __float__(self) -> float:
        return self._metres

    @property
    def m(self) -> float:
        return self._metres

    @property
    def km(self) -> float:
        return self._metres / KM.value


class LengthUnit(enum.Enum):
    "A unit of length; its value is its length in metres."

    METRES = 1.0
    KILOMETRES = 1000.0


M = LengthUnit.METRES
KM = LengthUnit.KILOMETRES
