from __future__ import annotations

import dataclasses as dc
from typing import Self

import numpy as np

from javhar_util.dtypes.scalars.floatable import Floatable

Number = int | float | np.integer | np.floating


@dc.dataclass(frozen=True, order=True, slots=True)
class U01(Floatable):
    "A floating-point value constrained to the interval [0, 1]."

    value: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.value <= 1.0:
            raise ValueError(f"U01 must be in [0, 1], got {self.value}")

    @classmethod
    def of(cls, value: Number) -> Self:
        "Build from any `Number`, coercing it to `float` first."
        return cls(float(value))

    @classmethod
    def of_raw(cls, raw: float) -> Self:
        return cls.of(raw)

    def __float__(self) -> float:
        return self.value

    def __mul__(self, other: Number) -> float:
        return self.value * float(other)

    def __rmul__(self, other: Number) -> float:
        return float(other) * self.value
