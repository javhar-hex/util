from __future__ import annotations

import dataclasses as dc
from typing import Self

from javhar_util.dtypes.supports_less_than import SupportsLessThan
from javhar_util.immutables import ZVec


@dc.dataclass(frozen=True)
class ArgMinMax[Arg, Val: SupportsLessThan]:
    """
    Immutable snapshot of extrema and their arguments. If nothing was added, `min` and
    `max` are None and `argmin` and `argmax` are empty.
    """

    min: Val | None
    max: Val | None
    argmin: ZVec[Arg]
    argmax: ZVec[Arg]

    def __post_init__(self) -> None:
        present = [self.min is not None, self.max is not None]
        present += [len(self.argmin) > 0, len(self.argmax) > 0]
        if any(present) and not all(present):
            raise ValueError(
                "min, max, argmin and argmax must be all present or all empty"
            )
        if self.min is not None and self.max is not None and self.max < self.min:
            raise ValueError(f"max ({self.max}) is less than min ({self.min})")


class ArgMinMaxBuilder[Arg, Val: SupportsLessThan]:
    """
    Streaming builder. Call .build() to get an ArgMinMax. Items tied for an extremum
    are kept in the order they were added.
    """

    def __init__(self) -> None:
        self._min: Val | None = None
        self._max: Val | None = None
        self._argmin: list[Arg] = []
        self._argmax: list[Arg] = []

    def add(self, item: Arg, value: Val) -> Self:
        """
        Ingest one (item, value). Raise ValueError if value is NaN. This only detects
        a value that is unequal to itself, not a NaN nested inside a compound value.
        """
        # NaN is the one common value unequal to itself; math.isnan would limit
        # this to floats, but values may be any ordered type.
        if value != value:  # noqa: PLR0124
            raise ValueError(f"cannot order {value!r}: it is not equal to itself")
        if self._min is None or value < self._min:
            self._min, self._argmin = value, [item]
        elif value == self._min:
            self._argmin.append(item)

        if self._max is None or value > self._max:
            self._max, self._argmax = value, [item]
        elif value == self._max:
            self._argmax.append(item)

        return self

    def build(self) -> ArgMinMax[Arg, Val]:
        """Immutable ArgMinMax of the items added so far."""
        return ArgMinMax(
            min=self._min,
            max=self._max,
            argmin=ZVec(self._argmin),
            argmax=ZVec(self._argmax),
        )
