from __future__ import annotations

import bisect
import dataclasses as dc
import math
from collections.abc import Sequence
from functools import cached_property

from javhar_util.dtypes.scalars.u01 import U01
from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class Distribution:
    """
    Where values rank among the real values of `series`, and the reverse. `None`s are
    ignored, and so is the order of the dates.
    """

    series: TimeSeries[float]

    @cached_property
    def quantiles(self) -> TimeSeries[U01]:
        """
        The `quantile_rank` of each of `series`' own values. `None` wherever the value is
        `None`, or everywhere if there are fewer than two real values to rank.
        """
        can_rank = len(self._ordered) >= 2
        ranks = [
            _rank(self._ordered, value) if value is not None and can_rank else None
            for value in self.series.values
        ]
        return TimeSeries.of_raw(self.series.dates, ranks, U01)

    def percentile(self, rank: U01) -> float:
        """
        The value at `rank`, the inverse of `quantile_rank`: `0` gives the lowest real
        value and `1` the highest, interpolating linearly between neighbouring values.
        """
        self._require_values()
        position = rank * (len(self._ordered) - 1)
        lower, upper = math.floor(position), math.ceil(position)
        fraction = position - lower
        return self._ordered[lower] * (1 - fraction) + self._ordered[upper] * fraction

    def quantile_rank(self, value: float) -> U01:
        """
        The rank at which `value` falls, averaging tied ranks. It is the inverse of
        `percentile`: `percentile(quantile_rank(v)) == v` for any `v` within
        `[min, max]`. A `value` outside that range gets `0` or `1`.
        """
        self._require_values()
        return U01(_rank(self._ordered, value))

    def _require_values(self) -> None:
        if not self._ordered:
            raise ValueError("a distribution without any real value has no ranks")

    @cached_property
    def _ordered(self) -> ZVec[float]:
        return ZVec(sorted(value for value in self.series.values if value is not None))


def _rank(ordered: Sequence[float], value: float) -> float:
    if value < ordered[0]:
        return 0.0
    if value > ordered[-1]:
        return 1.0
    return _position(ordered, value) / max(len(ordered) - 1, 1)


def _position(ordered: Sequence[float], value: float) -> float:
    "Index of `value` in `ordered`: the middle of its ties, or interpolated."
    left, right = bisect.bisect_left(ordered, value), bisect.bisect_right(ordered, value)
    if left < right:
        return (left + right - 1) / 2
    else:
        below, above = ordered[left - 1], ordered[left]
        return left - 1 + (value - below) / (above - below)
