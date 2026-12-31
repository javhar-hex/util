from __future__ import annotations

import dataclasses as dc
from functools import cached_property

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class PairedValues:
    """
    The values of `x` and `y` on every date where both have a real one: `xs[i]` and
    `ys[i]` belong to the same date. `x` and `y` need not share the same dates; a date
    missing from one series counts as `None` there.
    """

    x: TimeSeries[float]
    y: TimeSeries[float]

    @property
    def xs(self) -> ZVec[float]:
        return ZVec(x for x, _ in self._pairs)

    @property
    def ys(self) -> ZVec[float]:
        return ZVec(y for _, y in self._pairs)

    @cached_property
    def _pairs(self) -> ZVec[tuple[float, float]]:
        y_by_date = dict(zip(self.y.dates, self.y.values))
        candidates = (
            (x, y_by_date.get(date)) for date, x in zip(self.x.dates, self.x.values)
        )
        return ZVec((x, y) for x, y in candidates if x is not None and y is not None)
