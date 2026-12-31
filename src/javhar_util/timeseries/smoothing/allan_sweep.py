from __future__ import annotations

import dataclasses as dc
from collections.abc import Iterator
from functools import cached_property

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.smoothing.allan_minima import allan_minima
from javhar_util.timeseries.smoothing.allan_variance import AllanVariance
from javhar_util.timeseries.smoothing.window_means import WindowMeans


@dc.dataclass(frozen=True)
class AllanSweep:
    """
    The Allan variance of `series` across a range of averaging periods, to find how much
    smoothing suits it. Over a short period the variance is mostly measurement noise, and
    over a long one mostly genuine drift. In between lies a minimum, where the noise has
    been averaged out but real change hasn't been smeared away yet.

    Borrowed from clock and frequency metrology, where this is the "overlapping" Allan
    variance: it compares adjacent windows starting on every day, not just on multiples
    of the period. Unlike the usual implementations it copes with gaps: a window's mean
    is that of whichever days have a value.

    `taus_days` are the periods to try. To compare only the widths that a `SlidingWindow`
    can have, make them odd: `range(1, 366, 2)`. Periods with fewer than `min_pairs`
    pairs of windows to compare are skipped, as too uncertain to trust.
    """

    series: TimeSeries[float]
    taus_days: range
    min_pairs: int

    def __post_init__(self) -> None:
        if self.taus_days.start < 1 or self.taus_days.step < 1:
            raise ValueError(
                f"taus_days must be positive and ascending, got {self.taus_days}"
            )
        if self.min_pairs < 1:
            raise ValueError(f"min_pairs must be >= 1, got {self.min_pairs}")

    @cached_property
    def results(self) -> ZVec[AllanVariance]:
        "One for each of `taus_days` that has enough pairs, in the same order."
        return ZVec(self._results())

    @property
    def global_minimum(self) -> AllanVariance | None:
        "The lowest of `results`, or `None` if there are none."
        return min(self.results, key=lambda result: result.variance, default=None)

    def local_minima(self, radius_days: int) -> ZVec[AllanVariance]:
        "Those of `results` that are the lowest within `radius_days`; see `allan_minima`."
        return allan_minima(self.results, radius_days)

    def _results(self) -> Iterator[AllanVariance]:
        means = WindowMeans(self.series)
        for tau_days in self.taus_days:
            changes = means.changes(tau_days)
            if len(changes) >= self.min_pairs:
                yield AllanVariance(
                    tau_days=tau_days,
                    variance=float((changes**2).mean()) / 2,
                    num_pairs=len(changes),
                )
