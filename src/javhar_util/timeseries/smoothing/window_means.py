from __future__ import annotations

import dataclasses as dc
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from javhar_util.timeseries.core.timeseries import TimeSeries


# Not simply `rolling` followed by `TimeSeries.diff`, which gives the same `changes`: that
# rebuilds a data frame for every width, making a sweep over many widths some 300 times
# slower, and it is limited to the odd widths of a `SlidingWindow`.
@dc.dataclass(frozen=True)
class WindowMeans:
    """
    The mean of `series` over windows of any number of calendar days, starting on each
    day from its first real value to its last. Days without a value, or absent from
    `series` altogether, don't count towards a window's mean.
    """

    series: TimeSeries[float]

    def changes(self, width_days: int) -> NDArray[np.float64]:
        """
        How much the mean changes from each window of `width_days` to the one right after
        it, leaving out the pairs where either window has no values at all.
        """
        if width_days < 1:
            raise ValueError(f"width_days must be >= 1, got {width_days}")
        means = self._means(width_days)
        changes = means[width_days:] - means[:-width_days]
        return changes[~np.isnan(changes)]

    def _means(self, width_days: int) -> NDArray[np.float64]:
        "One for each window that fits; `nan` for those without any value."
        totals = self._running_total[width_days:] - self._running_total[:-width_days]
        counts = self._running_count[width_days:] - self._running_count[:-width_days]
        no_value = np.full_like(totals, np.nan)
        return np.divide(totals, counts, out=no_value, where=counts > 0)

    # A window's sum is the difference between two running totals, so that every width
    # takes the same time. Adding up each window separately made a sweep over a year of
    # widths about a thousand times slower.
    @cached_property
    def _running_total(self) -> NDArray[np.float64]:
        return _running_sum(np.nan_to_num(self._daily))

    @cached_property
    def _running_count(self) -> NDArray[np.float64]:
        return _running_sum((~np.isnan(self._daily)).astype(np.float64))

    @cached_property
    def _daily(self) -> NDArray[np.float64]:
        """
        One value per calendar day, `nan` where there is none, relative to the first:
        smaller totals lose less precision, and a shift doesn't affect any `changes`.
        """
        observed = [
            (date, value)
            for date, value in zip(self.series.dates, self.series.values)
            if value is not None
        ]
        if not observed:
            return np.empty(0)
        first_date, first_value = observed[0]
        last_date, _ = observed[-1]
        daily = np.full((last_date - first_date).days + 1, np.nan)
        for date, value in observed:
            daily[(date - first_date).days] = value - first_value
        return daily


def _running_sum(values: NDArray[np.float64]) -> NDArray[np.float64]:
    "`[i]` is the sum of the first `i` of `values`."
    return np.concatenate(([0.0], np.cumsum(values)))
