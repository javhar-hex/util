from __future__ import annotations

import dataclasses as dc
from functools import cached_property

from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.window_series import WindowSeries


@dc.dataclass(frozen=True)
class LocalExtrema:
    """
    The local minima and maxima of `series`: a date is a local maximum/minimum if its
    value is the highest/lowest within `window`, centered on that date.
    """

    series: TimeSeries[float]
    window: SlidingWindow

    @cached_property
    def minima(self) -> TimeSeries[float]:
        "`series`' own value at each local minimum, `None` everywhere else."
        return self._where_equal(WindowSeries.of_min(self.series, self.window))

    @cached_property
    def maxima(self) -> TimeSeries[float]:
        "`series`' own value at each local maximum, `None` everywhere else."
        return self._where_equal(WindowSeries.of_max(self.series, self.window))

    @cached_property
    def distance_from_extremum(self) -> TimeSeries[float]:
        """
        `series`' own value minus its value at the most recent local extremum (either
        kind) at or before that date. `None` before the first extremum.
        """
        distances: list[float | None] = []
        extremum: float | None = None
        for value, minimum, maximum in zip(
            self.series.values, self.minima.values, self.maxima.values
        ):
            if minimum is not None or maximum is not None:
                extremum = value
            if value is None or extremum is None:
                distances.append(None)
            else:
                distances.append(value - extremum)
        return TimeSeries.of(self.series.dates, distances)

    def _where_equal(self, extreme: WindowSeries[float]) -> TimeSeries[float]:
        is_extremum = self.series.equals(extreme.values)
        return TimeSeries.of(
            self.series.dates,
            [
                value if flag else None
                for value, flag in zip(self.series.values, is_extremum.values)
            ],
        )
