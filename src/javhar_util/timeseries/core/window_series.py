from __future__ import annotations

import dataclasses as dc
import datetime as dt
from functools import cached_property

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.rolling import MAX, MEAN, MIN, RollingReducer, rolling
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.timeseries_value import TimeSeriesValue


@dc.dataclass(frozen=True)
class WindowSeries[TSV: TimeSeriesValue]:
    """
    A centered rolling reduction (mean, max, or min) over a `SlidingWindow`, one row per
    date in the source series. Like a `groupby` result, this isn't itself the answer —
    read `values`, `established` or `provisional` to get a plain `TimeSeries` back, or
    hand it to `ProvisionalSeries` for a better estimate of the still-provisional tail.

    A date is provisional iff its window contains future dates, so that its value might
    still change when new observations arrive.
    """

    series: TimeSeries[TSV]
    window: SlidingWindow
    reducer: RollingReducer

    @classmethod
    def of_mean(
        cls, series: TimeSeries[TSV], window: SlidingWindow
    ) -> WindowSeries[TSV]:
        "Centered moving average."
        return cls(series, window, MEAN)

    @classmethod
    def of_max(cls, series: TimeSeries[TSV], window: SlidingWindow) -> WindowSeries[TSV]:
        "Highest real value within `window`, centered on each date."
        return cls(series, window, MAX)

    @classmethod
    def of_min(cls, series: TimeSeries[TSV], window: SlidingWindow) -> WindowSeries[TSV]:
        "Lowest real value within `window`, centered on each date."
        return cls(series, window, MIN)

    @cached_property
    def values(self) -> TimeSeries[TSV]:
        "The reduction centered on each of `series`' dates; see `rolling`."
        return rolling(self.series, self.window, self.reducer)

    @property
    def last_established_date(self) -> dt.date:
        """
        The latest date whose window doesn't reach past the series' end; later dates are
        provisional.
        """
        return self.series.last_date - dt.timedelta(days=self.window.radius)

    @property
    def is_provisional(self) -> ZVec[bool]:
        """
        Whether each row's date is within this window's radius of the series' last date.
        """
        return ZVec(date > self.last_established_date for date in self.series.dates)

    @property
    def established(self) -> TimeSeries[TSV]:
        "The sub-series up to and including the last non-provisional date."
        if not self.series.dates:
            return self.values
        return self.values.slice(self.series.first_date, self.last_established_date)

    @property
    def provisional(self) -> TimeSeries[TSV]:
        """
        The sub-series after the last non-provisional date, exactly as rolled: each
        window truncated at the series' end, as if every future value were `None`.
        """
        if not self.series.dates:
            return self.values
        first_provisional = self.last_established_date + dt.timedelta(days=1)
        return self.values.slice(first_provisional, self.series.last_date)
