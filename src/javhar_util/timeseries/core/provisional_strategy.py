from __future__ import annotations

import dataclasses as dc
import datetime as dt
from typing import Protocol

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.level_invariant_ar import LevelInvariantAR
from javhar_util.timeseries.core.rolling import rolling
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.timeseries_value import TimeSeriesValue
from javhar_util.timeseries.core.window_series import WindowSeries


class ProvisionalStrategy[TSV: TimeSeriesValue](Protocol):
    """
    How a `ProvisionalSeries` estimates `column`'s still-provisional tail: one value for
    each of `column.provisional`'s dates.
    """

    def __call__(self, column: WindowSeries[TSV]) -> TimeSeries[TSV]: ...


def _regular[TSV: TimeSeriesValue](column: WindowSeries[TSV]) -> TimeSeries[TSV]:
    "Provisional values equivalent to treating future values as Nones."
    return column.provisional


def _shrinking[TSV: TimeSeriesValue](column: WindowSeries[TSV]) -> TimeSeries[TSV]:
    "Provisional values use largest possible centered window without future dates."
    series = column.series

    def shrunk(date: dt.date) -> float | None:
        window = SlidingWindow.of_radius((series.last_date - date).days)
        reach = series.slice(date - dt.timedelta(days=window.radius), series.last_date)
        rolled = rolling(reach, window, column.reducer)
        return rolled.as_float.slice(date, date).values[0]

    dates = column.provisional.dates
    return TimeSeries.of_raw(
        dates=dates,
        raw_values=[shrunk(date) for date in dates],
        value_type=series.value_type,
    )


@dc.dataclass(frozen=True)
class Autoregressive:
    """
    Provisional values from forecasting the missing future: a `LevelInvariantAR` of the
    column's series reaches a window's radius past its last date, and then the ordinary
    full, non-shrinking window is applied at every provisional date over the
    real-plus-forecast series. Unlike `REGULAR`, the value from `window.width` days ago
    still rolls out of the window exactly when it should.

    `history` is how many of the most recent days (including "today") a forecast looks
    back over. All `None`s where `LevelInvariantAR.forecast` gives `None`.
    """

    history: int

    def __post_init__(self) -> None:
        if self.history < 2:
            raise ValueError(f"history must be >= 2, got {self.history}")

    def __call__[TSV: TimeSeriesValue](
        self, column: WindowSeries[TSV]
    ) -> TimeSeries[TSV]:
        dates = column.provisional.dates
        if not dates:
            return column.provisional
        series, window = column.series, column.window
        forecasts = LevelInvariantAR(series.as_float, self.history).forecast(
            days=window.radius
        )
        if forecasts is None:
            return TimeSeries.of_raw(dates, [None] * len(dates), series.value_type)
        reach = series.slice(
            dates[0] - dt.timedelta(days=window.radius), series.last_date
        )
        extended = self._with_forecasts(reach, forecasts)
        rolled = rolling(extended, window, column.reducer)
        return rolled.slice(dates[0], series.last_date)

    def _with_forecasts[TSV: TimeSeriesValue](
        self, series: TimeSeries[TSV], forecasts: ZVec[float]
    ) -> TimeSeries[TSV]:
        "`series`, then `forecasts`, one per day following its last date."
        last = series.last_date
        return TimeSeries.of_raw(
            dates=[
                *series.dates,
                *(last + dt.timedelta(days=k) for k in range(1, len(forecasts) + 1)),
            ],
            raw_values=[*series.as_float.values, *forecasts],
            value_type=series.value_type,
        )


REGULAR = _regular
SHRINKING = _shrinking
