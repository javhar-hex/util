"Centered rolling reductions of a `TimeSeries`."

from __future__ import annotations

from enum import Enum, auto

import polars as pl

from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.timeseries_value import TimeSeriesValue

_DATE = "date"
_VALUE = "value"


class RollingReducer(Enum):
    "Which reduction `rolling` computes over a window."

    MEAN = auto()
    MAX = auto()
    MIN = auto()


MEAN = RollingReducer.MEAN
MAX = RollingReducer.MAX
MIN = RollingReducer.MIN


def rolling[TSV: TimeSeriesValue](
    series: TimeSeries[TSV], window: SlidingWindow, reducer: RollingReducer
) -> TimeSeries[TSV]:
    """
    `reducer` over the `window` centered on each of `series`' dates; `None` where the
    window holds fewer than `window.min_num_obs` real values. Near either edge, where
    the window reaches past `series`' own dates, this uses whatever real values fall
    inside it. Use `WindowSeries` to know which dates that affects.
    """
    if not series.dates:
        return series  # polars can't upsample an empty frame
    observed = pl.DataFrame(
        {_DATE: series.dates, _VALUE: series.as_float.values},
        schema={_DATE: pl.Date, _VALUE: pl.Float64},
    )
    # A window counts rows, so every calendar date needs one.
    daily = observed.upsample(time_column=_DATE, every="1d")
    rolled = daily.with_columns(_reduced(window, reducer)).filter(
        pl.col(_DATE).is_in(observed[_DATE].implode())
    )
    return TimeSeries.of_raw(series.dates, rolled[_VALUE].to_list(), series.value_type)


def _reduced(window: SlidingWindow, reducer: RollingReducer) -> pl.Expr:
    value = pl.col(_VALUE)
    width, min_num_obs = window.width, window.min_num_obs
    if reducer is RollingReducer.MEAN:
        return value.rolling_mean(width, center=True, min_samples=min_num_obs)
    elif reducer is RollingReducer.MAX:
        return value.rolling_max(width, center=True, min_samples=min_num_obs)
    else:
        return value.rolling_min(width, center=True, min_samples=min_num_obs)
