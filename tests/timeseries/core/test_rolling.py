import datetime as dt

from javhar_util.dtypes.scalars.u01 import U01
from javhar_util.timeseries.core.rolling import MAX, MEAN, MIN, rolling
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_rolling_mean_established_in_the_interior() -> None:
    # Constant series: every centered average should equal the constant.
    series = TimeSeries.of(dates=_dates(11), values=[5.0] * 11)
    rolled = rolling(series, SlidingWindow.of_width(5, 1), MEAN)

    assert rolled.values[5] == 5.0


def test_rolling_mean_uses_a_partial_window_at_either_edge_rather_than_none() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[5.0] * 11)
    rolled = rolling(series, SlidingWindow.of_width(5, 1), MEAN)

    assert rolled.values[-1] == 5.0  # window runs past the last observed date
    assert rolled.values[0] == 5.0  # window runs before the first observed date


def test_rolling_mean_none_below_min_obs() -> None:
    # A single observation surrounded by gaps: no window has enough real data.
    dates = _dates(11)
    values: list[float | None] = [None] * 11
    values[5] = 5.0
    series = TimeSeries.of(dates=dates, values=values)
    rolled = rolling(series, SlidingWindow.of_width(5, 2), MEAN)

    assert rolled.values[5] is None  # only 1 real obs in its window, need 2


def test_rolling_max_finds_the_highest_value_within_the_centered_window() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 5.0, 2.0, 3.0, 4.0])
    rolled = rolling(series, SlidingWindow.of_width(3, 1), MAX)

    # window for index 2 (day 3) covers days 2-4: values 5.0, 2.0, 3.0.
    assert rolled.values[2] == 5.0


def test_rolling_max_uses_a_partial_window_at_either_edge_rather_than_none() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 5.0, 2.0, 3.0, 4.0])
    rolled = rolling(series, SlidingWindow.of_width(3, 1), MAX)

    assert rolled.values[-1] == 4.0  # window covers days 4-5: values 3.0, 4.0


def test_rolling_max_none_below_min_obs() -> None:
    dates = _dates(5)
    values: list[float | None] = [None, None, 5.0, None, None]
    series = TimeSeries.of(dates=dates, values=values)
    rolled = rolling(series, SlidingWindow.of_width(3, 2), MAX)

    assert rolled.values[2] is None  # only 1 real obs in its window, need 2


def test_rolling_min_finds_the_lowest_value_within_the_centered_window() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[5.0, 1.0, 4.0, 3.0, 2.0])
    rolled = rolling(series, SlidingWindow.of_width(3, 1), MIN)

    # window for index 2 (day 3) covers days 2-4: values 1.0, 4.0, 3.0.
    assert rolled.values[2] == 1.0


def test_rolling_dates_match_the_source_series() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, 3.0, 4.0, 5.0])
    rolled = rolling(series, SlidingWindow.of_width(3, 2), MEAN)

    assert list(rolled.dates) == list(series.dates)


def test_rolling_counts_calendar_days_rather_than_rows() -> None:
    dates = [_D0, _D0 + dt.timedelta(days=1), _D0 + dt.timedelta(days=5)]
    series = TimeSeries.of(dates=dates, values=[1.0, 3.0, 8.0])

    rolled = rolling(series, SlidingWindow.of_width(3, 1), MEAN)

    assert list(rolled.values) == [2.0, 2.0, 8.0]


def test_rolling_keeps_the_value_type() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[U01(0.2), U01(0.4)])

    rolled = rolling(series, SlidingWindow.of_width(3, 1), MAX)

    assert list(rolled.values) == [U01(0.4), U01(0.4)]


def test_rolling_over_an_empty_series_is_empty() -> None:
    empty: TimeSeries[float] = TimeSeries.of(dates=[], values=[])

    assert rolling(empty, SlidingWindow.of_width(3), MEAN) == empty
