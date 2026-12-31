import datetime as dt

from javhar_util.dtypes.scalars.duration import HOURS, Duration
from javhar_util.timeseries.core.rolling import MEAN
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.window_series import WindowSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_a_width_one_window_reproduces_the_raw_series_with_nothing_provisional() -> None:
    "A 1-day window needs no future data, so it's never provisional — unlike every wider window."
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, None, 4.0, 5.0])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=1))

    assert list(column.values.values) == [1.0, 2.0, None, 4.0, 5.0]
    assert list(column.is_provisional) == [False] * 5


def test_values_fall_back_to_provisional_at_the_tail() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[5.0] * 11)
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    assert column.values.values[-1] == 5.0
    assert column.is_provisional[-1] is True


def test_established_values_are_not_flagged_provisional() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[5.0] * 11)
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    assert column.values.values[5] == 5.0
    assert column.is_provisional[5] is False


def test_window_is_carried_through() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=3))

    assert column.window == SlidingWindow.of_width(width=3)


def test_series_and_reducer_are_carried_through() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=3))

    assert column.series == series
    assert column.reducer is MEAN


def test_established_is_the_prefix_up_to_the_provisional_cutoff() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[float(i) for i in range(11)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    established = column.established

    assert list(established.dates) == list(series.dates)[:9]
    assert list(established.values) == list(column.values.values)[:9]


def test_provisional_is_the_rolled_suffix_after_the_cutoff() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[float(i) for i in range(11)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    provisional = column.provisional

    assert list(provisional.dates) == list(series.dates)[9:]
    # windows truncated at the series' end: mean(7, 8, 9, 10), then mean(8, 9, 10).
    assert list(provisional.values) == [8.5, 9.0]


def test_provisional_is_empty_for_a_width_one_window() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, None, 4.0, 5.0])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=1))

    assert len(column.provisional.dates) == 0


def test_established_and_provisional_partition_the_values() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[float(i) for i in range(11)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    assert list(column.established.values) + list(column.provisional.values) == list(
        column.values.values
    )


def test_established_is_unaffected_by_the_provisional_algorithm() -> None:
    series = TimeSeries.of(dates=_dates(11), values=[float(10 - i) for i in range(11)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    established = column.established

    # index 2 (day 2): a full, untruncated window over days 0-4 (10, 9, 8, 7, 6).
    assert established.values[2] == 8.0
    # index 8 (day 8, the last established date): a full window over days 6-10.
    assert established.values[8] == 2.0


def test_of_max_takes_the_highest_value_within_each_centered_window() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 5.0, 2.0, 3.0, 4.0])
    column = WindowSeries.of_max(series, SlidingWindow(radius=1, min_num_obs=1))

    # window for index 2 (day 3) covers days 2-4: values 5.0, 2.0, 3.0.
    assert column.values.values[2] == 5.0


def test_of_min_takes_the_lowest_value_within_each_centered_window() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[5.0, 1.0, 4.0, 3.0, 2.0])
    column = WindowSeries.of_min(series, SlidingWindow(radius=1, min_num_obs=1))

    # window for index 2 (day 3) covers days 2-4: values 1.0, 4.0, 3.0.
    assert column.values.values[2] == 1.0


def test_of_max_preserves_a_non_float_value_type() -> None:
    "max/min need only an ordering, not arithmetic, so they apply as widely as of_mean does."
    durations = [Duration.of(h, HOURS) for h in [5.0, 9.0, 6.0]]
    series = TimeSeries.of(dates=_dates(3), values=durations)
    column = WindowSeries.of_max(series, SlidingWindow(radius=1, min_num_obs=1))

    assert column.values.values[0] == Duration.of(9, HOURS)


def test_an_empty_series_has_nothing_established_or_provisional() -> None:
    empty: TimeSeries[float] = TimeSeries.of(dates=[], values=[])
    column = WindowSeries.of_mean(empty, SlidingWindow.of_width(width=3))

    assert column.established == empty
    assert column.provisional == empty
    assert list(column.is_provisional) == []
