import datetime as dt

import pytest

from javhar_util.timeseries.analysis.local_extrema import LocalExtrema
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_a_missing_value_is_never_an_extremum() -> None:
    series = TimeSeries.of(_dates(5), [1.0, None, 3.0, None, 1.0])

    result = LocalExtrema(series, SlidingWindow.of_width(3))

    for extrema in (result.minima, result.maxima):
        assert extrema.values[1] is None
        assert extrema.values[3] is None


def test_minima_and_maxima_hold_the_series_value_at_each_extremum() -> None:
    series = TimeSeries.of(_dates(7), [5.0, 4.0, 3.0, 4.0, 6.0, 4.0, 2.0])
    result = LocalExtrema(series, SlidingWindow.of_width(3))

    assert list(result.maxima.values) == [5.0, None, None, None, 6.0, None, None]
    assert list(result.minima.values) == [None, None, 3.0, None, None, None, 2.0]
    assert list(result.maxima.dates) == list(series.dates)


def test_distance_from_extremum_measures_change_since_the_last_turning_point() -> None:
    series = TimeSeries.of(_dates(7), [5.0, 4.0, 3.0, 4.0, 6.0, 4.0, 2.0])
    result = LocalExtrema(series, SlidingWindow.of_width(3))

    assert list(result.distance_from_extremum.values) == [
        pytest.approx(v) for v in [0.0, -1.0, 0.0, 1.0, 0.0, -2.0, 0.0]
    ]


def test_distance_from_extremum_is_none_before_the_first_extremum() -> None:
    series = TimeSeries.of(_dates(5), [1.0, 2.0, 3.0, 4.0, 2.0])
    # Requiring 3 observations rules out the first and last date, whose windows have 2.
    extrema = LocalExtrema(series, SlidingWindow(radius=1, min_num_obs=3))

    assert list(extrema.distance_from_extremum.values) == [None, None, None, 0.0, -2.0]


def test_distance_from_extremum_is_none_where_the_value_is_missing() -> None:
    series = TimeSeries.of(_dates(4), [3.0, None, 1.0, 2.0])
    extrema = LocalExtrema(series, SlidingWindow(radius=1, min_num_obs=1))

    assert extrema.distance_from_extremum.values[1] is None


def test_an_empty_series_has_no_extrema() -> None:
    empty: TimeSeries[float] = TimeSeries.of([], [])
    extrema = LocalExtrema(empty, SlidingWindow.of_width(3))

    assert extrema.minima == empty
    assert extrema.distance_from_extremum == empty
