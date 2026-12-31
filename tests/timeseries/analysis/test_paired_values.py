import datetime as dt

from javhar_util.timeseries.analysis.paired_values import PairedValues
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_pairs_values_on_shared_dates() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    y = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])

    pairs = PairedValues(x, y)
    assert list(pairs.xs) == [1.0, 2.0, 3.0]
    assert list(pairs.ys) == [10.0, 20.0, 30.0]


def test_ignores_dates_where_either_side_is_none() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    y = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, None])

    pairs = PairedValues(x, y)
    assert list(pairs.xs) == [1.0]
    assert list(pairs.ys) == [10.0]


def test_treats_a_date_missing_from_one_series_as_none_there() -> None:
    # x covers days 0-4; y only starts at day 2, so only days 2-4 overlap.
    x = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, 3.0, 4.0, 5.0])
    y = TimeSeries.of(dates=_dates(5)[2:], values=[30.0, 40.0, 50.0])

    pairs = PairedValues(x, y)
    assert list(pairs.xs) == [3.0, 4.0, 5.0]
    assert list(pairs.ys) == [30.0, 40.0, 50.0]


def test_returns_empty_for_entirely_disjoint_date_ranges() -> None:
    x = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    y = TimeSeries.of(dates=_dates(4)[2:], values=[3.0, 4.0])

    pairs = PairedValues(x, y)
    assert list(pairs.xs) == []
    assert list(pairs.ys) == []
