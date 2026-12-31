import datetime as dt

import pytest

from javhar_util.timeseries.analysis.correlation import correlation
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_perfect_increasing_relationship_is_plus_one() -> None:
    x = TimeSeries.of(dates=_dates(4), values=[1.0, 2.0, 3.0, 4.0])
    y = TimeSeries.of(dates=_dates(4), values=[10.0, 20.0, 30.0, 40.0])

    assert correlation(x, y) == pytest.approx(1.0)


def test_perfect_decreasing_relationship_is_minus_one() -> None:
    x = TimeSeries.of(dates=_dates(4), values=[1.0, 2.0, 3.0, 4.0])
    y = TimeSeries.of(dates=_dates(4), values=[40.0, 30.0, 20.0, 10.0])

    assert correlation(x, y) == pytest.approx(-1.0)


def test_is_symmetric() -> None:
    x = TimeSeries.of(dates=_dates(5), values=[1.0, 3.0, 2.0, 5.0, 4.0])
    y = TimeSeries.of(dates=_dates(5), values=[2.0, 1.0, 4.0, 3.0, 5.0])

    assert correlation(x, y) == pytest.approx(correlation(y, x))


def test_no_linear_relationship_is_near_zero() -> None:
    x = TimeSeries.of(dates=_dates(4), values=[1.0, 2.0, 3.0, 4.0])
    y = TimeSeries.of(dates=_dates(4), values=[5.0, 3.0, 3.0, 5.0])

    assert correlation(x, y) == pytest.approx(0.0)


def test_ignores_dates_where_either_side_is_none() -> None:
    x = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, 3.0, 4.0, None])
    y = TimeSeries.of(dates=_dates(5), values=[10.0, 20.0, 30.0, 40.0, 999.0])

    assert correlation(x, y) == pytest.approx(1.0)


def test_rejects_fewer_than_two_overlapping_observations() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[1.0, None, None])
    y = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    with pytest.raises(ValueError):
        correlation(x, y)


def test_rejects_a_constant_x() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[5.0, 5.0, 5.0])
    y = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        correlation(x, y)


def test_rejects_a_constant_y() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    y = TimeSeries.of(dates=_dates(3), values=[5.0, 5.0, 5.0])

    with pytest.raises(ValueError):
        correlation(x, y)
