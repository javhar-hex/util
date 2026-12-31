import datetime as dt

import pytest

from javhar_util.timeseries.analysis.linear_regression import LinearRegression
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_fit_recovers_an_exact_affine_relationship() -> None:
    x = TimeSeries.of(dates=_dates(4), values=[1.0, 2.0, 3.0, 4.0])
    y = TimeSeries.of(dates=_dates(4), values=[12.0, 14.0, 16.0, 18.0])  # y = 10 + 2x

    regression = LinearRegression.fit(x, y)

    assert regression.bias == pytest.approx(10.0)
    assert regression.slope == pytest.approx(2.0)
    assert regression.residual_variance == pytest.approx(0.0)


def test_residual_variance_equals_var_y_when_x_is_uncorrelated_with_y() -> None:
    # By construction, slope is exactly 0: x carries no information about y,
    # so the best prediction is always y's mean, and the residual variance
    # is exactly y's own variance.
    x = TimeSeries.of(dates=_dates(4), values=[1.0, 2.0, 3.0, 4.0])
    y = TimeSeries.of(dates=_dates(4), values=[5.0, 3.0, 3.0, 5.0])

    regression = LinearRegression.fit(x, y)

    assert regression.slope == pytest.approx(0.0)
    assert regression.residual_variance == pytest.approx(1.0)


def test_weight_is_the_inverse_of_residual_variance() -> None:
    regression = LinearRegression(bias=0.0, slope=1.0, residual_variance=4.0)

    assert regression.weight == pytest.approx(0.25)


def test_a_perfect_fit_has_no_finite_weight() -> None:
    regression = LinearRegression(bias=0.0, slope=1.0, residual_variance=0.0)

    with pytest.raises(ValueError, match="perfect fit"):
        _ = regression.weight


def test_rejects_a_negative_residual_variance() -> None:
    with pytest.raises(ValueError, match="residual_variance"):
        LinearRegression(bias=0.0, slope=1.0, residual_variance=-1.0)


def test_fit_ignores_dates_where_either_side_is_none() -> None:
    x = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, None, 3.0, 4.0])
    y = TimeSeries.of(
        dates=_dates(5), values=[12.0, 14.0, 999.0, None, 18.0]
    )  # y = 10 + 2x

    regression = LinearRegression.fit(x, y)

    assert regression.bias == pytest.approx(10.0)
    assert regression.slope == pytest.approx(2.0)


def test_fit_rejects_fewer_than_two_overlapping_observations() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[1.0, None, None])
    y = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    with pytest.raises(ValueError):
        LinearRegression.fit(x, y)


def test_fit_rejects_a_constant_x() -> None:
    x = TimeSeries.of(dates=_dates(3), values=[5.0, 5.0, 5.0])
    y = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        LinearRegression.fit(x, y)


def test_fit_treats_a_date_missing_from_one_series_as_none_there() -> None:
    # x covers days 0-4; y only starts at day 2, and is itself None there too —
    # so only days 3 and 4 (x=4.0/5.0, y=18.0/20.0) end up usable.
    x = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, 3.0, 4.0, 5.0])
    y = TimeSeries.of(dates=_dates(5)[2:], values=[None, 18.0, 20.0])  # y = 10 + 2x

    regression = LinearRegression.fit(x, y)

    assert regression.bias == pytest.approx(10.0)
    assert regression.slope == pytest.approx(2.0)


def test_apply_maps_values_through_the_affine_map_and_preserves_none() -> None:
    regression = LinearRegression(bias=10.0, slope=2.0, residual_variance=1.0)
    series = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    assert list(regression.apply(series).values) == [12.0, None, 16.0]
