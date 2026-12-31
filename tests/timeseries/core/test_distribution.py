import datetime as dt

import pytest

from javhar_util.dtypes.scalars.u01 import U01
from javhar_util.timeseries.core.aggregation import sum_of
from javhar_util.timeseries.core.distribution import Distribution
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_weighted_average_of_quantiles_round_trips_through_float() -> None:
    # The composite-fitness pattern: quantile-rank several metrics, combine
    # them with weights, then re-rank the combination.
    weight_series = TimeSeries.of(dates=_dates(4), values=[10.0, 20.0, 20.0, 30.0])
    height_series = TimeSeries.of(dates=_dates(4), values=[1.0, 1.0, 2.0, 2.0])

    combined = sum_of(
        [
            Distribution(weight_series).quantiles.as_float.times(0.5),
            Distribution(height_series).quantiles.as_float.times(0.5),
        ]
    )
    ranks = Distribution(combined).quantiles.values

    assert isinstance(ranks[0], U01)
    assert [q.value if q else None for q in ranks] == [
        0.0,
        1 / 3,
        2 / 3,
        1.0,
    ]


def test_quantiles_span_zero_to_one_with_ties_averaged() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[10.0, 20.0, 20.0, 30.0])
    ranks = Distribution(series).quantiles.values

    assert [q.value if q else None for q in ranks] == [0.0, 0.5, 0.5, 1.0]


def test_quantiles_none_where_value_is_none() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[10.0, None, 30.0])
    first, second, third = Distribution(series).quantiles.values

    assert second is None
    assert first is not None and first.value == 0.0
    assert third is not None and third.value == 1.0


def test_quantiles_none_with_fewer_than_two_observations() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[10.0, None])
    ranks = Distribution(series).quantiles.values

    assert list(ranks) == [None, None]


def test_quantiles_dates_match_the_source_series() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])
    assert list(Distribution(series).quantiles.dates) == list(series.dates)


def test_percentile_at_the_endpoints_is_the_min_and_max() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[10.0, 40.0, 20.0, 30.0])

    assert Distribution(series).percentile(U01(0.0)) == pytest.approx(10.0)
    assert Distribution(series).percentile(U01(1.0)) == pytest.approx(40.0)


def test_percentile_interpolates_between_order_statistics() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])

    assert Distribution(series).percentile(U01(0.5)) == pytest.approx(20.0)
    assert Distribution(series).percentile(U01(0.25)) == pytest.approx(15.0)


def test_percentile_ignores_none() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[10.0, None, 20.0, 30.0])

    assert Distribution(series).percentile(U01(0.5)) == pytest.approx(20.0)


def test_percentile_is_the_inverse_of_quantiles() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[10.0, 40.0, 20.0, 50.0, 30.0])

    for value, rank in zip(series.values, Distribution(series).quantiles.values):
        assert value is not None and rank is not None
        assert Distribution(series).percentile(rank) == pytest.approx(value)


def test_percentile_rejects_an_all_none_series() -> None:
    series: TimeSeries[float] = TimeSeries.of(dates=_dates(3), values=[None, None, None])
    with pytest.raises(ValueError):
        Distribution(series).percentile(U01(0.5))


def test_quantile_rank_at_the_endpoints_is_zero_and_one() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[10.0, 40.0, 20.0, 30.0])

    assert float(Distribution(series).quantile_rank(10.0)) == pytest.approx(0.0)
    assert float(Distribution(series).quantile_rank(40.0)) == pytest.approx(1.0)


def test_quantile_rank_interpolates_between_order_statistics() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])

    assert float(Distribution(series).quantile_rank(20.0)) == pytest.approx(0.5)
    assert float(Distribution(series).quantile_rank(15.0)) == pytest.approx(0.25)


def test_quantile_rank_clamps_values_outside_the_observed_range() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])

    assert float(Distribution(series).quantile_rank(-100.0)) == pytest.approx(0.0)
    assert float(Distribution(series).quantile_rank(1000.0)) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "values",
    [
        [10.0, 20.0, 20.0, 30.0],
        [10.0, 10.0, 20.0],
        [10.0, 20.0, 20.0],
        [10.0, 10.0, 10.0],
    ],
)
def test_quantile_rank_agrees_with_quantiles_on_ties(values: list[float]) -> None:
    series = TimeSeries.of(dates=_dates(len(values)), values=values)

    for value, quantile in zip(values, Distribution(series).quantiles.values):
        assert quantile is not None
        assert float(Distribution(series).quantile_rank(value)) == pytest.approx(
            float(quantile)
        )
        assert Distribution(series).percentile(quantile) == pytest.approx(value)


def test_quantile_rank_of_a_single_observation_is_zero() -> None:
    series = TimeSeries.of(dates=_dates(1), values=[5.0])

    assert float(Distribution(series).quantile_rank(5.0)) == 0.0


def test_quantile_rank_is_the_inverse_of_percentile() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[10.0, 40.0, 20.0, 50.0, 30.0])

    for rank in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
        value = Distribution(series).percentile(U01(rank))
        assert float(Distribution(series).quantile_rank(value)) == pytest.approx(rank)


def test_quantile_rank_ignores_none() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[10.0, None, 20.0, 30.0])

    assert float(Distribution(series).quantile_rank(20.0)) == pytest.approx(0.5)


def test_quantile_rank_rejects_an_all_none_series() -> None:
    series: TimeSeries[float] = TimeSeries.of(dates=_dates(3), values=[None, None, None])
    with pytest.raises(ValueError):
        Distribution(series).quantile_rank(1.0)
