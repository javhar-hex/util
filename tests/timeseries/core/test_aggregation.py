import datetime as dt

import pytest

from javhar_util.timeseries.core.aggregation import mean_of, sum_of
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_mean_averages_available_values_and_ignores_none() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[3.0, 5.0, None])

    assert list(mean_of([a, b], require_all=False).values) == [2.0, 5.0, 3.0]


def test_mean_is_none_only_when_every_series_is_none() -> None:
    a: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, 1.0])
    b: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, None])

    assert list(mean_of([a, b], require_all=False).values) == [None, 1.0]


def test_mean_of_a_single_series_is_that_series() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    assert list(mean_of([a], require_all=False).values) == [1.0, 2.0, 3.0]


def test_mean_rejects_an_empty_sequence() -> None:
    with pytest.raises(ValueError):
        mean_of([], require_all=False)


def test_mean_rejects_mismatched_dates() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        mean_of([a, b], require_all=False)


def test_mean_weights_by_the_given_weights() -> None:
    a = TimeSeries.of(dates=_dates(1), values=[30.0])
    b = TimeSeries.of(dates=_dates(1), values=[25.0])

    result = mean_of([a, b], weights=[2.0, 5.0], require_all=False)

    assert result.values[0] == pytest.approx((30.0 * 2.0 + 25.0 * 5.0) / 7.0)


def test_mean_with_weights_renormalizes_among_the_series_available_that_date() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[10.0, None])
    b = TimeSeries.of(dates=_dates(2), values=[None, 20.0])

    result = mean_of([a, b], weights=[2.0, 5.0], require_all=False)

    assert list(result.values) == [10.0, 20.0]


def test_mean_with_equal_weights_matches_unweighted_mean() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[3.0, 5.0, None])

    weighted = mean_of([a, b], weights=[4.0, 4.0], require_all=False)
    unweighted = mean_of([a, b], require_all=False)
    assert list(weighted.values) == list(unweighted.values)


def test_mean_with_weights_is_none_only_when_every_series_is_none() -> None:
    a: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, 1.0])
    b: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, None])

    result = mean_of([a, b], weights=[1.0, 3.0], require_all=False)
    assert list(result.values) == [None, 1.0]


def test_mean_rejects_a_non_positive_weight() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(2), values=[3.0, 4.0])

    with pytest.raises(ValueError):
        mean_of([a, b], weights=[1.0, 0.0], require_all=False)


def test_mean_rejects_a_weight_count_that_does_not_match_the_series_count() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(2), values=[3.0, 4.0])

    with pytest.raises(ValueError):
        mean_of([a, b], weights=[1.0], require_all=False)


def test_mean_require_all_propagates_none_when_any_series_is_missing() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[3.0, 5.0, None])

    assert list(mean_of([a, b], require_all=True).values) == [2.0, None, None]


def test_mean_require_all_with_weights_propagates_none_when_any_series_is_missing() -> (
    None
):
    a = TimeSeries.of(dates=_dates(2), values=[10.0, None])
    b = TimeSeries.of(dates=_dates(2), values=[2.0, 20.0])

    result = mean_of([a, b], weights=[3.0, 1.0], require_all=True)

    assert result.values[0] == pytest.approx((10.0 * 3.0 + 2.0 * 1.0) / 4.0)
    assert result.values[1] is None


def test_mean_require_all_matches_ignoring_none_when_nothing_is_missing() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[4.0, 5.0, 6.0])

    require_all = mean_of([a, b], require_all=True)
    ignore_none = mean_of([a, b], require_all=False)
    assert list(require_all.values) == list(ignore_none.values)


def test_sum_adds_matching_series_elementwise() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])

    assert list(sum_of([a, b]).values) == [11.0, 22.0, 33.0]


def test_sum_adds_more_than_two_series() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(2), values=[10.0, 20.0])
    c = TimeSeries.of(dates=_dates(2), values=[100.0, 200.0])

    assert list(sum_of([a, b, c]).values) == [111.0, 222.0]


def test_sum_propagates_none() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, None])
    b = TimeSeries.of(dates=_dates(2), values=[10.0, 20.0])

    assert list(sum_of([a, b]).values) == [11.0, None]


def test_sum_of_a_single_series_is_that_series() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    assert list(sum_of([a]).values) == [1.0, 2.0, 3.0]


def test_sum_rejects_an_empty_sequence() -> None:
    with pytest.raises(ValueError):
        sum_of([])


def test_sum_rejects_mismatched_dates() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        sum_of([a, b])
