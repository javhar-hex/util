import datetime as dt
import math
from typing import Any

import pytest

from javhar_util.dtypes.scalars.duration import HOURS, Duration
from javhar_util.dtypes.scalars.u01 import U01
from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_of_sorts_by_date() -> None:
    dates = [_D0 + dt.timedelta(days=1), _D0]
    series = TimeSeries.of(dates=dates, values=[1.0, 0.0])
    assert list(series.dates) == [_D0, _D0 + dt.timedelta(days=1)]
    assert list(series.values) == [0.0, 1.0]


def test_first_date_and_last_date_are_the_series_own_endpoints() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, 3.0, 4.0, 5.0])

    assert series.first_date == _D0
    assert series.last_date == _D0 + dt.timedelta(days=4)


def test_first_observed_date_skips_leading_nones() -> None:
    values: list[float | None] = [None, None, 1.0, 2.0]
    series = TimeSeries.of(dates=_dates(4), values=values)

    assert series.first_observed_date == _D0 + dt.timedelta(days=2)


def test_first_observed_date_is_none_with_no_real_observations() -> None:
    values: list[float | None] = [None, None]
    series = TimeSeries.of(dates=_dates(2), values=values)

    assert series.first_observed_date is None


def test_of_rejects_duplicate_dates() -> None:
    with pytest.raises(ValueError):
        TimeSeries.of(dates=[_D0, _D0], values=[1.0, 2.0])


def test_eq_holds_for_separately_built_series_with_the_same_content() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    assert a == b


def test_eq_fails_for_different_values() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(2), values=[1.0, 3.0])

    assert a != b


def test_eq_fails_for_different_value_types_even_with_the_same_raw_floats() -> None:
    quantiles = TimeSeries.of(dates=_dates(2), values=[U01(0.1), U01(0.2)])
    floats = TimeSeries.of(dates=_dates(2), values=[0.1, 0.2])

    assert quantiles != floats


def test_eq_against_a_non_timeseries_is_false_not_an_error() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])

    assert a != "not a TimeSeries"


def test_hash_matches_for_separately_built_series_with_the_same_content() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    assert hash(a) == hash(b)


def test_hash_lets_equal_series_deduplicate_in_a_set() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    c = TimeSeries.of(dates=_dates(2), values=[9.0, 9.0])

    assert {a, b, c} == {a, c}


def test_of_rejects_mixed_value_types() -> None:
    # Typed as `Any` to model data whose homogeneity wasn't known statically
    # (e.g. read from an external source) — the scenario this check guards.
    mixed: list[Any] = [1.0, U01(0.5)]
    with pytest.raises(ValueError):
        TimeSeries.of(dates=_dates(2), values=mixed)


def test_of_reads_ints_as_floats() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1, 2.5, None])

    assert series.value_type is float
    assert series == TimeSeries.of(dates=_dates(3), values=[1.0, 2.5, None])


def test_of_rejects_nan() -> None:
    with pytest.raises(ValueError, match="NaN"):
        TimeSeries.of(dates=_dates(2), values=[1.0, math.nan])


def test_of_raw_matches_of_for_floats() -> None:
    raw: list[float | None] = [1.0, None, 3.0]

    assert TimeSeries.of_raw(_dates(3), raw, float) == TimeSeries.of(_dates(3), raw)


def test_of_raw_reads_values_back_as_the_given_value_type() -> None:
    series = TimeSeries.of_raw(_dates(2), [3600.0, None], Duration)

    assert series.value_type is Duration
    assert series.values == ZVec([Duration.of(1, HOURS), None])


def test_of_raw_sorts_by_date() -> None:
    series = TimeSeries.of_raw([_dates(2)[1], _dates(2)[0]], [2.0, 1.0], float)

    assert list(series.values) == [1.0, 2.0]


def test_of_supports_duration_values() -> None:
    values = [Duration.of(7, HOURS), Duration.of(8, HOURS)]
    series = TimeSeries.of(dates=_dates(2), values=values)
    assert list(series.values) == values


def test_of_supports_bool_values() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[True, False])
    assert list(series.values) == [True, False]


def test_of_defaults_to_float_when_every_value_is_none() -> None:
    series: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, None])
    assert series.value_type is float


def test_value_type_reflects_a_floatable_implementor() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[U01(0.25), U01(0.75)])
    assert series.value_type is U01


def test_as_float_strips_the_semantic_type() -> None:
    quantile_series = TimeSeries.of(dates=_dates(2), values=[U01(0.25), U01(0.75)])
    floats = quantile_series.as_float

    assert list(floats.values) == [0.25, 0.75]
    assert floats.value_type is float


def test_times_scales_values_and_preserves_none() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])
    scaled = series.times(2.0)

    assert list(scaled.values) == [2.0, None, 6.0]


def test_plus_adds_a_scalar_and_preserves_none() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, None, 3.0])

    assert list(series.plus(10.0).values) == [11.0, None, 13.0]


def test_log_takes_the_natural_log_and_preserves_none() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, None, math.e])

    values = list(series.log.values)

    assert values[0] == pytest.approx(0.0)
    assert values[1] is None
    assert values[2] == pytest.approx(1.0)


def test_log_rejects_a_zero_value() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[1.0, 0.0])

    with pytest.raises(ValueError):
        _ = series.log


def test_log_rejects_a_negative_value() -> None:
    series = TimeSeries.of(dates=_dates(2), values=[1.0, -5.0])

    with pytest.raises(ValueError):
        _ = series.log


def test_minus_subtracts_matching_series_elementwise() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    assert list(a.minus(b).values) == [9.0, 18.0, 27.0]


def test_minus_propagates_none() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[10.0, None])
    b = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])

    assert list(a.minus(b).values) == [9.0, None]


def test_divided_by_divides_matching_series_elementwise() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])
    b = TimeSeries.of(dates=_dates(3), values=[2.0, 4.0, 5.0])

    assert list(a.divided_by(b).values) == [5.0, 5.0, 6.0]


def test_divided_by_propagates_none() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[10.0, None])
    b = TimeSeries.of(dates=_dates(2), values=[2.0, 5.0])

    assert list(a.divided_by(b).values) == [5.0, None]


def test_divided_by_rejects_zero_over_zero() -> None:
    zero = TimeSeries.of(dates=_dates(1), values=[0.0])
    with pytest.raises(ValueError, match="NaN"):
        zero.divided_by(zero)


def test_divided_by_rejects_mismatched_dates() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        a.divided_by(b)


def test_diff_subtracts_the_value_from_days_days_earlier() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 3.0, 6.0, 10.0, 15.0])
    diff = series.diff(days=2)

    # index 4 (day 5) minus index 2 (day 3): 15.0 - 6.0.
    assert diff.values[4] == 9.0


def test_diff_is_none_before_days_days_of_history_exist() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    diff = series.diff(days=2)

    assert diff.values[0] is None
    assert diff.values[1] is None
    assert diff.values[2] == 2.0


def test_diff_is_none_if_either_side_is_missing() -> None:
    values: list[float | None] = [None, 2.0, 3.0]
    series = TimeSeries.of(dates=_dates(3), values=values)
    diff = series.diff(days=2)

    assert diff.values[2] is None  # index 2 minus index 0, and index 0 is None


def test_diff_is_none_if_the_earlier_date_has_no_row_at_all() -> None:
    dates = [_D0, _D0 + dt.timedelta(days=5)]  # a 4-day gap in the calendar
    series = TimeSeries.of(dates=dates, values=[1.0, 10.0])
    diff = series.diff(days=1)

    assert diff.values[1] is None  # day 4 (one day before the 2nd row) has no row


def test_diff_rejects_non_positive_days() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        series.diff(days=0)


def test_diff_dates_match_the_source_series() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    assert list(series.diff(days=1).dates) == list(series.dates)


def test_slice_is_inclusive_on_both_ends() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[float(i) for i in range(5)])
    sliced = series.slice(_D0 + dt.timedelta(days=1), _D0 + dt.timedelta(days=3))
    assert list(sliced.dates) == _dates(5)[1:4]
    assert list(sliced.values) == [1.0, 2.0, 3.0]


def test_tail_keeps_only_the_most_recent_n_rows() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[float(i) for i in range(5)])
    tail = series.tail(2)

    assert list(tail.dates) == _dates(5)[-2:]
    assert list(tail.values) == [3.0, 4.0]


def test_tail_with_n_at_least_the_series_length_returns_the_whole_series() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    assert list(series.tail(100).values) == [1.0, 2.0, 3.0]


def test_tail_rejects_a_non_positive_n() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        series.tail(0)


def test_equals_is_true_where_values_match_and_false_where_they_dont() -> None:
    a = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 5.0, 3.0])

    assert list(a.equals(b).values) == [True, False, True]


def test_equals_is_none_if_either_side_is_none() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, None])
    b: TimeSeries[float] = TimeSeries.of(dates=_dates(2), values=[None, 2.0])

    assert list(a.equals(b).values) == [None, None]


def test_equals_rejects_mismatched_dates() -> None:
    a = TimeSeries.of(dates=_dates(2), values=[1.0, 2.0])
    b = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError):
        a.equals(b)


def test_forward_fill_carries_the_last_real_value_forward() -> None:
    values: list[float | None] = [1.0, None, None, 2.0, None]
    series = TimeSeries.of(dates=_dates(5), values=values)

    assert list(series.forward_fill.values) == [1.0, 1.0, 1.0, 2.0, 2.0]


def test_forward_fill_leaves_a_leading_none_run_untouched() -> None:
    values: list[float | None] = [None, None, 1.0]
    series = TimeSeries.of(dates=_dates(3), values=values)

    assert list(series.forward_fill.values) == [None, None, 1.0]


def test_an_empty_series_has_no_first_or_last_date() -> None:
    empty: TimeSeries[float] = TimeSeries.of(dates=[], values=[])

    with pytest.raises(ValueError, match="empty"):
        _ = empty.first_date
    with pytest.raises(ValueError, match="empty"):
        _ = empty.last_date


def test_diff_and_is_in_latest_of_an_empty_series_are_empty() -> None:
    empty: TimeSeries[float] = TimeSeries.of(dates=[], values=[])

    assert list(empty.diff(days=7).values) == []
    assert list(empty.is_in_latest(days=7).values) == []


def test_is_in_latest_flags_only_the_most_recent_days() -> None:
    series = TimeSeries.of(dates=_dates(10), values=[float(i) for i in range(10)])
    flags = series.is_in_latest(days=3)

    assert list(flags.values) == [False] * 7 + [True] * 3


def test_is_in_latest_dates_match_the_source_series() -> None:
    series = TimeSeries.of(dates=_dates(5), values=[float(i) for i in range(5)])
    assert list(series.is_in_latest(days=2).dates) == list(series.dates)


def test_is_in_latest_true_for_every_date_when_days_covers_the_whole_series() -> None:
    series = TimeSeries.of(dates=_dates(4), values=[float(i) for i in range(4)])
    flags = series.is_in_latest(days=100)

    assert list(flags.values) == [True] * 4


def test_is_in_latest_rejects_non_positive_days() -> None:
    series = TimeSeries.of(dates=_dates(3), values=[1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        series.is_in_latest(days=0)
