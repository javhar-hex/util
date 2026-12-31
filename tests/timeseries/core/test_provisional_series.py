import datetime as dt

import pytest

from javhar_util.dtypes.scalars.duration import HOURS, Duration
from javhar_util.timeseries.core.provisional_series import ProvisionalSeries
from javhar_util.timeseries.core.provisional_strategy import (
    REGULAR,
    SHRINKING,
    ProvisionalStrategy,
)
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.window_series import WindowSeries

_D0 = dt.date(2024, 1, 1)
# Annotated, not bare: mypy can't infer `TSV` from a generic function passed straight to `ProvisionalStrategy[TSV]`.
_FLOAT_SHRINKING: ProvisionalStrategy[float] = SHRINKING
_FLOAT_REGULAR: ProvisionalStrategy[float] = REGULAR
_DURATION_SHRINKING: ProvisionalStrategy[Duration] = SHRINKING


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def _falling_column() -> WindowSeries[float]:
    "11 days falling 10, 9, ..., 0 under a 5-day mean: 9 established dates, 2 provisional."
    series = TimeSeries.of(dates=_dates(11), values=[float(10 - i) for i in range(11)])
    return WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))


def test_provisional_is_the_algorithms_estimate() -> None:
    column = _falling_column()

    provisional = ProvisionalSeries(column, _FLOAT_SHRINKING).provisional

    assert provisional == _FLOAT_SHRINKING(column)


def test_provisional_is_empty_for_a_width_one_window() -> None:
    "A 1-day window needs no future data, so it's never provisional."
    series = TimeSeries.of(dates=_dates(5), values=[1.0, 2.0, None, 4.0, 5.0])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=1))

    assert len(ProvisionalSeries(column, _FLOAT_SHRINKING).provisional.dates) == 0


def test_a_custom_provisional_strategy_is_accepted() -> None:
    "A ProvisionalStrategy can be any callable of the right shape -- not just REGULAR/SHRINKING."

    def always_zero(column: WindowSeries[float]) -> TimeSeries[float]:
        dates = column.provisional.dates
        return TimeSeries.of(dates=dates, values=[0.0] * len(dates))

    provisional_series = ProvisionalSeries(_falling_column(), always_zero)

    assert list(provisional_series.provisional.values) == [0.0, 0.0]


def test_a_strategy_returning_the_wrong_dates_is_rejected() -> None:
    def whole_series(column: WindowSeries[float]) -> TimeSeries[float]:
        return column.values

    with pytest.raises(ValueError, match="provisional dates"):
        _ = ProvisionalSeries(_falling_column(), whole_series).provisional


def test_combined_spans_every_date_with_the_algorithms_provisional_tail() -> None:
    column = _falling_column()

    combined = ProvisionalSeries(column, _FLOAT_SHRINKING).combined

    assert list(combined.dates) == list(column.series.dates)
    assert list(combined.values)[:9] == list(column.established.values)
    assert list(combined.values)[9:] == [1.0, 0.0]


def test_combined_with_the_regular_strategy_is_the_columns_own_values() -> None:
    column = _falling_column()

    assert ProvisionalSeries(column, _FLOAT_REGULAR).combined == column.values


def test_established_and_provisional_partition_the_series_with_no_overlap_or_gap() -> (
    None
):
    column = _falling_column()

    provisional = ProvisionalSeries(column, _FLOAT_SHRINKING).provisional

    assert list(column.established.dates) + list(provisional.dates) == list(
        column.series.dates
    )


def test_provisional_with_last_established_prepends_the_last_established_value() -> None:
    column = _falling_column()

    with_join = ProvisionalSeries(
        column, _FLOAT_SHRINKING
    ).provisional_with_last_established

    assert list(with_join.dates) == list(column.series.dates)[8:]
    assert list(with_join.values) == [column.established.values[-1], 1.0, 0.0]


def test_combined_preserves_the_series_value_type() -> None:
    series = TimeSeries.of(
        dates=_dates(5), values=[Duration.of(h, HOURS) for h in range(5)]
    )
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=3))

    combined = ProvisionalSeries(column, _DURATION_SHRINKING).combined

    assert combined.value_type is Duration
    assert combined.values[-1] == Duration.of(4, HOURS)
