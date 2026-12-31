import datetime as dt

import pytest

from javhar_util.dtypes.scalars.duration import HOURS, Duration
from javhar_util.timeseries.core.provisional_series import ProvisionalSeries
from javhar_util.timeseries.core.provisional_strategy import (
    REGULAR,
    SHRINKING,
    Autoregressive,
    ProvisionalStrategy,
)
from javhar_util.timeseries.core.sliding_window import SlidingWindow
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.window_series import WindowSeries

_D0 = dt.date(2024, 1, 1)
_WINDOW = SlidingWindow.of_width(width=3)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_shrinking_keeps_the_series_value_type_even_with_nothing_observed() -> None:
    series: TimeSeries[Duration] = TimeSeries.of_raw(_dates(3), [None] * 3, Duration)
    column = WindowSeries.of_mean(series, _WINDOW)

    assert SHRINKING(column).value_type is Duration


def test_provisional_regular_matches_values_own_estimate() -> None:
    series = TimeSeries.of(dates=_dates(7), values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0])
    column = WindowSeries.of_max(series, SlidingWindow(radius=2, min_num_obs=1))

    assert REGULAR(column).values[-1] == 6.0


def test_provisional_shrinking_shrinks_to_stay_centered() -> None:
    # A steady decline: an asymmetric window leaning on older, higher values would
    # overestimate the tail. A shrunk, genuinely centered window instead tracks the
    # decline all the way down, matching the raw value exactly at the very last date.
    series = TimeSeries.of(dates=_dates(11), values=[float(10 - i) for i in range(11)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    shrunk = SHRINKING(column)

    assert shrunk.values[0] == 1.0  # date 9, radius 1: mean(2.0, 1.0, 0.0)
    assert shrunk.values[1] == 0.0  # date 10, radius 0: just the raw value


def test_provisional_shrinking_applies_to_of_max_too() -> None:
    "The shrinking strategy isn't of_mean-specific -- it applies to whichever reducer built the column."
    series = TimeSeries.of(dates=_dates(7), values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 1.0])
    column = WindowSeries.of_max(series, SlidingWindow(radius=2, min_num_obs=1))

    assert SHRINKING(column).values[-1] == 1.0


def test_shrinking_windows_of_different_radii_agree_on_their_shared_provisional_tail() -> (
    None
):
    series = TimeSeries.of(dates=_dates(15), values=[float(i) for i in range(15)])
    short = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))  # radius 2
    long = WindowSeries.of_mean(series, SlidingWindow.of_width(width=11))  # radius 5

    # Both fall back to the same shrunk window on the last two dates (m=0 and m=1,
    # within both windows' provisional tails), so they agree exactly there.
    short_shrunk = SHRINKING(short)
    long_shrunk = SHRINKING(long)
    assert short_shrunk.values[-2:] == long_shrunk.values[-2:]


def test_autoregressive_is_exact_on_a_straight_line() -> None:
    "A centered moving average of a line is the line itself, so continuing it exactly loses nothing."
    series = TimeSeries.of(dates=_dates(16), values=[2.0 * i for i in range(16)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    provisional = ProvisionalSeries(column, Autoregressive(history=3)).provisional

    assert list(provisional.values) == pytest.approx([28.0, 30.0])


def test_autoregressive_keeps_up_with_a_sustained_trend_unlike_regular() -> None:
    "A steady rise: REGULAR's truncated window lags behind it, but the AR-forecast window stays centered."
    series = TimeSeries.of(dates=_dates(16), values=[2.0 * i for i in range(16)])
    column = WindowSeries.of_mean(series, SlidingWindow.of_width(width=5))

    ar = ProvisionalSeries(column, Autoregressive(history=3)).provisional.values[-1]
    regular_value = REGULAR(column).values[-1]

    assert ar == pytest.approx(30.0)  # the true centered mean at the last date
    assert regular_value == pytest.approx(28.0)


def test_autoregressive_applies_the_windows_reducer_to_the_extended_series() -> None:
    series = TimeSeries.of(dates=_dates(8), values=[float(i) for i in range(8)])
    column = WindowSeries.of_max(series, _WINDOW)

    # The rising series' forecast for the day after the last (8.0) is the window's max.
    assert ProvisionalSeries(column, Autoregressive(history=2)).provisional.values[
        -1
    ] == (pytest.approx(8.0))
    assert REGULAR(column).values[-1] == 7.0


def test_autoregressive_gives_no_estimate_when_no_model_can_be_fit() -> None:
    "history=5 needs 8 training rows; 4 days of history can't supply them."
    series = TimeSeries.of(dates=_dates(4), values=[0.0, 1.0, 3.0, 4.0])
    column = WindowSeries.of_mean(series, _WINDOW)

    assert list(
        ProvisionalSeries(column, Autoregressive(history=5)).provisional.values
    ) == [None]


def test_autoregressive_gives_no_estimate_when_todays_reading_is_missing() -> None:
    "Plenty of history to fit a model, but nothing real to seed the recursion from today."
    values: list[float | None] = [float(i) for i in range(15)] + [None]
    series = TimeSeries.of(dates=_dates(16), values=values)
    column = WindowSeries.of_mean(series, _WINDOW)

    assert list(
        ProvisionalSeries(column, Autoregressive(history=3)).provisional.values
    ) == [None]


def test_autoregressive_copes_with_a_date_missing_from_the_series() -> None:
    kept = [i for i in range(10) if i != 7]
    series = TimeSeries.of(
        dates=[_dates(10)[i] for i in kept], values=[float(i) for i in kept]
    )
    column = WindowSeries.of_mean(series, _WINDOW)

    assert ProvisionalSeries(column, Autoregressive(history=2)).provisional.values[
        -1
    ] == pytest.approx(9.0)


def test_autoregressive_preserves_the_series_value_type() -> None:
    series = TimeSeries.of(
        dates=_dates(8), values=[Duration.of(i, HOURS) for i in range(8)]
    )
    column = WindowSeries.of_mean(series, _WINDOW)

    estimate = ProvisionalSeries(column, Autoregressive(history=2)).provisional.values[
        -1
    ]

    assert isinstance(estimate, Duration)
    assert float(estimate) == pytest.approx(7 * 3600)


def test_autoregressive_rejects_a_history_below_2() -> None:
    with pytest.raises(ValueError, match="history"):
        Autoregressive(history=1)


@pytest.mark.parametrize("algorithm", [REGULAR, SHRINKING, Autoregressive(history=2)])
def test_every_strategy_estimates_nothing_for_an_empty_series(
    algorithm: ProvisionalStrategy[float],
) -> None:
    empty: TimeSeries[float] = TimeSeries.of(dates=[], values=[])

    assert algorithm(WindowSeries.of_mean(empty, _WINDOW)) == empty
