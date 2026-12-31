import datetime as dt
from collections.abc import Sequence

import pytest

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.level_invariant_ar import LevelInvariantAR
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)
# With history=2, today's candidates 1..4 give (diff, target) pairs (-1, 2), (-2, 1),
# (-1, 2), (-2, 1). OLS with no intercept: sum(d*t) / sum(d**2) = -8 / 10 = -0.8.
_VALUES = (0.0, 1.0, 3.0, 4.0, 6.0, 7.0)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def _model(values: Sequence[float | None], history: int) -> LevelInvariantAR:
    series: TimeSeries[float] = TimeSeries.of(
        dates=_dates(len(values)), values=list(values)
    )
    return LevelInvariantAR(series, history)


def test_coefficients_match_the_hand_computed_least_squares_fit() -> None:
    coefficients = _model(_VALUES, history=2).coefficients

    assert coefficients is not None
    assert list(coefficients) == pytest.approx([-0.8])


def test_forecast_feeds_each_value_into_the_next() -> None:
    forecasts = _model(_VALUES, history=2).forecast(days=2)

    # 7 - 0.8 * (6 - 7) = 7.8, then 7.8 - 0.8 * (7 - 7.8) = 8.44
    assert forecasts is not None
    assert list(forecasts) == pytest.approx([7.8, 8.44])


def test_forecast_is_exact_on_a_straight_line() -> None:
    "Any coefficients satisfying the one linear constraint continue the ramp exactly."
    forecasts = _model([2.0 * i + 1 for i in range(30)], history=3).forecast(days=2)

    assert forecasts is not None
    assert list(forecasts) == pytest.approx([61.0, 63.0])


def test_shifting_the_series_shifts_every_forecast_by_as_much() -> None:
    values = [*_VALUES, 6.5, 8.0]
    model = _model(values, history=3)
    shifted = _model([value + 100.0 for value in values], history=3)

    forecasts, shifted_forecasts = model.forecast(days=3), shifted.forecast(days=3)

    assert forecasts is not None
    assert shifted_forecasts is not None
    assert list(shifted_forecasts) == pytest.approx([f + 100.0 for f in forecasts])


def test_forecast_of_zero_days_is_empty() -> None:
    assert _model(_VALUES, history=2).forecast(days=0) == ZVec([])


def test_there_is_no_forecast_when_a_recent_reading_is_none() -> None:
    model = _model([*_VALUES, None, 8.0], history=2)

    assert model.coefficients is not None
    assert model.forecast(days=2) is None


def test_there_is_no_forecast_when_a_recent_calendar_day_is_absent() -> None:
    dates = [*_dates(6), _D0 + dt.timedelta(days=7)]
    model = LevelInvariantAR(TimeSeries.of(dates, [*_VALUES, 8.0]), history=2)

    assert model.coefficients is not None
    assert model.forecast(days=1) is None


def test_there_is_no_forecast_from_too_few_examples_to_fit() -> None:
    "history=2 needs >= 2 * (history - 1) = 2 training rows; 3 days gives only 1."
    model = _model(_VALUES[:3], history=2)

    assert model.coefficients is None
    assert model.forecast(days=1) is None


def test_fits_at_exactly_the_required_number_of_examples() -> None:
    assert _model(_VALUES[:4], history=2).coefficients is not None


def test_an_empty_series_has_no_forecast() -> None:
    assert _model([], history=2).forecast(days=1) is None


def test_the_fit_skips_an_example_spanning_a_missing_calendar_day() -> None:
    dates = [_D0 + dt.timedelta(days=i) for i in (0, 1, 3, 4, 5, 6)]

    coefficients = LevelInvariantAR(TimeSeries.of(dates, _VALUES), 2).coefficients

    assert coefficients is not None
    assert list(coefficients) == pytest.approx([-0.8])


def test_rejects_negative_days() -> None:
    with pytest.raises(ValueError, match="days"):
        _model(_VALUES, history=2).forecast(days=-1)


def test_rejects_a_history_below_2() -> None:
    with pytest.raises(ValueError, match="history"):
        _model(_VALUES, history=1)
