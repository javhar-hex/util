from __future__ import annotations

import dataclasses as dc
import datetime as dt
from collections.abc import Sequence
from functools import cached_property

import numpy as np

from javhar_util.immutables import ZMap, ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class LevelInvariantAR:
    """
    Forecasts a daily series from its own history: tomorrow's value is today's value plus
    a fixed linear combination of how each of the `history - 1` days before it differed
    from today. The `coefficients` are fit once, by ordinary least squares with no
    intercept, and then applied repeatedly, each forecast feeding the next -- so every
    horizon shares this same set of coefficients rather than a separate, noisier fit per
    day ahead. Because only differences from "today" ever enter the fit or a forecast,
    translating the whole series by a constant translates every forecast by that same
    constant.
    """

    series: TimeSeries[float]
    history: int

    def __post_init__(self) -> None:
        if self.history < 2:
            raise ValueError(f"history must be >= 2, got {self.history}")

    @cached_property
    def coefficients(self) -> ZVec[float] | None:
        """
        The weight of each day before today, oldest to newest (`[-1]` weights yesterday).

        Fits from every historical day with `history - 1` immediately preceding real days
        and one immediately following real day -- the same shape as a live forecast:
        `history` days in, one day out. `None` if fewer than `2 * (history - 1)` such
        examples survive: twice the coefficient count, a plain margin against an exact,
        noise-fitting interpolation, not a hard minimum.
        """
        rows: list[list[float]] = []
        targets: list[float] = []
        for today, today_value in self._real_values.items():
            window = self._days_ending_at(today)
            tomorrow = self._real_values.get(today + dt.timedelta(days=1))
            if window is not None and tomorrow is not None:
                rows.append(_diffs_from_today(window))
                targets.append(tomorrow - today_value)
        if len(rows) < 2 * (self.history - 1):
            return None
        coefficients, *_ = np.linalg.lstsq(np.array(rows), np.array(targets), rcond=None)
        return ZVec(coefficients.tolist())

    def forecast(self, days: int) -> ZVec[float] | None:
        """
        The `days` values following the series' last date, oldest to newest, each one
        forecast from the real-plus-forecast values before it. `None` if there are no
        `coefficients`, or if the `history` days ending at that last date aren't all real
        (nothing clean to start from).
        """
        if days < 0:
            raise ValueError(f"days must be >= 0, got {days}")
        if self.coefficients is None:
            return None
        recent = self._days_ending_at(self.series.last_date)
        if recent is None:
            return None
        forecasts: list[float] = []
        for _ in range(days):
            forecasts.append(_next_value(recent, self.coefficients))
            recent = [*recent[1:], forecasts[-1]]
        return ZVec(forecasts)

    def _days_ending_at(self, end: dt.date) -> list[float] | None:
        """
        The values of the `history` consecutive days ending at `end`, oldest to newest --
        `None` if any of them is missing.
        """
        days = [end - dt.timedelta(days=age) for age in reversed(range(self.history))]
        if any(day not in self._real_values for day in days):
            return None
        return [self._real_values[day] for day in days]

    @cached_property
    def _real_values(self) -> ZMap[dt.date, float]:
        dates, values = self.series.dates, self.series.values
        return ZMap({d: v for d, v in zip(dates, values) if v is not None})


def _next_value(recent: Sequence[float], coefficients: ZVec[float]) -> float:
    "The value following `recent`, whose last entry is today's."
    diffs = _diffs_from_today(recent)
    return recent[-1] + sum(c * d for c, d in zip(coefficients, diffs, strict=True))


def _diffs_from_today(recent: Sequence[float]) -> list[float]:
    """
    How each day before the last of `recent` ("today") differed from it, oldest to newest
    -- the only form in which values enter a fit or a forecast.
    """
    today = recent[-1]
    return [value - today for value in recent[:-1]]
