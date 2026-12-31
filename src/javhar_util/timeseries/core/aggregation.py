"Combine several `TimeSeries` over the same dates into one, date by date."

from __future__ import annotations

import datetime as dt
from collections.abc import Iterator, Sequence

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries import TimeSeries


def sum_of(series: Sequence[TimeSeries[float]]) -> TimeSeries[float]:
    "The sum on each date; `None` if any series is `None` there."
    dates = _shared_dates(series)
    return TimeSeries.of_raw(dates, [_sum(row) for row in _rows(series)], float)


def mean_of(
    series: Sequence[TimeSeries[float]],
    *,
    weights: Sequence[float] | None = None,
    require_all: bool,
) -> TimeSeries[float]:
    """
    The mean on each date, weighing every series equally unless `weights` are given.
    `require_all=False` averages whichever series have a value that date;
    `require_all=True` gives `None` on any date where even one series is `None`.
    """
    dates = _shared_dates(series)
    used_weights = [1.0] * len(series) if weights is None else weights
    _check_weights(used_weights, len(series))
    means = [_mean(row, used_weights, require_all) for row in _rows(series)]
    return TimeSeries.of_raw(dates, means, float)


def _shared_dates(series: Sequence[TimeSeries[float]]) -> ZVec[dt.date]:
    if not series:
        raise ValueError("at least one series is required")
    first, *rest = series
    for other in rest:
        first.require_same_dates(other)
    return first.dates


def _check_weights(weights: Sequence[float], num_series: int) -> None:
    if len(weights) != num_series:
        raise ValueError(f"got {len(weights)} weights for {num_series} series")
    if any(weight <= 0 for weight in weights):
        raise ValueError(f"weights must be > 0, got {list(weights)}")


def _rows(series: Sequence[TimeSeries[float]]) -> Iterator[tuple[float | None, ...]]:
    "Every series' value on one date, for each date."
    return zip(*(s.values for s in series), strict=True)


def _sum(row: Sequence[float | None]) -> float | None:
    present = [value for value in row if value is not None]
    return sum(present) if len(present) == len(row) else None


def _mean(
    row: Sequence[float | None], weights: Sequence[float], require_all: bool
) -> float | None:
    present = [
        (value, weight)
        for value, weight in zip(row, weights, strict=True)
        if value is not None
    ]
    if not present or (require_all and len(present) < len(row)):
        return None
    total = sum(value * weight for value, weight in present)
    return total / sum(weight for _, weight in present)
