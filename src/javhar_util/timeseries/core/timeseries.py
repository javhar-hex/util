from __future__ import annotations

import dataclasses as dc
import datetime as dt
from collections.abc import Sequence
from functools import cached_property
from typing import Any, cast

import polars as pl

from javhar_util.immutables import ZVec
from javhar_util.timeseries.core.timeseries_value import (
    TimeSeriesValue,
    common_type,
    from_raw,
    to_raw,
)

_DATE = "date"
_VALUE = "value"


@dc.dataclass(frozen=True)
class TimeSeries[TSV: TimeSeriesValue]:
    """
    Immutable, date-sorted daily series of a single metric.

    Uniform in exactly one value type `TSV` — `float`, `bool`, or a `Floatable`
    implementor (e.g. `U01`, `Duration`) — never a mix; `TimeSeries[U01]`
    and `TimeSeries[float]` are distinct types. Construction enforces every
    invariant every other method relies on: the wrapped frame has exactly a
    `date` and `value` column, sorted ascending by date, with no duplicate
    dates, and `value` holds only one real type (plus `None`), never NaN,
    which has no place in an ordering. There is no way to obtain a
    `TimeSeries` that violates any of that — read it once, top to bottom,
    and you know everything downstream can assume. A series may be empty,
    e.g. a `slice` that holds none of its dates.

    Methods below are grouped by argument shape rather than call graph,
    since (unlike a typical class) most of them don't call each other at
    all — they're independent operations in a small value algebra:
    construction and accessors first, then unary transforms (no argument
    but `self`), then series-plus-scalar, then series-plus-series
    (elementwise, both sides sharing the same dates), then operations on the
    dates themselves. Operations that need more than that live in their own
    modules: `aggregation`, `rolling` and `distribution`.
    """

    _df: pl.DataFrame
    _value_type: type[TSV]

    def __post_init__(self) -> None:
        if self._df[_VALUE].dtype != pl.Float64:
            raise ValueError(
                f"TimeSeries value column must be Float64, got {self._df[_VALUE].dtype}"
            )
        if self._df[_DATE].n_unique() != len(self._df):
            raise ValueError("TimeSeries dates must be unique")
        if not self._df[_DATE].is_sorted():
            raise ValueError("TimeSeries dates must be sorted ascending")
        if self._df[_VALUE].is_nan().any():
            raise ValueError("TimeSeries values must not be NaN; use None if missing")

    @classmethod
    def of(
        cls, dates: Sequence[dt.date], values: Sequence[TSV | None]
    ) -> TimeSeries[TSV]:
        return cls.of_raw(dates, [to_raw(v) for v in values], common_type(values))

    @classmethod
    def of_raw(
        cls,
        dates: Sequence[dt.date],
        raw_values: Sequence[float | None],
        value_type: type[TSV],
    ) -> TimeSeries[TSV]:
        "Build from plain floats, each read back as a `value_type`."
        df = pl.DataFrame(
            {_DATE: dates, _VALUE: list(raw_values)},
            schema_overrides={_VALUE: pl.Float64},
        ).sort(_DATE)
        return cls(_df=df, _value_type=value_type)

    def __eq__(self, other: object) -> bool:
        """
        Same value type and the same dates/values throughout — not to be
        confused with `equals`, which compares elementwise.
        """
        if not isinstance(other, TimeSeries):
            return NotImplemented
        return self._value_type == other._value_type and self._df.equals(other._df)

    def __hash__(self) -> int:
        return hash(
            (
                self._value_type,
                tuple(self._df[_DATE].to_list()),
                tuple(self._df[_VALUE].to_list()),
            )
        )

    @cached_property
    def dates(self) -> ZVec[dt.date]:
        return ZVec(self._df[_DATE].to_list())

    @property
    def first_date(self) -> dt.date:
        "This series' first date -- its earliest row, real value or not."
        self._require_dates()
        return self.dates[0]

    @property
    def last_date(self) -> dt.date:
        "This series' last date -- its most recent row, real value or not."
        self._require_dates()
        return self.dates[-1]

    @cached_property
    def values(self) -> ZVec[TSV | None]:
        return ZVec(
            from_raw(raw, self._value_type) for raw in self._df[_VALUE].to_list()
        )

    @cached_property
    def first_observed_date(self) -> dt.date | None:
        "Earliest date with a non-`None` value, or `None` if the series has none."
        return cast(
            "dt.date | None",
            self._df[_DATE].filter(self._df[_VALUE].is_not_null()).first(),
        )

    @property
    def value_type(self) -> type[TSV]:
        "The single type every real value has: `float`, `bool`, or a `Floatable`."
        return self._value_type

    @property
    def as_float(self) -> TimeSeries[float]:
        "This series' raw magnitudes, stripped of their semantic type."
        return TimeSeries(_df=self._df, _value_type=float)

    @property
    def log(self: TimeSeries[float]) -> TimeSeries[float]:
        "Elementwise natural log; `None` stays `None`. Every real value must be > 0."
        non_positive = [v for v in self.values if v is not None and v <= 0]
        if non_positive:
            raise ValueError(
                f"log requires every value to be > 0, got {min(non_positive)}"
            )
        return self._with_values(pl.col(_VALUE).log())

    @property
    def forward_fill(self: TimeSeries[float]) -> TimeSeries[float]:
        "Each `None` replaced by the most recent earlier real value."
        return self._with_values(pl.col(_VALUE).forward_fill())

    def plus(self: TimeSeries[float], constant: float) -> TimeSeries[float]:
        return self._with_values(pl.col(_VALUE) + constant)

    def times(self: TimeSeries[float], factor: float) -> TimeSeries[float]:
        return self._with_values(pl.col(_VALUE) * factor)

    def minus(self: TimeSeries[float], rhs: TimeSeries[float]) -> TimeSeries[float]:
        "Elementwise `self - rhs`; `None` if either value is `None`."
        self.require_same_dates(rhs)
        return self._with_values(pl.col(_VALUE) - rhs._df[_VALUE])

    def divided_by(self: TimeSeries[float], rhs: TimeSeries[float]) -> TimeSeries[float]:
        "Elementwise `self / rhs`; `None` if either is `None`. Rejects `0 / 0`."
        self.require_same_dates(rhs)
        return self._with_values(pl.col(_VALUE) / rhs._df[_VALUE])

    def equals(self: TimeSeries[float], rhs: TimeSeries[float]) -> TimeSeries[bool]:
        "Elementwise `self == rhs`; `None` if either side is `None`."
        self.require_same_dates(rhs)
        return TimeSeries(
            _df=self._df.with_columns(
                (pl.col(_VALUE) == rhs._df[_VALUE]).cast(pl.Float64).alias(_VALUE)
            ),
            _value_type=bool,
        )

    def require_same_dates(self, other: TimeSeries[Any]) -> None:
        "Raise unless `other` has exactly this series' dates."
        if self._df[_DATE].to_list() != other._df[_DATE].to_list():
            raise ValueError("every TimeSeries must have the same dates")

    def slice(self, start: dt.date, end: dt.date) -> TimeSeries[TSV]:
        "Time slice [start, end], inclusive on both ends."
        return TimeSeries(
            _df=self._df.filter(pl.col(_DATE).is_between(start, end)),
            _value_type=self._value_type,
        )

    def tail(self, n: int) -> TimeSeries[TSV]:
        "The most recent `n` rows."
        if n <= 0:
            raise ValueError(f"n must be positive, got {n}")
        return TimeSeries(_df=self._df.tail(n), _value_type=self._value_type)

    def diff(self: TimeSeries[float], days: int) -> TimeSeries[float]:
        """
        Each date's value minus its value `days` days earlier; `None` if either is
        missing, including a date this series has no row for at all.
        """
        if days < 1:
            raise ValueError(f"days must be >= 1, got {days}")
        by_date = dict(zip(self.dates, self.values, strict=True))
        earlier = [by_date.get(date - dt.timedelta(days=days)) for date in self.dates]
        return self.minus(TimeSeries.of_raw(self.dates, earlier, float))

    def is_in_latest(self, days: int) -> TimeSeries[bool]:
        """
        `True` for each date within the most recent `days` calendar dates,
        relative to this series' own latest date; `False` otherwise.
        """
        if days < 1:
            raise ValueError(f"days must be >= 1, got {days}")
        flags = [self.last_date - date < dt.timedelta(days=days) for date in self.dates]
        return TimeSeries.of_raw(self.dates, flags, bool)

    def _with_values(self, values: pl.Expr) -> TimeSeries[float]:
        return TimeSeries(
            _df=self._df.with_columns(values.alias(_VALUE)), _value_type=float
        )

    def _require_dates(self) -> None:
        if not self.dates:
            raise ValueError("an empty TimeSeries has no first or last date")
