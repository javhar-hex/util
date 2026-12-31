"The values a `TimeSeries` can hold, and their conversion to and from plain floats."

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, cast

from javhar_util.dtypes.scalars.floatable import Floatable

# The bound of every `TimeSeries[TSV]` type parameter. Each `TimeSeries` is
# uniform in exactly one real type — `float`, `bool`, or a `Floatable`
# implementor (e.g. `Duration`, `U01`) — never a mix; enforced at runtime by
# `TimeSeries.of`. Shared by every `TimeSeries`-parameterized class
# (`TimeSeries` itself, `WindowSeries`, `MetricTable`, ...).
type TimeSeriesValue = float | bool | Floatable


def to_raw(value: TimeSeriesValue | None) -> float | None:
    "The magnitude a `TimeSeries` stores for `value`."
    return None if value is None else float(value)


def from_raw[TSV: TimeSeriesValue](
    raw: float | None, value_type: type[TSV]
) -> TSV | None:
    "The `value_type` value that `raw` was stored for, the inverse of `to_raw`."
    if raw is None:
        return None
    reconstructed: Any
    if value_type is float:
        reconstructed = raw
    elif value_type is bool:
        reconstructed = bool(raw)
    else:
        reconstructed = cast("type[Floatable]", value_type).of_raw(raw)
    return cast(TSV, reconstructed)


def common_type[TSV: TimeSeriesValue](values: Sequence[TSV | None]) -> type[TSV]:
    "The single type present among `values`, defaulting to `float` if all `None`."
    types = {_value_type(v) for v in values if v is not None}
    resolved: Any
    if not types:
        resolved = float
    elif len(types) > 1:
        names = sorted(t.__name__ for t in types)
        raise ValueError(f"TimeSeries values must be a single type, got {names}")
    else:
        resolved = types.pop()
    return cast(type[TSV], resolved)


def _value_type(value: TimeSeriesValue) -> type[TimeSeriesValue]:
    "`value`'s type, reading `int` as `float`, as type checkers let callers do."
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float
    else:
        return type(value)
