from typing import Any

import pytest

from javhar_util.dtypes.scalars.duration import HOURS, Duration
from javhar_util.dtypes.scalars.u01 import U01
from javhar_util.timeseries.core.timeseries_value import (
    TimeSeriesValue,
    common_type,
    from_raw,
    to_raw,
)


@pytest.mark.parametrize("value", [2.5, True, False, U01(0.25), Duration.of(8, HOURS)])
def test_from_raw_is_the_inverse_of_to_raw(value: TimeSeriesValue) -> None:
    restored = from_raw(to_raw(value), type(value))

    assert restored == value
    assert type(restored) is type(value)


def test_none_has_no_raw_value() -> None:
    assert to_raw(None) is None
    assert from_raw(None, U01) is None


def test_common_type_ignores_none() -> None:
    assert common_type([None, U01(0.5), None]) is U01


def test_common_type_defaults_to_float() -> None:
    assert common_type([None, None]) is float


def test_common_type_reads_ints_as_floats_but_not_bools() -> None:
    assert common_type([1, 2.5]) is float
    assert common_type([True, False]) is bool


def test_common_type_rejects_a_mix() -> None:
    # Typed as `Any` to model values whose types weren't known statically.
    mixed: list[Any] = [1.0, U01(0.5)]
    with pytest.raises(ValueError, match="U01"):
        common_type(mixed)
