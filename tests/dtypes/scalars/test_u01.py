import math
from decimal import Decimal
from typing import Any

import numpy as np
import pytest

from javhar_util.dtypes.scalars.u01 import U01


def test_valid_initialization() -> None:
    assert U01(0.0).value == 0.0
    assert U01(1.0).value == 1.0
    assert U01(0.5).value == 0.5


def test_invalid_initialization() -> None:
    for val in [-0.1, 1.1, -1.0, 2.0, -199.0, np.inf, np.nan]:
        with pytest.raises(ValueError):
            U01(val)


def test_of_coerces_numeric_types_to_float() -> None:
    assert U01.of(Decimal("0.25")).value == 0.25
    assert U01.of(1).value == 1.0
    assert isinstance(U01.of(1).value, float)
    assert math.isclose(U01.of(np.float32(0.3)).value, 0.3, rel_tol=1e-7)
    assert U01.of(np.int32(1)).value == 1.0


def test_of_rejects_out_of_range_values() -> None:
    for val in [-1, 2, -199, np.float64(-0.5), np.float64(np.int64(2)), np.inf]:
        with pytest.raises(ValueError):
            U01.of(val)


def test_of_raw_round_trips_through_float() -> None:
    u = U01(0.3)
    assert U01.of_raw(float(u)) == u


def test_immutability() -> None:
    u: Any = U01(0.75)

    with pytest.raises(AttributeError):
        u.value = 0.5

    with pytest.raises(AttributeError):
        del u.value

    with pytest.raises(AttributeError):
        u.__dict__["attr"] = 0.5


def test_float_conversion() -> None:
    for val in [0.75, np.float64(0.75)]:
        u = U01(float(val))
        assert float(u) == 0.75


def test_eq() -> None:
    vals = [0.0, 0.1, 0.5, 1.0]
    for lhs in vals:
        others: list[object] = [str(lhs), None]
        assert U01(lhs) not in others
        for rhs in vals:
            raw_eq = lhs == rhs
            u01_eq = U01(lhs) == U01(rhs)
            assert raw_eq == u01_eq


def test_hash() -> None:
    for val in [0.0, 0.1, 0.5, 1.0]:
        u = U01(val)
        assert hash(u) == hash(U01(val))

        d = {u: "value"}
        assert d[u] == "value"

        s = {u, U01(val), U01(0.9)}
        assert len(s) == 2


def test_mul_with_number_types() -> None:
    u = U01(0.5)
    assert u * 2 == 1.0
    assert u * 0.5 == 0.25
    assert u * np.float32(4) == 2.0
    assert u * np.int32(3) == 1.5


def test_rmul_with_number_types() -> None:
    u = U01(0.5)
    assert 2 * u == 1.0
    assert 0.5 * u == 0.25
    assert np.float32(4) * u == 2.0
    assert np.int32(3) * u == 1.5


def test_repr() -> None:
    u = U01(0.5)
    assert isinstance(repr(u), str)


def test_ordering() -> None:
    assert U01(0.2) < U01(0.7)
    assert max(U01(0.2), U01(0.7)) == U01(0.7)
