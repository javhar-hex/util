import bisect
from typing import Any

import pytest

from javhar_util.dtypes.scalars.length import KM, Length, M


def test_of() -> None:
    length = Length.of(3.1, KM)
    assert length.km == pytest.approx(3.1)

    length = Length.of(3.1, M)
    assert length.m == pytest.approx(3.1)


def test_float_returns_metres() -> None:
    assert float(Length.of(3.1, KM)) == pytest.approx(3100.0)
    assert float(Length.of(3.1, M)) == pytest.approx(3.1)


def test_float_and_of_raw_round_trip() -> None:
    length = Length.of(3.1, KM)
    assert Length.of_raw(float(length)) == length


def test_km() -> None:
    length = Length.of(3100, M)
    assert length.km == pytest.approx(3.1)


def test_add() -> None:
    l1 = Length.of(3100, M)
    l2 = Length.of(4200, M)
    l3 = l1 + l2
    assert l3.km == pytest.approx(7.3)
    l4 = l2 + l1
    assert l4.km == pytest.approx(l3.km)


def test_sub() -> None:
    l1 = Length.of(3100, M)
    l2 = Length.of(4200, M)
    l3 = l2 - l1
    assert l3.km == pytest.approx(1.1)
    l4 = l1 - l2
    assert l4.km == pytest.approx(-l3.km)


def test_ordering() -> None:
    l1 = Length.of(3100, M)
    l2 = Length.of(4200, M)
    assert l1 < l2
    assert l2 > l1

    assert min([l1, l2]) == l1
    assert max([l1, l2]) == l2

    idx = bisect.bisect_left([l1, l2], Length.of(4000, M))
    assert idx == 1


def test_subclasses() -> None:
    class Distance(Length):
        pass

    class Elevation(Length):
        pass

    d1 = Distance.of(3.1, KM)
    d2 = Distance.of(2.7, KM)
    assert d1 + d2 == pytest.approx(Distance.of(5.8, KM))

    e1 = Elevation.of(800, M)
    e2 = Elevation.of(123, M)
    assert e1 + e2 == pytest.approx(Elevation.of(923, M))

    mismatched: Any = e1
    with pytest.raises(TypeError):
        _ = d1 + mismatched
    with pytest.raises(TypeError):
        _ = d1 - mismatched
    with pytest.raises(TypeError):
        _ = d1 < mismatched
