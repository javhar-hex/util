import math

import pytest

from javhar_util.dtypes.interval import Interval


def test_holds_min_and_max() -> None:
    interval = Interval(min=3.0, max=8.0)

    assert interval.min == 3.0
    assert interval.max == 8.0


def test_allows_a_single_point_interval() -> None:
    interval = Interval(min=5.0, max=5.0)

    assert interval.min == interval.max == 5.0


def test_rejects_max_below_min() -> None:
    with pytest.raises(ValueError):
        Interval(min=8.0, max=3.0)


def test_works_over_any_orderable_type() -> None:
    interval = Interval(min="a", max="z")

    assert interval.min == "a"
    assert interval.max == "z"


@pytest.mark.parametrize(
    ("low", "high"), [(math.nan, 1.0), (1.0, math.nan), (math.nan, math.nan)]
)
def test_rejects_nan(low: float, high: float) -> None:
    with pytest.raises(ValueError):
        Interval(min=low, max=high)
