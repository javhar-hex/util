from __future__ import annotations

import dataclasses as dc

import pytest

from javhar_util.immutables import ZVec
from javhar_util.stats.arg_min_max import ArgMinMax, ArgMinMaxBuilder


@dc.dataclass(frozen=True, order=True)
class _Score:
    major: int
    minor: int


def test_basic_min_max_with_ties() -> None:
    builder = ArgMinMaxBuilder[str, int]()
    data = [("a", 3), ("b", 1), ("c", 1), ("d", 9), ("e", 9)]
    for k, v in data:
        builder.add(k, v)

    snap = builder.build()
    assert snap.min == 1
    assert snap.max == 9
    assert list(snap.argmin) == ["b", "c"]  # preserves first-seen order
    assert list(snap.argmax) == ["d", "e"]


def test_empty_accumulator() -> None:
    builder = ArgMinMaxBuilder[str, int]()
    snap = builder.build()
    assert snap.min is None
    assert snap.max is None
    assert list(snap.argmin) == []
    assert list(snap.argmax) == []


def test_snapshot_immutability() -> None:
    builder = ArgMinMaxBuilder[str, int]()
    for k, v in [("x", 2), ("y", 5), ("z", 5)]:
        builder.add(k, v)

    snap1 = builder.build()
    # mutate accumulator after snapshot
    builder.add("w", 1).add("t", 7)

    # snap1 must remain unchanged
    assert snap1.min == 2
    assert snap1.max == 5
    assert list(snap1.argmin) == ["x"]
    assert list(snap1.argmax) == ["y", "z"]

    # current snapshot reflects new extrema
    snap2 = builder.build()
    assert snap2.min == 1
    assert snap2.max == 7
    assert list(snap2.argmin) == ["w"]
    assert list(snap2.argmax) == ["t"]


def test_all_equal_values() -> None:
    builder = ArgMinMaxBuilder[str, int]()
    for k in ["a", "b", "c"]:
        builder.add(k, 42)

    snap = builder.build()
    assert snap.min == 42
    assert snap.max == 42
    assert list(snap.argmin) == ["a", "b", "c"]
    assert list(snap.argmax) == ["a", "b", "c"]


def test_empty_instance_is_valid() -> None:
    empty = ArgMinMax[str, int](min=None, max=None, argmin=ZVec([]), argmax=ZVec([]))
    assert empty.min is None


def test_populated_instance_is_valid() -> None:
    populated = ArgMinMax[str, int](
        min=1, max=3, argmin=ZVec(["a"]), argmax=ZVec(["b", "c"])
    )
    assert populated.max == 3


@pytest.mark.parametrize(
    "min_, max_, argmin, argmax",
    [
        (None, 3, ["a"], ["b"]),
        (1, None, ["a"], ["b"]),
        (1, 3, [], ["b"]),
        (1, 3, ["a"], []),
        (None, None, ["a"], ["b"]),
        (3, 1, ["a"], ["b"]),
    ],
    ids=[
        "min-missing",
        "max-missing",
        "argmin-empty",
        "argmax-empty",
        "extrema-missing",
        "max-below-min",
    ],
)
def test_inconsistent_instance_is_rejected(
    min_: int | None, max_: int | None, argmin: list[str], argmax: list[str]
) -> None:
    with pytest.raises(ValueError):
        ArgMinMax[str, int](min=min_, max=max_, argmin=ZVec(argmin), argmax=ZVec(argmax))


@pytest.mark.parametrize("nan_position", [0, 1, 2])
def test_nan_is_rejected_wherever_it_appears(nan_position: int) -> None:
    values = [2.0, 1.0, 3.0]
    values.insert(nan_position, float("nan"))
    builder = ArgMinMaxBuilder[int, float]()
    with pytest.raises(ValueError, match="not equal to itself"):
        for idx, value in enumerate(values):
            builder.add(idx, value)


def test_rejected_nan_leaves_builder_unchanged() -> None:
    builder = ArgMinMaxBuilder[str, float]().add("a", 2.0)
    with pytest.raises(ValueError):
        builder.add("b", float("nan"))

    result = builder.add("c", 1.0).build()
    assert (result.min, result.max) == (1.0, 2.0)
    assert list(result.argmin) == ["c"]
    assert list(result.argmax) == ["a"]


def test_single_item_is_both_min_and_max() -> None:
    result = ArgMinMaxBuilder[str, int]().add("only", 7).build()
    assert (result.min, result.max) == (7, 7)
    assert list(result.argmin) == ["only"]
    assert list(result.argmax) == ["only"]


def test_add_returns_the_builder_for_chaining() -> None:
    builder = ArgMinMaxBuilder[str, int]()
    assert builder.add("a", 1) is builder


def test_strings_are_ordered_lexicographically() -> None:
    builder = ArgMinMaxBuilder[int, str]()
    for idx, word in enumerate(["pear", "apple", "fig", "apple"]):
        builder.add(idx, word)

    result = builder.build()
    assert (result.min, result.max) == ("apple", "pear")
    assert list(result.argmin) == [1, 3]
    assert list(result.argmax) == [0]


def test_dataclass_with_order_true_is_ordered_field_by_field() -> None:
    builder = ArgMinMaxBuilder[str, _Score]()
    for name, score in [
        ("a", _Score(1, 9)),
        ("b", _Score(1, 2)),
        ("c", _Score(2, 0)),
        ("d", _Score(1, 2)),
    ]:
        builder.add(name, score)

    result = builder.build()
    assert result.min == _Score(1, 2)
    assert result.max == _Score(2, 0)
    assert list(result.argmin) == ["b", "d"]
    assert list(result.argmax) == ["c"]
