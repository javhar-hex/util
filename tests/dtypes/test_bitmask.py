import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from javhar_util.dtypes import bitmask
from javhar_util.dtypes.bitmask import BitMask, num_masks


def test_constructor_accepts_non_negative_int() -> None:
    assert BitMask(0b1010).bits == 0b1010
    assert BitMask(0).bits == 0


def test_constructor_rejects_negative() -> None:
    with pytest.raises(ValueError):
        _ = BitMask(-1)


def test_constructor_rejects_non_int() -> None:
    not_an_int: Any = np.int64(0b1010)
    with pytest.raises(TypeError):
        _ = BitMask(not_an_int)


def test_of_coerces_index_types() -> None:
    assert BitMask.of(np.int64(0b1010)) == BitMask(0b1010)
    assert BitMask.of(True) == BitMask(1)


def test_of_rejects_non_index() -> None:
    not_an_index: Any = 3.14
    with pytest.raises(TypeError):
        _ = BitMask.of(not_an_index)


def test_of_rejects_negative() -> None:
    with pytest.raises(ValueError):
        _ = BitMask.of(-1)


def test_immutable() -> None:
    mask = BitMask(0b1010)
    with pytest.raises(AttributeError):
        mask.bits = 0  # type: ignore[misc]  # deliberate: proves the field is frozen
    with pytest.raises(AttributeError):
        del mask.bits


def test_universe() -> None:
    assert int(BitMask.universe(4)) == 0b1111
    assert int(BitMask.universe(1)) == 0b0001
    assert int(BitMask.universe(0)) == 0b0000


def test_num_masks() -> None:
    assert num_masks(0) == 1
    assert num_masks(1) == 2
    assert num_masks(4) == 16


def test_raw_of_item() -> None:
    assert bitmask.of_item(0) == 0b0001
    assert bitmask.of_item(3) == 0b1000
    assert bitmask.of_item(70) == 1 << 70


def test_raw_of_item_rejects_negative() -> None:
    with pytest.raises(ValueError):
        _ = bitmask.of_item(-1)


def test_raw_contains() -> None:
    assert bitmask.contains(0b1010, 1)
    assert bitmask.contains(0b1010, 3)
    assert not bitmask.contains(0b1010, 0)
    assert not bitmask.contains(0b1010, 70)
    assert not bitmask.contains(0, 0)


def test_raw_contains_rejects_negative() -> None:
    with pytest.raises(ValueError):
        _ = bitmask.contains(0b1010, -1)


@pytest.mark.parametrize("item_idx", range(8))
def test_raw_functions_agree_with_bitmask(item_idx: int) -> None:
    for bits in range(16):
        assert (item_idx in BitMask(bits)) == bitmask.contains(bits, item_idx)


def test_lsb() -> None:
    assert BitMask(0b1010).lsb == BitMask(0b0010)
    assert BitMask(0b0100).lsb == BitMask(0b0100)
    with pytest.raises(ValueError):
        _ = BitMask(0b0000).lsb

    assert BitMask(0b1010).lsb_index == 1
    assert BitMask(0b0100).lsb_index == 2
    with pytest.raises(ValueError):
        _ = BitMask(0b0000).lsb_index

    assert BitMask(0b1010).without_lsb == BitMask(0b1000)
    assert BitMask(0b0100).without_lsb == BitMask(0)
    with pytest.raises(ValueError):
        _ = BitMask(0b0000).without_lsb


def test_iter() -> None:
    assert list(BitMask(0b1000)) == [3]
    assert list(BitMask(0b1011)) == [0, 1, 3]
    assert list(BitMask(0)) == []

    assert list(BitMask(0b1011).select(["a", "b", "c", "d"])) == ["a", "b", "d"]


def test_len() -> None:
    assert len(BitMask(0b1011)) == 3
    assert len(BitMask(0)) == 0
    assert len(BitMask.universe(4)) == 4


def test_bool() -> None:
    assert not BitMask(0)
    assert BitMask(0b0001)


def test_invert_is_rejected_because_the_universe_is_unknown() -> None:
    mask: Any = BitMask(0b1010)
    with pytest.raises(TypeError, match="universe"):
        _ = ~mask


def test_difference_from_universe_is_complement() -> None:
    universe = BitMask.universe(4)
    for mask in map(BitMask, range(16)):
        assert mask | (universe - mask) == universe
        assert not mask & (universe - mask)


@pytest.mark.parametrize(
    "binary_operator", [operator.or_, operator.and_, operator.xor, operator.sub]
)
def test_binary_operator_rejects_non_bitmask_operand(
    binary_operator: Callable[[BitMask, Any], object],
) -> None:
    not_a_bitmask: Any = 0b1010
    with pytest.raises(TypeError):
        binary_operator(BitMask(0b1100), not_a_bitmask)


def test_binary_operations() -> None:
    assert BitMask(0b1100) | BitMask(0b1010) == BitMask(0b1110)
    assert BitMask(0b1100) & BitMask(0b1010) == BitMask(0b1000)
    assert BitMask(0b1100) ^ BitMask(0b1010) == BitMask(0b0110)
    assert BitMask(0b1100) - BitMask(0b1010) == BitMask(0b0100)


def test_hash_eq() -> None:
    assert BitMask(0b1010) == BitMask(0b1010)
    assert BitMask(0b1010) == BitMask(0b01010)
    # Test `==` and `!=` independently, in case a future `__ne__` is added that
    # diverges from `not __eq__`.
    assert not operator.eq(BitMask(0b1010), BitMask(0b1100))
    assert operator.ne(BitMask(0b1010), BitMask(0b1100))
    not_a_bitmask: Any = 0b1010
    assert BitMask(0b1010) != not_a_bitmask

    assert hash(BitMask(0b1010)) == hash(BitMask(0b1010))
    assert hash(BitMask(0b1010)) == hash(BitMask(0b01010))

    d = {BitMask(0b1010): "value"}
    assert d[BitMask(0b1010)] == "value"

    s = {BitMask(0b1010), BitMask(0b01010), BitMask(0b0101)}
    assert BitMask(0b1010) in s
    assert BitMask(0b001010) in s
    assert len(s) == 2


def test_ordering_is_unsupported() -> None:
    # `<` on sets means subset, so a numeric order would mislead. Deliberately
    # rejected by mypy too; the ignore makes this fail if that stops being flagged.
    with pytest.raises(TypeError):
        _ = BitMask(0b0001) < BitMask(0b0010)  # type: ignore[operator]


def test_int_conversion_goes_through_index() -> None:
    assert int(BitMask(0b1010)) == 0b1010


def test_index() -> None:
    vals = ["a", "b", "c", "d"]
    assert vals[BitMask(2)] == "c"


def test_repr() -> None:
    assert isinstance(repr(BitMask(0b1010)), str)


def test_item_operations() -> None:
    mask = BitMask(0b1010)

    assert mask.with_item(1) == mask
    assert mask.with_item(2) == BitMask(0b1110)

    assert mask.without_item(2) == mask
    assert mask.without_item(3) == BitMask(0b0010)


@pytest.mark.parametrize(
    "use_negative_index",
    [
        lambda: BitMask(0b1010).with_item(-1),
        lambda: BitMask(0b1010).without_item(-1),
        lambda: -1 in BitMask(0b1010),
    ],
    ids=["with_item", "without_item", "contains"],
)
def test_negative_item_index_is_rejected(
    use_negative_index: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="non-negative"):
        use_negative_index()


def test_contains() -> None:
    mask = BitMask(0b1010)
    assert 0 not in mask
    assert 1 in mask
    assert 2 not in mask
    assert 3 in mask
    assert 4 not in mask
