from __future__ import annotations

import dataclasses as dc

import pytest

from javhar_util.dtypes.supports_less_than import SupportsLessThan


@dc.dataclass(frozen=True)
class _Ordered(SupportsLessThan):
    n: int

    def __lt__(self, other: _Ordered) -> bool:
        return self.n < other.n


class _MissingLessThan(SupportsLessThan):
    pass


# These spell out < and > rather than calling min/max (FURB136), because the
# operators on a SupportsLessThan are what these tests are checking.
def _smaller[T: SupportsLessThan](a: T, b: T) -> T:
    return a if a < b else b  # noqa: FURB136


def _bigger[T: SupportsLessThan](a: T, b: T) -> T:
    return a if a > b else b  # noqa: FURB136


def test_builtin_types_satisfy_protocol() -> None:
    assert _smaller(1, 2) == 1
    assert _smaller(2.5, 1.5) == 1.5
    assert _smaller("b", "a") == "a"
    assert _smaller((1, 2), (1, 3)) == (1, 2)


def test_int_and_float_are_mutually_comparable() -> None:
    assert _smaller(1, 0.5) == 0.5


def test_explicit_implementer_satisfies_protocol() -> None:
    assert _smaller(_Ordered(2), _Ordered(1)) == _Ordered(1)


def test_greater_than_follows_from_less_than() -> None:
    assert _bigger(_Ordered(2), _Ordered(1)) == _Ordered(2)


def test_explicit_implementer_without_less_than_cannot_be_instantiated() -> None:
    # Instantiating is deliberately rejected by mypy too; the ignore makes this test
    # fail if the checker stops flagging it.
    with pytest.raises(TypeError):
        _MissingLessThan()  # type: ignore[abstract]


def test_type_without_less_than_is_rejected() -> None:
    # Rejected statically by mypy; at runtime `<` raises. The ignore makes this test
    # fail if the checker stops flagging it.
    with pytest.raises(TypeError):
        _smaller(object(), object())  # type: ignore[type-var]
