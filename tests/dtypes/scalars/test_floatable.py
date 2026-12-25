from __future__ import annotations

import dataclasses as dc
from typing import Any, Self

import pytest

from javhar_util.dtypes.scalars.floatable import Floatable


@dc.dataclass(frozen=True, slots=True)
class _Celsius(Floatable):
    degrees: float

    @classmethod
    def of_raw(cls, raw: float) -> Self:
        return cls(raw)

    def __float__(self) -> float:
        return self.degrees


class _WithoutOfRaw(Floatable):
    def __float__(self) -> float:
        return 0.0


def test_round_trips_through_float() -> None:
    celsius = _Celsius(21.5)
    assert _Celsius.of_raw(float(celsius)) == celsius


def test_subclass_without_of_raw_cannot_be_instantiated() -> None:
    incomplete: Any = _WithoutOfRaw
    with pytest.raises(TypeError, match="of_raw"):
        incomplete()


def test_slotted_subclass_has_no_dict() -> None:
    assert not hasattr(_Celsius(21.5), "__dict__")
