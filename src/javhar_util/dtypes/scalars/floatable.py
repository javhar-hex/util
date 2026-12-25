from __future__ import annotations

from abc import abstractmethod
from typing import Protocol, Self, SupportsFloat


class Floatable(SupportsFloat, Protocol):
    """
    A value that a container can store as a raw `float` and rebuild later:
    `type(x).of_raw(float(x)) == x`.

    Subclass it explicitly, even though matching its structure would satisfy the type
    checker: a class that forgets `of_raw` then cannot be instantiated, and a reader can
    see what `of_raw` is for.
    """

    # Without this, every subclass declared with `slots=True` would still get a `__dict__`.
    __slots__ = ()

    @classmethod
    @abstractmethod
    def of_raw(cls, raw: float) -> Self: ...
