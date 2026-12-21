from abc import abstractmethod
from typing import Any, Protocol


class SupportsLessThan(Protocol):
    """
    A type whose values can be compared with `<`.

    This guarantees only that `<` exists, not that it is a total order: NaN and sets
    satisfy it without being totally ordered. `>` needs no declaration, since Python
    evaluates `a > b` as `b < a` when `a` has no `__gt__`.

    Hand-written classes meant to satisfy this should inherit from it, so that removing
    their `__lt__` is an error. Dataclasses declare `order=True` instead and satisfy it
    structurally: mypy rejects inheriting this alongside `order=True`.
    """

    @abstractmethod
    # Any rather than Self, so that mutually comparable types like int and float fit.
    def __lt__(self, other: Any, /) -> bool: ...
