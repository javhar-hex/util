from __future__ import annotations

import dataclasses as dc

from javhar_util.dtypes.supports_less_than import SupportsLessThan


@dc.dataclass(frozen=True, slots=True)
class Interval[T: SupportsLessThan]:
    """
    A closed range [min, max] over any orderable type. `min` may equal `max`, a
    single-point interval.
    """

    min: T
    max: T

    def __post_init__(self) -> None:
        # Not simply `if self.min > self.max`: that is always false when either is NaN, so
        # it would let NaN through.
        if not (self.min < self.max or self.min == self.max):
            raise ValueError(f"min ({self.min}) must be <= max ({self.max})")
