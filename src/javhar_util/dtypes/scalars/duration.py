from __future__ import annotations

import dataclasses as dc
import enum
from typing import Self

from javhar_util.dtypes.scalars.floatable import Floatable


@dc.dataclass(frozen=True, order=True, slots=True)
class Duration(Floatable):
    "A span of time, possibly negative. `float(duration)` is in seconds, its SI unit."

    _seconds: float

    @classmethod
    def of(cls, value: float, unit: DurationUnit) -> Self:
        return cls(value * unit.value)

    @classmethod
    def of_raw(cls, raw: float) -> Self:
        return cls(raw)

    def __float__(self) -> float:
        return self._seconds

    @property
    def hours(self) -> float:
        return self._seconds / HOURS.value

    @property
    def hours_minutes(self) -> str:
        "Rendered as 'H:MM' or '-H:MM', rounded to the nearest minute."
        total_minutes = round(self._seconds / MINUTES.value)
        hours, minutes = divmod(abs(total_minutes), 60)
        sign = "-" if total_minutes < 0 else ""
        return f"{sign}{hours}:{minutes:02d}"


class DurationUnit(enum.Enum):
    "A unit of time; its value is its length in seconds."

    HOURS = 3600.0
    MINUTES = 60.0
    SECONDS = 1.0


HOURS = DurationUnit.HOURS
MINUTES = DurationUnit.MINUTES
SECONDS = DurationUnit.SECONDS
