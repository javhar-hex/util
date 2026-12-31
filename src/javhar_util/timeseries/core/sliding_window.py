from __future__ import annotations

import dataclasses as dc
from typing import Self


@dc.dataclass(frozen=True, slots=True)
class SlidingWindow:
    """
    A centered window over a daily series:
    * `radius`: how many calendar days it reaches either side of its center date;
    * `min_num_obs`: how many observed values it needs. A window with fewer has no result.

    The factories default `min_num_obs` to a majority of the window's days.
    """

    radius: int
    min_num_obs: int

    def __post_init__(self) -> None:
        if self.radius < 0:
            raise ValueError(f"radius must be >= 0, got {self.radius}")
        if not 1 <= self.min_num_obs <= self.width:
            raise ValueError(
                f"min_num_obs must be in [1, {self.width}], got {self.min_num_obs}"
            )

    @classmethod
    def of_radius(cls, radius: int, min_num_obs: int | None = None) -> Self:
        return cls(
            radius=radius,
            min_num_obs=radius + 1 if min_num_obs is None else min_num_obs,
        )

    @classmethod
    def of_width(cls, width: int, min_num_obs: int | None = None) -> Self:
        "`width` is the full window width in days, and must be odd."
        if width < 1 or width % 2 == 0:
            raise ValueError(f"width must be an odd number >= 1, got {width}")
        return cls.of_radius(radius=width // 2, min_num_obs=min_num_obs)

    @property
    def width(self) -> int:
        "The full window width in days, center date included."
        return 2 * self.radius + 1
