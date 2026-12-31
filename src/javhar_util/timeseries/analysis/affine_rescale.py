from __future__ import annotations

import dataclasses as dc

from javhar_util.dtypes.interval import Interval
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class AffineRescale:
    """
    The affine map that takes `source` onto `target`: for example, calibrating a metric
    so that its lowest value over some reference window reads as 0 and its highest as 1.

    `apply` extends that map to any series, and doesn't clamp: values outside `source`
    land outside `target` by the same proportion.
    """

    source: Interval[float]
    target: Interval[float]

    def __post_init__(self) -> None:
        for name, interval in (("source", self.source), ("target", self.target)):
            if interval.min == interval.max:
                raise ValueError(f"{name} must have a positive width, got {interval}")

    @classmethod
    def of(cls, reference: TimeSeries[float], target: Interval[float]) -> AffineRescale:
        "The map that takes `reference`'s own observed [min, max] onto `target`."
        values = [value for value in reference.values if value is not None]
        if not values:
            raise ValueError("reference has no real values to take a range from")
        return cls(source=Interval(min(values), max(values)), target=target)

    @property
    def slope(self) -> float:
        return (self.target.max - self.target.min) / (self.source.max - self.source.min)

    @property
    def bias(self) -> float:
        return self.target.min - self.slope * self.source.min

    def apply(self, series: TimeSeries[float]) -> TimeSeries[float]:
        "`series` mapped through `bias + slope * value`; `None` stays `None`."
        return series.times(self.slope).plus(self.bias)
