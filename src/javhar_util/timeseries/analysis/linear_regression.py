from __future__ import annotations

import dataclasses as dc
import statistics

from javhar_util.timeseries.analysis.paired_values import PairedValues
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class LinearRegression:
    """
    An affine map `y ≈ bias + slope * x`, fit by ordinary least squares over the dates
    where both series have a real value. `apply` maps any `TimeSeries[float]` through
    that same map, onto `y`'s scale.

    `residual_variance` is the mean squared residual of the fit: `0` for a perfect fit,
    and up to `Var(y)` for an `x` that carries no information about `y`.
    """

    bias: float
    slope: float
    residual_variance: float

    def __post_init__(self) -> None:
        if self.residual_variance < 0:
            raise ValueError(
                f"residual_variance must be >= 0, got {self.residual_variance}"
            )

    @classmethod
    def fit(cls, x: TimeSeries[float], y: TimeSeries[float]) -> LinearRegression:
        """
        Raises a `ValueError` on fewer than two dates where both have a real value, or
        when `x` is constant over them.
        """
        pairs = PairedValues(x, y)
        slope, bias = statistics.linear_regression(pairs.xs, pairs.ys)
        residual_variance = statistics.fmean(
            (y - (bias + slope * x)) ** 2 for x, y in zip(pairs.xs, pairs.ys)
        )
        return cls(bias=bias, slope=slope, residual_variance=residual_variance)

    @property
    def weight(self) -> float:
        """
        Inverse-variance weight for combining several mapped series: a near-useless `x`
        gets a near-zero weight, whatever its slope.
        """
        if self.residual_variance == 0:
            raise ValueError("a perfect fit has no finite inverse-variance weight")
        return 1 / self.residual_variance

    def apply(self, series: TimeSeries[float]) -> TimeSeries[float]:
        "`series` mapped through `bias + slope * value`; `None` stays `None`."
        return series.times(self.slope).plus(self.bias)
