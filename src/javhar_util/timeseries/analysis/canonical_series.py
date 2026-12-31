from __future__ import annotations

import dataclasses as dc
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from functools import cached_property

from javhar_util.immutables import ZMap
from javhar_util.timeseries.analysis.linear_regression import LinearRegression
from javhar_util.timeseries.core.aggregation import mean_of
from javhar_util.timeseries.core.timeseries import TimeSeries


@dc.dataclass(frozen=True)
class CanonicalSeries:
    """
    A single `combined` series built from several noisy measurements of the same
    underlying quantity: each of `sources` is calibrated (bias + slope) onto the scale of
    `target` via `LinearRegression`, and then blended by inverse-variance weight.

    `target` itself joins the blend at `target_weight`, or not at all if that is `0`.
    """

    target: TimeSeries[float]
    sources: ZMap[str, TimeSeries[float]]
    target_weight: float

    def __post_init__(self) -> None:
        if self.target_weight < 0:
            raise ValueError(f"target_weight must be >= 0, got {self.target_weight}")

    @classmethod
    def of_consensus(
        cls, candidates: Mapping[str, TimeSeries[float]]
    ) -> CanonicalSeries:
        """
        The target is the plain average of `candidates` themselves, only on dates where
        every one of them has a real value: otherwise a single candidate could define
        the target alone, which would undermine its point as a joint consensus.
        """
        if len(candidates) < 2:
            raise ValueError(
                f"of_consensus requires at least 2 candidates, got {len(candidates)}"
            )
        target = mean_of(list(candidates.values()), require_all=True)
        return cls(target=target, sources=ZMap(candidates), target_weight=0)

    @classmethod
    def of_reference(
        cls,
        series: Mapping[str, TimeSeries[float]],
        reference_name: str,
        reference_weight: float,
    ) -> CanonicalSeries:
        """
        The target is `series[reference_name]`. It has no fit of its own to derive a
        weight from, so it joins the blend at `reference_weight`: the inverse of its
        noise variance, on its own scale.
        """
        if reference_name not in series:
            raise ValueError(f"{reference_name!r} not found in series")
        others = {name: s for name, s in series.items() if name != reference_name}
        return cls(
            target=series[reference_name],
            sources=ZMap(others),
            target_weight=reference_weight,
        )

    @classmethod
    def of_partial_reference(
        cls, series: Mapping[str, TimeSeries[float]], reference_names: AbstractSet[str]
    ) -> CanonicalSeries:
        """
        The target is the consensus of just `reference_names`, more than one but not all
        of `series`. Every series, including those, is calibrated onto it and blended.
        """
        if len(reference_names) <= 1:
            raise ValueError(
                f"of_partial_reference requires more than 1 reference name, "
                f"got {len(reference_names)}"
            )
        missing = reference_names - series.keys()
        if missing:
            raise ValueError(f"reference_names not found in series: {sorted(missing)}")
        if reference_names == series.keys():
            raise ValueError(
                "reference_names covers all of series; use of_consensus instead"
            )
        references = {name: s for name, s in series.items() if name in reference_names}
        return dc.replace(cls.of_consensus(references), sources=ZMap(series))

    @cached_property
    def regressions(self) -> ZMap[str, LinearRegression]:
        "The fit of each of `sources` onto `target`."
        return ZMap(
            {
                name: LinearRegression.fit(x=source, y=self.target)
                for name, source in self.sources.items()
            }
        )

    @cached_property
    def combined(self) -> TimeSeries[float]:
        "On each date, the weighted mean of whichever series have a real value there."
        fits = self.regressions
        blend = [fits[name].apply(source) for name, source in self.sources.items()]
        weights = [fits[name].weight for name in self.sources]
        if self.target_weight > 0:
            blend.append(self.target)
            weights.append(self.target_weight)
        return mean_of(blend, weights=weights, require_all=False)
