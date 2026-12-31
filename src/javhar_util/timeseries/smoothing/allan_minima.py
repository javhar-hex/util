from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence

from javhar_util.immutables import ZVec
from javhar_util.timeseries.smoothing.allan_variance import AllanVariance


def allan_minima(
    results: Sequence[AllanVariance], radius_days: int
) -> ZVec[AllanVariance]:
    """
    Those of `results`, ascending by `tau_days`, whose variance is the lowest among all
    within `radius_days` of them.

    One within `radius_days` of the last result qualifies only if it is the global
    minimum: the curve might keep falling past where the results stop. The first results
    need no such rule, since no shorter period could undercut them.
    """
    if radius_days < 1:
        raise ValueError(f"radius_days must be >= 1, got {radius_days}")
    if not results:
        return ZVec([])
    taus = [result.tau_days for result in results]
    variances = [result.variance for result in results]
    global_minimum = min(variances)

    def is_minimum(tau: int, variance: float) -> bool:
        if tau + radius_days > taus[-1]:
            return variance == global_minimum
        start = bisect_left(taus, tau - radius_days)
        stop = bisect_right(taus, tau + radius_days)
        return variance == min(variances[start:stop])

    return ZVec(r for r in results if is_minimum(r.tau_days, r.variance))
