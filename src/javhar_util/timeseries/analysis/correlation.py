from __future__ import annotations

import statistics

from javhar_util.timeseries.analysis.paired_values import PairedValues
from javhar_util.timeseries.core.timeseries import TimeSeries


def correlation(x: TimeSeries[float], y: TimeSeries[float]) -> float:
    """
    Pearson correlation coefficient between `x` and `y`, over the dates where both have a
    real value: `+1` for a perfect increasing linear relationship, `-1` for a perfect
    decreasing one, `0` for no linear relationship. Raises a `ValueError` on fewer than
    two such dates, or when either series is constant over them.
    """
    pairs = PairedValues(x, y)
    return statistics.correlation(pairs.xs, pairs.ys)
