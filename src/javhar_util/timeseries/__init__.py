"""
Date-indexed series of a single value, and operations over them.

Split into three subpackages to keep dependencies flowing one way: `core` (`TimeSeries`,
`WindowSeries`, `SlidingWindow`) holds the value types themselves, with no dependencies
elsewhere in this package. `analysis` (`LinearRegression`, `CanonicalSeries`,
`LocalExtrema`) holds statistical methods built on top of `core` — regression, and
combining several series into one. `smoothing` (`AllanSweep`, `AllanVariance`) holds the
Allan-variance analysis of how much to smooth a series. `analysis` and `smoothing` may
each depend on `core` but not on each other, and `core` may depend on neither, per this
repo's package-DAG rule: nothing may depend upward past its own package boundary.
"""

from importlib.util import find_spec

if any(find_spec(name) is None for name in ("numpy", "polars")):
    raise ImportError("Install javhar-util[timeseries] to use this package.")
