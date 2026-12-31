from __future__ import annotations

import dataclasses as dc
from functools import cached_property

from javhar_util.timeseries.core.provisional_strategy import ProvisionalStrategy
from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.core.timeseries_value import TimeSeriesValue
from javhar_util.timeseries.core.window_series import WindowSeries


@dc.dataclass(frozen=True)
class ProvisionalSeries[TSV: TimeSeriesValue]:
    """
    A `WindowSeries` whose still-provisional tail is estimated by `algorithm`, replacing
    the values found there.
    """

    column: WindowSeries[TSV]
    algorithm: ProvisionalStrategy[TSV]

    @cached_property
    def provisional(self) -> TimeSeries[TSV]:
        "`algorithm`'s estimate for each of `column.provisional`'s dates."
        estimate = self.algorithm(self.column)
        expected = self.column.provisional.dates
        if estimate.dates != expected:
            raise ValueError(
                "algorithm must estimate exactly the column's provisional dates: "
                f"expected {len(expected)} dates, got {len(estimate.dates)}"
            )
        return estimate

    @property
    def combined(self) -> TimeSeries[TSV]:
        """
        `column.established` followed by `provisional`, concatenated into one series
        spanning every date.
        """
        return _concatenated(self.column.established, self.provisional)

    @property
    def provisional_with_last_established(self) -> TimeSeries[TSV]:
        """
        `provisional`, preceded by the last established date and its value -- so a
        plotted provisional tail joins up with the established line.
        """
        cutoff = self.column.last_established_date
        return _concatenated(self.column.values.slice(cutoff, cutoff), self.provisional)


def _concatenated[TSV: TimeSeriesValue](
    head: TimeSeries[TSV], tail: TimeSeries[TSV]
) -> TimeSeries[TSV]:
    return TimeSeries.of_raw(
        dates=[*head.dates, *tail.dates],
        raw_values=[*head.as_float.values, *tail.as_float.values],
        value_type=head.value_type,
    )
