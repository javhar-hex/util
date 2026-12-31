from __future__ import annotations

import dataclasses as dc


@dc.dataclass(frozen=True)
class AllanVariance:
    """
    The Allan variance of a daily series at one averaging period `tau_days`: how much the
    mean over `tau_days` days differs from the mean over the next `tau_days` days, as
    half the mean squared difference. It is estimated from `num_pairs` such pairs of
    windows, and is in the square of the series' own unit.
    """

    tau_days: int
    variance: float
    num_pairs: int

    def __post_init__(self) -> None:
        if self.tau_days < 1:
            raise ValueError(f"tau_days must be >= 1, got {self.tau_days}")
        if not self.variance >= 0:
            raise ValueError(f"variance must be >= 0, got {self.variance}")
        if self.num_pairs < 1:
            raise ValueError(f"num_pairs must be >= 1, got {self.num_pairs}")
