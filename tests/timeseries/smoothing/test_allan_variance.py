import pytest

from javhar_util.timeseries.smoothing.allan_variance import AllanVariance


def test_rejects_a_non_positive_tau() -> None:
    with pytest.raises(ValueError, match="tau_days"):
        AllanVariance(tau_days=0, variance=1.0, num_pairs=1)


@pytest.mark.parametrize("variance", [-1.0, float("nan")])
def test_rejects_a_variance_that_is_not_at_least_zero(variance: float) -> None:
    with pytest.raises(ValueError, match="variance"):
        AllanVariance(tau_days=1, variance=variance, num_pairs=1)


def test_rejects_an_estimate_from_no_pairs() -> None:
    with pytest.raises(ValueError, match="num_pairs"):
        AllanVariance(tau_days=1, variance=1.0, num_pairs=0)
