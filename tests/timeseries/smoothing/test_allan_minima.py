import random

import pytest

from javhar_util.timeseries.smoothing.allan_minima import allan_minima
from javhar_util.timeseries.smoothing.allan_variance import AllanVariance


def _av(tau_days: int, variance: float) -> AllanVariance:
    return AllanVariance(tau_days=tau_days, variance=variance, num_pairs=10)


def _curve(variances: dict[int, float]) -> list[AllanVariance]:
    return [_av(tau, variance) for tau, variance in sorted(variances.items())]


def _brute_force_minima_taus(variances: dict[int, float], radius: int) -> list[int]:
    "`local_minima`'s definition, taken literally: quadratic, but obviously correct."
    highest_tau = max(variances)
    global_minimum = min(variances.values())
    return [
        tau
        for tau, variance in sorted(variances.items())
        if variance == global_minimum
        or (
            tau + radius <= highest_tau
            and variance
            == min(v for t, v in variances.items() if abs(t - tau) <= radius)
        )
    ]


def test_finds_the_single_minimum_of_a_simple_trough() -> None:
    curve = _curve({1: 5.0, 2: 3.0, 3: 1.0, 4: 2.0, 5: 4.0})

    minima = allan_minima(curve, radius_days=2)

    assert [m.tau_days for m in minima] == [3]


def test_ignores_a_small_wobble_the_radius_smooths_over() -> None:
    # A small dip at tau=4, then a real, lower trough at tau=6 -- a wide-enough
    # radius should see past the wobble and report only the real one (a too-narrow
    # radius, tested separately, can't). Padded to tau=9 so tau=6 (radius=3) has a
    # full window on the right ([3, 9]).
    curve = _curve(
        {
            1: 5.0,
            2: 4.5,
            3: 4.0,
            4: 3.0,
            5: 3.5,
            6: 1.0,
            7: 1.2,
            8: 3.0,
            9: 5.0,
        }
    )

    minima = allan_minima(curve, radius_days=3)

    assert [m.tau_days for m in minima] == [6]


def test_too_narrow_a_radius_still_catches_the_wobble() -> None:
    curve = _curve(
        {
            1: 5.0,
            2: 4.5,
            3: 4.0,
            4: 3.0,
            5: 3.5,
            6: 1.0,
            7: 1.2,
            8: 3.0,
            9: 5.0,
        }
    )

    minima = allan_minima(curve, radius_days=1)

    assert [m.tau_days for m in minima] == [4, 6]


def test_finds_multiple_local_minima() -> None:
    # Two separate troughs, far enough apart that neither's window reaches the
    # other, and both far enough from the curve's right end (tau 10) to have a full
    # radius=2 window. tau=1 starts slightly higher, so its own (left-truncated)
    # window doesn't make it a plateau minimum.
    curve = _curve(
        {
            1: 9.5,
            2: 9.0,
            3: 9.0,
            4: 1.0,
            5: 9.0,
            6: 9.0,
            7: 9.0,
            8: 1.0,
            9: 9.0,
            10: 9.0,
        }
    )

    minima = allan_minima(curve, radius_days=2)

    assert [m.tau_days for m in minima] == [4, 8]


def test_a_boundary_point_that_is_the_global_minimum_is_still_reported() -> None:
    # A monotonically decreasing curve never gets a full window at tau=5 (the
    # curve just stops there), but it's still the single lowest variance in the
    # whole curve -- strong enough evidence to report despite the truncated window.
    curve = _curve({1: 5.0, 2: 4.0, 3: 3.0, 4: 2.0, 5: 1.0})

    minima = allan_minima(curve, radius_days=1)

    assert [m.tau_days for m in minima] == [5]


def test_a_boundary_dip_that_is_not_the_global_minimum_is_excluded() -> None:
    # tau=6 dips relative to its own truncated (one-sided) window, but the true,
    # lower, full-window minimum is at tau=3 -- tau=6's dip is exactly the kind of
    # boundary artifact that should stay excluded, since it isn't the global min.
    curve = _curve({1: 5.0, 2: 4.5, 3: 1.0, 4: 3.0, 5: 3.5, 6: 3.2})

    minima = allan_minima(curve, radius_days=1)

    assert [m.tau_days for m in minima] == [3]


def test_a_dip_near_the_left_end_is_reported_even_if_not_the_global_minimum() -> None:
    # tau=2's window is cut short on the left, but the curve starts at tau=1 --
    # there's nothing further left that could undercut it, so its truncated window
    # is the whole story. The deeper trough at tau=6 doesn't disqualify it.
    curve = _curve({1: 5.0, 2: 2.0, 3: 4.0, 4: 5.0, 5: 5.0, 6: 1.0, 7: 5.0, 8: 5.0})

    minima = allan_minima(curve, radius_days=2)

    assert [m.tau_days for m in minima] == [2, 6]


def test_ties_for_the_global_minimum_at_both_boundaries_are_all_reported() -> None:
    curve = _curve({1: 1.0, 2: 1.0, 3: 5.0, 4: 5.0, 5: 1.0, 6: 1.0})

    minima = allan_minima(curve, radius_days=1)

    assert [m.tau_days for m in minima] == [1, 2, 5, 6]


def test_a_flat_plateau_counts_every_point_as_a_minimum() -> None:
    # Padded to taus 1..7 so the plateau (3, 4, 5) each has a full radius=2 window.
    curve = _curve({1: 9.0, 2: 5.0, 3: 1.0, 4: 1.0, 5: 1.0, 6: 5.0, 7: 9.0})

    minima = allan_minima(curve, radius_days=2)

    assert [m.tau_days for m in minima] == [3, 4, 5]


def test_radius_only_considers_taus_actually_present() -> None:
    # tau=5's radius=2 window ([3, 7]) has no neighbor at 4 or 6 (missing), so it's
    # trivially its own minimum regardless of the gap. taus 1 and 2 descend into it,
    # so their own (left-truncated) windows don't make either a minimum.
    curve = _curve({1: 9.5, 2: 9.25, 3: 9.0, 5: 1.0, 7: 9.0, 8: 9.0, 9: 9.0})

    minima = allan_minima(curve, radius_days=2)

    assert [m.tau_days for m in minima] == [5]


def test_a_single_entry_curve_is_its_own_minimum() -> None:
    # No windowed candidate can ever have a full window here, but a lone point is
    # trivially the curve's global minimum, so it's still reported.
    curve = _curve({5: 3.0})

    minima = allan_minima(curve, radius_days=14)

    assert [m.tau_days for m in minima] == [5]


def test_empty_curve_has_no_minima() -> None:
    curve = _curve({})

    assert list(allan_minima(curve, radius_days=14)) == []


def test_rejects_a_non_positive_radius() -> None:
    curve = _curve({1: 1.0})
    with pytest.raises(ValueError):
        allan_minima(curve, radius_days=0)


@pytest.mark.parametrize("seed", range(50))
def test_matches_a_brute_force_reference_on_random_curves(seed: int) -> None:
    "Random gaps, and variances drawn from a tiny range so ties (plateaus) are common."
    rng = random.Random(seed)
    taus = rng.sample(range(1, 200), k=rng.randint(1, 120))
    variances = {tau: float(rng.randint(0, 6)) for tau in taus}
    radius = rng.randint(1, 15)

    minima = allan_minima(_curve(variances), radius_days=radius)

    assert [m.tau_days for m in minima] == _brute_force_minima_taus(variances, radius)
