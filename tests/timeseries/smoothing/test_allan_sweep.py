import datetime as dt

import pytest

from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.smoothing.allan_minima import allan_minima
from javhar_util.timeseries.smoothing.allan_sweep import AllanSweep

_D0 = dt.date(2024, 1, 1)
_REFERENCE_DATA = [
    79.7,
    80.6,
    79.9,
    79.8,
    79.3,
    80.0,
    81.4,
    80.8,
    81.4,
    80.7,
    80.9,
    80.7,
    78.9,
    81.5,
    81.2,
    81.2,
    79.1,
    79.1,
    80.0,
    80.5,
]
_REFERENCE_VARIANCES = [
    0.5489473684210532,
    0.4898529411764727,
    0.3761111111111126,
    0.2562500000000015,
    0.18420000000000156,
]


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def _alternating(n: int) -> TimeSeries[float]:
    "0, 2, 0, 2, ...: noise that every even averaging period cancels."
    return TimeSeries.of(_dates(n), [2.0 * (i % 2) for i in range(n)])


def test_results_hold_the_allan_variance_at_every_tau() -> None:
    results = AllanSweep(_alternating(6), range(1, 4), min_pairs=1).results

    assert [result.tau_days for result in results] == [1, 2, 3]
    assert [result.num_pairs for result in results] == [5, 3, 1]
    # 3-day means 2/3 and 4/3: (2/3)**2 / 2 = 2/9.
    assert [result.variance for result in results] == pytest.approx([2.0, 0.0, 2 / 9])


def test_results_compare_windows_starting_on_every_day() -> None:
    # 2-day means 0, 0.5, 2, 1.5, 0 give differences 2, 1, -2: (4 + 1 + 4) / 3 / 2 = 1.5.
    series = TimeSeries.of(_dates(6), [0.0, 0.0, 1.0, 3.0, 0.0, 0.0])

    (result,) = AllanSweep(series, range(2, 3), min_pairs=1).results

    assert result.num_pairs == 3
    assert result.variance == pytest.approx(1.5)


def test_results_match_a_published_implementation() -> None:
    "Expected values are the square of `allantools.oadev` (2024.06) on the same data."
    series = TimeSeries.of(_dates(len(_REFERENCE_DATA)), _REFERENCE_DATA)

    results = AllanSweep(series, range(1, 6), min_pairs=1).results

    assert [result.variance for result in results] == pytest.approx(_REFERENCE_VARIANCES)


def test_results_skip_a_tau_with_too_few_pairs() -> None:
    results = AllanSweep(_alternating(6), range(1, 100), min_pairs=2).results

    assert [result.tau_days for result in results] == [1, 2]


def test_results_only_cover_the_requested_taus() -> None:
    results = AllanSweep(_alternating(100), range(7, 40, 14), min_pairs=1).results

    assert [result.tau_days for result in results] == [7, 21, 35]


def test_global_minimum_is_the_tau_that_cancels_the_noise() -> None:
    minimum = AllanSweep(_alternating(20), range(1, 4), min_pairs=1).global_minimum

    assert minimum is not None
    assert minimum.tau_days == 2


def test_local_minima_are_those_of_the_results() -> None:
    sweep = AllanSweep(_alternating(20), range(1, 6), min_pairs=1)

    assert sweep.local_minima(radius_days=1) == allan_minima(sweep.results, 1)
    assert [m.tau_days for m in sweep.local_minima(radius_days=1)] == [2, 4]


def test_a_series_without_any_value_has_no_results_or_minimum() -> None:
    series: TimeSeries[float] = TimeSeries.of(_dates(4), [None] * 4)
    sweep = AllanSweep(series, range(1, 3), min_pairs=1)

    assert list(sweep.results) == []
    assert sweep.global_minimum is None


@pytest.mark.parametrize("taus_days", [range(5), range(5, 0, -1)])
def test_rejects_taus_that_are_not_positive_and_ascending(taus_days: range) -> None:
    with pytest.raises(ValueError, match="taus_days"):
        AllanSweep(_alternating(6), taus_days, min_pairs=1)


def test_rejects_a_non_positive_min_pairs() -> None:
    with pytest.raises(ValueError, match="min_pairs"):
        AllanSweep(_alternating(6), range(1, 3), min_pairs=0)
