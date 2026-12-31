import datetime as dt

import pytest

from javhar_util.immutables import ZMap
from javhar_util.timeseries.analysis.canonical_series import CanonicalSeries
from javhar_util.timeseries.analysis.linear_regression import LinearRegression
from javhar_util.timeseries.core.aggregation import mean_of
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_of_consensus_matches_manual_composition() -> None:
    dates = _dates(5)
    a = TimeSeries.of(dates, [10.0, 20.0, 30.0, 40.0, 50.0])
    b = TimeSeries.of(dates, [12.0, 18.0, 33.0, 38.0, 52.0])

    result = CanonicalSeries.of_consensus({"a": a, "b": b})

    target = mean_of([a, b], require_all=True)
    expected_reg_a = LinearRegression.fit(x=a, y=target)
    expected_reg_b = LinearRegression.fit(x=b, y=target)
    expected_combined = mean_of(
        [expected_reg_a.apply(a), expected_reg_b.apply(b)],
        weights=[expected_reg_a.weight, expected_reg_b.weight],
        require_all=False,
    )

    assert isinstance(result.regressions, ZMap)
    assert result.regressions["a"] == expected_reg_a
    assert result.regressions["b"] == expected_reg_b
    assert list(result.combined.values) == list(expected_combined.values)
    assert list(result.combined.dates) == dates


def test_of_consensus_target_needs_every_candidate() -> None:
    # If the target were built with require_all=False instead of True, the
    # fit would use a different, less trustworthy target on partial-coverage
    # days -- a single candidate could define it alone.
    dates = _dates(4)
    a = TimeSeries.of(dates, [10.0, None, 30.0, 25.0])
    b = TimeSeries.of(dates, [12.0, 18.0, 28.0, 35.0])

    result = CanonicalSeries.of_consensus({"a": a, "b": b})

    correct_target = mean_of([a, b], require_all=True)
    assert correct_target.values[1] is None
    expected_reg_a = LinearRegression.fit(x=a, y=correct_target)
    expected_reg_b = LinearRegression.fit(x=b, y=correct_target)
    assert result.regressions["a"] == expected_reg_a
    assert result.regressions["b"] == expected_reg_b


def test_of_consensus_fills_a_gap_from_whichever_candidate_is_present() -> None:
    dates = _dates(5)
    a = TimeSeries.of(dates, [10.0, 20.0, None, 40.0, 50.0])
    b = TimeSeries.of(dates, [12.0, 18.0, 33.0, 38.0, 52.0])

    result = CanonicalSeries.of_consensus({"a": a, "b": b})

    target = mean_of([a, b], require_all=True)
    expected_reg_a = LinearRegression.fit(x=a, y=target)
    expected_reg_b = LinearRegression.fit(x=b, y=target)

    assert expected_reg_a.apply(a).values[2] is None
    calibrated_b_at_gap = expected_reg_b.apply(b).values[2]
    assert calibrated_b_at_gap is not None
    assert result.combined.values[2] == calibrated_b_at_gap


def test_of_consensus_requires_at_least_two_candidates() -> None:
    a = TimeSeries.of(_dates(3), [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        CanonicalSeries.of_consensus({"a": a})


def test_of_reference_includes_the_reference_at_its_own_weight() -> None:
    dates = _dates(5)
    reference = TimeSeries.of(dates, [1.0, 2.0, 3.0, 4.0, 5.0])
    other = TimeSeries.of(dates, [2.1, 3.9, 6.2, 7.8, 10.1])

    result = CanonicalSeries.of_reference(
        {"ref": reference, "other": other}, "ref", reference_weight=2.0
    )

    expected_reg = LinearRegression.fit(x=other, y=reference)
    expected_combined = mean_of(
        [reference, expected_reg.apply(other)],
        weights=[2.0, expected_reg.weight],
        require_all=False,
    )
    assert "ref" not in result.regressions
    assert result.regressions["other"] == expected_reg
    assert list(result.combined.values) == list(expected_combined.values)


def test_of_reference_blends_multiple_others_by_inverse_variance_weight() -> None:
    dates = _dates(6)
    reference = TimeSeries.of(dates, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    tight = TimeSeries.of(dates, [1.1, 2.0, 2.9, 4.1, 5.0, 5.9])
    loose = TimeSeries.of(dates, [-2.0, 5.0, 0.0, 9.0, 1.0, 10.0])

    result = CanonicalSeries.of_reference(
        {"ref": reference, "tight": tight, "loose": loose}, "ref", reference_weight=1.0
    )

    assert result.regressions["tight"].weight > result.regressions["loose"].weight


def test_of_reference_rejects_a_reference_name_not_in_series() -> None:
    dates = _dates(3)
    other = TimeSeries.of(dates, [1.0, 2.0, 3.0])
    with pytest.raises(ValueError):
        CanonicalSeries.of_reference({"other": other}, "ref", reference_weight=1.0)


def test_of_partial_reference_regresses_its_own_members_too() -> None:
    # reference_names = {"a", "b"} (more than one, less than all three): the
    # target is the mean of just a and b, but every series -- including a
    # and b themselves -- gets a real fit against it, unlike the
    # single-reference case where the lone reference is a degenerate
    # self-fit.
    dates = _dates(5)
    a = TimeSeries.of(dates, [10.0, 20.0, 30.0, 40.0, 50.0])
    b = TimeSeries.of(dates, [12.0, 18.0, 33.0, 38.0, 52.0])
    c = TimeSeries.of(dates, [100.0, 150.0, 250.0, 300.0, 500.0])

    result = CanonicalSeries.of_partial_reference(
        {"a": a, "b": b, "c": c}, reference_names={"a", "b"}
    )

    target = mean_of([a, b], require_all=True)
    expected_reg_a = LinearRegression.fit(x=a, y=target)
    expected_reg_b = LinearRegression.fit(x=b, y=target)
    expected_reg_c = LinearRegression.fit(x=c, y=target)

    assert set(result.regressions.keys()) == {"a", "b", "c"}
    assert result.regressions["a"] == expected_reg_a
    assert result.regressions["b"] == expected_reg_b
    assert result.regressions["c"] == expected_reg_c


def test_of_partial_reference_rejects_zero_or_one_reference_names() -> None:
    dates = _dates(3)
    a = TimeSeries.of(dates, [1.0, 2.0, 3.0])
    b = TimeSeries.of(dates, [4.0, 5.0, 6.0])

    with pytest.raises(ValueError):
        CanonicalSeries.of_partial_reference({"a": a, "b": b}, reference_names=set())
    with pytest.raises(ValueError):
        CanonicalSeries.of_partial_reference({"a": a, "b": b}, reference_names={"a"})


def test_of_partial_reference_rejects_a_name_not_in_series() -> None:
    dates = _dates(3)
    a = TimeSeries.of(dates, [1.0, 2.0, 3.0])
    b = TimeSeries.of(dates, [4.0, 5.0, 6.0])

    with pytest.raises(ValueError):
        CanonicalSeries.of_partial_reference(
            {"a": a, "b": b}, reference_names={"a", "nope"}
        )


def test_of_partial_reference_rejects_covering_all_of_series() -> None:
    dates = _dates(3)
    a = TimeSeries.of(dates, [1.0, 2.0, 3.0])
    b = TimeSeries.of(dates, [4.0, 5.0, 6.0])

    with pytest.raises(ValueError):
        CanonicalSeries.of_partial_reference(
            {"a": a, "b": b}, reference_names={"a", "b"}
        )


def test_of_reference_with_nothing_to_blend_is_the_reference_itself() -> None:
    reference = TimeSeries.of(_dates(3), [1.0, 2.0, 4.0])

    result = CanonicalSeries.of_reference(
        {"ref": reference}, "ref", reference_weight=2.0
    )

    assert result.combined == reference


def test_rejects_a_negative_target_weight() -> None:
    a = TimeSeries.of(_dates(3), [1.0, 2.0, 4.0])

    with pytest.raises(ValueError, match="target_weight"):
        CanonicalSeries.of_reference({"a": a}, "a", reference_weight=-1.0)
