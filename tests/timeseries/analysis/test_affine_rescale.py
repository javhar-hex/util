import datetime as dt

import pytest

from javhar_util.dtypes.interval import Interval
from javhar_util.timeseries.analysis.affine_rescale import AffineRescale
from javhar_util.timeseries.core.timeseries import TimeSeries

_D0 = dt.date(2024, 1, 1)


def _dates(n: int) -> list[dt.date]:
    return [_D0 + dt.timedelta(days=i) for i in range(n)]


def test_of_fits_the_affine_map_from_the_references_own_min_and_max() -> None:
    reference = TimeSeries.of(dates=_dates(4), values=[10.0, 20.0, 30.0, 40.0])

    rescale = AffineRescale.of(reference, target=Interval(0.0, 1.0))

    assert rescale.source.min == pytest.approx(10.0)
    assert rescale.source.max == pytest.approx(40.0)
    assert rescale.slope == pytest.approx(1 / 30)
    assert rescale.bias == pytest.approx(-1 / 3)


def test_of_ignores_none_when_finding_the_range() -> None:
    reference = TimeSeries.of(dates=_dates(4), values=[None, 20.0, 30.0, None])

    rescale = AffineRescale.of(reference, target=Interval(0.0, 1.0))

    assert rescale.source.min == pytest.approx(20.0)
    assert rescale.source.max == pytest.approx(30.0)


def test_of_rejects_a_reference_with_no_real_values() -> None:
    reference: TimeSeries[float] = TimeSeries.of(
        dates=_dates(3), values=[None, None, None]
    )

    with pytest.raises(ValueError):
        AffineRescale.of(reference, target=Interval(0.0, 1.0))


def test_apply_maps_the_fitted_range_exactly_onto_the_target_range() -> None:
    reference = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])
    rescale = AffineRescale.of(reference, target=Interval(0.0, 1.0))

    result = rescale.apply(reference)

    assert list(result.values) == [pytest.approx(v) for v in [0.0, 0.5, 1.0]]


def test_apply_supports_a_non_zero_one_target_range() -> None:
    reference = TimeSeries.of(dates=_dates(3), values=[10.0, 20.0, 30.0])
    rescale = AffineRescale.of(reference, target=Interval(-1.0, 1.0))

    result = rescale.apply(reference)

    assert list(result.values) == [pytest.approx(v) for v in [-1.0, 0.0, 1.0]]


def test_apply_to_a_different_series_can_fall_outside_the_target_range() -> None:
    reference = TimeSeries.of(dates=_dates(2), values=[10.0, 20.0])
    rescale = AffineRescale.of(reference, target=Interval(0.0, 1.0))
    full_history = TimeSeries.of(dates=_dates(3), values=[0.0, 10.0, 20.0])

    result = rescale.apply(full_history)

    assert list(result.values) == [pytest.approx(v) for v in [-1.0, 0.0, 1.0]]


def test_apply_preserves_none() -> None:
    reference = TimeSeries.of(dates=_dates(2), values=[10.0, 20.0])
    rescale = AffineRescale.of(reference, target=Interval(0.0, 1.0))
    series = TimeSeries.of(dates=_dates(3), values=[10.0, None, 20.0])

    assert list(rescale.apply(series).values) == [0.0, None, 1.0]


def test_rejects_a_source_without_any_width() -> None:
    with pytest.raises(ValueError):
        AffineRescale(source=Interval(5.0, 5.0), target=Interval(0.0, 1.0))


def test_rejects_a_target_without_any_width() -> None:
    with pytest.raises(ValueError):
        AffineRescale(source=Interval(0.0, 1.0), target=Interval(1.0, 1.0))
