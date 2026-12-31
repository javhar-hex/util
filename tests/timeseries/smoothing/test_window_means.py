import datetime as dt

import pytest

from javhar_util.timeseries.core.timeseries import TimeSeries
from javhar_util.timeseries.smoothing.window_means import WindowMeans

_D0 = dt.date(2024, 1, 1)


def _daily(*values: float | None) -> TimeSeries[float]:
    dates = [_D0 + dt.timedelta(days=i) for i in range(len(values))]
    return TimeSeries.of(dates, list(values))


def test_changes_compare_each_window_with_the_one_right_after_it() -> None:
    # 2-day means: 0, 0.5, 2, 1.5, 0
    means = WindowMeans(_daily(0.0, 0.0, 1.0, 3.0, 0.0, 0.0))

    assert list(means.changes(2)) == pytest.approx([2.0, 1.0, -2.0])


def test_a_missing_value_does_not_count_towards_its_windows_mean() -> None:
    # 2-day means: 1, 4, 5
    means = WindowMeans(_daily(1.0, None, 4.0, 6.0))

    assert list(means.changes(2)) == pytest.approx([4.0])


def test_a_window_without_any_value_is_left_out() -> None:
    means = WindowMeans(_daily(1.0, 2.0, None, 5.0, 7.0))

    assert list(means.changes(1)) == pytest.approx([1.0, 2.0])


def test_a_date_absent_from_the_series_counts_as_a_missing_value() -> None:
    dates = [_D0 + dt.timedelta(days=i) for i in (0, 1, 3, 4)]
    absent = TimeSeries.of(dates, [1.0, 2.0, 5.0, 7.0])
    missing = _daily(1.0, 2.0, None, 5.0, 7.0)

    for width in (1, 2):
        assert list(WindowMeans(absent).changes(width)) == list(
            WindowMeans(missing).changes(width)
        )


def test_windows_start_at_the_first_real_value_and_end_at_the_last() -> None:
    padded = WindowMeans(_daily(None, None, 0.0, 2.0, 0.0, 3.0, None))
    trimmed = WindowMeans(_daily(0.0, 2.0, 0.0, 3.0))

    assert list(padded.changes(2)) == list(trimmed.changes(2))


@pytest.mark.parametrize("width", [2, 3, 4, 100])
def test_there_are_no_changes_without_room_for_two_windows(width: int) -> None:
    assert len(WindowMeans(_daily(1.0, 2.0, 3.0)).changes(width)) == 0


@pytest.mark.parametrize("values", [(), (None, None)])
def test_there_are_no_changes_without_any_value(values: tuple[None, ...]) -> None:
    assert len(WindowMeans(_daily(*values)).changes(1)) == 0


def test_rejects_a_non_positive_width() -> None:
    with pytest.raises(ValueError, match="width_days"):
        WindowMeans(_daily(1.0, 2.0)).changes(0)
