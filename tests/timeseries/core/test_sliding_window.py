import pytest

from javhar_util.timeseries.core.sliding_window import SlidingWindow


def test_width_is_twice_the_radius_plus_one() -> None:
    assert SlidingWindow(radius=1, min_num_obs=1).width == 3
    assert SlidingWindow(radius=3, min_num_obs=1).width == 7
    assert SlidingWindow(radius=17, min_num_obs=1).width == 35


def test_accepts_a_zero_radius_as_the_no_smoothing_case() -> None:
    assert SlidingWindow(radius=0, min_num_obs=1).width == 1


def test_rejects_a_negative_radius() -> None:
    with pytest.raises(ValueError):
        SlidingWindow(radius=-1, min_num_obs=1)


def test_rejects_non_positive_min_num_obs() -> None:
    with pytest.raises(ValueError):
        SlidingWindow(radius=1, min_num_obs=0)


def test_rejects_min_num_obs_above_the_width() -> None:
    assert SlidingWindow(radius=1, min_num_obs=3).min_num_obs == 3
    with pytest.raises(ValueError):
        SlidingWindow(radius=1, min_num_obs=4)


def test_of_radius_defaults_min_num_obs_to_radius_plus_one() -> None:
    assert SlidingWindow.of_radius(radius=3).min_num_obs == 4


def test_of_radius_honors_an_explicit_min_num_obs() -> None:
    assert SlidingWindow.of_radius(radius=3, min_num_obs=1).min_num_obs == 1


def test_of_width_derives_radius_from_width() -> None:
    assert SlidingWindow.of_width(width=3).radius == 1
    assert SlidingWindow.of_width(width=7).radius == 3
    assert SlidingWindow.of_width(width=35).radius == 17


def test_of_width_defaults_min_num_obs_to_radius_plus_one() -> None:
    assert SlidingWindow.of_width(width=7).min_num_obs == 4


def test_of_width_honors_an_explicit_min_num_obs() -> None:
    assert SlidingWindow.of_width(width=7, min_num_obs=1).min_num_obs == 1


def test_of_width_rejects_an_even_width() -> None:
    with pytest.raises(ValueError):
        SlidingWindow.of_width(width=8)


def test_of_width_accepts_a_width_of_one() -> None:
    assert SlidingWindow.of_width(width=1).radius == 0


def test_of_width_rejects_a_width_below_one() -> None:
    with pytest.raises(ValueError):
        SlidingWindow.of_width(width=0)
    with pytest.raises(ValueError):
        SlidingWindow.of_width(width=-3)
