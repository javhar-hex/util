from javhar_util.dtypes.scalars.duration import HOURS, MINUTES, SECONDS, Duration


def test_of_converts_to_hours() -> None:
    assert Duration.of(2, HOURS).hours == 2.0
    assert Duration.of(90, MINUTES).hours == 1.5
    assert Duration.of(3600, SECONDS).hours == 1.0


def test_float_returns_seconds() -> None:
    assert float(Duration.of(2, HOURS)) == 7200.0
    assert float(Duration.of(90, MINUTES)) == 5400.0
    assert float(Duration.of(3600, SECONDS)) == 3600.0


def test_float_and_of_raw_round_trip() -> None:
    duration = Duration.of(7.5, HOURS)
    assert Duration.of_raw(float(duration)).hours == duration.hours


def test_hours_minutes_formats_as_h_mm() -> None:
    assert Duration.of(5 + 39 / 60, HOURS).hours_minutes == "5:39"
    assert Duration.of(90, MINUTES).hours_minutes == "1:30"


def test_hours_minutes_pads_a_single_digit_minute() -> None:
    assert Duration.of(5, HOURS).hours_minutes == "5:00"
    assert Duration.of(305, MINUTES).hours_minutes == "5:05"


def test_hours_minutes_rounds_to_the_nearest_minute() -> None:
    assert Duration.of(29, SECONDS).hours_minutes == "0:00"
    assert Duration.of(31, SECONDS).hours_minutes == "0:01"


def test_hours_minutes_of_a_negative_duration() -> None:
    assert Duration.of(-90, MINUTES).hours_minutes == "-1:30"
    assert Duration.of(-20, SECONDS).hours_minutes == "0:00"


def test_ordering_ignores_the_unit() -> None:
    assert Duration.of(90, MINUTES) < Duration.of(2, HOURS)
    assert Duration.of(3600, SECONDS) == Duration.of(1, HOURS)
