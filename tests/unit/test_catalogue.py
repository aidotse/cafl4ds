"""P1.3.0: the clip catalogue — info files, places, clocks, linked rides, missing values and the sun check."""

from __future__ import annotations

import json
import zipfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

from cafl4ds.data import catalogue as cat

CONFIGS = Path(__file__).resolve().parents[2] / "cafl4ds" / "configs"
NOON = 1_504_022_400_000  # 2017-08-29 16:00 UTC, noon in New York
NYC = cat.Place("nyc", (40.45, 40.95), (-74.30, -73.65), "America/New_York")
ISRAEL = cat.Place("israel", (29.4, 33.4), (34.2, 35.9), "Asia/Jerusalem")
PLACES = [NYC, ISRAEL]


def _epoch_ms(zone: str, *when: int) -> int:
    return int(datetime(*when, tzinfo=ZoneInfo(zone)).timestamp() * 1000)  # type: ignore[misc,arg-type]


def _track(start_ms: int, *, lat: float = 40.7, lon: float = -74.0, north_mps: float = 10.0) -> np.ndarray:
    seconds = np.arange(41, dtype=float)
    return np.stack(
        [start_ms + 1000 * seconds, lat + seconds * north_mps / 111_195, np.full(41, lon), np.full(41, north_mps)],
        axis=1,
    )


def _record(name: str, ride: str | None, split: str = "train", start_ms: int = NOON, **track: float) -> cat.InfoRecord:
    return cat.InfoRecord(name, split, ride, start_ms, _track(start_ms, **track))


def _info(ride: str, start_ms: int, fixes: list[tuple[int, float, float, float]]) -> bytes:
    motion = [{"x": 0.1, "y": 0.2, "z": 0.3, "timestamp": start_ms + i} for i in range(5)]
    locations = [{"timestamp": t, "latitude": a, "longitude": o, "speed": v, "course": 1.0} for t, a, o, v in fixes]
    return json.dumps(
        {"rideID": ride, "accelerometer": motion, "gyro": motion, "locations": locations, "startTime": start_ms}
    ).encode()


# ---- info files ----


def test_an_info_file_gives_its_ride_start_and_time_ordered_track() -> None:
    """The IMU arrays are dropped, the fixes sorted by time, and a negative speed read as invalid."""
    fixes = [(NOON + 2000, 40.2, -74.0, 3.0), (NOON, 40.0, -74.0, -1.0), (NOON + 1000, 40.1, -74.0, 2.0)]
    record = cat.parse_info("100k/val/abc-def.json", _info("r1", NOON, fixes))
    assert (record.name, record.split, record.ride, record.start_ms) == ("abc-def", "val", "r1", NOON)
    assert record.track is not None
    assert record.track[:, 1].tolist() == [40.0, 40.1, 40.2]
    assert np.isnan(record.track[0, 3])  # a negative speed marks an invalid one
    assert record.track[1:, 3].tolist() == [2.0, 3.0]


@pytest.mark.parametrize("data", [b"", b"\n"])
def test_an_empty_info_file_gives_a_record_without_values(data: bytes) -> None:
    """One train clip's info file is empty: it keeps its name and split, and nothing is made up for the rest."""
    record = cat.parse_info("100k/train/a-b.json", data)
    assert (record.name, record.split) == ("a-b", "train")
    assert (record.ride, record.start_ms, record.track) == (None, None, None)


# ---- the sun and the clock ----


@pytest.mark.parametrize(
    ("lat", "lon", "zone", "when"),
    [
        (40.71, -74.01, "America/New_York", (2017, 3, 20, 19, 8)),  # almanac sunsets, on the local clock
        (40.71, -74.01, "America/New_York", (2017, 6, 21, 20, 31)),
        (40.71, -74.01, "America/New_York", (2017, 12, 21, 16, 32)),
    ],
)
def test_the_sun_is_at_the_horizon_at_almanac_sunsets(lat: float, lon: float, zone: str, when: tuple[int, ...]) -> None:
    """New York's published sunsets, read on the local clock, put the sun at the horizon: position and zone agree."""
    # Sunset is a geometric elevation of -0.833 degrees; a minute moves the sun by about 0.2.
    assert cat.sun_elevation(lat, lon, _epoch_ms(zone, *when) / 1000) == pytest.approx(-0.833, abs=0.3)


def test_the_sun_stands_overhead_on_the_equator_at_an_equinox_noon() -> None:
    """At an equinox the noon sun is overhead at (0, 0) and underfoot on the other side."""
    noon = datetime(2017, 3, 20, 12, 7, tzinfo=ZoneInfo("UTC")).timestamp()  # the equation of time is +7 minutes
    assert cat.sun_elevation(0.0, 0.0, noon) > 89.5
    assert cat.sun_elevation(0.0, 180.0, noon) < -89.5


@pytest.mark.parametrize(
    ("utc", "zone", "local"),
    [
        ("2017-03-12T06:59:59", "America/New_York", "2017-03-12 01:59:59"),
        ("2017-03-12T07:00:00", "America/New_York", "2017-03-12 03:00:00"),  # clocks go forward
        ("2017-03-12T09:59:59", "America/Los_Angeles", "2017-03-12 01:59:59"),
        ("2017-03-12T10:00:00", "America/Los_Angeles", "2017-03-12 03:00:00"),
        ("2017-03-20T12:00:00", "Asia/Jerusalem", "2017-03-20 14:00:00"),  # after the US changed, before Israel did
        ("2017-03-24T00:00:00", "Asia/Jerusalem", "2017-03-24 03:00:00"),
        ("2017-08-01T02:00:00", "America/New_York", "2017-07-31 22:00:00"),  # the local date differs from UTC's
    ],
)
def test_local_time_follows_daylight_saving(utc: str, zone: str, local: str) -> None:
    """The clock jumps on each zone's own date in March 2017, which the release's clips span."""
    start_ms = int(datetime.fromisoformat(utc + "+00:00").timestamp() * 1000)
    assert cat.local_datetime(start_ms, zone).strftime("%Y-%m-%d %H:%M:%S") == local


def test_the_configured_places_give_known_cities_their_place_and_zone() -> None:
    """The shipped boxes put known cities in the right place and time zone, and London in none."""
    with initialize_config_dir(str(CONFIGS), version_base=None):
        places = [cat.Place.from_config(p) for p in compose("build_catalogue").places]
    cities = {
        (40.75, -73.98): ("nyc", "America/New_York"),
        (37.77, -122.42): ("sf_bay_area", "America/Los_Angeles"),
        (32.08, 34.78): ("israel", "Asia/Jerusalem"),
        (36.17, -115.14): ("other_us_west", "America/Los_Angeles"),  # Las Vegas
        (35.08, -106.65): ("other_us_west", "America/Denver"),  # Albuquerque
        (41.88, -87.63): ("other_us_east", "America/Chicago"),  # Chicago
        (41.71, -86.90): ("other_us_east", "America/Chicago"),  # Michigan City, Indiana
        (39.77, -86.16): ("other_us_east", "America/New_York"),  # Indianapolis
        (33.75, -84.39): ("other_us_east", "America/New_York"),  # Atlanta
    }
    for (lat, lon), expected in cities.items():
        place = cat.locate(lat, lon, places)
        assert place is not None and (place.name, place.timezone) == expected
    assert cat.locate(51.5, -0.1, places) is None


def test_a_place_with_an_unknown_zone_is_refused() -> None:
    """A mistyped zone fails when the config is read."""
    with pytest.raises(Exception, match="Nowhere"):
        cat.Place.from_config({"name": "x", "lat": [0, 1], "lon": [0, 1], "timezone": "America/Nowhere"})


# ---- rides that travel together ----


def test_two_cameras_in_one_car_are_companions_and_passing_cars_are_not() -> None:
    """Only tracks that overlap for long enough and never part are linked."""
    records = [
        _record("a", "r1"),
        _record("b", "r2", start_ms=NOON + 1000, lat=40.7 + 10 / 111_195),  # the same car, a second later
        _record("c", "r3", north_mps=-10.0),  # the same spot, driving the other way
        _record("d", "r4", start_ms=NOON + 30_000, lat=40.7 + 300 / 111_195),  # the same path, 10 s of overlap
        _record("e", "r1", start_ms=NOON),  # a second clip of the same ride is no companion
        cat.InfoRecord("f", "train", "r5", NOON, None),
    ]
    assert cat.companion_rides(records) == [("r1", "r2")]
    assert cat.companion_rides(records[-1:]) == []


def test_linked_rides_share_a_session_through_a_chain() -> None:
    """Rides linked through a third share one session, named by the smallest id."""
    assert cat.link_sessions([("b", "c"), ("a", "c"), ("x", "y")]) == {"a": "a", "b": "a", "c": "a", "x": "x", "y": "x"}


# ---- the rows ----


def test_rows_carry_ride_clock_place_and_labels() -> None:
    """A clip with everything present gets every column."""
    labels = {"a": {"timeofday": "daytime", "weather": "clear", "scene": "highway"}}
    (clip,) = cat.build_clips([_record("a", "r1")], labels, PLACES)
    assert (clip.place, clip.timezone, clip.local_date, clip.local_time) == (
        "nyc",
        "America/New_York",
        "2017-08-29",
        "12:00:00",
    )
    assert (clip.start_utc, clip.local_hour) == ("2017-08-29T16:00:00Z", 12)
    assert clip.distance_km == pytest.approx(0.4, rel=1e-3)  # 40 s at 10 m/s
    assert clip.speed_mps == pytest.approx(10.0)
    assert (clip.timeofday, clip.weather, clip.scene) == ("daytime", "clear", "highway")
    assert clip.sun_elevation is not None and 55 < clip.sun_elevation < 60
    assert clip.usable


def test_missing_values_stay_missing_and_are_counted() -> None:
    """No track, no info file, one fix, or no known place: the values that depend on it are None."""
    records = [
        cat.InfoRecord("no-track", "train", "r1", NOON, None),
        cat.InfoRecord("no-file", "train", None, None, None),
        cat.InfoRecord("one-fix", "train", "r2", NOON, _track(NOON)[:1]),
        _record("at-sea", "r3", lat=0.0, lon=0.0),
    ]
    clips = {c.name: c for c in cat.build_clips(records, {"no-track": {"timeofday": "undefined"}}, PLACES)}
    track, file, fix, sea = (clips[n] for n in ("no-track", "no-file", "one-fix", "at-sea"))
    assert track.place == cat.UNKNOWN_PLACE and track.start_utc is not None
    assert (track.local_time, track.lat, track.sun_elevation, track.local_hour) == (None, None, None, None)
    assert track.usable  # its ride and label are known, so it can still be reserved
    assert not file.usable and file.ride_cross_split is None  # without a ride, no split can be shown to be clean
    assert fix.place == "nyc" and fix.distance_km is None
    assert sea.place == cat.UNKNOWN_PLACE and sea.local_time is None and sea.lat is not None
    missing = cat.missing_counts(list(clips.values()))
    assert missing["ride"] == 1 and missing["local_time"] == 3 and missing["timeofday"] == 3
    assert missing["timeofday=undefined"] == 1 and missing["place=unknown"] == 3


def test_rides_with_val_or_test_clips_are_not_usable_nor_are_their_companions() -> None:
    """A held-out ride's train clips are flagged, and so are those of a ride that travelled with it."""
    records = [
        _record("a", "r1"),
        _record("b", "r2"),
        _record("c", "r3"),
        _record("v", "r1", split="val"),
        _record("t", "r9", split="test"),
    ]
    clips = {c.name: c for c in cat.build_clips(records, {}, PLACES, sessions={"r2": "r2", "r9": "r2"})}
    assert set(clips) == {"a", "b", "c"}  # only the train split is catalogued
    assert (clips["a"].ride_cross_split, clips["a"].usable) == (True, False)
    assert (clips["b"].ride_cross_split, clips["b"].session_cross_split, clips["b"].usable) == (False, True, False)
    assert clips["c"].usable


def test_a_labelled_clip_without_an_info_file_is_an_error() -> None:
    """The labels and the info files must cover the same clips."""
    with pytest.raises(ValueError, match="no info file"):
        cat.build_clips([_record("a", "r1")], {"b": {}}, PLACES)


# ---- on disk ----


def test_the_catalogue_reloads_unchanged_and_joins_a_growing_manifest(tmp_path: Path) -> None:
    """A clip's last manifest line wins, and a line still being written is skipped."""
    clips = cat.build_clips([_record("a", "r1"), _record("b", "r2")], {}, PLACES)
    path = cat.write_catalogue(clips, tmp_path / "catalogue" / "clips.jsonl")
    assert cat.load_catalogue(path) == clips
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text('{"name": "a", "n_frames": 5}\n{"name": "a", "n_frames": 200}\n{"name": "b", "n_fr')
    assert [c.n_frames for c in cat.load_catalogue(path, manifest)] == [200, None]


def test_the_script_builds_from_the_zip(tmp_path: Path) -> None:
    """End to end on a three-clip zip: the scan, the cross-split ride, the empty file and the check."""
    from scripts import build_catalogue as script  # noqa: PLC0415

    fixes = [(NOON + 1000 * i, 40.7, -74.0, 0.0) for i in range(3)]
    archive = tmp_path / "info.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("100k/train/a-1.json", _info("r1", NOON, fixes))
        handle.writestr("100k/train/b-2.json", b"")
        handle.writestr("100k/val/c-3.json", _info("r1", NOON + 60_000, fixes))
    attributes = {"timeofday": "daytime", "weather": "clear", "scene": "highway"}
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps([{"name": f"{n}.jpg", "attributes": attributes} for n in ("a-1", "b-2")]))
    with initialize_config_dir(str(CONFIGS), version_base=None):
        config = compose("build_catalogue", [f"info_zip={archive}", f"labels_file={labels}", "workers=1"])
    path = tmp_path / "clips_train.jsonl"
    script.build(config, path)
    clips = cat.load_catalogue(path)
    assert [(c.name, c.ride, c.ride_cross_split) for c in clips] == [("a-1", "r1", True), ("b-2", None, None)]
    release = json.loads((tmp_path / "build.json").read_text())["release"]
    assert release["rides_across_splits"] == {"r1": {"train": 1, "val": 1}}
    assert release["without_ride"] == ["train/b-2"]
    report = script.check(clips)
    assert report["not_usable"] == {
        "ride_unknown": 1,
        "ride_has_val_or_test_clips": 1,
        "only_a_companion_ride_has": 0,
    }


# ---- the checks ----


def test_the_sun_check_sees_a_wrong_label_and_a_wrong_clock() -> None:
    """Labels made from the sun agree fully; three hours of clock error or one false label lower the agreement."""
    hours = range(24)
    records = [_record(f"h{h:02d}", f"r{h}", start_ms=NOON + 3_600_000 * h) for h in hours]
    height = [float(cat.sun_elevation(40.7, -74.0, NOON / 1000 + 3600 * h)) for h in hours]
    labels = {f"h{h:02d}": {"timeofday": "daytime" if height[h] > 0 else "night"} for h in hours}
    clips = cat.build_clips(records, labels, PLACES)
    assert cat.sun_against_label(clips)["day_night_agreement"] == 1.0
    assert cat.sun_against_label(clips, shift_hours=3)["day_night_agreement"] < 0.9
    labels["h00"] = {"timeofday": "night"}  # noon, labelled night
    wrong = cat.sun_against_label(cat.build_clips(records, labels, PLACES))
    assert wrong["table"]["night"]["up"] == 1 and wrong["day_night_agreement"] < 1.0
    assert cat.sun_against_label([])["day_night_agreement"] is None


def test_the_clock_runs_near_solar_time_in_the_right_zone_only() -> None:
    """New York's summer clock runs 0.93 h ahead of its solar time; Los Angeles' zone would put it 2 h behind."""
    (summer,) = cat.build_clips([_record("a", "r1")], {}, PLACES)
    assert cat.clock_minus_solar_hours(summer) == pytest.approx(-4 + 74 / 15, abs=0.01)
    misplaced = cat.Place("nyc", NYC.lat, NYC.lon, "America/Los_Angeles")
    (wrong,) = cat.build_clips([_record("a", "r1")], {}, [misplaced])
    assert cat.clock_minus_solar_hours(wrong) == pytest.approx(-7 + 74 / 15, abs=0.01)
