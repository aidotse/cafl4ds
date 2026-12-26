"""BDD100K's clip catalogue: one row per train clip, with its ride, clock time, place and labels (P1.3.0).

P1.3's streams are paths through clock time, weather and place, so each clip needs those keys. They come from three
sources: the GPS/IMU release (``bdd100k_info.zip``, one JSON per clip), the keyframe labels, and the extraction's
manifest. The first two are fixed, so they are built once into a JSON-lines file. The manifest still grows, so
:func:`load_catalogue` joins the extracted frame counts at load time.

*Place and local time.* A clip's place is the first box of an ordered list that holds its GPS centroid, and the box
names the IANA time zone (daylight saving included) its clock is read in. A clip without a track has neither.

*Missing values stay missing* (``None``). The labels' own value ``undefined`` is kept as released.

*Held-out rides.* A ride is one camera's recording session. A few cars carried two cameras, which recorded the same
drive under two ride ids, so rides whose tracks move together are linked into one ``session``
(:func:`companion_rides`). A clip is ``usable``, for a stream or a reservation, only if its ride is known and no ride
of its session has val or test clips.
"""

from __future__ import annotations

import dataclasses
import json
import os
import zipfile
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
from numpy.typing import ArrayLike

EARTH_RADIUS_KM = 6371.0088
UNKNOWN_PLACE = "unknown"


# ---- the GPS/IMU release ----


@dataclass(frozen=True)
class InfoRecord:
    """What the catalogue keeps of one clip's info file. ``track`` rows are ``(time ms, lat, lon, speed m/s)``."""

    name: str
    split: str
    ride: str | None
    start_ms: int | None
    track: np.ndarray | None


def _empty_array(data: bytes, key: str) -> bytes:
    """``data`` with the flat JSON array under ``key`` emptied: the IMU arrays are most of a file and are not kept."""
    at = data.find(f'"{key}"'.encode())
    if at < 0:
        return data
    start = data.find(b"[", at)
    end = data.find(b"]", start)
    return data[: start + 1] + data[end:] if 0 <= start < end else data


def parse_info(member: str, data: bytes) -> InfoRecord:
    """One info file (``100k/<split>/<clip>.json``) as a record; an empty file gives a record with no values.

    The track is the ``locations`` array. The release's other one, ``gps``, holds the same fixes but is absent from
    every clip of March 2017. A few tracks are out of order, so the fixes are sorted by time. A negative speed is the
    phone's mark for an invalid one, kept as NaN.
    """
    path = Path(member)
    if not data.strip():
        return InfoRecord(path.stem, path.parent.name, None, None, None)
    info = json.loads(_empty_array(_empty_array(data, "accelerometer"), "gyro"))
    fixes = sorted(
        (float(p["timestamp"]), float(p["latitude"]), float(p["longitude"]), float(p["speed"]))
        for p in info.get("locations") or []
    )
    track = np.array(fixes, dtype=np.float64) if fixes else None
    if track is not None:
        track[track[:, 3] < 0, 3] = np.nan
    start = info.get("startTime")
    return InfoRecord(
        path.stem, path.parent.name, info.get("rideID") or None, int(start) if start is not None else None, track
    )


def info_members(archive: str | Path) -> list[str]:
    """The archive's info files, in storage order (so consecutive reads stay close on disk)."""
    with zipfile.ZipFile(archive) as handle:
        members = [m for m in handle.infolist() if m.filename.endswith(".json")]
    return [m.filename for m in sorted(members, key=lambda m: m.header_offset)]


# ---- geometry, the sun and the clock ----


def distance_km(lat1: ArrayLike, lon1: ArrayLike, lat2: ArrayLike, lon2: ArrayLike) -> np.ndarray:
    """The great-circle distance between points given in degrees (elementwise)."""
    a1, o1, a2, o2 = (np.radians(np.asarray(v, dtype=np.float64)) for v in (lat1, lon1, lat2, lon2))
    h = np.sin((a2 - a1) / 2) ** 2 + np.cos(a1) * np.cos(a2) * np.sin((o2 - o1) / 2) ** 2
    return np.asarray(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(h, 0.0, 1.0))))


def sun_elevation(lat: ArrayLike, lon: ArrayLike, unix_seconds: ArrayLike) -> np.ndarray:
    """The sun's elevation in degrees at a UTC time and place (elementwise), without refraction.

    The Astronomical Almanac's low-precision solar position, good to about 0.01 degrees. It uses no time zone.
    """
    days = np.asarray(unix_seconds, dtype=np.float64) / 86400.0 + 2440587.5 - 2451545.0  # since J2000
    mean_longitude = 280.460 + 0.9856474 * days
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(mean_longitude + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    obliquity = np.radians(23.439 - 4e-7 * days)
    right_ascension = np.arctan2(np.cos(obliquity) * np.sin(ecliptic), np.cos(ecliptic))
    declination = np.arcsin(np.sin(obliquity) * np.sin(ecliptic))
    sidereal = np.radians((280.46061837 + 360.98564736629 * days) % 360.0)
    hour_angle = sidereal + np.radians(np.asarray(lon, dtype=np.float64)) - right_ascension
    phi = np.radians(np.asarray(lat, dtype=np.float64))
    sine = np.sin(phi) * np.sin(declination) + np.cos(phi) * np.cos(declination) * np.cos(hour_angle)
    return np.asarray(np.degrees(np.arcsin(np.clip(sine, -1.0, 1.0))))


@dataclass(frozen=True)
class Place:
    """A latitude-longitude box ``[low, high)`` with a name and one time zone. Boxes may share a name."""

    name: str
    lat: tuple[float, float]
    lon: tuple[float, float]
    timezone: str

    @classmethod
    def from_config(cls, spec: Mapping[str, Any]) -> Place:
        """A place from its config entry (``name``, ``lat``, ``lon``, ``timezone``)."""
        (south, north), (west, east) = spec["lat"], spec["lon"]
        ZoneInfo(str(spec["timezone"]))  # an unknown zone fails here, not on a clip
        return cls(str(spec["name"]), (float(south), float(north)), (float(west), float(east)), str(spec["timezone"]))

    def holds(self, lat: float, lon: float) -> bool:
        """Whether the point lies in the box."""
        return self.lat[0] <= lat < self.lat[1] and self.lon[0] <= lon < self.lon[1]


def locate(lat: float, lon: float, places: Sequence[Place]) -> Place | None:
    """The first place whose box holds the point, or ``None``."""
    return next((p for p in places if p.holds(lat, lon)), None)


def local_datetime(start_ms: int, zone: str) -> datetime:
    """A UTC epoch time (ms) on the clock of an IANA time zone, daylight saving included."""
    return datetime.fromtimestamp(start_ms / 1000, tz=UTC).astimezone(ZoneInfo(zone))


# ---- rides that travel together ----


def companion_rides(
    records: Iterable[InfoRecord], min_overlap_s: float = 20.0, max_separation_m: float = 50.0
) -> list[tuple[str, str]]:
    """Pairs of different rides recorded in one car, or in cars moving as one.

    Two rides are companions when a clip of each overlaps in time by ``min_overlap_s`` and the two tracks,
    interpolated every second, never part by more than ``max_separation_m``. Only clips that overlap can show this, so
    a pair whose released clips never coincide is not found.
    """
    tracked = [r for r in records if r.ride is not None and r.track is not None and len(r.track) > 1]
    tracked.sort(key=lambda r: (float(r.track[0, 0]), r.name))  # type: ignore[index]
    tracks = [r.track for r in tracked if r.track is not None]
    if not tracks:
        return []
    first = np.array([t[0] for t in tracks])
    end = np.array([t[-1, 0] for t in tracks])
    pairs: set[tuple[str, str]] = set()
    for i, track in enumerate(tracks):
        stop = int(np.searchsorted(first[:, 0], end[i] - 1000 * min_overlap_s, side="right"))
        later = np.arange(i + 1, stop)
        if not later.size:
            continue
        # Clips that overlap start under a minute or so apart: a car cannot be 5 km away and still be the same one.
        later = later[distance_km(first[later, 1], first[later, 2], first[i, 1], first[i, 2]) < 5.0]
        for j in later:
            a, b = tracked[i].ride, tracked[j].ride
            begin, finish = first[j, 0], min(end[i], end[j])
            if a is None or b is None or a == b or finish - begin < 1000 * min_overlap_s:
                continue
            grid = np.arange(begin, finish + 1, 1000.0)
            other = tracks[j]
            here = [np.interp(grid, track[:, 0], track[:, c]) for c in (1, 2)]
            there = [np.interp(grid, other[:, 0], other[:, c]) for c in (1, 2)]
            if 1000 * distance_km(*here, *there).max() <= max_separation_m:
                pairs.add((min(a, b), max(a, b)))
    return sorted(pairs)


def link_sessions(pairs: Iterable[tuple[str, str]]) -> dict[str, str]:
    """Each linked ride's session: the smallest ride id among the rides it is linked to, directly or in a chain."""
    parent: dict[str, str] = {}

    def root(ride: str) -> str:
        while parent.setdefault(ride, ride) != ride:
            ride = parent[ride]
        return ride

    for a, b in pairs:
        low, high = sorted((root(a), root(b)))
        parent[high] = low
    return {ride: root(ride) for ride in sorted(parent)}


# ---- the catalogue ----


@dataclass(frozen=True)
class Clip:
    """One train clip. ``None`` means the release does not say."""

    name: str
    ride: str | None
    session: str | None  # the ride, or the smallest id among the rides that travelled with it
    ride_cross_split: bool | None  # the ride also has val or test clips
    session_cross_split: bool | None  # a ride of the session has val or test clips
    start_ms: int | None  # UTC epoch, ms
    start_utc: str | None
    place: str
    timezone: str | None
    local_date: str | None
    local_time: str | None  # HH:MM:SS on the place's clock
    lat: float | None  # the track's centroid
    lon: float | None
    n_fixes: int
    distance_km: float | None  # along the track
    speed_mps: float | None  # the mean of the track's valid speeds
    sun_elevation: float | None  # degrees, at the clip's start and centroid
    timeofday: str | None
    weather: str | None
    scene: str | None
    n_frames: int | None = None  # extracted frames, joined at load time

    @property
    def usable(self) -> bool:
        """Whether a stream or a reservation may take the clip (see the module docstring)."""
        return self.ride is not None and not self.ride_cross_split and not self.session_cross_split

    @property
    def local_hour(self) -> int | None:
        """The hour of the local clock (0-23)."""
        return int(self.local_time[:2]) if self.local_time is not None else None


def build_clips(
    records: Sequence[InfoRecord],
    labels: Mapping[str, Mapping[str, str]],
    places: Sequence[Place],
    sessions: Mapping[str, str] | None = None,
    split: str = "train",
) -> list[Clip]:
    """The catalogue's rows, sorted by clip name.

    Args:
        records: Every clip of every split: the val and test clips say which rides are held out.
        labels: Clip name to its keyframe attributes (``timeofday``, ``weather``, ``scene``).
        places: The ordered place boxes.
        sessions: Ride to session, for the linked rides (:func:`link_sessions`).
        split: The split to catalogue.

    Raises:
        ValueError: If a labelled clip has no record.
    """
    sessions = sessions or {}
    held_rides = {r.ride for r in records if r.split != split and r.ride is not None}
    held_sessions = {sessions.get(ride, ride) for ride in held_rides}
    mine = sorted((r for r in records if r.split == split), key=lambda r: r.name)
    if lost := sorted(set(labels) - {r.name for r in mine}):
        raise ValueError(f"{len(lost)} labelled clips have no info file: {lost[:5]}")

    clips = []
    for r in mine:
        lat = lon = distance = speed = elevation = place = local = None
        if r.track is not None:
            lat, lon = (float(v) for v in r.track[:, 1:3].mean(axis=0))
            place = locate(lat, lon, places)
            if len(r.track) > 1:
                steps = distance_km(r.track[:-1, 1], r.track[:-1, 2], r.track[1:, 1], r.track[1:, 2])
                distance = float(steps.sum())
            if not np.isnan(r.track[:, 3]).all():
                speed = float(np.nanmean(r.track[:, 3]))
            if r.start_ms is not None:
                elevation = float(sun_elevation(lat, lon, r.start_ms / 1000))
        if place is not None and r.start_ms is not None:
            local = local_datetime(r.start_ms, place.timezone)
        session = None if r.ride is None else sessions.get(r.ride, r.ride)
        attributes = labels.get(r.name, {})
        clips.append(
            Clip(
                name=r.name,
                ride=r.ride,
                session=session,
                ride_cross_split=None if r.ride is None else r.ride in held_rides,
                session_cross_split=None if session is None else session in held_sessions,
                start_ms=r.start_ms,
                start_utc=None
                if r.start_ms is None
                else datetime.fromtimestamp(r.start_ms / 1000, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
                place=place.name if place is not None else UNKNOWN_PLACE,
                timezone=place.timezone if place is not None else None,
                local_date=local.strftime("%Y-%m-%d") if local is not None else None,
                local_time=local.strftime("%H:%M:%S") if local is not None else None,
                lat=None if lat is None else round(lat, 6),
                lon=None if lon is None else round(lon, 6),
                n_fixes=0 if r.track is None else len(r.track),
                distance_km=None if distance is None else round(distance, 4),
                speed_mps=None if speed is None else round(speed, 3),
                sun_elevation=None if elevation is None else round(elevation, 3),
                timeofday=attributes.get("timeofday"),
                weather=attributes.get("weather"),
                scene=attributes.get("scene"),
            )
        )
    return clips


def load_labels(path: str | Path) -> dict[str, dict[str, str]]:
    """Clip name to its keyframe attributes, from a BDD100K label file."""
    return {Path(r["name"]).stem: r["attributes"] for r in json.loads(Path(path).read_text(encoding="utf-8"))}


def write_catalogue(clips: Sequence[Clip], path: str | Path) -> Path:
    """Write the catalogue as JSON lines, atomically. Frame counts are left out: they are joined at load time."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for clip in clips:
            row = dataclasses.asdict(clip)
            del row["n_frames"]
            handle.write(json.dumps(row) + "\n")
    os.replace(temporary, destination)
    return destination


def extracted_frames(manifest: str | Path) -> dict[str, int]:
    """Clip name to its extracted frame count. A last line still being written is skipped; a clip's last line wins."""
    lines = Path(manifest).read_text(encoding="utf-8").split("\n")
    rows = [json.loads(line) for line in lines[:-1] if line.strip()]
    return {str(r["name"]): int(r["n_frames"]) for r in rows}


def load_catalogue(path: str | Path, manifest: str | Path | None = None) -> list[Clip]:
    """The catalogue written by :func:`write_catalogue`, with ``n_frames`` joined from an extraction manifest."""
    frames = extracted_frames(manifest) if manifest is not None else {}
    with Path(path).open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [Clip(**row, n_frames=frames.get(row["name"])) for row in rows]


# ---- checks ----


def count_by(clips: Iterable[Clip], *keys: str) -> Counter[tuple[Any, ...]]:
    """How many clips hold each combination of the named attributes."""
    return Counter(tuple(getattr(c, key) for key in keys) for c in clips)


def missing_counts(clips: Sequence[Clip]) -> dict[str, int]:
    """Per column, how many clips have no value (``undefined`` labels are counted apart, as ``<label>=undefined``)."""
    fields = [f.name for f in dataclasses.fields(Clip) if f.name != "n_frames"]
    counts = {name: sum(getattr(c, name) is None for c in clips) for name in fields}
    counts["place=unknown"] = sum(c.place == UNKNOWN_PLACE for c in clips)
    for name in ("timeofday", "weather", "scene"):
        counts[f"{name}=undefined"] = sum(getattr(c, name) == "undefined" for c in clips)
    return {name: n for name, n in counts.items() if n}


def sun_against_label(clips: Sequence[Clip], twilight: float = 6.0, shift_hours: float = 0.0) -> dict[str, Any]:
    """The time-of-day label against the sun's elevation, which rests on the UTC time and the GPS position alone.

    The sun's band is ``dark`` below ``-twilight`` degrees, ``up`` above ``+twilight``, and ``low`` between.

    Args:
        clips: The clips to compare (those without an elevation or a time-of-day label are skipped).
        twilight: The half-width of the ``low`` band, in degrees (6 is civil twilight's limit below the horizon).
        shift_hours: Move every clock by this much first: how far the agreement falls says what error it would show.

    Returns:
        ``table`` (label to band to count) and ``day_night_agreement``: of the clips labelled ``daytime`` or ``night``
        whose sun is not low, the share whose label matches it (``None`` if there are none).
    """
    kept = [c for c in clips if c.sun_elevation is not None and c.timeofday not in (None, "undefined")]
    table = {label: dict.fromkeys(("dark", "low", "up"), 0) for label in ("daytime", "dawn/dusk", "night")}
    if kept:
        when = np.array([c.start_ms for c in kept], dtype=np.float64) / 1000 + 3600 * shift_hours
        elevation = sun_elevation([c.lat for c in kept], [c.lon for c in kept], when)
        for clip, height in zip(kept, elevation, strict=True):
            band = "dark" if height < -twilight else "up" if height > twilight else "low"
            table[str(clip.timeofday)][band] += 1
    right = table["daytime"]["up"] + table["night"]["dark"]
    wrong = table["daytime"]["dark"] + table["night"]["up"]
    return {"table": table, "day_night_agreement": right / (right + wrong) if right + wrong else None}


def clock_minus_solar_hours(clip: Clip) -> float | None:
    """The local clock minus local mean solar time, in hours: it tests the time zone, which the sun's elevation cannot.

    A zone's clock runs within about an hour of its longitude's solar time, and daylight saving adds one more.
    """
    if clip.start_ms is None or clip.timezone is None or clip.lon is None:
        return None
    offset = local_datetime(clip.start_ms, clip.timezone).utcoffset()
    return offset.total_seconds() / 3600 - clip.lon / 15 if offset is not None else None
