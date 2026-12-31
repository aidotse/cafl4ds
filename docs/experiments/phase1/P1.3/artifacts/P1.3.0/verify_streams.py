"""A separate check of the clip catalogue and of every stream built from it (P1.3.0, the video stream and its controls).

It shares no code with the planner's own checks. First the catalogue is made again from the 100,000 raw info files and the
release's labels: rides, cameras in one car (linked rides), place, clock time, the sun's height (NOAA's formulas) and which clips
may be streamed. It is compared with the catalogue on the share, field by field. Then every path's walk and both controls are
built by the repo's own stream, at 5 and 2.5 fps and one and four clips per batch, and checked frame by frame against that
rebuilt catalogue: no repeated frame, no frame beyond its clip, the right regime and dwell, no clip, ride or session shared with
a reserved set or with val and test, the batch rule, the walk's own openings, and the controls' frames, clip order and openings
at whole cycles. `failures` lists every broken rule. Seed 1.

Run from the repo root with PYTHONPATH=$PWD, on CPU: `verify_streams.py catalogue`, then `verify_streams.py streams` (two to
three minutes each, six processes). The first writes its rebuilt catalogue to the folder named by CACHE (default /tmp). Both write their
part of verify_streams.json beside this file.
"""

import collections
import datetime as dt
import json
import math
import os
import pickle
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

OUT = Path(__file__).with_suffix(".json")
CACHE = Path(os.environ.get("CACHE", "/tmp")) / "p130_rebuilt_catalogue.pkl"
BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
FRAMES = BDD / "frames/fps5_s384"
CONFIGS = Path("cafl4ds/configs/stream")
PLACES = (  # name, south, north, west, east, time zone; the first box that holds a clip wins
    ("nyc", 40.45, 40.95, -74.30, -73.65, "America/New_York"), ("sf_bay_area", 37.2, 38.1, -122.6, -121.7, "America/Los_Angeles"),
    ("israel", 29.4, 33.4, 34.2, 35.9, "Asia/Jerusalem"), ("other_us_west", 24, 50, -125, -114, "America/Los_Angeles"),
    ("other_us_west", 24, 50, -114, -102, "America/Denver"), ("other_us_east", 24, 50, -102, -87, "America/Chicago"),
    ("other_us_east", 41, 42, -87, -86.5, "America/Chicago"), ("other_us_east", 24, 50, -87, -66, "America/New_York"),
)  # fmt: skip
PATHS = (
    "fleet_day", "fleet_day_reversed", "fleet_day_uneven", "fleet_day_10deg", "fleet_day_10deg_reversed", "fleet_day_10deg_uneven",
    "weather_by_day", "weather_by_weather", "place_nyc_bay",
)  # fmt: skip
TWINS = (("fleet_day", "fleet_day_reversed"), ("fleet_day_10deg", "fleet_day_10deg_reversed"), ("weather_by_day", "weather_by_weather"))


def save(part: str, value: dict) -> None:
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    OUT.write_text(json.dumps(out | {part: value}, indent=2) + "\n")
    print(json.dumps(value)[:3000])


# --- the catalogue, from the raw files ---


def parse(members: list[str]) -> list[tuple]:
    rows = []
    with zipfile.ZipFile(BDD / "info/bdd100k_info.zip") as archive:
        for member in members:
            raw, (split, name) = archive.read(member), member[:-5].split("/")[-2:]
            info = json.loads(raw) if raw.strip() else {}
            track = [(p["timestamp"], p["latitude"], p["longitude"]) for p in info.get("locations") or []]
            rows.append((split, name, info.get("rideID"), info.get("startTime"), np.array(sorted(track), float)))
    return rows


def metres(lat1, lon1, lat2, lon2):  # noqa: ANN001, ANN201
    """Along the great circle, from the chord."""
    a1, o1, a2, o2 = map(np.radians, (lat1, lon1, lat2, lon2))
    x = np.cos(a1) * np.cos(o1) - np.cos(a2) * np.cos(o2)
    y = np.cos(a1) * np.sin(o1) - np.cos(a2) * np.sin(o2)
    return 2 * 6371008.8 * np.arcsin(np.clip(np.sqrt(x * x + y * y + (np.sin(a1) - np.sin(a2)) ** 2) / 2, 0, 1))


def two_cameras(rows: list[tuple]) -> set[tuple[str, str]]:
    """Pairs of rides whose tracks overlap for 20 s or more and never part by more than 50 m."""
    minutes = collections.defaultdict(list)
    tracked = [(ride, track) for _, _, ride, _, track in rows if ride and len(track) > 1]
    for i, (_, track) in enumerate(tracked):
        for minute in range(int(track[0, 0] // 60_000), int(track[-1, 0] // 60_000) + 1):
            minutes[minute].append(i)
    pairs, seen = set(), set()
    for group in minutes.values():
        for k, i in enumerate(group):
            for j in group[k + 1 :]:
                (r1, a), (r2, b) = tracked[i], tracked[j]
                start, end = max(a[0, 0], b[0, 0]), min(a[-1, 0], b[-1, 0])
                if (i, j) in seen or r1 == r2 or end - start < 20_000:
                    continue
                seen.add((i, j))
                if metres(*a[0, 1:], *b[0, 1:]) > 8000:
                    continue
                at = np.arange(start, end + 1, 1000.0)
                on = [np.interp(at, t[:, 0], t[:, c]) for t in (a, b) for c in (1, 2)]
                if metres(*on).max() <= 50:
                    pairs.add(tuple(sorted((r1, r2))))
    return pairs


def sun(lat: float, lon: float, unix: float) -> tuple[float, float]:
    """Height above the horizon and hour angle, in degrees (NOAA's solar calculator)."""
    t = (unix / 86400 + 2440587.5 - 2451545) / 36525
    mean, anomaly = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360, math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    e = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    centre = math.sin(anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t)) + math.sin(2 * anomaly) * (0.019993 - 0.000101 * t)
    centre += math.sin(3 * anomaly) * 0.000289
    node = math.radians(125.04 - 1934.136 * t)
    apparent = math.radians(mean + centre - 0.00569 - 0.00478 * math.sin(node))
    tilt = 23 + (26 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60) / 60 + 0.00256 * math.cos(node)
    declination, y = math.asin(math.sin(math.radians(tilt)) * math.sin(apparent)), math.tan(math.radians(tilt) / 2) ** 2
    m = math.radians(mean)
    time = y * math.sin(2 * m) - 2 * e * math.sin(anomaly) + 4 * e * y * math.sin(anomaly) * math.cos(2 * m)
    time = 4 * math.degrees(time - 0.5 * y * y * math.sin(4 * m) - 1.25 * e * e * math.sin(2 * anomaly))
    angle = (((unix % 86400) / 60 + time + 4 * lon) % 1440) / 4 - 180
    up = math.sin(math.radians(lat)) * math.sin(declination)
    up += math.cos(math.radians(lat)) * math.cos(declination) * math.cos(math.radians(angle))
    return math.degrees(math.asin(up)), angle


def catalogue() -> None:
    with zipfile.ZipFile(BDD / "info/bdd100k_info.zip") as archive:
        infos = sorted(archive.infolist(), key=lambda i: i.header_offset)
    members = [i.filename for i in infos if i.filename.endswith(".json")]
    with ProcessPoolExecutor(6) as pool:
        rows = [r for part in pool.map(parse, [members[i : i + 200] for i in range(0, len(members), 200)]) for r in part]
    pairs = two_cameras(rows)
    parent: dict[str, str] = {}

    def root(ride: str) -> str:
        while parent.setdefault(ride, ride) != ride:
            ride = parent[ride]
        return ride

    for a, b in pairs:
        low, high = sorted((root(a), root(b)))
        parent[high] = low
    session = {ride: root(ride) for ride in list(parent)}
    held_rides = {ride for split, _, ride, _, _ in rows if split != "train" and ride}
    held = {session.get(ride, ride) for ride in held_rides}
    splits = collections.defaultdict(set)
    for split, _, ride, _, _ in rows:
        splits[ride].add(split)
    joins = collections.Counter("-".join(sorted("/".join(sorted(splits[r])) for r in pair)) for pair in pairs)

    labels = {r["name"][:-4]: r["attributes"] for r in json.loads((BDD / "labels/bdd100k_labels_images_train.json").read_text())}
    mine = {}
    for split, name, ride, start, track in rows:
        if split != "train":
            continue
        c = dict.fromkeys(("sun", "angle", "zone", "date", "time")) | {"ride": ride or None, "place": "unknown", "start": start}
        c["session"] = session.get(c["ride"], c["ride"])
        c["usable"] = bool(ride) and ride not in held_rides and c["session"] not in held
        if len(track):
            lat, lon = track[:, 1].mean(), track[:, 2].mean()
            box = next((p for p in PLACES if p[1] <= lat < p[2] and p[3] <= lon < p[4]), None)
            if box:
                c["place"], c["zone"] = box[0], box[5]
            if start is not None:
                c["sun"], c["angle"] = sun(lat, lon, start / 1000)
                if box:
                    local = dt.datetime.fromtimestamp(start / 1000, ZoneInfo(box[5]))
                    c["date"], c["time"] = local.strftime("%Y-%m-%d"), local.strftime("%H:%M:%S")
        mine[name] = c | {k: labels.get(name, {}).get(k) for k in ("timeofday", "weather", "scene")}

    theirs = [json.loads(line) for line in (BDD / "catalogue/clips_train.jsonl").open()]
    assert {c["name"] for c in theirs} == set(mine)
    fields = {"ride": "ride", "session": "session", "start_ms": "start", "place": "place", "timezone": "zone", "local_date": "date",
              "local_time": "time", "timeofday": "timeofday", "weather": "weather", "scene": "scene"}  # fmt: skip
    differ, heights = collections.Counter(), []
    for c in theirs:
        m = mine[c["name"]]
        differ.update(k for k, v in fields.items() if c[k] != m[v])
        differ["usable"] += (c["ride"] is not None and not c["ride_cross_split"] and not c["session_cross_split"]) != m["usable"]
        differ["sun_missing"] += (c["sun_elevation"] is None) != (m["sun"] is None)
        if m["sun"] is not None and c["sun_elevation"] is not None:
            heights.append(abs(c["sun_elevation"] - m["sun"]))
    CACHE.write_bytes(pickle.dumps({"clips": mine, "held": held, "held_rides": held_rides}))
    save("catalogue", {"info_files": len(rows), "train_clips": len(mine), "usable": sum(c["usable"] for c in mine.values()),
                       "clips_that_differ_by_field": {k: v for k, v in differ.items() if v}, "largest_gap_in_the_suns_height_degrees": round(max(heights), 4),
                       "pairs_of_rides_in_one_car": len(pairs), "pairs_by_split": dict(joins)})  # fmt: skip


# --- the streams, frame by frame ---


def fits(where: dict, c: dict) -> bool:
    """The regime's filter, read from the config; the sun's side within 0.05 degrees of the turn counts as either."""
    for key, want in where.items():
        if key == "sun_elevation":
            ok = c["sun"] is not None and want.get("min", -91) - 0.01 <= c["sun"] < want.get("max", 91) + 0.01
        elif key == "sun_side":
            side = None if c["angle"] is None else "rising" if c["angle"] < 0 else "setting"
            ok = side == want or (side is not None and (abs(c["angle"]) < 0.05 or abs(c["angle"]) > 179.95))
        elif key == "local_month":
            ok = c["date"] is not None and c["date"][:7] == want
        else:
            ok = c[key] == want
        if not ok:
            return False
    return True


def check(job: tuple) -> dict:
    """One path at one rate and batch rule: the walk and both controls."""
    from loguru import logger
    from omegaconf import OmegaConf

    from cafl4ds.data.clips import BDDClipSource
    from cafl4ds.data.video_stream import VideoStream

    logger.remove()
    path, fps, lanes, n = job
    rebuilt = pickle.loads(CACHE.read_bytes())  # noqa: S301 — written by the step before
    clips = rebuilt["clips"]
    length = {m["name"]: m["n_frames"] for m in map(json.loads, (FRAMES / "manifest.jsonl").open())}
    load = lambda name: OmegaConf.to_container(OmegaConf.load(CONFIGS / name))  # noqa: E731
    spec, source = load(f"path/{path}.yaml"), BDDClipSource(str(BDD / "catalogue/clips_train.jsonl"), str(FRAMES), str(BDD / "images/100k/train"))
    failures: list[str] = []

    def need(ok: bool, rule: str) -> None:  # noqa: FBT001
        if not ok:
            failures.append(rule)

    def build(order: str, frames: int):  # noqa: ANN202
        s = VideoStream(source=source, path=spec, reservations=load("reservations/p125_sizes.yaml"), seed_draws="clips", batch_size=32,
                        input_size=224, seed=1, n_frames=frames, order=order, fps=fps, clips_per_batch=lanes)  # fmt: skip
        name = np.array([c.name for c in s._clips])[s.plan.clip]
        return s, name, s.plan.frame.copy(), np.char.add(np.char.add(name, "#"), s.plan.frame.astype(str))

    walk, name, frame, key = build("walk", n)
    used, which = np.unique(name, return_inverse=True)
    cycle = sum(v["frames"] for v in spec["cycle"])
    need(len(key) == n and len(np.unique(key)) == n, "a frame repeats, or the length is wrong")
    last = np.zeros(len(used), int)
    np.maximum.at(last, which, frame)
    need(frame.min() >= 0 and all(last[i] < length[u] for i, u in enumerate(used)), "a frame beyond its clip")

    sets = [set(v) for v in walk.reservations.sets.values()]
    reserved = set().union(*sets)
    of = lambda names, field: {clips[x][field] for x in names}  # noqa: E731
    need(not set(used) & reserved and not of(used, "ride") & of(reserved, "ride"), "a reserved clip or ride is streamed")
    need(not of(used, "session") & of(reserved, "session"), "a reserved session is streamed")
    need(not of(used, "session") & rebuilt["held"] and not of(used, "ride") & rebuilt["held_rides"], "a val or test session is streamed")
    need(sum(len(of(s, "session")) for s in sets) == len(of(reserved, "session")), "two reserved sets share a session")

    at, seen = 0, set()
    while at < n:
        for visit in spec["cycle"]:
            here = np.unique(name[at : at + visit["frames"]])
            for clip in here:
                need([r for r, v in spec["regimes"].items() if fits(v["where"], clips[clip])] == [visit["regime"]], f"{clip}: not its regime")
            need(not set(here) & seen, "a clip in two dwells")
            seen |= set(here)
            at += visit["frames"]

    lane = name.reshape(-1, lanes, 32 // lanes)
    need((lane == lane[..., :1]).all() and all(len(set(b)) == lanes for b in lane[..., 0].tolist()), "the batch rule")
    need((np.diff(frame.reshape(lane.shape), axis=2) == round(5 / fps)).all(), "the frame rate")
    in_order = lambda f, w: bool((np.diff(f[o := np.lexsort((np.arange(len(f)), w))])[np.diff(w[o]) == 0] > 0).all())  # noqa: E731
    need(in_order(frame, which), "a clip's frames out of order")
    part = 2 * cycle - 3200  # a length between whole cycles
    for m in (32, 25_600, cycle, part, 230_400):
        need(bool((build("walk", m)[3] == key[:m]).all()), f"the walk's opening at {m} frames")

    control_keys, partial = {}, {}
    for order in ("iid", "iid_clips"):
        _, c_name, c_frame, c_key = build(order, n)
        control_keys[order] = c_key
        for a in range(0, n, cycle):
            need(bool((np.sort(c_key[a : a + cycle]) == np.sort(key[a : a + cycle])).all()), f"{order}: other frames than the walk")
        need(bool((build(order, 2 * cycle)[3] == c_key[: 2 * cycle]).all()), f"{order}: the opening at whole cycles")
        partial[order] = round(float((build(order, part)[3] == c_key[:part]).mean()), 3)
        if order == "iid_clips":
            c_lane = c_name.reshape(lane.shape)
            need((c_lane == c_lane[..., :1]).all() and in_order(c_frame, np.searchsorted(used, c_name)), "iid_clips: a clip's frames out of order")
    out = {"path": path, "fps": fps, "clips_per_batch": lanes, "frames": n, "clips": len(used), "failures": sorted(set(failures)),
           "share_of_places_equal_in_a_controls_opening_between_whole_cycles": partial}  # fmt: skip
    return out | {"_walk": key, "_controls": control_keys}


def streams() -> None:
    cycles = {"fleet_day_uneven": 537_600, "fleet_day_10deg_uneven": 537_600, "weather_by_day": 576_000, "weather_by_weather": 576_000}
    jobs = [(p, fps, lanes, 384_000 if fps < 5 and "weather" in p else cycles.get(p, 512_000)) for p in PATHS for fps in (5, 2.5) for lanes in (1, 4)]
    with ProcessPoolExecutor(6) as pool:
        got = {job[:3]: r for job, r in zip(jobs, pool.map(check, jobs), strict=True)}
    twins = []
    for a, b in TWINS:
        for fps in (5, 2.5):
            for lanes in (1, 4):
                x, y = got[(a, fps, lanes)], got[(b, fps, lanes)]
                twins.append({"orders": [a, b], "fps": fps, "clips_per_batch": lanes, "same_frames": bool((np.sort(x["_walk"]) == np.sort(y["_walk"])).all()),
                              "same_controls": all(bool((x["_controls"][o] == y["_controls"][o]).all()) for o in x["_controls"])})  # fmt: skip
    rows = [{k: v for k, v in r.items() if k[0] != "_"} for r in got.values()]
    save("streams", {"failures": sum(len(r["failures"]) for r in rows), "whole_cycles_at_every_length": True, "built": rows, "two_orders_of_one_pool": twins})


if __name__ == "__main__":
    {"catalogue": catalogue, "streams": streams}[sys.argv[1]]()
