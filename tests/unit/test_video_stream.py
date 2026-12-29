"""P1.3.0 — the video stream: its paths, the batch rule, the controls, the reservations and the loader."""

from __future__ import annotations

import copy
import dataclasses
import importlib.util
import json
import threading
import time
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from cafl4ds import adaptation
from cafl4ds.data.catalogue import Clip, sun_elevation, write_catalogue
from cafl4ds.data.clips import BDDClipSource, Frame, SyntheticClipSource
from cafl4ds.data.video import ClipFile, clip_path, encode_jpeg, write_clip_file
from cafl4ds.data.video_plan import (
    Pacing,
    PathPlanner,
    PoolExhausted,
    Sampling,
    SunnyClip,
    check_plan,
    compile_filter,
    deal,
    longest_stream,
    parse_path,
    stride_for,
    with_sun,
)
from cafl4ds.data.video_stream import VideoBatch, VideoStream, fit

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "cafl4ds" / "configs"

DAY = {"timeofday": "daytime"}
NIGHT = {"timeofday": "night"}
RESERVED: dict[str, Any] = {
    "canary_support": {"axes": {"scene": ["city street", "highway", "residential"]}, "per_cell": 3},
    "canary_query": {"axes": {"scene": ["city street", "highway", "residential"]}, "per_cell": 3},
    "head_settle": {"total": 9},
}
RULES = [pytest.param(k, id=f"{k}_clips_per_batch") for k in (1, 2, 4, 16)]


def _path(day: int = 96, night: int = 64, night_first: bool = False, **order: object) -> dict[str, Any]:
    pacing = order or {"by": "solar_day"}
    cycle = [{"regime": "day", "frames": day}, {"regime": "night", "frames": night}]
    return {
        "name": "test",
        "regimes": {"day": {"where": DAY, "order": pacing}, "night": {"where": NIGHT, "order": pacing}},
        "cycle": cycle[::-1] if night_first else cycle,
    }


SOURCE = SyntheticClipSource(n_rides=200, size=(9, 16))


def _stream(**options: object) -> VideoStream:
    defaults: dict[str, Any] = {
        "source": SOURCE,
        "path": _path(),
        "reservations": RESERVED,
        "seed_draws": "clips",
        "batch_size": 16,
        "input_size": 8,
        "workers": 0,
    }
    if "n_frames" not in options:
        defaults["n_cycles"] = 2
    return VideoStream(**{**defaults, **options})


def _delivered(stream: VideoStream) -> list[tuple[str, int]]:
    """The stream's frames in order, as (clip name, stored frame)."""
    names = [c.name for c in stream._clips]
    return [(names[c], f) for c, f in zip(stream.plan.clip.tolist(), stream.plan.frame.tolist(), strict=True)]


def _by_name() -> dict[str, Clip]:
    return {c.name: c for c in SOURCE.clips}


# ---- the sun and the filters ----


def _at(hours: Sequence[float], lat: float = 40.7, lon: float = -73.9, day: int = 1488326400) -> list[SunnyClip]:
    """Clips at the given UTC hours of one day."""
    base = SOURCE.clips[0]
    rows = []
    for i, h in enumerate(hours):
        when = day + 3600 * h
        rows.append(
            dataclasses.replace(
                base,
                name=f"c{i:03d}",
                lat=lat,
                lon=lon,
                start_ms=round(1000 * when),
                sun_elevation=float(sun_elevation(lat, lon, when)),
            )
        )
    return with_sun(rows)


def test_the_side_of_the_day_matches_whether_the_sun_climbs() -> None:
    """The side from the hour angle agrees with the change in the catalogue's own elevation, everywhere and all year."""
    rng = np.random.default_rng(0)
    for lat, lon in ((40.7, -73.9), (37.8, -122.3), (31.5, 34.8)):  # NYC, the Bay Area, Israel
        for day in (1486000000, 1497960000, 1508000000):  # February, the June solstice, October
            clips = _at(rng.uniform(0, 24, 200).tolist(), lat, lon, day)
            for c in clips:
                if min(abs(float(c.hour_angle or 0)), 180 - abs(float(c.hour_angle or 0))) < 0.25:
                    continue  # within a minute of noon or midnight: the highest point lies some seconds off noon
                seconds = float(c.clip.start_ms or 0) / 1000
                climbs = sun_elevation(lat, lon, seconds + 30) > sun_elevation(lat, lon, seconds - 30)
                assert c.sun_side == ("rising" if climbs else "setting")


@pytest.mark.parametrize("descending", [False, True])
@pytest.mark.parametrize("start", ["midnight", "noon"])
@pytest.mark.parametrize("deep_night", [None, -18.0, -6.0])
def test_a_solar_day_never_mixes_the_morning_with_the_evening(
    start: str, descending: bool, deep_night: float | None
) -> None:
    """One change of side per day, rising by increasing and setting by decreasing elevation, whatever the options."""
    clips = _at(np.random.default_rng(1).uniform(0, 24, 300).tolist())
    pacing = Pacing(by="solar_day", start=start, descending=descending, deep_night=deep_night)
    ordered = [clips[i] for i in pacing.sort(clips)]
    assert len({c.clip.name for c in ordered}) == len(clips)
    sides = [c.sun_side for c in ordered]
    assert sum(a != b for a, b in zip(sides, sides[1:], strict=False)) == 1  # one change of side in the whole day
    assert (sides[0] == "rising") == ((start == "midnight") != descending)
    if descending:
        ordered.reverse()
    floor = -90.0 if deep_night is None else deep_night
    heights = {
        side: [
            c.clip.sun_elevation for c in ordered if c.sun_side == side and float(c.clip.sun_elevation or 0) >= floor
        ]
        for side in ("rising", "setting")
    }
    assert heights["rising"] == sorted(heights["rising"], key=float)  # type: ignore[arg-type]
    assert heights["setting"] == sorted(heights["setting"], key=float, reverse=True)  # type: ignore[arg-type]
    # Sorting by height alone is what this key replaces: it swaps sides over and over.
    alone = [c.sun_side for c in sorted(clips, key=lambda c: float(c.clip.sun_elevation or 0))]
    assert sum(a != b for a, b in zip(alone, alone[1:], strict=False)) > 50


def test_deep_night_runs_by_solar_time_at_the_dark_end_of_each_side() -> None:
    """Far below the horizon, clips go by solar time (or as drawn), and stay on their side of midnight."""
    clips = _at(np.random.default_rng(2).permutation(np.linspace(0, 23.9, 240)).tolist())
    ordered = [clips[i] for i in Pacing(by="solar_day", start="noon", deep_night=-18.0).sort(clips)]
    deep = [float(c.clip.sun_elevation or 0) < -18 for c in ordered]
    first, last = deep.index(True), len(deep) - deep[::-1].index(True)
    assert all(deep[first:last])  # one block, in the middle of the night
    angles = [(float(c.hour_angle or 0)) % 360 for c in ordered[first:last]]
    assert angles == sorted(angles)  # evening, through solar midnight, to morning
    drawn = [clips[i] for i in Pacing(by="solar_day", start="noon", deep_night_by="random").sort(clips)]
    assert [c.clip.name for c in drawn[:first]] == [c.clip.name for c in ordered[:first]]
    assert [c.clip.name for c in drawn[first:last]] != [c.clip.name for c in ordered[first:last]]
    assert [c.sun_side for c in drawn] == [c.sun_side for c in ordered]


def test_clock_order_starts_where_it_is_told() -> None:
    """A clock order may start at noon, so that a night stays whole."""
    clips = [
        SunnyClip(dataclasses.replace(SOURCE.clips[0], local_time=t), None)
        for t in ("01:00:00", "13:00:00", "23:00:00", "11:59:59", "12:00:00")
    ]
    assert Pacing(by="local_time").sort(clips) == [0, 3, 4, 1, 2]
    assert Pacing(by="local_time", start="12:00").sort(clips) == [4, 1, 2, 0, 3]
    assert Pacing(by="local_time", start="12:00", descending=True).sort(clips) == [3, 0, 2, 1, 4]


def test_filters_on_values_ranges_the_clock_and_the_side_of_the_day() -> None:
    """Values, half-open ranges, clock ranges past midnight, one side of the day or either; unknown never passes."""
    clips = _at(np.linspace(0, 23.9, 48).tolist())

    def kept(where: dict[str, Any]) -> list[SunnyClip]:
        return [c for c in clips if compile_filter(where)(c)]

    low = {"sun_elevation": {"min": -6, "max": 6}}
    assert all(-6 <= float(c.clip.sun_elevation or 0) < 6 for c in kept(low)) and kept(low)
    both = kept({**low, "sun_side": "either"})
    rising, setting = (kept({**low, "sun_side": side}) for side in ("rising", "setting"))
    assert rising and setting and len(rising) + len(setting) == len(both) == len(kept(low))
    assert {c.sun_side for c in rising} == {"rising"}

    late = compile_filter({"local_time": {"min": "22:00", "max": "02:00"}})  # past midnight
    times = {"21:59:59": False, "22:00:00": True, "00:30:00": True, "02:00:00": False, "12:00:00": False}
    for text, inside in times.items():
        assert late(SunnyClip(dataclasses.replace(clips[0].clip, local_time=text), 0.0)) is inside
    month = compile_filter({"local_month": "2017-03", "weather": ["clear", "rainy"]})
    march = dataclasses.replace(clips[0].clip, local_date="2017-03-31", weather="rainy")
    assert month(SunnyClip(march, None)) and not month(SunnyClip(dataclasses.replace(march, weather="snowy"), None))
    unknown = dataclasses.replace(march, sun_elevation=None, local_time=None)
    assert not compile_filter(low)(SunnyClip(unknown, None)) and not late(SunnyClip(unknown, None))


@pytest.mark.parametrize(
    "where",
    [
        {"time_of_day": "night"},  # no such column
        {"sun_elevation": 5},  # a number is a range's bound, not a value
        {"weather": {"min": "clear"}},  # a label has no range
        {"sun_elevation": {"min": 6, "max": -6}},
        {"sun_elevation": {"low": 6}},
        {"local_time": {"min": 720}},  # an unquoted 12:00 in YAML
        {"local_time": {"min": "25:00"}},
        {"sun_side": "up"},
    ],
)
def test_a_malformed_filter_is_refused(where: dict[str, Any]) -> None:
    """A typo in a filter fails instead of matching nothing."""
    with pytest.raises(ValueError):
        compile_filter(where)


@pytest.mark.parametrize("path", sorted((_CONFIG_DIR / "stream" / "path").glob("*.yaml")), ids=lambda p: p.stem)
def test_the_example_paths_parse(path: Path) -> None:
    """Every path is valid, its dwells suit batches up to 128, and whole cycles come within a fifth of 0.5M frames."""
    spec = parse_path(OmegaConf.to_container(OmegaConf.load(path)))
    assert spec.name == path.stem
    if spec.name != "synthetic":
        assert all(v.frames % 128 == 0 for v in spec.cycle)
        assert 512_000 <= -(-512_000 // spec.cycle_frames) * spec.cycle_frames <= 1.2 * 512_000


@pytest.mark.parametrize("name", ["fleet_day_10deg", "fleet_day_10deg_reversed", "fleet_day_10deg_uneven"])
def test_the_10_degree_day_hands_over_to_dusk_at_one_height_of_the_sun(name: str) -> None:
    """Every clip of the day has a sun of 10 degrees or more, every dusk clip one below it, and the pools match."""
    folder = _CONFIG_DIR / "stream" / "path"
    where, base = (
        {k: v["where"] for k, v in OmegaConf.to_container(OmegaConf.load(folder / f"{n}.yaml"))["regimes"].items()}
        for n in (name, "fleet_day_10deg")
    )
    assert where == base  # the same clips in every version: only the order and the stays differ
    assert where["day"]["sun_elevation"] == {"min": 10} and where["dusk"]["sun_elevation"] == {"min": -12, "max": 10}


# ---- the batch rule ----


def test_dealing_keeps_every_run_in_order_with_different_clips_in_a_batch() -> None:
    """The batch rule holds in every batch, and no run is lost or out of order."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        lanes, batches = int(rng.integers(1, 9)), int(rng.integers(1, 30))
        need, runs = lanes * batches, []
        while need:
            runs.append(int(min(rng.integers(1, 12), batches, need)))
            need -= runs[-1]
        clip, run = deal(runs, lanes)
        assert clip.shape == (batches, lanes)
        assert all(len(set(row)) == lanes for row in clip.tolist())
        for i, n in enumerate(runs):
            assert run.reshape(-1)[clip.reshape(-1) == i].tolist() == list(range(n))
        if lanes == 1:
            assert clip[:, 0].tolist() == [i for i, n in enumerate(runs) for _ in range(n)]


def test_clips_open_in_order_until_the_batches_run_out() -> None:
    """Dealing to several lanes keeps the path's order."""
    clip, _ = deal([3] * 40, 4)
    first_seen = list(dict.fromkeys(clip.reshape(-1).tolist()))
    assert first_seen == list(range(40))


@pytest.mark.parametrize("runs,lanes", [([3, 2], 2), ([5, 1], 2), ([], 1)])
def test_runs_that_cannot_fill_the_batches_are_refused(runs: list[int], lanes: int) -> None:
    """A total that leaves a part batch, or a clip longer than the stream, is an error."""
    if not runs:
        assert deal(runs, lanes)[0].shape == (0, 1)
        return
    with pytest.raises(ValueError, match="cannot be dealt"):
        deal(runs, lanes)


@pytest.mark.parametrize("clips_per_batch", RULES)
@pytest.mark.parametrize("fps", [5, 2.5, 1])
def test_every_batch_is_full_and_holds_the_asked_number_of_clips(clips_per_batch: int, fps: float) -> None:
    """Equal runs of consecutive frames, at the stream's rate, of exactly the asked number of clips."""
    if 16 // clips_per_batch > 45 * fps / 5:
        pytest.skip("no synthetic clip is that long at this rate")
    path = _path(32, 32) if fps == 1 else _path()
    stream = _stream(clips_per_batch=clips_per_batch, fps=fps, path=path, n_cycles=1)
    for batch in stream:
        assert batch.images.shape == (16, 3, 8, 8)
        counts = Counter(k.clip for k in batch.keys)
        assert len(counts) == clips_per_batch and set(counts.values()) == {16 // clips_per_batch}
        assert len({k.dwell for k in batch.keys}) == 1
        by_clip: dict[str, list[int]] = {}
        for key in batch.keys:
            by_clip.setdefault(key.clip, []).append(key.frame)
        for frames in by_clip.values():
            assert set(np.diff(frames)) <= {round(5 / fps)}


# ---- the path ----


@pytest.mark.parametrize("clips_per_batch", RULES)
@pytest.mark.parametrize("seed_draws,fps", [("clips", 5), ("clips", 2.5), ("frames", 2.5)])
def test_a_shorter_stream_is_the_longer_ones_opening(clips_per_batch: int, seed_draws: str, fps: float) -> None:
    """The prefix property, under every batch rule, wherever the shorter stream ends."""
    options = {"clips_per_batch": clips_per_batch, "seed_draws": seed_draws, "fps": fps, "seed": 3}
    longest = _delivered(_stream(n_frames=320, **options))
    for n in (16, 80, 96, 160, 240):  # inside a dwell, at a dwell's end, at a cycle's end, in a later cycle
        assert _delivered(_stream(n_frames=n, **options)) == longest[:n]


def test_the_opening_is_the_same_down_to_the_pixels_and_the_keys() -> None:
    """The prefix property on what the loader hands out."""
    short, long = (list(_stream(n_frames=n, clips_per_batch=2, seed=1)) for n in (96, 320))
    for a, b in zip(short, long, strict=False):
        assert torch.equal(a.images, b.images) and a.keys == b.keys and (a.era, a.step) == (b.era, b.step)


@pytest.mark.parametrize("clips_per_batch", RULES)
def test_no_frame_repeats_and_every_cycle_streams_fresh_clips(clips_per_batch: int) -> None:
    """Single pass: no frame twice, no clip in two dwells."""
    stream = _stream(clips_per_batch=clips_per_batch, n_cycles=3)
    frames = _delivered(stream)
    assert len(set(frames)) == len(frames) == 3 * 160
    clips = [{stream._clips[i].name for i in d.clips} for d in stream.walk.dwells]
    assert sum(map(len, clips)) == len(set().union(*clips))  # no clip serves two dwells


def test_dwells_follow_the_cycle_and_hold_only_their_regimes_clips() -> None:
    """Dwells have their exact lengths, eras and boundaries, and only clips of their regime."""
    stream = _stream(n_cycles=2)
    batches = list(stream)
    assert [b.era for b in batches] == [0] * 6 + [1] * 4 + [0] * 6 + [1] * 4
    assert stream.leg_boundary_steps == [6, 10, 16]
    assert stream.era_names == {0: "day", 1: "night"} and stream.num_eras == 2
    keys = [k for b in batches for k in b.keys]
    assert Counter((k.cycle, k.dwell, k.regime) for k in keys) == {
        (0, 0, "day"): 96,
        (0, 1, "night"): 64,
        (1, 2, "day"): 96,
        (1, 3, "night"): 64,
    }
    assert all(k.timeofday == {"day": "daytime", "night": "night"}[k.regime] for k in keys)


def test_a_day_paced_by_the_sun_runs_morning_to_evening_in_every_dwell() -> None:
    """The pacing reaches the delivered frames, in each cycle anew."""
    stream = _stream(path=_path(256, 64), n_cycles=2)
    sunny = {c.clip.name: c for c in with_sun(SOURCE.clips)}
    for dwell in (0, 2):
        order = list(dict.fromkeys(k.clip for b in stream for k in b.keys if k.dwell == dwell))
        sides = [sunny[name].sun_side for name in order]
        assert sides == sorted(sides, key=["rising", "setting"].index) and len(set(sides)) == 2  # type: ignore[arg-type]


def test_a_path_the_catalogue_cannot_fill_says_what_is_short() -> None:
    """The error names the regime and the shortfall, and the reported longest stream is exactly the longest."""
    with pytest.raises(PoolExhausted, match=r"the regime 'night' runs out in cycle \d+ .* it needs 640 frames and has"):
        _stream(path=_path(96, 640), n_cycles=20)
    planner = PathPlanner([c for c in SOURCE.clips if c.usable], parse_path(_path()), Sampling(16), 0)
    found = longest_stream(planner)
    longest = VideoStream(SOURCE, _path(), {}, "clips", n_frames=found["frames"], batch_size=16, workers=0)
    assert len(longest.plan) == found["frames"]
    with pytest.raises(PoolExhausted, match=found["runs_out"]):
        VideoStream(SOURCE, _path(), {}, "clips", n_frames=found["frames"] + 16, batch_size=16, workers=0)


def test_bad_streams_are_refused() -> None:
    """Lengths, regimes, rates and options that cannot work fail when the stream is built."""
    with pytest.raises(ValueError, match="no multiple of the batch size"):
        _stream(path=_path(100, 64))
    with pytest.raises(ValueError, match="multiple of the batch size"):
        _stream(n_frames=100)
    with pytest.raises(ValueError, match="fit both"):
        overlapping = _path()
        overlapping["regimes"]["night"] = {"where": {"place": "nyc"}}
        _stream(path=overlapping)
    with pytest.raises(ValueError, match="visits"):
        undefined = _path()
        undefined["cycle"] = undefined["cycle"][:1]
        _stream(path=undefined)
    with pytest.raises(ValueError, match="no multiple of clips_per_batch"):
        _stream(clips_per_batch=3)
    with pytest.raises(ValueError, match="either|not both"):
        _stream(n_frames=160, n_cycles=1)
    with pytest.raises(ValueError, match="seed_draws"):
        _stream(seed_draws="both")
    with pytest.raises(ValueError, match="order"):
        _stream(order="sorted")
    for fps in (2, 3, 10, 0):
        with pytest.raises(ValueError, match="whole number"):
            stride_for(fps, 5.0)
    assert [stride_for(f, 5.0) for f in (5, 2.5, 5 / 3, 1.25, 1, 0.5)] == [1, 2, 3, 4, 5, 10]


# ---- the seeds ----


def test_what_the_drives_seed_varies_is_a_setting() -> None:
    """The seed draws other clips, or only other frames of the same clips."""

    def clips(stream: VideoStream) -> list[str]:
        return list(dict.fromkeys(name for name, _ in _delivered(stream)))

    a, b = (_stream(seed_draws="clips", seed=s) for s in (1, 2))
    assert set(clips(a)) != set(clips(b))
    a, b = (_stream(seed_draws="frames", seed=s, fps=2.5, clips_per_batch=4) for s in (1, 2))
    assert clips(a) == clips(b)  # the same clips in the same order
    assert _delivered(a) != _delivered(b)  # other frames of them
    assert [n for n, _ in _delivered(a)] == [n for n, _ in _delivered(b)]
    a, b = (_stream(seed_draws="frames", seed=s) for s in (1, 2))
    assert _delivered(a) == _delivered(b)  # at the stored rate there is nothing left to vary
    assert _delivered(_stream(seed=1)) == _delivered(_stream(seed=1))


def test_the_reservations_ignore_the_seed_the_path_and_the_extraction() -> None:
    """The held-out sets depend on their own seed alone."""
    half = SOURCE.without([c.name for c in SOURCE.clips[::2]])
    streams = [
        _stream(),
        _stream(seed=5),
        _stream(path=_path(32, 32), n_cycles=1),
        _stream(source=half, extracted_only=True, path=_path(32, 32), n_cycles=1),
    ]
    assert len({s.reservations.digest() for s in streams}) == 1
    assert len({json.dumps(s.split_fingerprint(), sort_keys=True) for s in streams}) == 1
    assert _stream(reservation_seed=1).reservations.digest() != streams[0].reservations.digest()


# ---- the controls ----


@pytest.mark.parametrize("span", ["stream", "cycle"])
@pytest.mark.parametrize("order", ["iid", "iid_clips"])
@pytest.mark.parametrize("clips_per_batch", RULES)
def test_a_control_delivers_the_walks_frames_and_batch_sizes(clips_per_batch: int, order: str, span: str) -> None:
    """Frame for frame and batch for batch, down to the pixels and keys, only the order differs."""
    options = {"clips_per_batch": clips_per_batch, "seed": 2, "n_frames": 400}  # it ends inside a dwell
    walk, control = _stream(**options), _stream(order=order, shuffle_span=span, **options)
    assert sorted(_delivered(control)) == sorted(_delivered(walk)) and _delivered(control) != _delivered(walk)
    a, b = list(walk), list(control)
    assert [len(x.images) for x in a] == [len(x.images) for x in b] and len(walk) == len(control) == 25
    pixels = [{k: x.images[i] for x in s for i, k in enumerate(x.keys)} for s in (a, b)]
    assert pixels[0].keys() == pixels[1].keys()  # keys too: each frame keeps the walk's regime, dwell and cycle
    assert all(torch.equal(pixels[0][k], pixels[1][k]) for k in pixels[0])
    assert {x.era for x in b} == {0} and control.num_eras == 1 and control.leg_boundary_steps == walk.leg_boundary_steps


@pytest.mark.parametrize("span", ["stream", "cycle"])
@pytest.mark.parametrize("order", ["iid", "iid_clips"])
def test_a_controls_shuffle_follows_the_drives_seed(order: str, span: str) -> None:
    """The seeds of a control are its repeats: over the very same frames, each must deliver another order."""
    options: dict[str, Any] = {"seed_draws": "frames", "clips_per_batch": 2, "n_cycles": 2}
    walks = [_delivered(_stream(seed=s, **options)) for s in (1, 2)]
    assert walks[0] == walks[1]  # at the stored rate the seed moves nothing in the walk, so the shuffle alone can
    one, other, again = (_delivered(_stream(order=order, shuffle_span=span, seed=s, **options)) for s in (1, 2, 1))
    assert one != other and sorted(one) == sorted(other)
    assert one == again


def test_a_controls_cycles_are_shuffled_apart() -> None:
    """Two cycles of as many frames, each shuffled within itself: the second does not repeat the first's permutation."""
    plan = _stream(order="iid", shuffle_span="cycle", n_cycles=2).plan
    frames = list(zip(plan.clip.tolist(), plan.frame.tolist(), strict=True))
    half = len(frames) // 2
    moved = []
    for cycle in (frames[:half], frames[half:]):
        rank = {frame: i for i, frame in enumerate(sorted(cycle))}
        moved.append([rank[frame] for frame in cycle])
    assert sorted(moved[0]) == sorted(moved[1]) == list(range(half)) and moved[0] != moved[1]


@pytest.mark.parametrize("clips_per_batch", RULES)
def test_the_clip_shuffle_keeps_each_clips_frames_in_order(clips_per_batch: int) -> None:
    """Whole clips move; inside a clip nothing does, and the batch rule still holds."""
    options = {"clips_per_batch": clips_per_batch, "n_cycles": 3, "shuffle_span": "stream"}
    walk, control = (_stream(order=o, **options) for o in ("walk", "iid_clips"))

    def runs(stream: VideoStream) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for name, frame in _delivered(stream):
            out.setdefault(name, []).append(frame)
        return out

    assert runs(walk) == runs(control)
    assert list(runs(walk)) != list(runs(control))  # the clips themselves are shuffled
    opening = [{k.dwell for b in s.batches(0, 10) for k in b.keys} for s in (walk, control)]
    assert opening[0] == {0, 1} and len(opening[1]) > 3  # the path is gone: late dwells are in from the start
    for batch in control:
        assert len({k.clip for k in batch.keys}) == clips_per_batch


def test_the_frame_shuffle_mixes_clips_and_regimes_in_a_batch() -> None:
    """After the global shuffle no order is left."""
    batches = list(_stream(order="iid", shuffle_span="stream", n_cycles=3))
    assert np.mean([len({k.clip for k in b.keys}) for b in batches]) > 8
    assert np.mean([len({k.regime for k in b.keys}) for b in batches]) > 1.9


@pytest.mark.parametrize("order", ["iid", "iid_clips"])
def test_only_a_control_shuffled_within_cycles_opens_with_a_shorter_control(order: str) -> None:
    """A shuffle over the whole stream has no prefix property; one within cycles has it at whole cycles."""

    def frames(cycles: int, span: str) -> list[tuple[str, int]]:
        return _delivered(_stream(order=order, shuffle_span=span, n_cycles=cycles, clips_per_batch=2))

    assert frames(3, "cycle")[:320] == frames(2, "cycle")
    assert set(frames(3, "stream")[:320]) != set(frames(2, "stream"))


@pytest.mark.parametrize("order", ["iid", "iid_clips"])
@pytest.mark.parametrize("clips_per_batch", [1, 4])
def test_the_same_day_in_another_order_shares_its_controls(order: str, clips_per_batch: int) -> None:
    """Two orders of the same regimes stream the same frames, so their controls are identical."""

    def pair(kind: str) -> list[list[tuple[str, int]]]:
        paths = (_path(), _path(night_first=True, by="solar_day", descending=True))
        return [_delivered(_stream(path=p, order=kind, clips_per_batch=clips_per_batch)) for p in paths]

    day_first, night_first = pair("walk")
    assert day_first != night_first and sorted(day_first) == sorted(night_first)
    one, other = pair(order)
    assert one == other


# ---- what is held out ----


@pytest.mark.parametrize("order", ["walk", "iid", "iid_clips"])
def test_no_reserved_session_and_no_unusable_clip_is_streamed(order: str) -> None:
    """Even when the path uses up the catalogue."""
    found = longest_stream(PathPlanner(_stream()._clips, parse_path(_path()), Sampling(16), 0))
    stream = _stream(order=order, n_frames=found["frames"])  # as much of the catalogue as the path can take
    rows, held = _by_name(), stream.reservations.held_sessions
    used = {rows[name] for name, _ in _delivered(stream)}
    assert held and all(c.usable and c.session not in held for c in used)
    assert any(not c.usable for c in SOURCE.clips)


def test_the_built_stream_is_checked_against_every_rule() -> None:
    """Each rule, broken by hand, is caught by the check that runs when a stream is built."""
    stream = _stream(clips_per_batch=2)
    plan, rule, clips, held = stream.plan, stream.sampling, stream._clips, stream.reservations.held_sessions
    check_plan(plan, plan, clips, held, rule, "walk")

    def broken(kind: str = "walk", catalogue: Sequence[Clip] = clips, **arrays: np.ndarray) -> None:
        check_plan(dataclasses.replace(plan, **arrays), plan, catalogue, held, rule, kind)

    first = plan.clip[0]
    reserved = [dataclasses.replace(c, session=min(held)) if i == first else c for i, c in enumerate(clips)]
    with pytest.raises(ValueError, match="reserved sessions"):
        broken(catalogue=reserved)
    unusable = [dataclasses.replace(c, session_cross_split=True) if i == first else c for i, c in enumerate(clips)]
    with pytest.raises(ValueError, match="unusable"):
        broken(catalogue=unusable)
    with pytest.raises(ValueError, match="do not have"):
        broken(frame=np.where(np.arange(len(plan)) == 0, 45, plan.frame))
    with pytest.raises(ValueError, match="repeats"):
        broken(clip=np.r_[plan.clip[:-1], plan.clip[0]], frame=np.r_[plan.frame[:-1], plan.frame[0]])
    swapped = np.r_[8, np.arange(1, 8), 0, np.arange(9, len(plan))]  # trade frames between a batch's two clips
    with pytest.raises(ValueError, match="different clips"):
        broken(clip=plan.clip[swapped], frame=plan.frame[swapped])
    with pytest.raises(ValueError, match="consecutive"):
        order = np.r_[1, 0, np.arange(2, len(plan))]
        broken(clip=plan.clip[order], frame=plan.frame[order])
    with pytest.raises(ValueError, match="not the walk's"):
        spare = next(i for i in range(len(clips)) if i not in set(plan.clip.tolist()))
        broken("iid", clip=np.r_[plan.clip[:-1], spare], frame=np.r_[plan.frame[:-1], 0])


def test_the_probes_read_the_reserved_keyframes() -> None:
    """Canary and settling pool hold the reserved clips' keyframes, labels and strata."""
    stream = _stream()
    support = stream.eval_sets.probe_support
    names, rows = stream.reservations.sets["canary_support"], _by_name()
    assert support.images.shape == (9, 3, 8, 8) and Counter(support.labels.tolist()) == {0: 3, 1: 3, 2: 3}
    assert support.labels.tolist() == [SOURCE.scenes.index(str(rows[n].scene)) for n in names]
    expected = torch.from_numpy(fit(SOURCE.keyframe(names[0]), (8, 8))).float() / 255
    assert torch.equal(support.images[0], expected)
    assert support.groups is not None
    times = [stream.eval_sets.group_names[g] for g in support.groups.tolist()]
    assert times == [rows[n].timeofday for n in names]
    assert stream.selection_sets is None
    settle = stream.labelled_pool("well")
    assert len(settle.images) == 9 and sum(len(b.images) for b in stream.stationary_batches()) == 9
    with pytest.raises(ValueError, match="drive"):
        stream.labelled_pool("drive")


# ---- the loader ----


def test_every_frame_carries_the_keys_of_its_clip_and_the_pixels_match() -> None:
    """Clip, session, times, sun, place and labels agree with the catalogue, and the image with the clip."""
    rows = _by_name()
    for batch in _stream(fps=2.5, clips_per_batch=4, n_cycles=1):
        for image, key in zip(batch.images, batch.keys, strict=True):
            clip = rows[key.clip]
            frame, at = SOURCE.frames(key.clip, [key.frame])[0]
            assert torch.equal(image, torch.from_numpy(fit(frame, (8, 8))).float() / 255)
            assert key.time_s == at == key.frame / 5
            labels = (clip.session, clip.place, clip.timeofday, clip.weather, clip.scene)
            assert (key.session, key.place, key.timeofday, key.weather, key.scene) == labels
            assert key.clock is not None and key.clock[:10] in (clip.local_date, key.clock[:10])
            start = f"{clip.local_date} {clip.local_time}"
            elapsed = np.datetime64(key.clock.replace(" ", "T")) - np.datetime64(start.replace(" ", "T"))
            assert abs(elapsed / np.timedelta64(1, "s") - at) <= 1
            assert key.sun_elevation == pytest.approx(clip.sun_elevation, abs=0.06)


@pytest.mark.parametrize("order", ["walk", "iid"])
def test_the_batches_do_not_depend_on_the_number_of_workers(order: str) -> None:
    """Threads that finish out of turn change nothing."""

    class Jittery(SyntheticClipSource):
        def frames(self, name: str, indices: Sequence[int]) -> list[Frame]:
            time.sleep(0.004 * (int(name[:8], 16) % 3))  # threads finish out of turn
            return super().frames(name, indices)

    source = Jittery(n_rides=200, size=(9, 16))
    passes = [
        list(_stream(source=source, order=order, workers=w, prefetch=p, clips_per_batch=2, n_cycles=1))
        for w, p in ((0, 1), (1, 1), (3, 2), (6, 8))
    ]
    for other in passes[1:]:
        assert len(other) == len(passes[0])
        for a, b in zip(passes[0], other, strict=True):
            assert torch.equal(a.images, b.images) and a.keys == b.keys and a.step == b.step


def test_the_loader_reads_only_a_bounded_number_of_batches_ahead() -> None:
    """Memory is bounded, and an abandoned pass leaves no thread behind."""
    started: set[int] = set()
    lock = threading.Lock()

    class Watched(VideoStream):
        def _read(self, step: int) -> tuple[np.ndarray, list[float], np.ndarray | None]:
            with lock:
                started.add(step)
            return super()._read(step)

    stream = Watched(SOURCE, _path(), RESERVED, "clips", n_cycles=3, batch_size=16, input_size=8, workers=4, prefetch=5)
    batches = iter(stream)
    for done in range(8):
        next(batches)
        time.sleep(0.02)
        assert max(started) < done + 5  # the batch handed over and at most four more
    batches.close()  # type: ignore[attr-defined]
    time.sleep(0.05)
    assert max(started) < 13 and not [t for t in threading.enumerate() if t.name.startswith("clips")]


def test_a_stream_can_be_read_from_any_step() -> None:
    """Starting late gives the same batches without reading the earlier ones."""
    stream = _stream(workers=2)
    whole = list(stream)
    part = list(stream.batches(5, 9))
    assert [b.step for b in part] == [5, 6, 7, 8]
    assert all(torch.equal(a.images, b.images) for a, b in zip(whole[5:9], part, strict=True))
    assert isinstance(whole[0], VideoBatch) and len(whole) == len(stream)


@pytest.mark.parametrize("size,shape", [(24, (24, 24)), ([12, 20], (12, 20))])
def test_the_input_size_is_a_side_or_a_pair(size: int | list[int], shape: tuple[int, int]) -> None:
    """Square or 16:9 inputs, as floats in [0, 1]."""
    batch = next(iter(_stream(input_size=size)))
    assert batch.images.shape == (16, 3, *shape)
    assert batch.images.dtype == torch.float32 and 0 <= float(batch.images.min()) <= float(batch.images.max()) <= 1


def test_a_clip_that_is_not_extracted_stops_the_stream_before_it_starts() -> None:
    """It fails when built, naming the clip, unless told to use only what is there."""
    needed = _delivered(_stream())[0][0]
    source = SOURCE.without([needed])
    with pytest.raises(FileNotFoundError, match=needed):
        _stream(source=source)
    assert needed not in {name for name, _ in _delivered(_stream(source=source, extracted_only=True))}


# ---- real clip files ----


@pytest.fixture(name="on_disk", scope="module")
def _on_disk(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The synthetic clips written as an extraction leaves them: clip files, manifest, catalogue and keyframes."""
    root = tmp_path_factory.mktemp("bdd")
    small = SyntheticClipSource(n_rides=60, size=(18, 32))
    lines = []
    for clip in small.clips:
        n = clip.n_frames or 0
        frames = small.frames(clip.name, range(n))
        meta = {"name": clip.name, "fps": 5.0}
        jpegs = [encode_jpeg(image) for image, _ in frames]
        write_clip_file(clip_path(root / "frames", clip.name), jpegs, [t for _, t in frames], meta)
        lines.append(json.dumps({"name": clip.name, "n_frames": n}))
        (root / "keyframes").mkdir(exist_ok=True)
        small.keyframe(clip.name).save(root / "keyframes" / f"{clip.name}.jpg")
    (root / "frames" / "manifest.jsonl").write_text("\n".join(lines) + "\n")
    write_catalogue(small.clips, root / "clips.jsonl")
    return root


def _disk_source(root: Path, stored_fps: float = 5.0) -> BDDClipSource:
    return BDDClipSource(
        str(root / "clips.jsonl"), str(root / "frames"), str(root / "keyframes"), stored_fps=stored_fps
    )


def test_a_stream_reads_the_extracted_clip_files(on_disk: Path) -> None:
    """The same stream over files in the extraction's own format, against a direct read."""
    source = _disk_source(on_disk)
    small = {**RESERVED, "head_settle": {"total": 3}}
    options = {"source": source, "reservations": small, "path": _path(64, 64), "n_cycles": 1, "input_size": [18, 32]}
    for order in ("walk", "iid"):
        batches = list(_stream(order=order, workers=3, **options))
        assert len(batches) == 8
        for batch in batches:
            for image, key in zip(batch.images, batch.keys, strict=True):
                file = ClipFile(clip_path(on_disk / "frames", key.clip))
                direct = torch.from_numpy(fit(file.frame(key.frame), (18, 32))).float() / 255
                assert torch.equal(image, direct) and key.time_s == pytest.approx(file.times[key.frame])
    assert _stream(**options).eval_sets.probe_query.images.shape == (9, 3, 18, 32)


def test_near_and_far_frames_of_a_clip_read_alike(on_disk: Path) -> None:
    """Reading neighbours in one request returns the same frames as one by one."""
    source = _disk_source(on_disk)
    clip = max(source.clips, key=lambda c: c.n_frames or 0)
    file = ClipFile(clip_path(on_disk / "frames", clip.name))
    last = (clip.n_frames or 0) - 1
    for indices in ([0], [last], [3, 4, 5], [0, last], [0, 5, 10, 15], [2, 4, 6]):
        read = source.frames(clip.name, indices)
        assert all(
            np.array_equal(np.asarray(a), np.asarray(file.frame(i))) for (a, _), i in zip(read, indices, strict=True)
        )
    for indices in ([last + 1], [-1], []):
        with pytest.raises(IndexError):
            source.frames(clip.name, indices)


def test_missing_wrong_or_cut_clip_files_fail_loudly(on_disk: Path, tmp_path: Path) -> None:
    """No clip file problem passes silently."""
    source = _disk_source(on_disk)
    with pytest.raises(FileNotFoundError, match="not extracted"):
        source.frames("ffffffff-00000000", [0])
    with pytest.raises(ValueError, match="fps"):
        _disk_source(on_disk, stored_fps=2.0).frames(source.clips[0].name, [0])
    name = source.clips[0].name
    broken = BDDClipSource(
        str(on_disk / "clips.jsonl"), str(tmp_path), str(tmp_path), str(on_disk / "frames/manifest.jsonl")
    )
    target = clip_path(tmp_path, name)
    target.parent.mkdir(parents=True)
    whole = clip_path(on_disk / "frames", name).read_bytes()
    target.write_bytes(whole)
    broken.frames(name, [0])
    target.write_bytes(whole[: len(whole) // 2])
    with pytest.raises(OSError):
        broken.frames(name, [source.clips[0].n_frames - 1])  # type: ignore[operator]


# ---- the reader ----

_SCENES = ("city street", "highway", "residential")
_SELECTION = {
    "selection_support": {"axes": {"scene": list(_SCENES)}, "per_cell": 4},
    "selection_query": {"axes": {"scene": list(_SCENES)}, "per_cell": 3},
}
_READ = [
    "stream=video",
    "stream/path=synthetic",
    "stream/reservations=synthetic",
    "+stream.reservations.selection_support={axes:{scene:[city street,highway,residential]},per_cell:4}",
    "+stream.reservations.selection_query={axes:{scene:[city street,highway,residential]},per_cell:3}",
    "stream.n_cycles=1",
    "batch_size=16",
    "img_size=16",
    "threads=1",
    "knn_k=3",
    "probe_per_class=4",
    "pool.kind=selection",
]


def test_the_selection_set_carries_the_catalogues_labels() -> None:
    """Support first, then query, each keyframe with its scene, time of day and weather; no clip of it is streamed."""
    stream = _stream(reservations={**RESERVED, **_SELECTION})
    frames, n_support = stream.selection_frames()
    names = [*stream.reservations.sets["selection_support"], *stream.reservations.sets["selection_query"]]
    assert (n_support, len(names), frames.images.shape) == (12, 21, (21, 3, 8, 8))
    by_name = {c.name: c for c in SOURCE.clips}
    for i, name in enumerate(names):
        clip = by_name[name]
        assert frames.canary_names[int(frames.canary[i])] == clip.scene
        assert frames.stratum is not None and frames.stratum_names[int(frames.stratum[i])] == clip.timeofday
        assert frames.regime_names[int(frames.era_key[i])] == f"{clip.timeofday}·{clip.weather}"
        assert np.array_equal(frames.images[i].numpy(), fit(SOURCE.keyframe(name), (8, 8)))
    assert not {n for n, _ in _delivered(stream)} & set(names)
    sets = stream.selection_sets
    assert sets is not None and torch.equal(sets.probe_support.labels, frames.canary[:12])
    with pytest.raises(ValueError, match="no selection set"):
        _stream().selection_frames()


def test_a_selection_clip_without_a_time_of_day_is_still_read() -> None:
    """The set is drawn by scene, so BDD's ``undefined`` times of day come with it: a stratum of their own."""
    options = {**RESERVED, **_SELECTION}
    odd = _stream(reservations=options).reservations.sets["selection_query"][0]
    source = copy.copy(SOURCE)
    source.clips = [dataclasses.replace(c, timeofday="undefined") if c.name == odd else c for c in SOURCE.clips]
    stream = _stream(source=source, reservations=options)
    frames, _ = stream.selection_frames()
    assert frames.stratum is not None
    assert frames.stratum_names[3] == "undefined" and (frames.stratum == 3).nonzero().tolist() == [[12]]
    assert stream.selection_sets is not None and stream.selection_sets.probe_query.groups is None


def test_the_reader_reads_the_selection_set_with_its_objects(on_disk: Path, tmp_path: Path) -> None:
    """End to end on files in BDD's layout: the scene, an object task from the labels file, and a large-object one."""
    clips = _disk_source(on_disk).clips
    records = []
    for i, clip in enumerate(clips):
        boxes = [{"category": "car", "box2d": {"x1": 0, "y1": 0, "x2": 640 if i % 4 else 64, "y2": 72}}] * (i % 2)
        records.append({"name": f"{clip.name}.jpg", "labels": boxes})
    (tmp_path / "labels.json").write_text(json.dumps(records))
    where = [
        "data=bdd_clips",
        f"data.catalogue={on_disk / 'clips.jsonl'}",
        f"data.frames_dir={on_disk / 'frames'}",
        f"data.keyframes_dir={on_disk / 'keyframes'}",
        f"data.labels_file={tmp_path / 'labels.json'}",
    ]
    small = [
        "stream.reservations.canary_support.per_cell=2",
        "stream.reservations.canary_query.per_cell=2",
        "stream.reservations.head_settle.total=3",
        "stream.extracted_only=true",
        "stream.path.cycle=[{regime:day,frames:64},{regime:night,frames:64}]",
    ]
    tasks = "tasks=[scene,'presence:car','large_cell:car:0.04']"
    config = _compose([*where, *_READ, *small, tasks], "read_adaptation")
    summary = _load_script("read_adaptation").run(config, tmp_path / "read")
    assert summary["pool"] == {"kind": "selection", "n_fit": 12, "n_query": 9}
    assert {"scene|knn", "scene|linear", "presence:car|linear"} <= set(summary["encoders"]["b5"]["bacc"])

    pool, _, query = _load_script("read_adaptation").build_pool(config)
    order = {c.name: i for i, c in enumerate(clips)}
    stream = instantiate(config.stream, source=instantiate(config.data))
    rows = [order[n] for n in stream.reservations.sets["selection_query"]]
    assert adaptation.task_labels(pool, "presence:car")[query].tolist() == [i % 2 for i in rows]
    # 640 x 72 of 1280 x 720 is 5% of the frame, 64 x 72 half a percent
    assert adaptation.task_labels(pool, "large_cell:car:0.04")[query].tolist() == [
        int(i % 2 and i % 4 > 0) for i in rows
    ]


def test_the_reader_refuses_a_drive_that_held_out_other_clips(tmp_path: Path) -> None:
    """A video drive's report says what it held out; read on another reservation, it could be read on its own diet."""
    reserve = [o for o in _READ if o.startswith("+stream")]
    _load_script("run_deploy_harness").run_deploy(
        _compose([*_DRIVE, *reserve, "checkpoint_legs=final", "max_steps=2"]), tmp_path / "drive"
    )
    end = tmp_path / "drive" / "checkpoints" / "s0" / "final.pt"
    read = ["data=clip_synthetic", *_READ, "~encoders", f"+encoders=[{{name:end,kind:checkpoint,path:'{end}'}}]"]
    script = _load_script("read_adaptation")
    summary = script.run(_compose(read, "read_adaptation"), tmp_path / "same")
    assert set(summary["encoders"]) == {"end"}
    with pytest.raises(ValueError, match="held out other clips"):
        script.run(_compose([*read, "stream.reservation_seed=1"], "read_adaptation"), tmp_path / "other")


# ---- the drive harness ----


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", _REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(overrides: list[str], config_name: str = "deploy") -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        return compose(config_name=config_name, overrides=overrides)


_DRIVE = [
    "data=clip_synthetic",
    "stream=video",
    "stream/path=synthetic",
    "stream/reservations=synthetic",
    "stream.seed_draws=clips",
    "stream.n_cycles=1",
    "stream.clips_per_batch=2",
    "stream.workers=2",
    "batch_size=16",
    "img_size=16",
    "monitor.knn_k=3",
    "eval_every=6",
    "seeds=[0]",
]


@pytest.mark.parametrize("order", ["walk", "iid", "iid_clips"])
def test_the_drive_harness_runs_on_the_video_stream(order: str, tmp_path: Path) -> None:
    """End to end on CPU: the walk and both controls, with checkpoints at matched steps."""
    legs = ["checkpoint_legs=true", f"stream.order={order}"]
    _load_script("run_deploy_harness").run_deploy(_compose([*_DRIVE, *legs]), tmp_path)
    (path,) = (tmp_path / "reports").glob("*.json")
    report = json.loads(path.read_text())
    assert report["validation"]["passed"]
    config = report["config"]
    assert (config["diet"], config["order"], config["video"]["n_frames"]) == ("video", order, 192)
    (log,) = tmp_path.glob("*_live.jsonl")
    losses = [r for r in map(json.loads, log.read_text().splitlines()) if r["series"] == "loss"]
    assert [r["step"] for r in losses] == list(range(12))
    assert {r["era"] for r in losses} == ({0, 1} if order == "walk" else {0})
    saved = {p.name for p in (tmp_path / "checkpoints" / "s0").glob("*.pt")}
    assert saved == {"step00006.pt", "final.pt"}  # the same matched step in the walk and in its controls


def test_a_stream_must_be_told_its_path_and_defaults_to_p13s_choices() -> None:
    """The path has no default. The rest are P1.3's: own clips per seed, 5 fps, controls shuffled within cycles."""
    with pytest.raises(Exception, match="stream/path"):
        _compose(["data=clip_synthetic", "stream=video"])
    config = _compose([o for o in _DRIVE if "seed_draws" not in o])
    assert (config.stream.seed_draws, config.stream.fps, config.stream.shuffle_span) == ("clips", 5, "cycle")


# ---- the planning script ----


def test_the_capacity_table_reports_the_longest_stream_and_what_limits_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fewer clips or a lower rate shorten the stream, and the limits follow from its length."""
    script = _load_script("plan_video_stream")
    usable = [c for c in SOURCE.clips if c.usable]
    held = frozenset(str(c.session) for c in usable[::2])
    monkeypatch.setattr(script, "held_out", lambda clips: {"none": frozenset(), "half": held})
    options = {"paths": ["synthetic"], "fps": [5, 2.5], "clips_per_batch": [2], "target": 960, "seeds": 3}
    rows = script.capacity(OmegaConf.create({"batch_size": 16, "seed": 0, "capacity": options}), SOURCE.clips, 5.0)
    frames = {(r["fps"], r["reservation"]): r["frames"] for r in rows}
    assert len(rows) == 4 and frames[5, "none"] > frames[5, "half"] and frames[5, "none"] > frames[2.5, "none"]
    for row in rows:
        assert row["frames"] <= sum(r["frames"] for r in row["regimes"].values())
        assert row["runs_out"] in ("day", "night") and row["runs_out"] in row["why"]
        assert row["holds_target"] == (row["frames"] >= 960)
        assert row["holds_target_for_all_seeds_on_disjoint_clips"] == (row["frames"] >= 2880)


def test_the_contact_sheet_shows_the_streams_own_frames(tmp_path: Path) -> None:
    """One row per clip in stream order, its frames in order, each with its key."""
    script = _load_script("plan_video_stream")
    options = OmegaConf.create({"sheet": {"rows": 3, "columns": 4, "every": 2, "width": 32}})
    stream = _stream(input_size=[18, 32])
    path = script.sheet(options, stream, tmp_path)
    keys = json.loads(path.with_suffix(".json").read_text())
    clips = list(dict.fromkeys(name for name, _ in _delivered(stream)))
    assert path.is_file() and [k["clip"] for k in keys[::4]] == clips[::2][:3]
    for row in range(3):
        frames = [k["frame"] for k in keys if k["row"] == row]
        assert len(frames) == 4 and frames == sorted(frames)
