"""What the video streams hold, beyond their length in frames (P1.3.0, the video stream and its controls).

Four parts, all on the real catalogue with P1.2.5-sized reservations, at 5 fps and one clip per batch unless named:
  length  how many clips stand behind a number of frames: near the target length, at the longest stream, and at 2.5 fps;
  seeds   the share of clips two drive seeds have in common, over ten pairs of seeds, in the whole stream and per regime;
  cycles  what holds at whole cycles only: the controls' openings, and the frames and controls the two weather orders share;
  light   the fleet day the smoke drive ran on (seed 1): the sun at the change to dusk, and how much two neighbouring clips
          differ in brightness (their keyframes' mean grey level) against any two clips of the same dwell.
The first part checks itself against the smoke drive's own record (its clips and the digest of its frames) and against
stream_capacity.json. Reads the share and outputs/p130; run from the repo root, on CPU (two minutes, six processes).
Writes stream_checks.json beside itself.
"""

import json
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import cache
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
CONFIGS = Path("cafl4ds/configs/stream")
DRIVE = Path("outputs/p130/smoke_long/simsiam/corpus/manifest.json")
FLEET, UNEVEN, BY_DAY, BY_WEATHER, PLACE = "fleet_day", "fleet_day_uneven", "weather_by_day", "weather_by_weather", "place_nyc_bay"
CYCLE = {FLEET: 102_400, UNEVEN: 179_200, BY_DAY: 96_000, BY_WEATHER: 96_000, PLACE: 102_400}
TARGET = 512_000
SEEDS = (1, 2, 3, 4, 5)


def load(name: str) -> dict:
    from omegaconf import OmegaConf

    return OmegaConf.to_container(OmegaConf.load(CONFIGS / name))


@cache
def source():  # noqa: ANN201
    from loguru import logger

    from cafl4ds.data.clips import BDDClipSource

    logger.remove()
    return BDDClipSource(str(BDD / "catalogue/clips_train.jsonl"), str(BDD / "frames/fps5_s384"), str(BDD / "images/100k/train"))


def build(job: tuple) -> dict:
    """One stream: per frame its clip and index; per run of a clip its name, regime and dwell (walk only)."""
    from cafl4ds.data.video_stream import VideoStream

    path, order, n_frames, seed, fps = job
    s = VideoStream(source=source(), path=load(f"path/{path}.yaml"), reservations=load("reservations/p125_sizes.yaml"),
                    seed_draws="clips", batch_size=32, seed=seed, n_frames=n_frames, order=order, fps=fps)  # fmt: skip
    clip, frame, dwell = s.plan.clip, s.plan.frame, s.plan.dwell
    names = np.array([c.name for c in s._clips])
    out = {"clips": len(np.unique(clip))}
    if order == "walk":
        first = np.r_[True, clip[1:] != clip[:-1]]
        regime = np.array([d.regime for d in s.plan.dwells])
        out |= {"name": names[clip[first]], "regime": regime[dwell[first]], "dwell": dwell[first]}
        out["digest"] = s.describe()["digest"] if (path, n_frames, seed, fps) == (FLEET, TARGET, 1, 5) else None
    keep = n_frames == TARGET or order != "walk"
    return out | ({"key": clip.astype(np.int64) * 100_000 + frame} if keep and seed == 1 and fps == 5 else {})


def longest(path: str) -> tuple[int, int]:
    """Frames and clips of the longest walk of whole dwells (seed 0, as stream_capacity.json counts it)."""
    from cafl4ds.data.reservations import parse_request, reserve
    from cafl4ds.data.video_plan import PathPlanner, PoolExhausted, Sampling, parse_path

    clips = source().clips
    pool = reserve(clips, {k: parse_request(v) for k, v in load("reservations/p125_sizes.yaml").items()}, 0).stream_clips(clips)
    planner, frames, used = PathPlanner(pool, parse_path(load(f"path/{path}.yaml")), Sampling(32), 0), 0, 0
    while True:
        try:
            dwell = planner.next_dwell()
        except PoolExhausted:
            return frames, used
        frames, used = frames + 32 * dwell.batches, used + len(dwell.clips)


def shared(a: set, b: set) -> float:
    return len(a & b) / ((len(a) + len(b)) / 2)


def overlap(walks: list[dict]) -> dict:
    """The share of clips two seeds have in common: mean over the pairs of seeds, overall and per regime."""
    pair = lambda sets: round(float(np.mean([shared(x, y) for x, y in combinations(sets, 2)])), 3)  # noqa: E731
    regimes = np.unique(walks[0]["regime"])
    return {"all": pair([set(w["name"]) for w in walks]),
            "by_regime": {str(r): pair([set(w["name"][w["regime"] == r]) for w in walks]) for r in regimes}}  # fmt: skip


def grey(name: str) -> float:
    from PIL import Image

    image = Image.open(BDD / f"images/100k/train/{name}.jpg")
    image.draft("L", (160, 90))
    return float(np.asarray(image.convert("L").resize((64, 36))).mean())


if __name__ == "__main__":
    lengths = {FLEET: (409_600, TARGET), UNEVEN: (537_600,), BY_DAY: (384_000, 480_000, TARGET, 576_000), PLACE: (409_600, TARGET)}
    jobs = [(p, "walk", n, s, 5) for p, ns in lengths.items() for n in ns for s in SEEDS]
    jobs += [(BY_WEATHER, "walk", TARGET, 1, 5), (FLEET, "walk", TARGET, 1, 2.5)]
    controls = ("iid", "iid_clips")
    steps = (800, 3200, 7200, 12_800)
    jobs += [(p, o, TARGET, 1, 5) for p in (FLEET, BY_DAY, BY_WEATHER) for o in controls]
    jobs += [(p, o, 480_000, 1, 5) for p in (BY_DAY, BY_WEATHER) for o in controls]
    jobs += [(FLEET, o, 32 * n, 1, 5) for o in controls for n in steps]
    with ProcessPoolExecutor(6) as pool:
        ends = dict(zip(CYCLE, pool.map(longest, CYCLE), strict=True))
        got = dict(zip(jobs, pool.map(build, jobs), strict=True))

    smoke = got[(FLEET, "walk", TARGET, 1, 5)]
    recorded = json.loads(DRIVE.read_text())["config"]["video"]
    assert (smoke["clips"], smoke["digest"]) == (recorded["clips"], recorded["digest"]), "not the smoke drive's stream"
    capacity = {
        r["path"]: r["frames"]
        for r in json.loads((HERE / "stream_capacity.json").read_text())
        if (r["fps"], r["clips_per_batch"], r["reservation"]) == (5, 1, "today")
    }
    assert all(capacity[p] == frames for p, (frames, _) in ends.items()), (capacity, ends)

    length = {
        p: {
            "cycle_frames": CYCLE[p],
            "clips_at": {n: got[(p, "walk", n, 1, 5)]["clips"] for n in lengths.get(p, (TARGET,))},
            "longest": {"frames": ends[p][0], "clips": ends[p][1]},
        }
        for p in CYCLE
    }
    length[FLEET]["clips_at_half_the_rate"] = {TARGET: got[(FLEET, "walk", TARGET, 1, 2.5)]["clips"]}

    same = lambda a, b: round(len(np.intersect1d(a, b)) / len(a), 3)  # noqa: E731
    at = lambda p, o, n: got[(p, o, n, 1, 5)]["key"]  # noqa: E731
    cycles = {
        "fleet_day_control_against_the_opening_of_the_long_one": {
            o: {n: {"whole_cycles": 32 * n % CYCLE[FLEET] == 0, "same_frames": same(at(FLEET, o, 32 * n), at(FLEET, o, TARGET)[: 32 * n]),
                    "same_order": bool(np.array_equal(at(FLEET, o, 32 * n), at(FLEET, o, TARGET)[: 32 * n]))} for n in steps}
            for o in controls
        },
        "two_weather_orders_at_512000_frames": {
            "same_frames": same(at(BY_DAY, "walk", TARGET), at(BY_WEATHER, "walk", TARGET)),
            "same_control": {o: bool(np.array_equal(at(BY_DAY, o, TARGET), at(BY_WEATHER, o, TARGET))) for o in controls},
        },
        "two_weather_orders_at_480000_frames": {
            "same_control": {o: bool(np.array_equal(at(BY_DAY, o, 480_000), at(BY_WEATHER, o, 480_000))) for o in controls},
        },
    }  # fmt: skip

    rows = map(json.loads, (BDD / "catalogue/clips_train.jsonl").open())
    height = {r["name"]: r["sun_elevation"] for r in rows}
    names, regime, dwell = smoke["name"], smoke["regime"], smoke["dwell"]
    sun = np.array([height[n] for n in names])
    with ThreadPoolExecutor(6) as pool:
        bright = np.array(list(pool.map(grey, names)))
    to_dusk = [(sun[dwell == k][-1], sun[dwell == k + 1][0]) for k in range(dwell.max()) if regime[dwell == k][0] == "day"]
    gaps = {}
    for r in ("day", "dusk", "night"):
        per_dwell = [bright[dwell == k] for k in np.unique(dwell[regime == r])]
        i = [np.triu_indices(len(x), 1) for x in per_dwell]
        gaps[r] = {
            "neighbours": round(float(np.concatenate([np.abs(np.diff(x)) for x in per_dwell]).mean()), 1),
            "any_two_of_the_dwell": round(float(np.mean([np.abs(x[a] - x[b]).mean() for x, (a, b) in zip(per_dwell, i, strict=True)])), 1),
        }
    light = {
        "sun_at_the_last_day_clip_and_the_first_dusk_clip": [round(float(v), 1) for v in np.mean(to_dusk, axis=0)],
        "dusk_clips_with_the_sun_above_20_degrees": round(float((sun[regime == "dusk"] > 20).mean()), 3),
        "brightness_gap_grey_levels": gaps,
    }

    out = {
        "about": "5 fps, one clip per batch, P1.2.5-sized reservations; seeds: mean over the ten pairs of five drive seeds",
        "length": length,
        "seeds": {p: {n: overlap([got[(p, "walk", n, s, 5)] for s in SEEDS]) for n in ns} for p, ns in lengths.items()},
        "cycles": cycles,
        "light_on_the_fleet_day": light,
    }
    (HERE / "stream_checks.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))
