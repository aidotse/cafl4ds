"""Two questions about the count-once test's own support (P1.3.0, why the count-once test decides).

sessions  The test treats the val frames as independent. Frames filmed in one driving session could be alike, and then they would carry less
          information than their count. So the frames' share of an effect's variance is computed twice: frame by frame, and with the frames of
          one session summed first. A ratio of 1 says the frames of a session behave as independent ones. On P1.2.5's and P1.1.4's drives as
          P1.3.1 read them (five seeds per order, C = 1), kNN and linear, both tasks, four arms: with one probe fit, as the tables of detectable
          effects, and with the ten fits averaged.
splits    The check on real healthy drives splits one fixed set of drives into two groups at random. What does that check give on numbers that
          have nothing to do with drives? Fifteen fixed numbers of several shapes, 100,000 random splits into five and five.

A val frame's session comes from the raw info files (its ride, and rides linked by catalogue_build.json as two cameras in one car). The match of
frames to clips is checked against the referee's own scene labels. Reads the share and outputs/p131/q1; run from the repo root, on CPU, in under a
minute. Writes count_once_support.json beside itself.
"""

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import stats

HERE, READS = Path(__file__).resolve().parent, Path("outputs/p131/q1")
BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
ARMS, TASKS = ("dino_simsiam", "mae_je", "dino_dino", "mae"), ("scene", "presence_cell:traffic light")
SCENES = ("city street", "highway", "residential")


def rides(members: list[str]) -> list[tuple[str, str | None]]:
    with zipfile.ZipFile(BDD / "info/bdd100k_info.zip") as archive:
        raw = ((Path(m).stem, archive.read(m)) for m in members)
        return [(name, json.loads(text).get("rideID") if text.strip() else None) for name, text in raw]


def sessions() -> tuple[np.ndarray, np.ndarray]:
    """Per labelled val frame, in the referee's order: its session and its scene."""
    with zipfile.ZipFile(BDD / "info/bdd100k_info.zip") as archive:
        members = [m for m in archive.namelist() if "/val/" in m and m.endswith(".json")]
    with ProcessPoolExecutor(6) as pool:
        ride = dict(r for part in pool.map(rides, [members[i::50] for i in range(50)]) for r in part)
    linked: dict[str, str] = {}

    def root(r: str) -> str:
        while linked.get(r, r) != r:
            r = linked[r]
        return r

    for pair in json.loads((HERE / "catalogue_build.json").read_text())["companion_rides"]:
        low, high = sorted(root(r) for r in pair)
        linked[high] = low
    names, scenes = [], []
    for r in json.loads((BDD / "geometry/bdd100k_labels_images_val_box2d.json").read_text()):
        a = r["attributes"]
        known = all(a.get(k) not in (None, "undefined") for k in ("timeofday", "weather", "scene"))
        if known and a["scene"] in SCENES and (BDD / "images/100k/val" / r["name"]).is_file():
            names.append(Path(r["name"]).stem)
            scenes.append(a["scene"])
    return np.array([root(ride[n]) if ride[n] else f"alone {n}" for n in names]), np.array(scenes)


def ratio(effect: np.ndarray, y: np.ndarray, group: np.ndarray) -> float:
    """Variance of the balanced mean with each group's frames summed first, over the same with the frames apart."""
    classes, size = np.unique(y, return_counts=True)
    part = effect.astype(float).copy()
    for c, n in zip(classes, size, strict=True):
        part[y == c] = (part[y == c] - part[y == c].mean()) / (len(classes) * n)
    return float((np.bincount(np.unique(group, return_inverse=True)[1], part) ** 2).sum() / (part**2).sum())


def false_alarms(values: np.ndarray, rng: np.random.Generator, splits: int = 100_000) -> float:
    """How often a t-test at 5% calls two random groups of five of the same fixed numbers different."""
    drawn = np.argsort(rng.random((splits, len(values))), axis=1)[:, :10]
    return float((stats.ttest_ind(values[drawn[:, :5]], values[drawn[:, 5:]], axis=1, equal_var=False).pvalue < 0.05).mean())


if __name__ == "__main__":
    session, scene = sessions()
    kinds = [f"{contrast}, {fits}" for contrast in ("gain", "walk_minus_iid") for fits in ("one fit", "ten fits")]
    found: dict[str, list[float]] = {k: [] for k in kinds}
    shuffled: dict[str, list[float]] = {k: [] for k in kinds}
    rng = np.random.default_rng(0)
    for arm in ARMS:
        read = lambda name: np.load(READS / arm / f"{name}.npz")  # noqa: E731, B023
        pool, floor = read("pool"), read("floor")
        group = session[pool["query_index"]]
        code = {s: i for i, s in enumerate(SCENES)}
        assert (np.array([code[s] for s in scene[pool["query_index"]]]) == pool["labels|scene"]).all()
        walk, iid = ([read(f"{order}_s{s}_end") for s in range(1, 6)] for order in ("walk", "iid"))
        for task in TASKS:
            at = pool["pos|" + task]
            y = pool["labels|" + task][at]
            for rung in ("knn", "linear"):
                key = f"{task}|{rung}"
                mean = lambda drives: np.mean([d[key] for d in drives], axis=0)  # noqa: E731, B023 — [fits, frames]
                for contrast, effect in (("gain", mean(walk) - floor[key]), ("walk_minus_iid", mean(walk) - mean(iid))):
                    for fits, value in (("one fit", effect[0]), ("ten fits", effect.mean(axis=0))):
                        found[f"{contrast}, {fits}"].append(ratio(value, y, group[at]))
                        shuffled[f"{contrast}, {fits}"].append(ratio(value, y, rng.permutation(group[at])))
    size = np.unique(group, return_counts=True)[1]  # the scene task reads every query frame
    summary = lambda v: {"reads": len(v), "median": round(float(np.median(v)), 4), "min": round(min(v), 4), "max": round(max(v), 4)}  # noqa: E731
    shapes = {
        "normal": rng.normal(size=15), "one far outlier": np.r_[rng.normal(size=14), 20.0], "two far clusters": np.r_[rng.normal(size=8), 50 + rng.normal(size=7)],
        "an even trend": np.arange(15.0), "heavy tails (Cauchy)": rng.standard_cauchy(15),
    }  # fmt: skip
    out = {
        "sessions": {
            "scene_frames": len(group), "sessions": len(size), "share_of_frames_with_another_of_their_session": round(float(size[size > 1].sum() / size.sum()), 3),
            "variance_by_session_over_by_frame": {k: summary(v) for k, v in found.items()},
            "the_same_with_sessions_drawn_at_random": {k: summary(v) for k, v in shuffled.items()},
        },
        "splits_of_fifteen_fixed_numbers": {k: round(false_alarms(v, rng), 3) for k, v in shapes.items()},
    }  # fmt: skip
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
