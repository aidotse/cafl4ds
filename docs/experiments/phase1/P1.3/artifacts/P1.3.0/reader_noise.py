"""What more probe fits, or more label draws, do to the smallest effect the referee detects (P1.3.0; same test frames, five seeds per order).

The count-once test's frames part also holds which frames one fit, or one label draw, happens to get right. Splitting that off:
    variance of an effect = (images + reader / n) + drives / 5,   n = probe fits or label draws.
`reader` is the disagreement between fits (or draws), frame by frame, of the drives' mean minus the floor (or minus the IID mean); both sides of a
contrast use the same fits and draws. An entry of `resolution_baseline.json` (one fit, three draws) is then scaled by the ratio of the two standard
errors. The linear rung's split comes from P1.3.1's ten fits, the 100-shot rung's from three draws; 25 fits, and 10 or 40 draws, are extrapolated.
`measured_40_draws` checks that against three sets of drives read at 40 draws, and sets 40 draws
against ten seeds there: three draws cannot tell their own noise from the drives', so the split above credits some of it to the drives. Not counted: a fit or draw that shifts the whole score (`shift_sd`).
Reads outputs/{p131/q1,p125,p114,p12audit}; run from the repo root. Writes reader_noise.json beside itself."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
O = Path("outputs")
TASKS = ("scene", "presence_cell:traffic light")
SLICES = {"pooled": None, "daytime": "daytime", "night": "night", "dawn_dusk": "dawn/dusk"}
# per arm: (folder, seed of its file 0) in the order they are searched; P1.2.5 names a seed's file one lower
FILES = {
    "dino_simsiam": (("p125/ladder/dino_simsiam_p9e-5", 1), ("p114/ladder/dino_simsiam_iid", 0)),
    "mae_je": (("p125/ladder/mae_je", 1), ("p125/ladder_ft/mae_je", 1), ("p114/ladder/mae_je_iid", 0)),
    "dino_dino": (("p125/ladder/dino_dino", 1), ("p125/ladder_ft/dino_dino", 1), ("p114/ladder/dino_dino_iid", 0)),
    "mae": (("p114/ladder/mae", 0),),
}


def load(path: Path, key: str) -> np.ndarray | None:
    if not path.exists():
        return None
    with np.load(path) as z:
        return z[key].astype(float) if key in z.files else None


def three_draws(arm: str, kind: str, seed: int, key: str) -> np.ndarray | None:
    for folder, first in FILES[arm]:
        x = load(O / folder / ("floor.npz" if kind == "floor" else f"{kind}_s{seed - first}_end.npz"), key)
        if x is not None:
            return x
    return None


def parts(a: np.ndarray, b: np.ndarray, y: np.ndarray, paired_floor: bool) -> dict[str, float]:
    """a [drives, n, frames]; b the floor [n, frames] or the IID drives [drives, n, frames]."""
    classes, size = np.unique(y, return_counts=True)
    k = len(classes)
    w = np.zeros(len(y))
    for c, m in zip(classes, size):
        w[y == c] = 1 / (k * m)
    frames = lambda v: sum(v[y == c].var(ddof=1) / m for c, m in zip(classes, size)) / k**2  # noqa: E731

    def centred(v: np.ndarray) -> np.ndarray:
        v = v.copy()
        for c in classes:
            v[..., y == c] -= v[..., y == c].mean(-1, keepdims=True)
        return v

    def spread(v: np.ndarray) -> float:  # per-frame variance over the first axis, as a variance of the balanced mean
        v = centred(v)
        e = ((v - v.mean(0)) ** 2).sum(0) / (len(v) - 1)
        return sum(e[y == c].mean() / m for c, m in zip(classes, size)) / k**2

    effect = (a - b).mean(0) if paired_floor else a.mean(0) - b.mean(0)  # [n, frames]
    n = len(effect)
    drives = 0.0
    flips = 0.0
    for x in (a - b,) if paired_floor else (a, b):
        per_drive = x.mean(1)
        f = spread(per_drive)
        flips += f / len(x)
        drives += max((per_drive @ w).var(ddof=1), f) / len(x)
    reader = spread(effect)
    # the part of `reader` that is each drive's own answer to a fit, beyond what all drives share: more seeds shrink it too
    own = 0.0
    for x in (a - b,) if paired_floor else (a, b):
        e = centred(x)
        e = e - e.mean(0) - e.mean(1, keepdims=True) + e.mean((0, 1))
        e = (e**2).sum((0, 1)) / ((len(x) - 1) * (n - 1))
        own += sum(e[y == c].mean() / m for c, m in zip(classes, size)) / k**2 / len(x)
    images = max(frames(effect.mean(0)) - reader / n - flips, 0.0)
    shift = max((effect @ w).var(ddof=1) - reader, 0.0)
    return {"images": images, "reader": reader, "own": min(own, reader), "drives": drives, "shift": shift, "n": n}


def se(p: dict[str, float], n: int, seeds: int = 5, pool: float = 1.0) -> float:
    reader = p["reader"] - p["own"] + p["own"] * 5 / seeds
    return float(np.sqrt((p["images"] + reader / n) / pool + p["drives"] * 5 / seeds))


base = json.loads((HERE / "resolution_baseline.json").read_text())["arms"]
names: dict[str, np.ndarray] = {}
rows = []
for arm in FILES:
    q1 = O / "p131/q1" / arm
    pool = np.load(q1 / "pool.npz")
    strata = json.loads((O / FILES[arm][0][0] / "summary.json").read_text())["stratum_names"]
    for task in TASKS:
        at = pool["pos|" + task]
        y = pool["labels|" + task][at]
        time = np.array([strata[str(i)] for i in pool["stratum"][at]])
        for rung, now, more in (("linear", 1, (10, 25)), ("ft100", 3, (10, 40))):
            key = f"{task}|{rung}"
            if rung == "linear":
                get = lambda kind, s: load(q1 / ("floor.npz" if kind == "floor" else f"{kind}_s{s}_end.npz"), key)  # noqa: E731, B023
            else:
                get = lambda kind, s: three_draws(arm, kind, s, key)  # noqa: E731, B023
            walk = np.stack([get("walk", s) for s in range(1, 6)])
            others = {"gain": get("floor", 0)}
            iid = [x for s in range(1, 16) if (x := get("iid", s)) is not None]  # the first five seeds with this read
            others["walk_minus_iid"] = np.stack(iid[:5])
            for contrast, other in others.items():
                for name, value in SLICES.items():
                    m = np.ones(len(y), bool) if value is None else time == value
                    p = parts(walk[..., m], other[..., m], y[m], contrast == "gain")
                    entry = 100 * base[arm]["referee"][f"{contrast}|{key}|{name}"]["at"]["5"]["mdd"]
                    rows.append(
                        {
                            "arm": arm, "task": task, "rung": rung, "contrast": contrast, "slice": name, "frames": int(m.sum()),
                            "entry_now": entry,
                            **{f"entry_{n}": entry * se(p, n) / se(p, now) for n in more},
                            "entry_now_ten_seeds": 100 * base[arm]["referee"][f"{contrast}|{key}|{name}"]["at"]["10"]["mdd"],
                            "se_ratio_ten_seeds": se(p, now, 10) / se(p, now),
                            "own_share_of_reader": p["own"] / max(p["reader"], 1e-12),
                            f"entry_{more[-1]}_twice_the_frames": entry * se(p, more[-1], pool=2) / se(p, now),
                            "reader_share_now": p["reader"] / now / max(p["images"] + p["reader"] / now, 1e-12),
                            "shift_sd": 100 * p["shift"] ** 0.5,
                        }
                    )  # fmt: skip

# the check: SE at 40 draws, extrapolated from three of them, against the 40 themselves
checks = []
for arm, dirs, floor in (
    ("dino_simsiam", ("a3c/p125_walk", "a3c/p125_iid"), "floor"),
    ("mae_je", ("a3d/walk_a", "a3d/walk_b", "a3d/iid"), None),  # no floor at 40 draws
    ("mae_je_p121", ("a3c/p121_je_walk", "a3c/p121_je_iid"), "b5"),
):
    pool = np.load(O / "p12audit" / dirs[0] / "pool.npz")
    for task in TASKS:
        y = pool["labels|" + task][pool["pos|" + task]]
        key = f"{task}|ft100"
        find = lambda names: [x for n in names for d in dirs if (x := load(O / "p12audit" / d / f"{n}.npz", key)) is not None]  # noqa: E731, B023
        walk = np.stack(find([f"walk_s{s}_end" for s in range(5)]))
        contrasts = {"walk_minus_iid": np.stack(find([f"iid_s{s}_end" for s in range(5)]))}
        if floor:
            contrasts["gain"] = find([floor])[0]
        for contrast, other in contrasts.items():
            cut = lambda x, i: x[..., i, :]  # noqa: E731
            full = parts(walk, other, y, contrast == "gain")
            guess, real3, seeds10 = [], [], []
            for start in range(0, 39, 3):
                p3 = parts(cut(walk, slice(start, start + 3)), cut(other, slice(start, start + 3)), y, contrast == "gain")
                guess.append(se(p3, 40))
                real3.append(se(p3, 3))
                seeds10.append(se(p3, 3, 10))
            checks.append({"arm": arm, "task": task, "contrast": contrast, "se_3": 100 * float(np.mean(real3)), "se_40_from_3": 100 * float(np.mean(guess)),
                           "se_40": 100 * se(full, 40), "se_3_ten_seeds": 100 * float(np.mean(seeds10)), "se_40_ten_seeds": 100 * se(full, 40, 10), "shift_sd_40": 100 * full["shift"] ** 0.5})  # fmt: skip

summary = {}
for rung, cols in (("linear", ("entry_now", "entry_10", "entry_25", "entry_now_ten_seeds", "entry_25_twice_the_frames")), ("ft100", ("entry_now", "entry_10", "entry_40", "entry_now_ten_seeds", "entry_40_twice_the_frames"))):
    for contrast in ("gain", "walk_minus_iid"):
        for name in SLICES:
            r = [x for x in rows if (x["rung"], x["contrast"], x["slice"]) == (rung, contrast, name)]
            summary[f"{contrast}|{rung}|{name}"] = {c: [round(float(f([x[c] for x in r])), 2) for f in (np.median, min, max)] for c in cols} | {
                "reader_share_now": round(float(np.median([x["reader_share_now"] for x in r])), 2), "frames": sorted({x["frames"] for x in r})}  # fmt: skip
rnd = lambda d: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()}  # noqa: E731
out = {"units": "points of balanced accuracy; summary cells are [median, min, max] over arms and tasks", "summary": summary,
       "measured_40_draws": [rnd(c) for c in checks], "cells": [rnd(r) for r in rows]}  # fmt: skip
(HERE / "reader_noise.json").write_text(json.dumps(out, indent=1) + "\n")
for k, v in summary.items():
    print(k, v)
for c in out["measured_40_draws"]:
    print(c)
