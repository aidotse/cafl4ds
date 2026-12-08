"""P1.2.1's minimum detectable gap on the frozen rungs, from the gate's own seed x image bootstrap.

The gate tests Δ = adapted − B5 one-sided at 0.025. With the bootstrap's standard deviation of Δ as its standard error,
the gain it detects with 80% power is (z_0.975 + z_0.80) x SE ≈ 2.80 x SE. Read on the walk ends (5 seeds) against B5,
at the output, as the gate reads them. Writes mdg.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.1/mdg.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

LADDER = Path("outputs/p121/ladder")
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["knn", "linear"]
WALK = [f"walk_s{s}_end" for s in range(5)]
NB = 4000
Z = 1.959964 + 0.841621  # one-sided 0.025, 80% power


def bootstrap_sd(adapted: np.ndarray, reference: np.ndarray, labels: np.ndarray, seed: int = 0) -> float:
    """The SD of Δ over the gate's resamples (the RNG path of :func:`adaptation.bootstrap_delta`)."""
    rng = np.random.default_rng(seed)
    n_seeds = adapted.shape[0]
    classes = np.unique(labels)
    rec_a, rec_r = np.zeros((NB, n_seeds)), np.zeros(NB)
    for cls in classes:
        m = np.flatnonzero(labels == cls)
        w = rng.multinomial(m.size, np.full(m.size, 1.0 / m.size), size=NB)
        rec_a += w @ adapted[:, m].T / m.size
        rec_r += w @ reference[m] / m.size
    draw = rng.integers(0, n_seeds, size=(NB, n_seeds))
    deltas = np.take_along_axis(rec_a / classes.size, draw, axis=1).mean(axis=1) - rec_r / classes.size
    return float(deltas.std(ddof=1))


def main() -> None:
    out: dict = {}
    for bb in ("je", "mae"):
        d = LADDER / bb
        pool = np.load(d / "pool.npz")
        for t, task in TASKS.items():
            lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
            for rung in RUNGS:
                key = f"{task}|{rung}"
                walk = np.stack([np.load(d / f"{n}.npz")[key].astype(float).mean(0) for n in WALK])
                b5 = np.load(d / "b5.npz")[key].astype(float).mean(0)
                ref = adaptation.bootstrap_delta(walk, b5, lab, n_boot=NB)
                sd = bootstrap_sd(walk, b5, lab)
                out[f"{bb}|{t}|{rung}"] = {
                    "delta": round(ref["delta"], 4),
                    "lo": round(ref["lo"], 4),
                    "hi": round(ref["hi"], 4),
                    "se": round(sd, 4),
                    "mdg": round(Z * sd, 4),
                }
    # The fine-tune rungs, from the 40-draw re-read (draws.json): SE approximated from the draw-aware 95% interval.
    draws = json.loads(Path(__file__).with_name("draws.json").read_text())
    for bb in ("je", "mae"):
        for key, by_n in draws[f"{bb}_minus_b5"].items():
            task, rung = key.split("|")
            t = next(k for k, v in TASKS.items() if v == task)
            x = by_n["40"]
            se = (x["ci95"][1] - x["ci95"][0]) / (2 * 1.959964)
            out[f"{bb}|{t}|{rung}@40draws"] = {"delta": round(x["delta"], 4), "se_from_ci": round(se, 4), "mdg": round(Z * se, 4)}
    path = Path(__file__).with_name("mdg.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    for k, v in out.items():
        print(k, v)


if __name__ == "__main__":
    main()
