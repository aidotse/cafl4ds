"""P1.1.4 — an independent check of the natural loss at a tuned C. It shares no code with cafl4ds.

MAE-init JE, scene, the five walks minus the ten IID drives read at every checkpoint (seeds 6-15), pooled and per time
of day. ``tuned_referee.py`` reads the same contrast with the repo's own probe, rule and tests. This script writes the
probe, the choice of C and the test again, on the same saved val features and the same labelled frames:

* C is chosen per drive by five-fold cross-validation inside the fit frames, over the same nine candidates, on two
  probe fits and with folds of its own;
* ten probe fits are averaged, at C = 1 and at the chosen C;
* the p value is the exact permutation test's, over every split of the 15 drives into 5 and 10.

Run from the repo root (CPU, ~4 min on 16 cores)::

    .venv/bin/python docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_natural_check.py
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import balanced_accuracy_score  # noqa: E402
from sklearn.model_selection import StratifiedKFold  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

POOL = Path("outputs/p12tuned/pools/val.npz")
FEATURES = {
    "walk": "outputs/p12tuned/features/val/p125__drive__mae_je_walk__s{seed}__{step}/mean.npy",
    "iid": "outputs/p114_tuned/card0/features/val/p114__drive__mae_je_iid_6to15__s{seed}__{step}/mean.npy",
}
SEEDS = {"walk": range(1, 6), "iid": range(6, 16)}
STEPS = ["step00100", "step00212", "step00423", "step00846", "step01269", "final"]
CANDIDATES = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
SLICES = {"pooled": None, "daytime": 0, "dawn_dusk": 1, "night": 2}
N_FITS = 10


def probe(x: np.ndarray, y: np.ndarray, c: float) -> Any:
    """A standardized logistic regression."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000)).fit(x, y)


def read_drive(job: tuple[str, int, str]) -> tuple[tuple[str, int, str], float, dict[str, np.ndarray]]:
    """One saved state: its chosen C, and how often each query frame is read right over the fits, at both C."""
    group, seed, step = job
    pool = np.load(POOL)
    y, query = pool["labels|scene"], pool["query|scene"]
    x = np.load(FEATURES[group].format(seed=seed, step=step)).astype(np.float64)
    fits = [pool[f"sub{k}|scene"] for k in range(N_FITS)]
    score = np.zeros(len(CANDIDATES))
    for k in (0, 1):
        rows = fits[k]
        for train, held in StratifiedKFold(5, shuffle=True, random_state=100 + k).split(rows, y[rows]):
            for i, c in enumerate(CANDIDATES):
                predicted = probe(x[rows][train], y[rows][train], c).predict(x[rows][held])
                score[i] += balanced_accuracy_score(y[rows][held], predicted)
    chosen = CANDIDATES[int(score.argmax())]
    right = {
        name: np.mean([probe(x[r], y[r], c).predict(x[query]) == y[query] for r in fits], axis=0)
        for name, c in (("c1", 1.0), ("tuned", chosen))
    }
    return job, chosen, right


def permutation_p(walk: np.ndarray, iid: np.ndarray) -> float:
    """Exact two-sided p of the difference in means, over every relabelling of the drives."""
    every = np.concatenate([walk, iid])
    chosen = np.array(list(itertools.combinations(range(every.size), walk.size)))
    inside = every[chosen].sum(axis=1)
    gaps = inside / walk.size - (every.sum() - inside) / iid.size
    return float(np.mean(np.abs(gaps) >= abs(walk.mean() - iid.mean()) - 1e-12))


def main() -> None:
    """Read every state, and write the gap per step, slice and C."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    pool = np.load(POOL)
    labels, stratum = pool["labels|scene"][pool["query|scene"]], pool["stratum"][pool["query|scene"]]
    jobs = [(g, s, step) for step in STEPS for g, seeds in SEEDS.items() for s in seeds]
    with ProcessPoolExecutor(args.workers) as workers:
        found = {job: (c, right) for job, c, right in workers.map(read_drive, jobs)}
    out: dict[str, Any] = {
        "what": "MAE-init JE, scene, linear probe: five walks minus ten IID drives (seeds 6-15), points of balanced accuracy",
        "fits": N_FITS,
        "steps": {},
    }
    for step in STEPS:
        entry: dict[str, Any] = {"C": {g: [found[g, s, step][0] for s in seeds] for g, seeds in SEEDS.items()}}
        for name, (where, sid) in itertools.product(("c1", "tuned"), SLICES.items()):
            keep = np.ones(labels.size, dtype=bool) if sid is None else stratum == sid
            score = {
                g: np.array(
                    [
                        100
                        * np.mean([found[g, s, step][1][name][keep & (labels == c)].mean() for c in np.unique(labels)])
                        for s in seeds
                    ]
                )
                for g, seeds in SEEDS.items()
            }
            entry.setdefault(name, {})[where] = {
                "gap": round(float(score["walk"].mean() - score["iid"].mean()), 3),
                "p_permutation": round(permutation_p(score["walk"], score["iid"]), 4),
                "walk": round(float(score["walk"].mean()), 2),
                "iid": round(float(score["iid"].mean()), 2),
            }
        out["steps"][step] = entry
    args.out.write_text(json.dumps(out, indent=2) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
