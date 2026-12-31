"""P1.3.1's check of the probe-strength rule: the rule against C = 1 and against the best C one could pick on the test frames.

Encoders: P1.2.5's end checkpoints (five walks per arm) and their two frozen starts, patch-mean readout, on BDD val. The
rule is the reader's own (``cafl4ds.adaptation.choose_strength``, as ``probe_strength.rule=cv`` runs it), on the
features ``docs/experiments/phase1/P1.2/artifacts/tuned_probe/extract.py`` saved. Per encoder and task:

* ``fixed`` — balanced accuracy at C = 1;
* ``rule`` — at the C the rule chose inside the fit frames;
* ``best`` — at the C that reads best on the test frames themselves. Out of reach in practice, and flattering.

Each is the mean of the first three probe fits, as the page's table has it, and of all 25 beside it. Writes
probe_strength.json beside this file; run from the repo root (CPU, a few minutes at 16 workers):

    PYTHONPATH=. python docs/experiments/phase1/P1.3/artifacts/P1.3.1/probe_strength.py [workers]
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

OUT = Path(os.environ.get("MAIN", "/home/mauricio/projects/cafl4ds")) / "outputs/p12tuned"
TASKS = {"scene": "scene", "traffic light": "presence_cell:traffic light"}
RULE = adaptation.StrengthRule()
SEEDS = list(range(25))
ARMS = {
    "frozen DINO": ["wells__p125__dino_simsiam_heads"],
    "frozen MAE": ["wells__p125__mae_je_heads"],
    "DINO-init SimSiam": [f"p125__partG__drive__dino_simsiam_p9e-5_walk__s{s}__final" for s in range(1, 6)],
    "MAE-init JE": [f"p125__drive__mae_je_walk__s{s}__final" for s in range(1, 6)],
    "DINO-init DINO": [f"p125__drive__dino_dino_walk__s{s}__final" for s in range(1, 6)],
}
POOL = dict(np.load(OUT / "pools/val.npz"))  # before the fork


def read(cell: tuple[str, str]) -> tuple[np.ndarray, dict]:
    """One encoder and task: balanced accuracy per fit and candidate ``[25, 9]``, and the rule's choice."""
    encoder, task = cell
    x = np.load(OUT / "features/val" / encoder / "mean.npy")
    y, query = POOL[f"labels|{task}"], POOL[f"query|{task}"]
    fits = [POOL[f"sub{s}|{task}"] for s in SEEDS]
    choice = adaptation.choose_strength(x, y, fits, SEEDS, RULE)
    scores = [
        [adaptation.balanced_accuracy(adaptation.linear_correctness(x, y, f, query, c), y[query]) for c in RULE.candidates]
        for f in fits
    ]
    return np.array(scores), choice


def main() -> None:
    """Fill the table."""
    cells = [(e, t) for encoders in ARMS.values() for e in encoders for t in TASKS.values()]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 16) as workers:
        done = dict(zip(cells, workers.map(read, cells), strict=True))
    table: dict = {}
    for arm, encoders in ARMS.items():
        for name, task in TASKS.items():
            row: dict = {"C": [done[e, task][1]["C"] for e in encoders], "edge": [done[e, task][1]["edge"] for e in encoders]}
            for n in (3, 25):
                per = [done[e, task][0][:n].mean(axis=0) for e in encoders]
                chosen = [RULE.candidates.index(c) for c in row["C"]]
                rule = [float(p[k]) for p, k in zip(per, chosen, strict=True)]
                best = [float(p.max()) for p in per]
                row[f"{n}_fits"] = {
                    "fixed": round(100 * float(np.mean([p[-1] for p in per])), 2),
                    "rule": round(100 * float(np.mean(rule)), 2),
                    "best": round(100 * float(np.mean(best)), 2),
                    "largest_loss": round(100 * max(b - r for b, r in zip(best, rule, strict=True)), 2),
                }
            table.setdefault(arm, {})[name] = row
            print(f"{arm:18s} {name:14s} {row['3_fits']} | 25: {row['25_fits']} | C {row['C']}", flush=True)
    out = {"candidates": list(RULE.candidates), "n_folds": RULE.n_folds, "n_fits": RULE.n_fits, "table": table}
    Path(__file__).with_name("probe_strength.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
