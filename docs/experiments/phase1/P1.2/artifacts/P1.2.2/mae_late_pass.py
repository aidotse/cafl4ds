"""P1.2.2 — does the repaired MAE climb late in the pass? The canary at C = 1 against a C of each state's own.

P1.2.2's confirmation drives logged the canary's linear read at C = 1 only (``canary_trajectory.py``), and saved no
encoder on the way. P1.1.4's MAE drives run the same repaired recipe on P1.2.5's data split and saved the encoder at six
checkpoints: five walks (seeds 1-5) and fifteen shuffled drives (seeds 1-15). So the canary's own frames (900 support,
900 query) are read again on them, four ways: at C = 1, at the C that P1.3.1's rule picks inside the support frames, at
a C picked there by a second cross-validation with separate code, and with kNN, which has no C.

The report gives, per read, the change from step 423 to the end (each drive, the mean, its 95% t interval over drives,
and how many drives rise) and the mean at every checkpoint against the frozen start. The referee's linear read at the
same checkpoints is in P1.1.4's ``tuned_referee.json`` (``start.mae``).

Run from the repo root (CPU; the states of a step are cached, so one step at a time is fine)::

    P=docs/experiments/phase1/P1.2/artifacts/P1.2.2/mae_late_pass.py
    .venv/bin/python $P --steps step00423           # ~1 min on 8 cores; likewise final, and the other steps
    .venv/bin/python $P                             # reads what is missing, and writes mae_late_pass.json
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402

P11 = Path(__file__).resolve().parents[3] / "P1.1/artifacts"
sys.path[:0] = [str(P11 / "P1.1.1"), str(P11 / "P1.1.4")]
from canary_own_c import second_c  # noqa: E402
from tuned_canary import read_state  # noqa: E402

FEATURES = "outputs/p114/features/mae"
STEPS = ("step00100", "step00212", "step00423", "step00846", "step01269", "final")
DRIVES = {"walk": range(1, 6), "shuffled": range(1, 16)}
STEMS = {"walk": "mae_walk", "shuffled": "mae_iid"}
READS = {
    "linear_c1": "C = 1, as the harness logs it",
    "linear_own": "C by P1.3.1's rule inside the support frames",
    "linear_own_second": "C by ten-fold cross-validation, separate code",
    "knn": "k = 20",
}


def read(name: str) -> tuple[str, dict[str, float]]:
    """One saved state's canary, in points of accuracy."""
    got = read_state((FEATURES, name))[1]
    probe = torch.load(f"{FEATURES}/probe.pt")
    x = torch.load(f"{FEATURES}/features/{name}.pt")["backbone"].float().numpy()
    query, labels = probe["is_query"].bool().numpy(), probe["labels"].long().numpy()
    second, fitted = second_c(x[~query], labels[~query])
    return name, {
        "C": got["C"],
        "C_second": second,
        "linear_c1": 100 * got["linear_c1"],
        "linear_own": 100 * got["linear_tuned"],
        "linear_own_second": 100 * float(fitted.score(x[query], labels[query])),
        "knn": 100 * got["knn"],
    }


def main() -> None:
    """Read the states (cached), then report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--steps", nargs="+", choices=STEPS, help="read these checkpoints into the cache, and stop")
    parser.add_argument("--cache", type=Path, default=Path("outputs/p114_tuned/fallout/mae_late_pass.json"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    table = json.loads(args.cache.read_text()) if args.cache.is_file() else {}
    wanted = [f"{STEMS[o]}/s{s}/{t}" for t in args.steps or STEPS for o, seeds in DRIVES.items() for s in seeds]
    with ProcessPoolExecutor(args.workers) as pool:
        table.update(dict(pool.map(read, [w for w in ["well", *wanted] if w not in table])))
    args.cache.write_text(json.dumps(table))
    print(len(table), "states read")
    if args.steps:
        return
    out: dict[str, Any] = {
        "what": "MAE's repaired recipe, P1.1.4's drives: canary accuracy in points (900 support, 900 query frames)",
        "reads": READS,
        "start": {r: round(table["well"][r], 2) for r in READS},
        "change_from_step_423_to_end": {},
        "against_start_by_step": {"steps": [100, 212, 423, 846, 1269, 1692]},
        "states": table,
    }
    for order, seeds in DRIVES.items():
        out["change_from_step_423_to_end"][order], out["against_start_by_step"][order] = {}, {}
        for r in READS:
            score = np.array([[table[f"{STEMS[order]}/s{s}/{t}"][r] for t in STEPS] for s in seeds])
            change = score[:, 5] - score[:, 2]
            half = stats.t.ppf(0.975, change.size - 1) * change.std(ddof=1) / change.size**0.5
            out["change_from_step_423_to_end"][order][r] = {
                "mean": round(float(change.mean()), 2),
                "half_95": round(float(half), 2),
                "drives_up": [int((change > 0).sum()), int(change.size)],
                "per_drive": [round(float(v), 2) for v in change],
            }
            out["against_start_by_step"][order][r] = [round(float(v), 2) for v in score.mean(0) - table["well"][r]]
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
