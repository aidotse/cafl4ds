"""P1.1.1 — the canary's linear read at a C of each state's own, on every branch that saved its encoder.

The in-drive canary fits its linear probe at C = 1. This reads the same probe on the same 405 support and 405 query
frames at the C that P1.3.1's rule picks inside the support frames, and with kNN, which has no C. The states of the
first two reads below are also read at a C picked by a second cross-validation, which shares no code with that rule.

What is read, in points of accuracy, one probe fit per state:

* ``lr1e-4``: the shuffled drives' branches at lr 1e-4 against the same seeds' branches at lr 3e-5, at the end;
* ``collapse``: the forced collapse (audit C6) against its twin, at step 100 and at the end;
* ``damage``: every surgical dose, right after the damage (against the state before it) and at the end (against its
  undamaged twin), with MAE's dent as a share of JE's;
* ``walk_excess``: what lr 1e-4 costs the walk beyond the shuffled control, per seed. Those walks saved no encoder, so
  this comes from the logged canary (the promoted ``health.csv``): the linear read at C = 1 and kNN.

Features (block 12's normed output, ``backbone``) come from ``scripts/extract_block_features.py``: P1.1.2's extraction
holds the damage branches (``outputs/p112/features_{je,mae}``), and ``run_canary_features.sh`` writes the C6 ones.

Run from the repo root (CPU; each state is cached, so one backbone at a time is fine)::

    A=docs/experiments/phase1/P1.1/artifacts/P1.1.1
    .venv/bin/python $A/canary_own_c.py --only c6    # ~30 s on 8 cores; then --only je and --only mae, ~1 min each
    .venv/bin/python $A/canary_own_c.py              # reads what is missing, and writes canary_own_c.json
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
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from scipy import stats  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedKFold, cross_val_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "P1.1.4"))
from tuned_canary import RULE, read_state  # noqa: E402

READS = ("linear_c1", "linear_own", "knn")
SECOND = "linear_own_second"
KINDS = ("noise0.3", "noise0.5", "noise0.75", "noise1.0", "reinit4", "reinit12")
SEEDS = (0, 1, 2)
ROOTS = {
    "je": "outputs/p112/features_je",
    "mae": "outputs/p112/features_mae",
    "c6": "outputs/p114_tuned/fallout/c6",
}


def second_c(features: np.ndarray, labels: np.ndarray, folds: int = 10, seed: int = 3) -> tuple[float, Any]:
    """A C picked by a cross-validation written apart from the repo's rule: other folds, scikit-learn throughout."""

    def probe(c: float) -> Any:
        return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))

    split = StratifiedKFold(folds, shuffle=True, random_state=seed)
    score = [cross_val_score(probe(c), features, labels, cv=split).mean() for c in RULE.candidates]
    c = RULE.candidates[int(np.argmax(score))]
    return c, probe(c).fit(features, labels)


def read(job: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    """One saved state: accuracy in points per read, and the C each cross-validation picked."""
    root, name = job
    got = read_state(job)[1]
    out = {
        "C": got["C"],
        "linear_c1": 100 * got["linear_c1"],
        "linear_own": 100 * got["linear_tuned"],
        "knn": 100 * got["knn"],
    }
    if root != ROOTS["c6"] and "je_iid_none" not in name:
        return name, out  # the second cross-validation covers the lr-1e-4 and collapse reads
    probe = torch.load(f"{root}/probe.pt")
    x = torch.load(f"{root}/features/{name}.pt")["backbone"].float().numpy()
    query, labels = probe["is_query"].bool().numpy(), probe["labels"].long().numpy()
    c, fitted = second_c(x[~query], labels[~query])
    return name, {**out, "C_second": c, SECOND: 100 * float(fitted.score(x[query], labels[query]))}


def wanted(which: str) -> list[str]:
    """The states of one feature set that the report uses."""
    if which == "c6":
        arms = [
            f"dial_iid_alpha{a}_lr1e-4/s{s}/{t}" for a in ("0.0", "1.0") for s in SEEDS for t in ("step00100", "final")
        ]
        return ["well", *arms]
    out = ["well"]
    for order in ("iid", "walk"):
        for s in SEEDS:
            out += [f"{which}_o0.0_{order}/s{s}/step00065", f"{which}_{order}_none/s{s}/final"]
            out += [f"{which}_{order}_{k}/s{s}/{t}" for k in KINDS for t in ("post_damage", "final")]
    return out


def summary(values: list[float]) -> dict[str, Any]:
    """Per seed, the mean, and the half-width of its 95% t interval over the seeds."""
    v = np.asarray(values, dtype=float)
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / v.size**0.5)
    return {"per_seed": [round(float(x), 2) for x in v], "mean": round(float(v.mean()), 2), "half_95": round(half, 2)}


def difference(
    a: dict[str, Any], b: dict[str, Any], first: str, second: str, reads: tuple[str, ...] = READS
) -> dict[str, Any]:
    """``first`` minus ``second`` per read, over the seeds; the names hold ``{s}``."""
    return {r: summary([a[first.format(s=s)][r] - b[second.format(s=s)][r] for s in SEEDS]) for r in reads}


def walk_excess() -> dict[str, Any]:
    """(walk - shuffled) at lr 1e-4 minus the same at lr 3e-5, per seed, from the logged canary."""
    runs = {
        ("walk", "1e-4"): "dial/je_walk_alpha0.0_lr1e-4_s012",
        ("iid", "1e-4"): "dial/je_iid_alpha0.0_lr1e-4_s012",
        ("walk", "3e-5"): "branch/je_walk_none",
        ("iid", "3e-5"): "branch/je_iid_none",
    }
    logs = {k: pd.read_csv(HERE / v / "health.csv") for k, v in runs.items()}
    out: dict[str, Any] = {}
    # 110-117 is the last eight readings before the 1-frame batch at step 118; 111-118 the last eight with it.
    for name, low, high in (("steps 110-117", 110, 117), ("steps 111-118", 111, 118), ("steps 66-117", 66, 117)):
        out[name] = {}
        for read_name, column in (("linear_c1", "linear_acc"), ("knn", "knn_acc")):
            mean = {
                k: np.array([100 * d[(d.seed == s) & d.step.between(low, high)][column].mean() for s in SEEDS])
                for k, d in logs.items()
            }
            walk, iid = (mean[o, "1e-4"] - mean[o, "3e-5"] for o in ("walk", "iid"))
            out[name][read_name] = {"walk": summary(walk), "iid": summary(iid), "excess": summary(walk - iid)}
    return out


def main() -> None:
    """Read every state (cached), then report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--only", choices=sorted(ROOTS), help="read this feature set into the cache, and stop")
    parser.add_argument("--cache", type=Path, default=Path("outputs/p114_tuned/fallout/canary_own_c"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    table: dict[str, dict[str, Any]] = {}
    for which in [args.only] if args.only else ROOTS:
        cache = args.cache / f"{which}.json"
        table[which] = json.loads(cache.read_text()) if cache.is_file() else {}
        todo = [(ROOTS[which], s) for s in wanted(which) if s not in table[which]]
        with ProcessPoolExecutor(args.workers) as pool:
            table[which].update(dict(pool.map(read, todo)))
        cache.write_text(json.dumps(table[which]))
        print(which, len(table[which]), "states,", len(todo), "read", flush=True)
    if args.only:
        return
    je, c6 = table["je"], table["c6"]
    damage: dict[str, Any] = {}
    for bb in ("je", "mae"):
        t = table[bb]
        for order in ("iid", "walk"):
            for kind in KINDS:
                arm = f"{bb}_{order}_{kind}/s{{s}}/"
                damage[f"{bb}|{order}|{kind}"] = {
                    "after": difference(t, t, arm + "post_damage", f"{bb}_o0.0_{order}/s{{s}}/step00065"),
                    "end": difference(t, t, arm + "final", f"{bb}_{order}_none/s{{s}}/final"),
                }

    def mean(arm: str, when: str, name: str) -> float:
        return float(damage[arm][when][name]["mean"])

    share = {
        f"{order}|{kind}": {
            when: {
                r: round(mean(f"mae|{order}|{kind}", when, r) / mean(f"je|{order}|{kind}", when, r), 2)
                for r in READS[:2]
            }
            for when in ("after", "end")
        }
        for order in ("iid", "walk")
        for kind in ("noise0.5", "noise0.75", "noise1.0")
    }
    twin, forced = "dial_iid_alpha0.0_lr1e-4/s{s}/", "dial_iid_alpha1.0_lr1e-4/s{s}/"
    both = (*READS, SECOND)
    report = {
        "what": "canary accuracy in points, one probe fit per state (405 support, 405 query frames)",
        "reads": {
            "linear_c1": "C = 1, as the harness logs it",
            "linear_own": "C by P1.3.1's rule inside the support frames",
            SECOND: "C by ten-fold cross-validation, separate code",
            "knn": "k = 20",
        },
        "lr1e-4_minus_3e-5_shuffled_end": difference(c6, je, twin + "final", "je_iid_none/s{s}/final", both),
        "collapse_minus_twin": {t: difference(c6, c6, forced + t, twin + t, both) for t in ("step00100", "final")},
        "walk_excess_logged": walk_excess(),
        "damage": damage,
        "mae_dent_over_je_dent": share,
        "start_cpu_minus_card": {r: round(c6["well"][r] - je["well"][r], 2) for r in ("linear_c1", "knn")},
        "states": table,
    }
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
