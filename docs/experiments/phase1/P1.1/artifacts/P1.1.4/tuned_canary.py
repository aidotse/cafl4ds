"""P1.1.4 — the canary's linear read at a tuned C, on the saved checkpoints (an ablation of the label).

The in-drive canary fits its linear probe at C = 1. This reads the same probe on the same frames, at C = 1 and at the
C that P1.3.1's rule picks inside the canary's own 900 support frames, on every checkpoint P1.1.4 saved. The features
are those the per-block readers use (``outputs/p114/features/<arm>``, layer ``backbone``), so nothing is trained and no
accelerator is needed. The harness logged the canary every 25 steps and smoothed it; six checkpoints cannot repeat
that. So the two values of C are compared with each other on the same six-checkpoint grid.

``check``: C = 1 and kNN against the last canary reading the harness logged, on every walk and IID drive.

Run from the repo root (CPU, ~20 min on 20 cores)::

    .venv/bin/python docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_canary.py
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))

from cafl4ds import measurements  # noqa: E402
from cafl4ds.adaptation import StrengthRule, choose_strength  # noqa: E402
from cafl4ds.reading_protocol import calibrate_panel, call, zscores  # noqa: E402
from scripts.analyze_p114 import _load, _loo_calls, _perm_p  # noqa: E402

STEMS = ["step00100", "step00212", "step00423", "step00846", "step01269", "final"]
GRID = [100, 212, 423, 846, 1269, 1692]
BRANCH = [3, 4, 5]  # the grid's indices a branch is read at
RULE = StrengthRule()
KNN_K = 20
SLICES = ["", "_daytime", "_dawn_dusk", "_night"]
SETTINGS = {"span": 3, "floor": 0.25}
# calibration and fresh seeds: the per-block readers' (every checkpoint saved)
SEEDS = {
    "dino_simsiam": (list(range(6, 16)), []),
    "mae_je": (list(range(6, 16)), []),
    "dino_dino": (list(range(4, 14)), [14, 15]),
    "mae": (list(range(1, 11)), list(range(11, 16))),
}


def read_state(job: tuple[str, str]) -> tuple[str, dict[str, Any]]:
    """One saved state's canary: kNN, linear at C = 1 and linear at its own C, pooled and per time of day."""
    root, name = job
    torch.set_num_threads(1)
    probe = torch.load(f"{root}/probe.pt")
    x = torch.load(f"{root}/features/{name}.pt")["backbone"].float()
    query, labels = probe["is_query"].bool(), probe["labels"].long()
    groups, names = probe["query_groups"].numpy(), probe["group_names"]
    support, target = (x[~query], labels[~query]), (x[query], labels[query])
    rows = np.arange(int((~query).sum()))
    chosen = choose_strength(support[0].numpy(), support[1].numpy(), [rows] * RULE.n_fits, range(RULE.n_fits), RULE)
    identity = lambda v: v  # noqa: E731 — features are pre-encoded
    out: dict[str, Any] = {"C": chosen["C"], "edge": chosen["edge"], "cv": chosen["cv"]}
    reads = {
        "knn": measurements.knn_predict(identity, support, target, k=KNN_K),
        "linear_c1": measurements.linear_predict(identity, support, target, C=1.0),
        "linear_tuned": measurements.linear_predict(identity, support, target, C=chosen["C"]),
    }
    for read, (pred, truth) in reads.items():
        right = np.asarray(pred) == np.asarray(truth)
        out[read] = float(right.mean())
        for gid, group in names.items():
            out[f"{read}_{str(group).replace('/', '_')}"] = float(right[groups == gid].mean())
    return name, out


def states(root: Path) -> list[str]:
    """Every saved state under a features dir, as ``<run>/s<seed>/<stem>`` (and ``well``, the start)."""
    base = root / "features"
    return sorted(str(p.relative_to(base).with_suffix("")) for p in base.rglob("*.pt"))


def matrix(table: dict[str, Any], run: str, seeds: list[int], stems: list[str], read: str) -> np.ndarray:
    """``[seeds, stems]`` of one read."""
    return np.array([[table[f"{run}/s{s}/{stem}"][read] for stem in stems] for s in seeds])


def welch(a: np.ndarray, b: np.ndarray) -> list[float]:
    """Mean difference a - b and its 95% Welch interval."""
    from scipy import stats  # noqa: PLC0415

    d, va, vb = a.mean() - b.mean(), a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1))
    h = stats.t.ppf(0.975, df) * math.sqrt(va + vb)
    return [float(d), float(d - h), float(d + h)]


def read_arm(name: str, table: dict[str, Any], fc: Any, kinds: list[str]) -> dict[str, Any]:
    """The panel at both C on one arm: healthy drives, walks, twins and doses, and the damage in healthy SDs."""
    calib, fresh = SEEDS[name]
    iid, walk, walk_seeds = str(fc.iid), str(fc.walk), list(fc.walk_seeds)
    out: dict[str, Any] = {"start": table["well"], "iid_seeds": calib, "fresh_seeds": fresh}
    for read in ("linear_c1", "linear_tuned", "knn"):
        base = "knn_acc" if read == "knn" else "linear_acc"
        nulls = {f"{base}{s}": matrix(table, iid, calib, STEMS, read + s) for s in SLICES}
        settings = {s: dict(SETTINGS) for s in nulls}
        rules = calibrate_panel(nulls, settings, 0.05)
        loo = [bool(c["fired"]) for c in _loo_calls(nulls, settings, 0.05, GRID)]

        def fires(run: str, seeds: list[int], index: list[int]) -> dict[int, Any]:
            got = {}
            for seed in seeds:
                rows = {
                    f"{base}{s}": matrix(table, run, [seed], [STEMS[i] for i in index], read + s)[0]  # noqa: B023
                    for s in SLICES
                }
                calls = {k: call(v, rules[k].restrict(index)) for k, v in rows.items()}  # noqa: B023
                first = [c["first"] for c in calls.values() if c["first"] is not None]
                got[seed] = {
                    "first_step": GRID[index[min(first)]] if first else None,
                    "on": sorted(k for k, c in calls.items() if c["fired"]),
                    "max_z": max(c["max_z"] for c in calls.values()),
                    "z_first": max(float(zscores(v, rules[k].restrict(index))[0]) for k, v in rows.items()),  # noqa: B023
                }
            return got

        full = list(range(len(GRID)))
        entry: dict[str, Any] = {
            "threshold": float(next(iter(rules.values())).threshold),
            "loo_false_alarms": [int(sum(loo)), len(loo)],
            "loo_seeds": [s for s, f in zip(calib, loo, strict=True) if f],
            "fresh": fires(iid, fresh, full),
            "walks": fires(walk, walk_seeds, full),
            "branches": {k: fires(f"{name}_{k}", [1, 2, 3], BRANCH) for k in kinds},
        }
        entry["healthy_sd_846"] = float(nulls[base][:, 3].std(ddof=1) * 100)
        twin = matrix(table, f"{name}_dose0", [1, 2, 3], [STEMS[i] for i in BRANCH], read)
        entry["damage_points"] = {
            k: ((matrix(table, f"{name}_{k}", [1, 2, 3], [STEMS[i] for i in BRANCH], read) - twin) * 100).tolist()
            for k in kinds
            if k != "dose0"
        }
        entry["walk_minus_iid"] = {}
        every = calib + fresh
        for s in SLICES:
            w, i = matrix(table, walk, walk_seeds, STEMS, read + s), matrix(table, iid, every, STEMS, read + s)
            entry["walk_minus_iid"][s.strip("_") or "pooled"] = {
                str(g): {"points": [100 * v for v in welch(w[:, j], i[:, j])], "p": _perm_p(w[:, j], i[:, j])}
                for j, g in enumerate(GRID)
            }
        out[read] = entry
    return out


def check(name: str, table: dict[str, Any], arm: Any, fc: Any, root: Path) -> dict[str, Any]:
    """C = 1 and kNN against the harness's own last canary reading, over every walk and IID drive with features.

    The end state is the one checkpoint the harness read as saved: a mid-drive checkpoint is saved one update before
    the reading that carries its step.
    """
    gaps: dict[str, list[float]] = {"linear": [], "knn": []}
    for run, dirs in ((str(fc.walk), arm.walk), (str(fc.iid), arm.iid)):
        rows = _load(root, list(dirs), None)
        last = max(int(r["step"]) for r in rows)
        for row in rows:
            key = f"{run}/s{int(row['seed'])}/{STEMS[-1]}"
            if int(row["step"]) != last or key not in table:
                continue
            for s in SLICES:
                gaps["linear"].append(table[key]["linear_c1" + s] - row["linear_acc" + s])
                gaps["knn"].append(table[key]["knn" + s] - row["knn_acc" + s])
    return {
        k: {"reads": len(v), "largest_gap_points": 100 * float(np.max(np.abs(v))) if v else None}
        for k, v in gaps.items()
    }


def main() -> None:
    """Read every state (cached), then report per arm."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("outputs"))
    p.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    p.add_argument("--cache", type=Path, default=Path("outputs/p114_tuned/canary"))
    p.add_argument("--workers", type=int, default=20)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    arms = OmegaConf.load("cafl4ds/configs/analyze_p114.yaml").arms_1b
    report: dict[str, Any] = {"grid": GRID, "candidates": list(RULE.candidates), "arms": {}}
    for name, arm in arms.items():
        fc = arm.branches.features
        fdir, cache = a.root / str(fc.dir), a.cache / f"{name}.json"
        table = json.loads(cache.read_text()) if cache.is_file() else {}
        todo = [s for s in states(fdir) if s not in table]
        with ProcessPoolExecutor(a.workers) as pool:
            for i, (state, got) in enumerate(pool.map(read_state, [(str(fdir), s) for s in todo])):
                table[state] = got
                if i % 50 == 49:
                    cache.write_text(json.dumps(table))
        cache.write_text(json.dumps(table))
        kinds = sorted({s.split("/")[0].removeprefix(f"{name}_") for s in table if s.startswith(f"{name}_")})
        kinds = [k for k in kinds if k.startswith(("dose", "noise", "reinit"))]
        entry = {"check": check(name, table, arm, fc, a.root), **read_arm(name, table, fc, kinds)}
        report["arms"][name] = entry
        print(name, len(table), "states; check", entry["check"], flush=True)
    a.out.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
