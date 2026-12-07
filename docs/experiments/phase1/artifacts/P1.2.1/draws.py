"""P1.2.1's fine-tune rungs re-read with 40 label draws, scored at 3, 10 and 40 draws (P1.2 audit, A3 and C1).

Reads the re-read of run_p12audit_a3c.sh (outputs/p12audit/a3c): B5 and the five MAE walk ends (p121_mae); B5 and the
five hybrid (JE) walk ends (p121_je_walk) and its three IID ends (p121_je_iid). Draw d is seeded by d, so the first three
draws must repeat P1.2.1's original read (outputs/p121/ladder), which this script checks, with the pools. Writes
draws.json beside this file: per contrast, rung and draw count, Δ with its draw-aware 95% interval (images within class,
shared by both arms; seeds per arm; draws paired across arms) and the one-sided p of no gain. For MAE, it also scores the
FAIL bar (every rung's upper bound below +0.02), the frozen rungs taken from the original read with the gate's bootstrap.
Run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.1/draws.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

A3C = Path("outputs/p12audit/a3c")
ORIG = Path("outputs/p121/ladder")
TASKS = ["scene", "presence_cell:traffic light"]
FT = ["ft10", "ft100"]
FROZEN = ["knn", "linear"]
DRAWS = (3, 10, 40)
NB = 4000
BAR = 0.02
WALK = [f"walk_s{s}_end" for s in range(5)]
IID = [f"iid_s{s}_end" for s in range(3)]


def _same_pool(a: Path, b: Path) -> None:
    pa, pb = np.load(a / "pool.npz"), np.load(b / "pool.npz")
    if set(pa.files) != set(pb.files) or not all(np.array_equal(pa[k], pb[k]) for k in pa.files):
        raise ValueError(f"{a} and {b} built different pools")


def _stack(d: Path, names: list[str], key: str) -> np.ndarray:
    """Per-image correctness ``[seeds, draws, images]``."""
    out = []
    for n in names:
        a = np.load(d / f"{n}.npz")[key].astype(np.float64)
        out.append(a.reshape(-1, a.shape[-1]))
    return np.stack(out)


def _check_repeat(new: Path, old: Path, names: list[str]) -> None:
    """The first three draws of the re-read must equal the original three-draw read."""
    for n in names:
        a, b = np.load(new / f"{n}.npz"), np.load(old / f"{n}.npz")
        for task in TASKS:
            for rung in FT:
                key = f"{task}|{rung}"
                if not np.array_equal(a[key][:3], b[key]):
                    raise ValueError(f"{new}/{n} {key}: the first three draws do not repeat the original read")


def draw_aware(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap Δs of ``arm`` minus ``ref`` (both ``[seeds, draws, images]``, same draws)."""
    d = arm.shape[1]
    classes = np.unique(lab)
    w = np.zeros((NB, lab.size))
    for c in classes:
        mem = np.flatnonzero(lab == c)
        w[:, mem] = rng.multinomial(mem.size, np.full(mem.size, 1 / mem.size), size=NB) / mem.size / classes.size
    draws = rng.integers(0, d, (NB, d))

    def resampled(x: np.ndarray) -> np.ndarray:
        s = x.shape[0]
        rec = np.einsum("bn,sdn->bsd", w, x)
        seeds = rng.integers(0, s, (NB, s))
        r = np.take_along_axis(rec, seeds[:, :, None].repeat(d, 2), 1)
        return np.take_along_axis(r, draws[:, None, :].repeat(s, 1), 2).mean((1, 2))

    return resampled(arm) - resampled(ref)


def _bal(x: np.ndarray, lab: np.ndarray) -> float:
    return float(np.mean([adaptation.balanced_accuracy(x[s].mean(0), lab) for s in range(x.shape[0])]))


def _score(arm_dir: Path, arm: list[str], ref_dir: Path, ref: list[str], lab: np.ndarray, rng: np.random.Generator) -> dict:
    out: dict = {}
    for task in TASKS:
        for rung in FT:
            key = f"{task}|{rung}"
            a_all, r_all = _stack(arm_dir, arm, key), _stack(ref_dir, ref, key)
            for nd in DRAWS:
                a, r = a_all[:, :nd], r_all[:, :nd]
                deltas = draw_aware(a, r, lab[task], rng)
                out.setdefault(key, {})[str(nd)] = {
                    "delta": round(_bal(a, lab[task]) - _bal(r, lab[task]), 4),
                    "ci95": [round(float(q), 4) for q in np.quantile(deltas, [0.025, 0.975])],
                    "p_no_gain": round(float(np.mean(deltas <= 0)), 4),
                }
    return out


def main() -> None:
    mae, je_w, je_i = A3C / "p121_mae", A3C / "p121_je_walk", A3C / "p121_je_iid"
    _same_pool(mae, ORIG / "mae")
    _same_pool(je_w, ORIG / "je")
    _same_pool(je_i, ORIG / "je")
    _check_repeat(mae, ORIG / "mae", ["b5", *WALK])
    _check_repeat(je_w, ORIG / "je", ["b5", *WALK])
    _check_repeat(je_i, ORIG / "je", IID)
    pool = np.load(mae / "pool.npz")
    lab = {t: pool[f"labels|{t}"][pool[f"pos|{t}"]] for t in TASKS}
    rng = np.random.default_rng(0)
    out: dict = {
        "mae_minus_b5": _score(mae, WALK, mae, ["b5"], lab, rng),
        "je_minus_b5": _score(je_w, WALK, je_w, ["b5"], lab, rng),
        "je_walk_minus_iid": _score(je_w, WALK, je_i, IID, lab, rng),
    }
    frozen = {}
    for task in TASKS:
        for rung in FROZEN:
            key = f"{task}|{rung}"
            ad = _stack(ORIG / "mae", WALK, key).mean(1)
            ref = _stack(ORIG / "mae", ["b5"], key)[0, 0]
            b = adaptation.bootstrap_delta(ad, ref, lab[task], n_boot=NB)
            frozen[key] = {"delta": round(float(b["delta"]), 4), "ci95": [round(float(b["lo"]), 4), round(float(b["hi"]), 4)]}
    uppers = [v["ci95"][1] for v in frozen.values()]
    uppers += [out["mae_minus_b5"][k]["40"]["ci95"][1] for k in out["mae_minus_b5"]]
    out["mae_fail_bar"] = {"frozen_rungs": frozen, "largest_upper_bound_40_draws": max(uppers), "fail": max(uppers) < BAR}
    path = Path(__file__).with_name("draws.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
