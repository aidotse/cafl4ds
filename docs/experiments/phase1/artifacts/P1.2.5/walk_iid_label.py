"""P1.2's walk - IID contrasts on every rung, read by the logic of P1.1.4's label (P1.2 audit, C1).

P1.1.4's label (rule B) reads a drive against its healthy IID drives on the same recipe. P1.2 has no fitted bands, so this
is the label's logic, not the label: each rung's walk end (5 seeds) minus its IID end (3-5 seeds), with a 95% interval,
uncorrected. Frozen rungs resample images (within class, shared) and seeds (per arm); fine-tune rungs also resample the
paired label draws. A rung "drops" where its interval sits below zero. Routes: linear drops -> degradation; kNN and a
fine-tune rung drop together -> degradation (the second route); kNN alone -> geometry (when the fine-tune rungs were
read); a fine-tune drop of 2+ points alone -> the trainability flag. Fine-tune contrasts are left out where the IID ends
carry no valid fine-tune read: P1.2.5's IID ends were read on the frozen rungs only, and DINO-init DINO's predate the
fine-tune fix. Writes walk_iid_label.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.5/walk_iid_label.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

O = Path("outputs")
DRIVES = {  # name: (ladder dir, are the IID ends' fine-tune reads valid?)
    "mae_init_je_p121": (O / "p121/ladder/je", True),
    "mae_p121": (O / "p121/ladder/mae", True),
    "dino_init_dino": (O / "p125/ladder/dino_dino", False),
    "dino_init_simsiam_3e-5": (O / "p125/ladder/dino_simsiam", False),
    "dino_init_simsiam_9e-5": (O / "p125/ladder/dino_simsiam_p9e-5", False),
    "mae_init_je_protected": (O / "p125/ladder/mae_je", False),
    "mae_init_je_unprotected": (O / "p125/ladder/mae_je_np", False),
}
TASKS = ["scene", "presence_cell:traffic light"]
NB = 4000


def _load(d: Path, names: list[str], key: str) -> np.ndarray:
    """Per-image correctness ``[seeds, draws, images]`` (frozen rungs have one draw)."""
    out = []
    for n in names:
        a = np.load(d / f"{n}.npz")[key].astype(np.float64)
        out.append(a.reshape(-1, a.shape[-1]))
    return np.stack(out)


def _resampled(arm: np.ndarray, w: np.ndarray, draws: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap means of ``arm`` under shared image weights ``w`` and paired draws, seeds resampled per arm."""
    s, d, _ = arm.shape
    rec = np.einsum("bn,sdn->bsd", w, arm)
    seeds = rng.integers(0, s, (NB, s))
    a = np.take_along_axis(rec, seeds[:, :, None].repeat(d, 2), 1)
    return np.take_along_axis(a, draws[:, None, :].repeat(s, 1), 2).mean((1, 2))


def _contrast(walk: np.ndarray, iid: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> dict:
    d = min(walk.shape[1], iid.shape[1])
    walk, iid = walk[:, :d], iid[:, :d]
    classes = np.unique(lab)
    w = np.zeros((NB, lab.size))
    for c in classes:
        mem = np.flatnonzero(lab == c)
        w[:, mem] = rng.multinomial(mem.size, np.full(mem.size, 1 / mem.size), size=NB) / mem.size / classes.size
    draws = rng.integers(0, d, (NB, d))
    deltas = _resampled(walk, w, draws, rng) - _resampled(iid, w, draws, rng)

    def bal(x: np.ndarray) -> float:
        return float(np.mean([adaptation.balanced_accuracy(x[s].mean(0), lab) for s in range(x.shape[0])]))

    lo, hi = np.quantile(deltas, [0.025, 0.975])
    return {"delta": round(bal(walk) - bal(iid), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _label(rungs: dict, ft_valid: bool) -> str:
    def drops(r: str) -> bool:
        return r in rungs and rungs[r]["ci95"][1] < 0

    ft_drop = drops("ft10") or drops("ft100")
    if drops("linear"):
        return "degradation (linear)"
    if drops("knn") and ft_drop:
        return "degradation (kNN with a fine-tune rung)"
    if drops("knn"):
        return "geometry" if ft_valid else "geometry, or the second route (fine-tune not read against IID)"
    if any(drops(r) and rungs[r]["delta"] <= -0.02 for r in ("ft10", "ft100")):
        return "quiet, trainability flag"
    return "quiet"


def main() -> None:
    rng = np.random.default_rng(0)
    out: dict = {}
    for name, (d, ft_valid) in DRIVES.items():
        iid = sorted(p.stem for p in d.glob("iid_s*_end.npz"))
        walk = [f"walk_s{s}_end" for s in range(5)]
        pool = np.load(d / "pool.npz")
        entry: dict = {"n_iid": len(iid), "fine_tune_valid": ft_valid}
        for task in TASKS:
            lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
            rungs = {}
            for rung in ["linear", "knn"] + (["ft10", "ft100"] if ft_valid else []):
                key = f"{task}|{rung}"
                rungs[rung] = _contrast(_load(d, walk, key), _load(d, iid, key), lab, rng)
            entry[task] = {"rungs": rungs, "reads": _label(rungs, ft_valid)}
        out[name] = entry
    path = Path(__file__).with_name("walk_iid_label.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
