"""The 9e-5 recipe's fine-tune rungs re-read with 40 label draws, its IID ends fine-tuned for the first time (P1.2 audit,
A3 and C1).

Reads the re-read of run_p12audit_a3c.sh (outputs/p12audit/a3c): DINO-init SimSiam at 9e-5 with the protections, its
floor and five walk ends (p125_walk) and its five IID ends (p125_iid). Draw d is seeded by d, so the walk ends' and the
floor's first three draws must repeat P1.2.5's original read (outputs/p125/ladder/dino_simsiam_p9e-5), which this script
checks, with the pools. Writes draws_9e-5.json beside this file: walk − floor and walk − IID on the fine-tune rungs at
3, 10 and 40 draws, each with its draw-aware 95% interval (images within class, shared; seeds per arm; draws paired), and
the drive's read by the logic of P1.1.4's label (as in walk_iid_label.py), the frozen rungs from walk_iid_label.json and
the fine-tune rungs at 40 draws. Run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.5/draws_9e-5.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

A3C = Path("outputs/p12audit/a3c")
ORIG = Path("outputs/p125/ladder/dino_simsiam_p9e-5")
LABEL = Path(__file__).with_name("walk_iid_label.json")
TASKS = ["scene", "presence_cell:traffic light"]
FT = ["ft10", "ft100"]
DRAWS = (3, 10, 40)
NB = 4000
WALK = [f"walk_s{s}_end" for s in range(5)]
IID = [f"iid_s{s}_end" for s in range(5)]


def _pool(d: Path) -> dict:
    p = np.load(d / "pool.npz")
    return {k: p[k] for k in p.files}


def _stack(d: Path, names: list[str], key: str) -> np.ndarray:
    """Per-image correctness ``[seeds, draws, images]``."""
    out = []
    for n in names:
        a = np.load(d / f"{n}.npz")[key].astype(np.float64)
        out.append(a.reshape(-1, a.shape[-1]))
    return np.stack(out)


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


def main() -> None:
    walk_d, iid_d = A3C / "p125_walk", A3C / "p125_iid"
    pools = [_pool(walk_d), _pool(iid_d), _pool(ORIG)]
    for p in pools[1:]:
        if set(p) != set(pools[0]) or not all(np.array_equal(p[k], pools[0][k]) for k in p):
            raise ValueError("the re-read and the original read built different pools")
    for n in ["floor", *WALK]:
        a, b = np.load(walk_d / f"{n}.npz"), np.load(ORIG / f"{n}.npz")
        for task in TASKS:
            for rung in FT:
                key = f"{task}|{rung}"
                if not np.array_equal(a[key][:3], b[key]):
                    raise ValueError(f"{n} {key}: the first three draws do not repeat the original read")
    lab = {t: pools[0][f"labels|{t}"][pools[0][f"pos|{t}"]] for t in TASKS}
    rng = np.random.default_rng(0)
    out: dict = {"walk_minus_floor": {}, "walk_minus_iid": {}}
    for task in TASKS:
        for rung in FT:
            key = f"{task}|{rung}"
            walk = _stack(walk_d, WALK, key)
            refs = {"walk_minus_floor": _stack(walk_d, ["floor"], key), "walk_minus_iid": _stack(iid_d, IID, key)}
            for name, ref in refs.items():
                for nd in DRAWS:
                    a, r = walk[:, :nd], ref[:, :nd]
                    deltas = draw_aware(a, r, lab[task], rng)
                    out[name].setdefault(key, {})[str(nd)] = {
                        "delta": round(_bal(a, lab[task]) - _bal(r, lab[task]), 4),
                        "ci95": [round(float(q), 4) for q in np.quantile(deltas, [0.025, 0.975])],
                        "p_no_gain": round(float(np.mean(deltas <= 0)), 4),
                    }
    frozen = json.loads(LABEL.read_text(encoding="utf-8"))["dino_init_simsiam_9e-5"]
    reads = {}
    for task in TASKS:
        rungs = dict(frozen[task]["rungs"])
        for rung in FT:
            rungs[rung] = out["walk_minus_iid"][f"{task}|{rung}"]["40"]

        def drops(r: str, rungs: dict = rungs) -> bool:
            return rungs[r]["ci95"][1] < 0

        if drops("linear"):
            reads[task] = "degradation (linear)"
        elif drops("knn") and (drops("ft10") or drops("ft100")):
            reads[task] = "degradation (kNN with a fine-tune rung)"
        elif drops("knn"):
            reads[task] = "geometry"
        elif any(drops(r) and rungs[r]["delta"] <= -0.02 for r in FT):
            reads[task] = "quiet, trainability flag"
        else:
            reads[task] = "quiet"
    out["label_logic_40_draws"] = reads
    path = Path(__file__).with_name("draws_9e-5.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
