"""P1.2.2's fine-tune rungs re-read with 40 label draws, scored at 3, 10 and 40 draws (P1.2 audit, A3).

Reads the confirmation's re-read (run_p12audit_a3b.sh: B5 and walk ends s0-s1 on card 0, s2-s4 on card 1; draw d is
seeded by d, so the first 3 and 10 draws repeat the earlier reads). Writes draws.json beside this file: per rung and
draw count, Δ = adapted − B5 with two 95% intervals, draws held fixed (the gate's bootstrap) and draw-aware (images
within class, seeds and paired draws all resampled), and the one-sided p of no gain. Run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.2/draws.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

ROOT = Path("outputs/p12audit/a3b")
TASKS = ["scene", "presence_cell:traffic light"]
RUNGS = ["ft10", "ft100"]
DRAWS = (3, 10, 40)
NB = 4000


def draw_aware(adapted: np.ndarray, ref: np.ndarray, lab: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Bootstrap Δs with images (within class, shared), seeds and draws (paired across arms) resampled.

    Args:
        adapted: per-image correctness ``[seeds, draws, images]``.
        ref: the floor's ``[draws, images]``.
    """
    s, d, n = adapted.shape
    w = np.zeros((NB, n))
    classes = np.unique(lab)
    for c in classes:
        mem = np.flatnonzero(lab == c)
        w[:, mem] = rng.multinomial(mem.size, np.full(mem.size, 1 / mem.size), size=NB) / mem.size / classes.size
    rec_ad = np.einsum("bn,sdn->bsd", w, adapted)
    rec_ref = w @ ref.T
    seeds, draws = rng.integers(0, s, (NB, s)), rng.integers(0, d, (NB, d))
    a = np.take_along_axis(rec_ad, seeds[:, :, None].repeat(d, 2), 1)
    a = np.take_along_axis(a, draws[:, None, :].repeat(s, 1), 2).mean((1, 2))
    return a - np.take_along_axis(rec_ref, draws, 1).mean(1)


def main() -> None:
    p0, p1 = np.load(ROOT / "part0/pool.npz"), np.load(ROOT / "part1/pool.npz")
    if set(p0.files) != set(p1.files) or not all(np.array_equal(p0[k], p1[k]) for k in p0.files):
        raise ValueError("the two reads built different pools")
    b5 = np.load(ROOT / "part0/b5.npz")
    walks = [np.load(ROOT / f"part{0 if s < 2 else 1}/walk_s{s}_end.npz") for s in range(5)]
    rng = np.random.default_rng(0)
    out: dict = {}
    for task in TASKS:
        lab = p0[f"labels|{task}"][p0[f"pos|{task}"]]
        for rung in RUNGS:
            key = f"{task}|{rung}"
            for nd in DRAWS:
                ref = b5[key].astype(float)[:nd]
                ad = np.stack([w[key].astype(float)[:nd] for w in walks])
                deltas = draw_aware(ad, ref, lab, rng)
                point = float(
                    np.mean([adaptation.balanced_accuracy(ad[s].mean(0), lab) for s in range(ad.shape[0])])
                    - adaptation.balanced_accuracy(ref.mean(0), lab)
                )
                fixed = adaptation.bootstrap_delta(ad.mean(1), ref, lab, n_boot=NB)
                out.setdefault(key, {})[str(nd)] = {
                    "delta": round(point, 4),
                    "draws_fixed": [round(float(fixed["lo"]), 4), round(float(fixed["hi"]), 4)],
                    "draw_aware": [round(float(np.quantile(deltas, q)), 4) for q in (0.025, 0.975)],
                    "p_no_gain": round(float(np.mean(deltas <= 0)), 4),
                }
    path = Path(__file__).with_name("draws.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
