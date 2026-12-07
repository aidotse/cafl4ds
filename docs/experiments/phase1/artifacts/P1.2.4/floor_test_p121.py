"""P1.2.4's floor test read on P1.2.1's recipe, with intervals (P1.2 audit, B2).

P1.2.4 floor-tested only its confirmed (protections) recipe; its attribution ran on P1.2.1's. This reads P1.2.1's walk ends
(the JE ladder) against the frozen DINO and supervised ViT-B floors P1.2.4 read on the same val pool, on the primary
(linear) rung, with the gate's seed x image bootstrap, Holm over the two tasks, and the seed-level test beside it. The
rule is P1.2.4's: the floor per task is the frozen backbone reading highest on the primary rung (DINO on both), and the
recipe beats it at one-sided p <= 0.025 on either task (Holm). Post hoc. Beside it, the same walk ends against DINO read at
its layer-chosen blocks (P1.2 audit, B1): the block the train-side selection set chose and the val-best block, from
P1.2.5's layer_floors.json, with P1.2.1's walk ends from P1.2.2's per-block read on the same query frames. Writes
floor_test_p121.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.4/floor_test_p121.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from cafl4ds import adaptation

O = Path("outputs")
JE = O / "p121/ladder/je"
FLOORS = {"dino": O / "p124/floors/dino", "sup": O / "p124/floors/sup"}
TASKS = ["scene", "presence_cell:traffic light"]
ALPHA = 0.025
BLOCKS_JE = O / "p122/blocks/je"
BLOCKS_DINO = O / "p12audit/b1/val/dino"
LAYERS = Path(__file__).parents[1] / "P1.2.5/layer_floors.json"
LAYER_TASK = {"scene": "scene", "presence_cell:traffic light": "traffic_light"}


def _rows(arr: np.ndarray) -> np.ndarray:
    """Per-image correctness, averaged over any label-draw rows, as ``[N]``."""
    a = np.asarray(arr, dtype=np.float64)
    return a.reshape(-1, a.shape[-1]).mean(0)


def main() -> None:
    pool = np.load(JE / "pool.npz")
    walks = [np.load(JE / f"walk_s{s}_end.npz") for s in range(5)]
    out: dict = {}
    for name, d in FLOORS.items():
        fpool = np.load(d / "pool.npz")
        if set(fpool.files) != set(pool.files) or not all(np.array_equal(fpool[k], pool[k]) for k in pool.files):
            raise ValueError(f"{name}'s pool differs from P1.2.1's")
        ref = np.load(d / f"{name}.npz")
        rows = {}
        for task in TASKS:
            key = f"{task}|linear"
            lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
            ad = np.stack([_rows(w[key]) for w in walks])
            r = _rows(ref[key])
            b = adaptation.bootstrap_delta(ad, r, lab)
            per_seed = np.array([adaptation.balanced_accuracy(a, lab) for a in ad]) - adaptation.balanced_accuracy(r, lab)
            rows[task] = {
                "floor": round(float(adaptation.balanced_accuracy(r, lab)), 4),
                "delta": round(float(b["delta"]), 4),
                "ci95": [round(float(b["lo"]), 4), round(float(b["hi"]), 4)],
                "p_one_sided": round(float(b["p_one_sided"]), 4),
                "p_seed_level": round(float(stats.ttest_1samp(per_seed, 0, alternative="greater").pvalue), 4),
            }
        order = sorted(TASKS, key=lambda t: rows[t]["p_one_sided"])
        running = 0.0
        for i, task in enumerate(order):
            running = max(running, min(1.0, rows[task]["p_one_sided"] * (len(order) - i)))
            rows[task]["p_holm"] = round(running, 4)
            rows[task]["beats"] = running <= ALPHA
        out[name] = rows
    pj, pd = np.load(BLOCKS_JE / "pool.npz"), np.load(BLOCKS_DINO / "pool.npz")
    if not np.array_equal(pj["query_index"], pd["query_index"]):
        raise ValueError("the per-block reads used different query frames")
    floors = json.loads(LAYERS.read_text(encoding="utf-8"))["floors"]
    walks_b = [np.load(BLOCKS_JE / f"walk_s{s}_end.npz") for s in range(5)]
    dino_b = np.load(BLOCKS_DINO / "dino.npz")
    layered: dict = {}
    for task in TASKS:
        f = floors[f"{LAYER_TASK[task]}|linear"]["dino"]
        by_layer = f["val_by_layer"]
        lab = pj[f"labels|{task}"][pj[f"pos|{task}"]]
        ad = np.stack([_rows(w[f"{task}|linear"]) for w in walks_b])
        for which, layer in (("selection_chosen", f["chosen_layer"]), ("val_best", max(by_layer, key=by_layer.get))):
            key = f"{task}|linear" + ("" if layer == "output" else f"@{layer}")
            b = adaptation.bootstrap_delta(ad, _rows(dino_b[key]), lab)
            layered.setdefault(task, {})[which] = {
                "layer": layer,
                "delta": round(float(b["delta"]), 4),
                "ci95": [round(float(b["lo"]), 4), round(float(b["hi"]), 4)],
                "p_one_sided": round(float(b["p_one_sided"]), 4),
            }
    out["dino_layer_chosen"] = layered
    path = Path(__file__).with_name("floor_test_p121.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
