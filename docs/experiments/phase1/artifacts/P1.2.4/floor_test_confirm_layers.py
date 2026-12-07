"""P1.2.4's confirmed (protections) recipe against the frozen floors read at their layer-chosen blocks (P1.2 audit, B1).

The P1.2 audit read P1.2.1's recipe against DINO at its best layer (floor_test_p121.py), but not P1.2.4's confirmed
recipe, whose floor test read DINO and the supervised ViT-B at their output only. This closes that gap. The confirmed
walk ends (P1.2.4's confirmation ladder, read at their output) are contrasted with each of those two floors at the block
the train-side selection set chose and at its val-best block, from P1.2.5's layer_floors.json, on the primary (linear) rung, with the gate's seed x image
bootstrap and the seed-level test beside it. The same contrast against each floor's output is recomputed as a check that it
reproduces P1.2.4's floor test. Descriptive: the pre-registered verdicts stand as run. Writes
floor_test_confirm_layers.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.4/floor_test_confirm_layers.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import stats

from cafl4ds import adaptation

O = Path("outputs")
CONFIRM = O / "p124/confirm/ladder/je"
BLOCKS = O / "p12audit/b1/val"
FLOORS = ["dino", "sup"]
LAYERS = Path(__file__).parents[1] / "P1.2.5/layer_floors.json"
TASKS = ["scene", "presence_cell:traffic light"]
LAYER_TASK = {"scene": "scene", "presence_cell:traffic light": "traffic_light"}


def _rows(arr: np.ndarray) -> np.ndarray:
    """Per-image correctness, averaged over any label-draw rows, as ``[N]``."""
    a = np.asarray(arr, dtype=np.float64)
    return a.reshape(-1, a.shape[-1]).mean(0)


def main() -> None:
    pc = np.load(CONFIRM / "pool.npz")
    floors = json.loads(LAYERS.read_text(encoding="utf-8"))["floors"]
    walks = [np.load(CONFIRM / f"walk_s{s}_end.npz") for s in range(5)]
    out: dict = {}
    for name in FLOORS:
        pd = np.load(BLOCKS / name / "pool.npz")
        if set(pc.files) != set(pd.files) or not all(np.array_equal(pc[k], pd[k]) for k in pc.files):
            raise ValueError(f"the confirmation ladder and {name}'s per-block read used different pools")
        ref = np.load(BLOCKS / name / f"{name}.npz")
        for task in TASKS:
            f = floors[f"{LAYER_TASK[task]}|linear"][name]
            by_layer = f["val_by_layer"]
            lab = pc[f"labels|{task}"][pc[f"pos|{task}"]]
            ad = np.stack([_rows(w[f"{task}|linear"]) for w in walks])
            acc = [adaptation.balanced_accuracy(a, lab) for a in ad]
            row = out.setdefault(name, {}).setdefault(task, {"arm_mean": round(float(np.mean(acc)), 4)})
            for which, layer in (("output", "output"), ("selection_chosen", f["chosen_layer"]), ("val_best", max(by_layer, key=by_layer.get))):
                key = f"{task}|linear" + ("" if layer == "output" else f"@{layer}")
                r = _rows(ref[key])
                b = adaptation.bootstrap_delta(ad, r, lab)
                per_seed = np.array(acc) - adaptation.balanced_accuracy(r, lab)
                row[which] = {
                    "layer": layer,
                    "floor": round(float(adaptation.balanced_accuracy(r, lab)), 4),
                    "delta": round(float(b["delta"]), 4),
                    "ci95": [round(float(b["lo"]), 4), round(float(b["hi"]), 4)],
                    "p_one_sided": round(float(b["p_one_sided"]), 4),
                    "p_seed_level": round(float(stats.ttest_1samp(per_seed, 0, alternative="greater").pvalue), 4),
                    "seeds_above": int((per_seed > 0).sum()),
                }
    path = Path(__file__).with_name("floor_test_confirm_layers.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
