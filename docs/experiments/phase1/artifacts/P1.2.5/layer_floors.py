"""The gain against layer-chosen frozen floors (P1.2 audit, B1), from the per-block reads of run_p12audit.sh.

Each encoder's readout (its output, or one of blocks 4-12) is chosen on the train-side selection set (for an adapted arm,
on the mean over its five walk ends), then read on val. Deltas carry the gate's seed x image bootstrap. Writes
layer_floors.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.5/layer_floors.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

O = Path("outputs")
A = O / "p12audit/b1"
LAYERS = [""] + [f"@block{b:02d}" for b in range(4, 13)]
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["linear", "knn"]
FLOORS = ["b5", "dino", "student", "sup"]
WALK = [f"walk_s{s}_end" for s in range(5)]
ARMS = {  # name: (val read, selection read, its frozen start's name in both)
    "mae_init_je_p121": (O / "p122/blocks/je", A / "sel/p121_je", "b5"),
    "mae_init_je_protected_p125": (A / "val/mae_je", A / "sel/mae_je", "floor"),
    "dino_init_simsiam_3e-5": (A / "val/dino_simsiam", A / "sel/dino_simsiam", "floor"),
    "dino_init_simsiam_9e-5_claim": (A / "val/dino_simsiam_p9e-5", A / "sel/dino_simsiam_p9e-5", "floor"),
}
NB = 4000


def layer_name(layer: str) -> str:
    """``output`` or ``block<NN>``."""
    return "output" if layer == "" else layer[1:]


def choose(sel_dir: Path, names: list[str], key: str) -> str:
    """The layer with the highest selection-set read (mean over ``names``)."""
    enc = json.loads((sel_dir / "summary.json").read_text())["encoders"]
    reads = {L: float(np.mean([enc[n]["bacc"][key + L]["pooled"] for n in names])) for L in LAYERS}
    return max(reads, key=reads.get)


def correct(path: Path, key: str) -> np.ndarray:
    """Per-image correctness, draws averaged."""
    a = np.load(path)[key].astype(float)
    return a.mean(0) if a.ndim == 2 else a


def labels(read_dir: Path, task: str) -> np.ndarray:
    pool = np.load(read_dir / "pool.npz")
    return pool[f"labels|{task}"][pool[f"pos|{task}"]]


def delta(arm: np.ndarray, floor: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    b = adaptation.bootstrap_delta(arm, floor, lab, n_boot=NB)
    return {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi")}


def main() -> None:
    out: dict = {"floors": {}, "arms": {}}
    best = {}
    for t, task in TASKS.items():
        for rung in RUNGS:
            key = f"{task}|{rung}"
            cells = {}
            for f in FLOORS:
                L = choose(A / f"sel/{f}", [f], key)
                lab = labels(A / f"val/{f}", task)
                val = {layer_name(x): round(adaptation.balanced_accuracy(correct(A / f"val/{f}/{f}.npz", key + x), lab), 4) for x in LAYERS}
                cells[f] = {"chosen_layer": layer_name(L), "val_at_chosen": val[layer_name(L)], "val_by_layer": val}
            out["floors"][f"{t}|{rung}"] = cells
            bf = max(cells, key=lambda f: cells[f]["val_at_chosen"])
            best[key] = (bf, next(x for x in LAYERS if layer_name(x) == cells[bf]["chosen_layer"]))
    ref_query = np.load(A / "val/b5/pool.npz")["query_index"]
    for arm, (vd, sd, floor) in ARMS.items():
        same_pool = np.array_equal(np.load(vd / "pool.npz")["query_index"], ref_query)
        for t, task in TASKS.items():
            lab = labels(vd, task)
            for rung in RUNGS:
                key = f"{task}|{rung}"
                la, lf = choose(sd, WALK, key), choose(sd, [floor], key)
                fv = {x: adaptation.balanced_accuracy(correct(vd / f"{floor}.npz", key + x), lab) for x in LAYERS}
                lb = max(fv, key=fv.get)
                w_out = np.stack([correct(vd / f"{n}.npz", key) for n in WALK])
                w_ch = np.stack([correct(vd / f"{n}.npz", key + la) for n in WALK])
                start = lambda x: correct(vd / f"{floor}.npz", key + x)  # noqa: E731
                row = {
                    "arm_layer": layer_name(la),
                    "start_layer_selection": layer_name(lf),
                    "start_layer_val_best": layer_name(lb),
                    "output_vs_start_output": delta(w_out, start(""), lab),
                    "output_vs_start_selection_layer": delta(w_out, start(lf), lab),
                    "output_vs_start_val_best_layer": delta(w_out, start(lb), lab),
                    "arm_layer_vs_start_selection_layer": delta(w_ch, start(lf), lab),
                }
                if same_pool:
                    bf, bl = best[key]
                    row["best_floor"] = f"{bf}@{layer_name(bl)}"
                    row["arm_layer_vs_best_floor"] = delta(w_ch, correct(A / f"val/{bf}/{bf}.npz", key + bl), lab)
                out["arms"].setdefault(arm, {})[f"{t}|{rung}"] = row
    path = Path(__file__).with_name("layer_floors.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
