"""P1.2.2's repaired recipe read per block, from the reads of run_p122_blocks.sh.

For each gate task x frozen rung: B5 and the confirmation's five walk ends at the output and blocks 4-12 on val; the
same-layer delta (walk - B5) at each layer, beside the small-decoder (P1.2.1 recipe) profile from P1.2.2's earlier
per-block read; and the layer-chosen contrasts, with each layer chosen on P1.2.1's train-side selection set (the walk on
the mean over its five seeds), never on val, and B5's best val layer as a conservative bound; both sides at their best
val layer is the symmetric (in-sample) bound. The repaired recipe's
contrast against the best frozen floor of all reuses P1.2.5's layer_floors.json choice. Deltas carry the gate's
seed x image bootstrap. Writes blocks_dec512.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.2/blocks_dec512.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

O = Path("outputs")
VAL, SEL = O / "p122/blocks_dec512/val", O / "p122/blocks_dec512/sel"
OLD = O / "p122/blocks/mae"  # the small decoder's walk ends (P1.2.1's recipe), val only
CONFIRM = O / "p122/confirm/ladder/mae"  # the confirmation's output read, a repeat check
B1 = O / "p12audit/b1/val"  # the frozen floors per block (P1.2 audit, B1)
LAYER_FLOORS = Path(__file__).parents[1] / "P1.2.5/layer_floors.json"
LAYERS = [""] + [f"@block{b:02d}" for b in range(4, 13)]
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["linear", "knn"]
WALK = [f"walk_s{s}_end" for s in range(5)]
NB = 4000


def layer_name(layer: str) -> str:
    """``output`` or ``block<NN>``."""
    return "output" if layer == "" else layer[1:]


def from_name(name: str) -> str:
    return "" if name == "output" else f"@{name}"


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


def walk(read_dir: Path, key: str) -> np.ndarray:
    return np.stack([correct(read_dir / f"{n}.npz", key) for n in WALK])


def delta(arm: np.ndarray, floor: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    b = adaptation.bootstrap_delta(arm, floor, lab, n_boot=NB)
    return {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi")}


def bacc(c: np.ndarray, lab: np.ndarray) -> float:
    return round(float(np.mean([adaptation.balanced_accuracy(x, lab) for x in np.atleast_2d(c)])), 4)


def main() -> None:
    q = np.load(VAL / "pool.npz")["query_index"]
    checks = {
        "same_val_pool_as_confirmation": bool(np.array_equal(q, np.load(CONFIRM / "pool.npz")["query_index"]))
        if (CONFIRM / "pool.npz").exists()
        else None,
        "same_val_pool_as_small_decoder_read": bool(np.array_equal(q, np.load(OLD / "pool.npz")["query_index"])),
        "same_val_pool_as_b1_floors": bool(np.array_equal(q, np.load(B1 / "b5/pool.npz")["query_index"])),
    }
    best_floor = json.loads(LAYER_FLOORS.read_text())["floors"]
    out: dict = {"checks": checks, "cells": {}}
    for t, task in TASKS.items():
        lab = labels(VAL, task)
        for rung in RUNGS:
            key = f"{task}|{rung}"
            b5 = {L: correct(VAL / "b5.npz", key + L) for L in LAYERS}
            w = {L: walk(VAL, key + L) for L in LAYERS}
            # repeat checks: the output read reproduces the confirmation's (readout=mean here, the default embed there:
            # the same patch mean, pooled by different ops, so a few near-tie images may flip); B5 reproduces the
            # audit's floor read (readout=mean there too) exactly
            conf = {"b5": correct(CONFIRM / "b5.npz", key), **{n: correct(CONFIRM / f"{n}.npz", key) for n in WALK}}
            here = {"b5": b5[""], **dict(zip(WALK, w[""], strict=True))}
            checks[f"{t}|{rung}|output_vs_confirmation_max_abs_bacc"] = round(
                max(abs(bacc(here[n], lab) - bacc(conf[n], lab)) for n in conf), 4
            )
            if checks["same_val_pool_as_b1_floors"]:
                checks[f"{t}|{rung}|b5_equals_b1_floor_every_layer"] = all(
                    np.array_equal(b5[L], correct(B1 / "b5/b5.npz", key + L)) for L in LAYERS
                )
            la, lb5 = choose(SEL, WALK, key), choose(SEL, ["b5"], key)
            b5_val = {L: bacc(b5[L], lab) for L in LAYERS}
            lv = max(b5_val, key=b5_val.get)
            w_val = {L: bacc(w[L], lab) for L in LAYERS}
            lwv = max(w_val, key=w_val.get)  # in-sample, like lv: the symmetric bound, both sides at their val best
            cell = {
                "val_by_layer": {
                    layer_name(L): {"b5": b5_val[L], "walk_mean": bacc(w[L], lab)} for L in LAYERS
                },
                "same_layer_delta": {layer_name(L): delta(w[L], b5[L], lab) for L in LAYERS},
                "small_decoder_same_layer_delta": {
                    layer_name(L): delta(walk(OLD, key + L), correct(OLD / "b5.npz", key + L), labels(OLD, task))
                    for L in LAYERS
                },
                "walk_layer_selection": layer_name(la),
                "b5_layer_selection": layer_name(lb5),
                "b5_layer_val_best": layer_name(lv),
                "output_vs_b5_output": delta(w[""], b5[""], lab),
                "output_vs_b5_selection_layer": delta(w[""], b5[lb5], lab),
                "output_vs_b5_val_best_layer": delta(w[""], b5[lv], lab),
                "walk_layer_vs_b5_selection_layer": delta(w[la], b5[lb5], lab),
                "walk_layer_vs_b5_val_best_layer": delta(w[la], b5[lv], lab),
                "walk_layer_val_best": layer_name(lwv),
                "walk_val_best_vs_b5_val_best": delta(w[lwv], b5[lv], lab),
            }
            if checks["same_val_pool_as_b1_floors"]:
                floors = best_floor[f"{t}|{rung}"]
                bf = max(floors, key=lambda f: floors[f]["val_at_chosen"])
                bl = from_name(floors[bf]["chosen_layer"])
                cell["best_floor"] = f"{bf}@{layer_name(bl)}"
                cell["walk_layer_vs_best_floor"] = delta(w[la], correct(B1 / f"{bf}/{bf}.npz", key + bl), lab)
            out["cells"][f"{t}|{rung}"] = cell
    path = Path(__file__).with_name("blocks_dec512.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(checks, indent=1))
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
