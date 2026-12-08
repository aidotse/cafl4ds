"""P1.2.1's walk vs IID on the frozen rungs, read per block (from run_iid_blocks.sh's reads).

The gate's secondary read compares JE's walk with its IID control at the output only. P1.2.5 found adaptation's kNN
costs sitting in the last blocks, so this reads the contrast at every block, and with each arm at its own layer chosen
on P1.2.1's train-side selection set (the mean over its seeds), as P1.2.5's layer_floors.py does. Walk ends: P1.2.2's
per-block val read (outputs/p122/blocks/je) and the P1.2 audit's selection read (outputs/p12audit/b1/sel/p121_je).
IID ends: outputs/p121/iid_blocks/{val,sel}. Checks: the two val reads share the query pool, and B5 reads identically
in both at every layer. Writes iid_blocks.json beside this file; run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.1/iid_blocks.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

O = Path("outputs")
WALK_VAL, WALK_SEL = O / "p122/blocks/je", O / "p12audit/b1/sel/p121_je"
IID_VAL, IID_SEL = O / "p121/iid_blocks/val", O / "p121/iid_blocks/sel"
LAYERS = [""] + [f"@block{b:02d}" for b in range(4, 13)]
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
RUNGS = ["knn", "linear"]
WALK = [f"walk_s{s}_end" for s in range(5)]
IID = [f"iid_s{s}_end" for s in range(3)]
NB = 4000


def layer_name(layer: str) -> str:
    return "output" if layer == "" else layer[1:]


def choose(sel_dir: Path, names: list[str], key: str) -> str:
    """The layer with the highest selection-set read (mean over ``names``)."""
    enc = json.loads((sel_dir / "summary.json").read_text())["encoders"]
    reads = {L: float(np.mean([enc[n]["bacc"][key + L]["pooled"] for n in names])) for L in LAYERS}
    return max(reads, key=reads.get)


def rows(read_dir: Path, names: list[str], key: str) -> np.ndarray:
    """Per-image correctness ``[S, N]`` (the leading draws axis averaged)."""
    return np.stack([np.load(read_dir / f"{n}.npz")[key].astype(float).mean(0) for n in names])


def contrast(walk: np.ndarray, iid: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    b = adaptation.bootstrap_contrast(walk, iid, lab, n_boot=NB)
    return {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi")}


def main() -> None:
    pw, pi = np.load(WALK_VAL / "pool.npz"), np.load(IID_VAL / "pool.npz")
    assert np.array_equal(pw["query_index"], pi["query_index"]), "the two val reads do not share the query pool"
    out: dict = {"checks": {}, "contrasts": {}}
    for t, task in TASKS.items():
        lab = pw[f"labels|{task}"][pw[f"pos|{task}"]]
        for rung in RUNGS:
            key = f"{task}|{rung}"
            same_b5 = all(np.array_equal(rows(WALK_VAL, ["b5"], key + L), rows(IID_VAL, ["b5"], key + L)) for L in LAYERS)
            out["checks"][key] = {"b5_identical_every_layer": bool(same_b5)}
            lw, li = choose(WALK_SEL, WALK, key), choose(IID_SEL, IID, key)
            out["contrasts"][f"{t}|{rung}"] = {
                "walk_layer": layer_name(lw),
                "iid_layer": layer_name(li),
                "output": contrast(rows(WALK_VAL, WALK, key), rows(IID_VAL, IID, key), lab),
                "each_at_chosen_layer": contrast(rows(WALK_VAL, WALK, key + lw), rows(IID_VAL, IID, key + li), lab),
                "same_layer": {
                    layer_name(L): contrast(rows(WALK_VAL, WALK, key + L), rows(IID_VAL, IID, key + L), lab) for L in LAYERS[1:]
                },
            }
    path = Path(__file__).with_name("iid_blocks.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out["checks"]))
    for k, v in out["contrasts"].items():
        print(k, v["walk_layer"], v["iid_layer"], "out", v["output"], "chosen", v["each_at_chosen_layer"])
        print("   ", {L: v["same_layer"][L]["delta"] for L in v["same_layer"]})


if __name__ == "__main__":
    main()
