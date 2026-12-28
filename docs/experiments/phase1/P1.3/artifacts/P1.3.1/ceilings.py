"""Question 2: the room each task leaves above the best frozen read, from the tuned ceilings (read_adaptation.py mode=ceiling).

Four learning rates over two rounds of runs (1e-5, 3e-5, 1e-4; then 3e-6), the rate and the stopping step picked on reserved frames. Room is the
ceiling minus the best frozen linear read (output, class token, blocks 4-12) at 500 labels per class; margins count test frames. BDD train frames,
frozen DINO, one seed. The bar: room of at least twice max(2, e), where e is the smallest gain P1.2.5's five drives detect on val (25 probe fits).
Reads outputs/p131/ceilings; run from the repo root. Writes ceilings.json beside itself."""

import json
from pathlib import Path

import numpy as np

OUT = Path("outputs/p131/ceilings")
E = {
    "scene": 1.0,
    "presence_cell:traffic light": 1.5,
    "weather": 1.6,
    "large_cell:car,bus,truck:0.02": 1.1,
    "presence_cell:bus": 3.5,
    "presence_cell:pedestrian": 1.1,
}
runs = {n: json.loads((OUT / n / "ceiling.json").read_text())["tasks"] for n in ("a", "b", "low_a", "low_b")}
rows = {}
for task, e in E.items():
    name = "".join(c if c.isalnum() else "_" for c in task)
    rates = {(n, lr): r for n, t in runs.items() if task in t for lr, r in t[task]["fine_tunes"].items()}
    pick = max(rates, key=lambda k: max(rates[k]["reserved"].values()))
    first = next(n for n in ("a", "b") if task in runs[n])
    frozen, best = (np.load(OUT / n / f"{name}.npz") for n in (first, pick[0]))
    y = frozen["labels"]
    assert (y == best["labels"]).all() and (frozen["query"] == best["query"]).all()
    classes = np.unique(y)
    d = best[f"ceiling|{pick[1]}"] - frozen["frozen"]
    room = 100 * np.mean([d[y == c].mean() for c in classes])
    margin = 196 * np.sqrt(sum(d[y == c].var(ddof=1) / (y == c).sum() for c in classes)) / len(classes)
    bar = 2 * max(2.0, e)
    rows[task] = {
        "test_frames": int(y.size),
        "ceiling": round(100 * rates[pick]["query"], 1),
        "picked_rate": float(pick[1]),
        "best_frozen": round(100 * runs[first][task]["scores"]["frozen"], 1),
        "best_frozen_read": runs[first][task]["frozen_readout"]["frozen"],
        "room": round(float(room), 1),
        "margin_95": round(float(margin), 1),
        "bar": bar,
        "enters": bool(room >= bar),
        "room_by_time_of_day": {
            g.split(": ")[1]: round(100 * (v["ceiling"] - runs[first][task]["groups"][g]["frozen"]), 1)
            for g, v in runs[pick[0]][task]["groups"].items()
            if g.startswith("time of day")
        },
    }
    print(task, rows[task])
Path(__file__).with_suffix(".json").write_text(json.dumps({"units": "points of balanced accuracy", "tasks": rows}, indent=2) + "\n")
