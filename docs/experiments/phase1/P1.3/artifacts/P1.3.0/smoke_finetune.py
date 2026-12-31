"""The referee's fine-tune rungs on the long DINO-init SimSiam drive's saved checkpoints (P1.3.0, the smoke drive).

Each checkpoint against the drive's own start: the change in balanced accuracy, its 95% margin over the test frames with the label draws held fixed,
and the change per draw. The start must equal the certified frozen floor frame for frame. One drive, so no margin counts drives.
Reads outputs/p130 (run_p130_smoke_finetune.sh); run from the repo root. Writes smoke_finetune.json beside itself."""

import json
from pathlib import Path

import numpy as np

READ = Path("outputs/p130/smoke_long/read_simsiam_ft")
FLOOR = Path("outputs/p130/cert/ladder/dino_simsiam/floor.npz")
pool, floor = np.load(READ / "pool.npz"), np.load(FLOOR)
reads = {k: np.load(READ / f"{k}.npz") for k in ("step00000", "step07200", "final")}
rows = []
for task in ("scene", "presence_cell:traffic light"):
    y = pool["labels|" + task][pool["pos|" + task]]
    classes, size = np.unique(y, return_counts=True)
    w = np.zeros(len(y))
    for c, m in zip(classes, size, strict=True):
        w[y == c] = 100 / (len(classes) * m)
    for rung in ("knn", "ft10", "ft100"):
        key = f"{task}|{rung}"
        start = reads["step00000"][key].astype(float)
        assert (start == floor[key]).all(), key
        for name, z in reads.items():
            d = z[key].astype(float) - start
            mean = d.mean(0)
            var = sum((w[y == c] * mean[y == c]).var(ddof=1) * m for c, m in zip(classes, size, strict=True))
            rows.append(
                {
                    "task": task,
                    "rung": rung,
                    "checkpoint": name,
                    "score": round(float((z[key] @ w).mean()), 2),
                    "change": round(float(mean @ w), 2),
                    "margin_95_frames": round(float(1.96 * var**0.5), 2),
                    "change_per_draw": np.round(d @ w, 2).tolist(),
                }
            )
            print(rows[-1])
out = {"units": "points of balanced accuracy", "start_equals_certified_floor": True, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
