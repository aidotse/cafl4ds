"""The long DINO-init SimSiam drive and its shuffled twin (P1.3.0, the smoke drives): every rung against their shared start.

The change in balanced accuracy and its 95% margin over the test frames, fits and label draws held fixed. One drive per order, so no margin counts
drives. kNN and linear average 25 probe fits, the linear rung at the C that P1.3.1's rule picks per encoder (run_p130_smoke_tuned.sh); the fine-tunes
average three label draws. Reads outputs/p130; run from the repo root. Writes smoke_twin.json beside itself."""

import json
from pathlib import Path

import numpy as np

OUT = Path("outputs/p130")
TUNED = OUT / "long_tuned/read"
FINE = {"walk": OUT / "smoke_long/read_simsiam_ft", "shuffled": OUT / "smoke_long_iid/read_simsiam"}
LIVE = {"walk": OUT / "smoke_long/simsiam", "shuffled": OUT / "smoke_long_iid/simsiam"}
rows = []
for task in ("scene", "presence_cell:traffic light"):
    for rung in ("knn", "linear", "knn@cls", "linear@cls", "ft10", "ft100"):
        for order, prefix in (("walk", "walk"), ("shuffled", "twin")):
            for step in ("step07200", "final"):
                fine = rung.startswith("ft")
                folder = FINE[order] if fine else TUNED
                start, end = ("step00000", step) if fine else ("start", f"{prefix}_{step}")
                pool = np.load(folder / "pool.npz")
                y = pool["labels|" + task][pool["pos|" + task]]
                classes, size = np.unique(y, return_counts=True)
                w = np.zeros(len(y))
                for c, m in zip(classes, size, strict=True):
                    w[y == c] = 100 / (len(classes) * m)
                a, b = (np.load(folder / f"{k}.npz")[f"{task}|{rung}"].astype(float).mean(0) for k in (start, end))
                var = sum((w[y == c] * (b - a)[y == c]).var(ddof=1) * m for c, m in zip(classes, size, strict=True))
                change = round(float((b - a) @ w), 2)
                row = {"task": task, "rung": rung, "order": order, "checkpoint": step, "start": round(float(a @ w), 2)}
                rows.append({**row, "change": change, "margin_95_frames": round(float(1.96 * var**0.5), 2)})
rankme = {}
for order, folder in LIVE.items():
    live: dict[int, float] = {}
    for line in next(folder.glob("*_live.jsonl")).read_text().splitlines():
        record = json.loads(line)
        if record.get("rankme") is not None:
            live[int(record["step"])] = float(record["rankme"])
    near = lambda s, live=live: round(float(np.mean([v for k, v in live.items() if abs(k - s) <= 100])), 1)  # noqa: E731
    rankme[order] = {str(s): near(s) for s in (0, 800, 1600, 2400, 4000, 5300, 7200, 9600, 12800, 15999)}
strength = {
    name: {key: read["C"] for key, read in enc["probe_strength"].items()}
    for name, enc in json.loads((TUNED / "summary.json").read_text())["encoders"].items()
}
out = {"units": "points of balanced accuracy", "rankme_mean_within_100_steps": rankme, "C_by_the_rule": strength, "rows": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
for r in rows:
    print(r["task"][-13:], r["rung"], r["order"], r["checkpoint"], r["start"], r["change"], "+-", r["margin_95_frames"])
print(rankme)
