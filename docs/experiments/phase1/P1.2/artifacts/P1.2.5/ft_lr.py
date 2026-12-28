"""DINO-init DINO's fine-tune gains with a learning rate chosen for each side (P1.2.5).

The record fine-tunes both sides at 1e-5, picked on frozen DINO alone, at the bottom of its grid. Here frozen DINO and the arm's five walk ends each
pick from 1e-6, 3e-6, 1e-5 and 3e-5 on scene at 100 labels per class, on frames reserved inside the val fit pool. Then the test frames are read at each
side's pick, with the record's three label draws, and the gain's interval resamples drives, frames and draws. Reads outputs/p12tuned/ft_lr
(run_p125_ft_lr.sh) and outputs/p125/ladder_ft; run from the repo root. Writes ft_lr.json beside itself."""

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

NEW, OLD = Path("outputs/p12tuned/ft_lr"), Path("outputs/p125/ladder_ft/dino_dino")
frozen = json.loads((NEW / "select/frozen/lr_select.json").read_text())["scores"]
walks = [json.loads((NEW / f"select/walk_s{s}/lr_select.json").read_text())["scores"] for s in range(1, 6)]
pick = {
    "frozen": {lr: round(100 * float(np.mean(v)), 2) for lr, v in frozen.items()},
    "adapted": {lr: round(100 * float(np.mean([w[lr] for w in walks])), 2) for lr in walks[0]},
}
lead = 100 * (np.array(frozen["3e-05"]) - np.array(frozen["1e-05"]))
pool, record = np.load(NEW / "read_frozen/pool.npz"), np.load(OLD / "pool.npz")
own, same = np.load(NEW / "read_frozen/floor.npz"), np.load(OLD / "floor.npz")
arm = [np.load(OLD / f"walk_s{s}_end.npz") for s in range(5)]
rows = []
for task in ("scene", "presence_cell:traffic light"):
    at = pool["pos|" + task]
    y = pool["labels|" + task][at]
    assert (at == record["pos|" + task]).all() and (y == record["labels|" + task][at]).all()
    for rung in ("ft10", "ft100"):
        key = f"{task}|{rung}"
        adapted = np.stack([a[key] for a in arm]).astype(float)
        row = {"task": task, "rung": rung}
        for name, floor in (("both at 1e-5", same), ("each at its own rate", own)):
            d = adaptation.bootstrap_delta(adapted, floor[key].astype(float), y)
            row[name] = {k: round(100 * d[k], 2) for k in ("delta", "lo", "hi")} | {"p": round(d["p_one_sided"], 4)}
        rows.append(row)
        print(row)
out = {
    "units": "points of balanced accuracy",
    "reserved_frames_score_per_rate": pick,
    "picked": json.loads((NEW / "picks.json").read_text())["frozen"] + " frozen, 1e-05 adapted",
    "frozen_3e-5_over_1e-5": {"mean": round(float(lead.mean()), 2), "se": round(float(lead.std(ddof=1) / len(lead) ** 0.5), 2)},
    "gains": rows,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(pick, out["picked"])
