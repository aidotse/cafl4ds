"""The in-drive canary's trajectory on P1.2.2's confirmation drives, slimmed from the drives' live logs.

Each confirmation drive (the repaired MAE recipe, 5 seeds) logged the canary's train-side scene reads every 25 steps
in its ``health`` series. This keeps the seed mean and range of the linear and kNN reads per logged step, which back
the detail doc's canary-trajectory paragraph. The linear read is at C = 1; ``mae_late_pass.py`` reads the same recipe at
a tuned C. Writes canary_trajectory.json beside this file;
run from the repo root:

    uv run python docs/experiments/phase1/P1.2/artifacts/P1.2.2/canary_trajectory.py
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

DRIVE = Path("outputs/p122/confirm/drive/mae_walk")
SEEDS = range(1, 6)
READS = ["linear_acc", "knn_acc"]


def main() -> None:
    by_step: dict[str, dict[int, list[float]]] = {r: defaultdict(list) for r in READS}
    for s in SEEDS:
        with (DRIVE / f"mae_deploy_s{s}_live.jsonl").open(encoding="utf-8") as fh:
            for line in fh:
                row = json.loads(line)
                if row.get("series") != "health":
                    continue
                for r in READS:
                    by_step[r][int(row["step"])].append(float(row[r]))
    out: dict = {"source": str(DRIVE), "seeds": len(SEEDS)}
    for r in READS:
        steps = sorted(by_step[r])
        if any(len(by_step[r][t]) != len(SEEDS) for t in steps):
            raise ValueError(f"{r}: not every seed logged every step")
        vals = np.array([by_step[r][t] for t in steps])
        out[r] = {
            "step": steps,
            "mean": [round(float(v), 4) for v in vals.mean(1)],
            "min": [round(float(v), 4) for v in vals.min(1)],
            "max": [round(float(v), 4) for v in vals.max(1)],
        }
    path = Path(__file__).with_name("canary_trajectory.json")
    path.write_text(json.dumps(out) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
