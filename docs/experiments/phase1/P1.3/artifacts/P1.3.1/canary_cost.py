"""What one canary reading costs in probe fits (P1.3.1, Question 5): choosing C, and one more split at a chosen C.

P1.1.4's saved canary features (outputs/p114/features; 1,800 frames, 900 to fit on and 900 to score), each arm at its
start and at the end of one walk. Every fit runs on one CPU core, the four arms side by side. Seconds are the median of
three splits.

    PYTHONPATH=. .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/canary_cost.py
"""

from __future__ import annotations

import json
import os
import time
from multiprocessing import get_context
from pathlib import Path
from typing import Any

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"  # before numpy loads

import numpy as np  # noqa: E402
import torch  # noqa: E402

from cafl4ds.adaptation import StrengthRule, choose_strength, linear_correctness  # noqa: E402

FEATURES = Path("outputs/p114/features")
WALK = {"dino_simsiam": "dino_simsiam_np_walk", "mae_je": "mae_je_walk", "dino_dino": "dino_dino_walk", "mae": "mae_walk"}
RULE = StrengthRule()
SPLITS = 3


def cost(arm: str) -> dict[str, Any]:
    """Seconds per choice of C and per single fit, at the arm's start and at the end of its first walk."""
    labels = np.asarray(torch.load(FEATURES / arm / "probe.pt", weights_only=False)["labels"])
    states = {"start": "well.pt", "end of a walk": f"{WALK[arm]}/s1/final.pt"}
    out: dict[str, Any] = {}
    for state, path in states.items():
        x = torch.load(FEATURES / arm / "features" / path, weights_only=False)["backbone"].float().numpy()
        choose, fit, chosen = [], [], []
        for seed in range(SPLITS):
            rows = np.random.default_rng(seed).permutation(len(x))
            support, query = rows[: len(x) // 2], rows[len(x) // 2 :]
            begin = time.perf_counter()
            c = choose_strength(x, labels, [support] * RULE.n_fits, range(RULE.n_fits), RULE)["C"]
            middle = time.perf_counter()
            linear_correctness(x, labels, support, query, c)
            fit.append(time.perf_counter() - middle)
            choose.append(middle - begin)
            chosen.append(c)
        out[state] = {
            "choose_C_s": round(float(np.median(choose)), 2),
            "one_fit_s": round(float(np.median(fit)), 3),
            "C": chosen,
        }
    return out


def main() -> None:
    """Time every arm and write the table beside this script."""
    with get_context("spawn").Pool(len(WALK)) as pool:
        arms = dict(zip(WALK, pool.map(cost, WALK), strict=True))
    result = {
        "what": "seconds on one CPU core, median of 3 splits; one task (scene, 3 classes), 900 frames fitted",
        "fits_per_choice": RULE.n_fits * RULE.n_folds * len(RULE.candidates),
        "arms": arms,
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
