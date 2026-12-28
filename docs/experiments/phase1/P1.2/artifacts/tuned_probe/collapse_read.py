"""P1.2, tuned probe — how much of a collapse each frozen rung sees, on collapse_extract.py's features (CPU).

Scene, on P1.2.5's selection set (1,350 fit and 1,350 query frames): kNN, the linear rung at C = 1 with one fit, and by
the rule with 25 fits. Writes outputs/p12tuned/parte/read.json, which summarise.py folds into tuned_probe.json.
"""

import json
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import numpy as np  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

OUT = Path(os.environ.get("MAIN", "/home/mauricio/projects/cafl4ds")) / "outputs/p12tuned"


def main() -> None:
    """Read the frozen start and every end state."""
    pool = np.load(OUT / "pools/sel1350.npz")
    labels, query, seeds = pool["labels|scene"], pool["query|scene"], range(25)
    fits = [pool[f"sub{s}|scene"] for s in seeds]
    states = {"frozen DINO": OUT / "features/sel1350/wells__p125__dino_simsiam_heads/mean.npy"}
    states |= {p.stem: p for p in sorted((OUT / "parte").glob("*.npy"))}
    out = {}
    for name, path in states.items():
        x = np.load(path)
        choice = adaptation.choose_strength(x, labels, fits, seeds, adaptation.StrengthRule())
        one = adaptation.frozen_correctness(x, labels, fits[0], query, 20)
        many = np.mean([adaptation.linear_correctness(x, labels, f, query, choice["C"]) for f in fits], axis=0)
        reads = {"knn": one["knn"], "linear C=1": one["linear"], "linear tuned": many}
        out[name] = {k: round(100 * adaptation.balanced_accuracy(v, labels[query]), 1) for k, v in reads.items()}
        out[name] |= {"C": choice["C"]}
        print(name, out[name], flush=True)
    (OUT / "parte/read.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
