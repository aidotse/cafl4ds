"""How often Phase 1's drives fall under the collapse warning's two lines (`rankme_warn_share` and `rankme_proj_warn_share`, cafl4ds/deploy.py).

A drive falls when its lowest RankMe is under 0.33 of its first reading. Read on the encoder and, where the arm has one, on the projector. Beside it
stands the canary's kNN: the mean of its last five readings minus the first. Counted are the drives of P1.2.1 to P1.2.5 and P1.3.0 with at least ten
readings, without the off-domain drives, the zero-rate ones and the resume check's. Reads outputs/p121 to p125 and outputs/p130; run from the repo
root. Writes rankme_warning.json beside itself: the counts, then one row per drive."""

import csv
import glob
import json
import math
from collections import defaultdict
from pathlib import Path

from cafl4ds.deploy import DEFAULT_TIER_B_THRESHOLDS

LEFT_OUT = ("offdomain", "zero", "resume_check")
MIN_READINGS = 10
LINE = DEFAULT_TIER_B_THRESHOLDS["rankme_warn_share"]
LINE_PROJ = DEFAULT_TIER_B_THRESHOLDS["rankme_proj_warn_share"]


def series(rows: list[dict[str, str]], key: str) -> list[float]:
    """A signal's finite readings."""
    return [v for v in (float(r.get(key) or "nan") for r in rows) if math.isfinite(v)]


def lowest_share(values: list[float]) -> float | None:
    """The lowest reading as a share of the first."""
    return min(values) / values[0] if values else None


drives = []
for run in ("p121", "p122", "p123", "p124", "p125", "p130"):
    # glob, not Path.rglob: some run folders are links
    for path in map(Path, sorted(glob.glob(f"outputs/{run}/**/corpus/health.csv", recursive=True))):
        if any(word in str(path) for word in LEFT_OUT):
            continue
        by_seed = defaultdict(list)
        with path.open() as f:
            for row in csv.DictReader(f):
                by_seed[row["seed"]].append(row)
        for seed, rows in by_seed.items():
            encoder, projector, knn = (series(rows, k) for k in ("rankme", "rankme_proj", "knn_acc"))
            if len(encoder) >= MIN_READINGS:
                drives.append(
                    {
                        "drive": str(path.parent.parent.relative_to("outputs")),
                        "seed": int(seed),
                        "encoder_lowest_share": lowest_share(encoder),
                        "projector_lowest_share": lowest_share(projector),
                        "knn_change": sum(knn[-5:]) / len(knn[-5:]) - knn[0],
                    }
                )


def count(rows: list[dict]) -> dict[str, int]:
    """How many drives, and on how many the canary's kNN ended lower."""
    return {"drives": len(rows), "knn_ended_lower": sum(d["knn_change"] < 0 for d in rows)}


under = [d for d in drives if d["encoder_lowest_share"] < LINE]
over = [d for d in drives if d["encoder_lowest_share"] >= LINE]
with_projector = [d for d in drives if d["projector_lowest_share"] is not None]
fell = [d for d in with_projector if d["projector_lowest_share"] < LINE_PROJ]
counts = {
    "encoder": {
        "all": count(drives),
        "under_the_line": count(under),
        "not_under_it": count(over),
        "nearest_to_the_line": {
            "below": round(max(d["encoder_lowest_share"] for d in under), 3),
            "above": round(min(d["encoder_lowest_share"] for d in over), 3),
        },
    },
    "projector": {
        "all": count(with_projector),
        "under_the_line": count(fell),
        "of_these_encoder_not_under": count([d for d in fell if d in over]),
    },
}
print(json.dumps(counts, indent=2))
rows = [{k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()} for d in drives]
report = {"line": {"encoder": LINE, "projector": LINE_PROJ}, "counts": counts, "drives": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
