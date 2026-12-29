"""The resolution baseline's linear rung at a C of each encoder's own, 25 probe fits averaged: slims the full report.

The full report comes from ``scripts/analyze_resolution.py`` with ``root=`` set to P1.1.4's mirror of the ladders
(``outputs/p114_tuned/referee/mirror/tuned``), where only the linear rung is replaced. The same command on the mirror
``fixed0`` (C = 1, one fit) must give ``resolution_baseline.json`` back; the largest difference is stored as a check.
Run from the repo root.
"""

import json
from pathlib import Path

HERE, FULL = Path(__file__).resolve().parent, Path("outputs/p114_tuned/referee")
SEEDS = ("3", "5", "10")


def cells(name: str) -> dict[str, dict[str, dict]]:
    """Every referee entry of one full report, per arm."""
    return {arm: r["referee"] for arm, r in json.loads((FULL / f"resolution_{name}.json").read_text())["arms"].items()}


tuned, fixed = cells("tuned"), cells("fixed0")
published = {a: r["referee"] for a, r in json.loads((HERE / "resolution_baseline.json").read_text())["arms"].items()}
gaps = [
    100 * abs((e["mdd_at_5_seeds"] if "mdd_at_5_seeds" in e else e["at"]["5"]["mdd"]) - fixed[a][k]["at"]["5"]["mdd"])
    for a, r in published.items()
    for k, e in r.items()
]
out = {
    "what": "The smallest effect the linear rung detects, at each encoder's own C, 25 probe fits averaged per frame",
    "units": "points of balanced accuracy; two-sided 5%, 80% power, count-once test",
    "check_c1_one_fit_against_published": {"entries": len(gaps), "largest_gap_points": round(max(gaps), 4)},
    "arms": {
        arm: {
            key: {
                "delta": round(100 * e["observed"]["delta"], 3),
                "p": round(e["observed"]["p"], 5),
                "mdd_at_seeds": {n: round(100 * e["at"][n]["mdd"], 3) for n in SEEDS},
            }
            for key, e in report.items()
            if "|linear|" in key
        }
        for arm, report in tuned.items()
    },
}
(HERE / "resolution_tuned.json").write_text(json.dumps(out, indent=1) + "\n")
print(out["check_c1_one_fit_against_published"], {a: len(r) for a, r in out["arms"].items()})
