"""Does the new software image move a drive? P1.3.0's three reference drives per recipe against P1.2.5's five, on the walk's end reads.

Per recipe, task and rung (16 reads): the new image's seeds 1-3 minus P1.2.5's seeds 1-5, by the count-once test (the same val frames, both groups'
spread between drives) and by a plain t-test on the drives' scores (Welch). Beside it the difference seed by seed, for the three seeds both have.
The linear rung is the ladder's own, C = 1 and one probe fit; the fine-tunes average three label draws. Reads outputs/p125 and outputs/p130; run
from the repo root with PYTHONPATH=$PWD. Writes new_image_check.json beside itself.
"""

import json
from pathlib import Path

import numpy as np
from scipy import stats

from cafl4ds.resolution import count_once_test, split_noise

OUT = Path("outputs")
# P1.2.5 names a seed's file one lower than the seed; MAE-init JE's fine-tunes are in a folder of their own
OLD = {"dino_simsiam": ("p125/ladder/dino_simsiam_p9e-5",), "mae_je": ("p125/ladder/mae_je", "p125/ladder_ft/mae_je")}
TASKS, RUNGS = ("scene", "presence_cell:traffic light"), ("knn", "linear", "ft10", "ft100")


def read(folders: tuple[str, ...], name: str, key: str) -> np.ndarray:
    """One drive's right-or-wrong per val frame, averaged over its label draws."""
    for folder in folders:
        with np.load(OUT / folder / f"{name}.npz") as z:
            if key in z.files:
                return z[key].astype(float).mean(axis=0)
    raise KeyError((folders, name, key))


rows = []
for arm, old_folders in OLD.items():
    new_folders = (f"p130/cert/ladder/{arm}",)
    pools = [np.load(OUT / f[0] / "pool.npz") for f in (old_folders, new_folders)]
    for task in TASKS:
        old_y, y = (p["labels|" + task][p["pos|" + task]] for p in pools)
        assert np.array_equal(old_y, y)
        assert np.array_equal(pools[0]["query_index"], pools[1]["query_index"])
        for rung in RUNGS:
            key = f"{task}|{rung}"
            old = np.stack([read(old_folders, f"walk_s{s - 1}_end", key) for s in range(1, 6)])
            new = np.stack([read(new_folders, f"walk_s{s}_end", key) for s in range(1, 4)])
            score = lambda x: 100 * np.mean([x[:, y == c].mean(axis=1) for c in np.unique(y)], axis=0)  # noqa: E731, B023
            test = count_once_test(split_noise(new, y, second=old))
            rows.append(
                {
                    "arm": arm, "task": task, "rung": rung,
                    "new_minus_old": round(100 * test["delta"], 2),
                    "margin_95": round(50 * (test["hi"] - test["lo"]), 2),
                    "p_count_once": round(test["p"], 3),
                    "p_t_test_on_scores": round(float(stats.ttest_ind(score(new), score(old), equal_var=False).pvalue), 3),
                    "seed_by_seed": np.round(score(new) - score(old)[:3], 3).tolist(),
                }
            )  # fmt: skip
hint = [d for r in rows if (r["arm"], r["rung"]) == ("mae_je", "knn") for d in r["seed_by_seed"]]
out = {
    "about": "points of balanced accuracy, new image (seeds 1-3) minus P1.2.5 (seeds 1-5), the walk's end",
    "reads": len(rows),
    "below_5_percent": {k: sum(r[k] < 0.05 for r in rows) for k in ("p_count_once", "p_t_test_on_scores")},
    "margin_95": {k: round(float(f([r["margin_95"] for r in rows])), 1) for k, f in (("min", min), ("median", np.median), ("max", max))},
    "same_sign_on_all_three_seeds": [f"{r['arm']}|{r['task']}|{r['rung']}" for r in rows if len({np.sign(d) for d in r["seed_by_seed"]}) == 1],
    "mae_je_knn_seed_by_seed": {"pairs": len(hint), "higher_on_the_new_image": sum(d > 0 for d in hint), "min": min(hint), "max": max(hint)},
    "rows": rows,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
