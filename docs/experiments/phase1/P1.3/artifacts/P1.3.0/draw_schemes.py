"""Label draws for the fine-tune rungs: the same draws for every drive, or each drive its own (P1.3.0; five seeds, saved reads at 40 draws).

A draw's effect on a score has a part common to all drives and a part of its own with each drive. The same draws everywhere leave the common part
undivided by the number of drives; own draws divide both. Either way the two sides of a contrast use the same draws: the frozen floor reads every
draw, and a walk and its IID twin share their seed's. Two results per read: `draw_error`, the score's error from the draws alone; and `total`, the
standard error that also counts the test images and the drives, each once. 40 draws are at hand, so own draws are tried up to 8 per drive.
Run from the repo root; writes draw_schemes.json beside itself."""

import json
from pathlib import Path

import numpy as np

O = Path("outputs/p12audit")
SETS = {
    "DINO-init SimSiam, 9e-5": (("a3c/p125_walk", "a3c/p125_iid"), "floor"),
    "MAE-init JE, protected": (("a3d/walk_a", "a3d/walk_b", "a3d/iid"), None),
    "MAE-init JE, P1.2.1": (("a3c/p121_je_walk", "a3c/p121_je_iid"), "b5"),
    "MAE, repaired": (("a3b/part0", "a3b/part1"), "b5"),
    "MAE, P1.2.1": (("a3c/p121_mae", "a3c/p121_je_walk"), "b5"),
}
SAME, OWN = (3, 8, 10, 20, 40), (2, 4, 8, 10)
rng = np.random.default_rng(0)


def load(dirs: tuple[str, ...], name: str, key: str) -> np.ndarray | None:
    for d in dirs:
        path = O / d / f"{name}.npz"
        if path.exists():
            with np.load(path) as z:
                if key in z.files:
                    return z[key].astype(np.float32)
    return None


rows = []
for arm, (dirs, floor) in SETS.items():
    pool = np.load(O / dirs[0] / "pool.npz")
    for task in ("scene", "presence_cell:traffic light"):
        y = pool["labels|" + task][pool["pos|" + task]]
        classes, size = np.unique(y, return_counts=True)
        w = np.zeros(len(y))
        for c, m in zip(classes, size, strict=True):
            w[y == c] = 100 / (len(classes) * m)
        images = lambda v: sum(m * (w[y == c] * v[y == c]).var(ddof=1) for c, m in zip(classes, size, strict=True))  # noqa: E731, B023
        for rung in ("ft10", "ft100"):
            key = f"{task}|{rung}"
            walk = [x for s in range(5) if (x := load(dirs, f"walk_s{s}_end", key)) is not None]
            iid = [x for s in range(5) if (x := load(dirs, f"iid_s{s}_end", key)) is not None]
            contrasts = {}
            if floor and (f := load(dirs, floor, key)) is not None:
                contrasts["gain"] = np.stack(walk) - f
            if len(iid) == 5:
                contrasts["walk_minus_iid"] = np.stack(walk) - np.stack(iid)
            for contrast, x in contrasts.items():  # x [drives, draws, frames]
                s, n = x.shape[:2]
                d = x @ w
                e = d - d.mean(1, keepdims=True)
                own = ((e - e.mean(0)) ** 2).sum() / ((s - 1) * (n - 1))
                common = max(e.mean(0).var(ddof=1) - own / s, 0.0)
                error = lambda scheme, k: float(np.sqrt(common / (k if scheme == "same" else s * k) + own / (s * k)))  # noqa: E731, B023
                # the check: the RMS error of own draws, 4 per drive, against their finite-supply formula
                rms = np.sqrt(np.mean([(np.mean([d[i, p].mean() for i, p in enumerate(rng.permutation(n)[: 4 * s].reshape(s, 4))]) - d.mean()) ** 2 for _ in range(4000)]))
                formula = np.sqrt(common / (4 * s) * (1 - 4 * s / n) + own / (4 * s) * (1 - 4 / n))
                full = x.mean(1)
                resid = full - full.mean(0)
                flips = sum((w[y == c][0] ** 2) * resid[:, y == c].var(0, ddof=1).sum() for c in classes)
                drives = max(d.mean(1).var(ddof=1) - own / n - flips, 0.0) / s

                def total(scheme: str, k: int) -> float:  # the image part is measured on random choices of draws
                    part = []
                    for _ in range(1 if (scheme, k) == ("same", n) else 12):
                        p = rng.permutation(n)
                        pick = [p[:k]] * s if scheme == "same" else p[: s * k].reshape(s, k)
                        part.append(images(np.mean([x[i, q].mean(0) for i, q in enumerate(pick)], 0)))  # noqa: B023
                    return float(np.sqrt(np.mean(part) + drives + error(scheme, k) ** 2))  # noqa: B023

                rows.append(
                    {
                        "arm": arm, "task": task, "rung": rung, "contrast": contrast, "effect_40": float(d.mean()),
                        "sd_common": common**0.5, "sd_own": own**0.5, "check_rms_over_formula": float(rms / formula),
                        "draw_error": {"same": {k: error("same", k) for k in SAME}, "own": {k: error("own", k) for k in OWN}},
                        "total": {"same": {k: total("same", k) for k in SAME}, "own": {k: total("own", k) for k in OWN if s * k <= n}},
                    }
                )  # fmt: skip
summary = {}
for rung in ("ft10", "ft100"):
    for contrast in ("gain", "walk_minus_iid"):
        r = [x for x in rows if (x["rung"], x["contrast"]) == (rung, contrast)]
        summary[f"{contrast}|{rung}"] = {"reads": len(r)} | {
            f"{what}_{scheme}": {k: round(float(np.median([x[what][scheme][k] for x in r])), 2) for k in r[0][what][scheme]}
            for what in ("draw_error", "total") for scheme in ("same", "own")
        }  # fmt: skip
        print(contrast, rung, summary[f"{contrast}|{rung}"])
print("check: RMS over formula", round(min(x["check_rms_over_formula"] for x in rows), 3), "to", round(max(x["check_rms_over_formula"] for x in rows), 3))
r3 = lambda v: round(v, 3) if isinstance(v, float) else {k: r3(u) for k, u in v.items()} if isinstance(v, dict) else v  # noqa: E731
out = {"units": "points of balanced accuracy, five drives; keys are label draws per drive; summary cells are medians over reads", "summary": summary, "reads": [r3(x) for x in rows]}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
