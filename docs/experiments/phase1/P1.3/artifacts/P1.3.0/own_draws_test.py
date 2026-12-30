"""What the count-once test makes of label draws of each seed's own (P1.3.0; saved reads at 40 draws, five seeds, eight draws per seed).

A seed's walk and its shuffled twin share their draws, so what the draws have in common cancels in walk - IID. The deciding test takes the two
orders as independent, and so counts it. Per read: the test's standard error and the half-width of its 95% interval, with the orders independent
(`unpaired`) and on each seed's difference (`paired_by_seed`); for a gain, with the frozen floor averaged over all seeds' draws (`floor_averaged`)
and taken at each seed's own (`floor_at_own_draws`). Root mean squares over 40 random choices of the draws.
Run from the repo root with PYTHONPATH=$PWD, on CPU, in seconds; writes own_draws_test.json beside itself."""

import json
from pathlib import Path

import numpy as np

from cafl4ds.resolution import count_once_test, split_noise

O = Path("outputs/p12audit")
SETS = {  # as in draw_schemes.py: where the reads are, and the frozen floor's name
    "DINO-init SimSiam, 9e-5": (("a3c/p125_walk", "a3c/p125_iid"), "floor"),
    "MAE-init JE, protected": (("a3d/walk_a", "a3d/walk_b", "a3d/iid"), None),
    "MAE-init JE, P1.2.1": (("a3c/p121_je_walk", "a3c/p121_je_iid"), "b5"),
    "MAE, repaired": (("a3b/part0", "a3b/part1"), "b5"),
    "MAE, P1.2.1": (("a3c/p121_mae", "a3c/p121_je_walk"), "b5"),
}
SEEDS, DRAWS, CHOICES = 5, 8, 40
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
        zero = np.zeros(len(y))
        for rung in ("ft10", "ft100"):
            key = f"{task}|{rung}"
            walk = np.stack([x for s in range(SEEDS) if (x := load(dirs, f"walk_s{s}_end", key)) is not None])
            iid = [x for s in range(SEEDS) if (x := load(dirs, f"iid_s{s}_end", key)) is not None]
            frozen = load(dirs, floor, key) if floor else None
            got: dict[str, list[tuple[float, float]]] = {}
            for _ in range(CHOICES):
                pick = rng.permutation(walk.shape[1])[: SEEDS * DRAWS].reshape(SEEDS, DRAWS)
                own = lambda a: np.stack([a[s, pick[s]].mean(0) for s in range(SEEDS)])  # noqa: E731, B023
                noises = {}
                if frozen is not None:
                    at_own = np.stack([frozen[pick[s]].mean(0) for s in range(SEEDS)])
                    noises["gain|floor_averaged"] = split_noise(own(walk), y, floor=at_own.mean(0))
                    noises["gain|floor_at_own_draws"] = split_noise(own(walk) - at_own, y, floor=zero)
                if len(iid) == SEEDS:
                    twin = own(np.stack(iid))
                    noises["walk_minus_iid|unpaired"] = split_noise(own(walk), y, second=twin)
                    noises["walk_minus_iid|paired_by_seed"] = split_noise(own(walk) - twin, y, floor=zero)
                for name, noise in noises.items():
                    t = count_once_test(noise)
                    got.setdefault(name, []).append((100 * t["se"], 50 * (t["hi"] - t["lo"])))
            for name, values in got.items():
                se, half = np.sqrt((np.array(values) ** 2).mean(0))
                rows.append({"arm": arm, "task": task, "rung": rung, "contrast": name, "se": round(float(se), 3), "half_width": round(float(half), 3)})
summary = {}
for rung in ("ft10", "ft100"):
    for name in sorted({r["contrast"] for r in rows}):
        r = [x for x in rows if (x["rung"], x["contrast"]) == (rung, name)]
        summary[f"{name}|{rung}"] = {"reads": len(r)} | {k: round(float(np.median([x[k] for x in r])), 2) for k in ("se", "half_width")}
        print(rung, name, summary[f"{name}|{rung}"])
out = {"units": "points of balanced accuracy; five seeds, eight label draws of its own per seed; summary cells are medians over reads", "summary": summary, "reads": rows}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
