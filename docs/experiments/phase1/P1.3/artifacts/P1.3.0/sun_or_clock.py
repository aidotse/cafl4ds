"""Does the sun's height or the local clock say more about a clip's light? (P1.3.0, why the set is built this way.)

NYC's train clips with a known sun, in the morning and evening hours (5 to 9 and 17 to 21 local time), where the light changes. Each clip's
brightness is its keyframe's mean grey level. Both predictors are cut into 48 equally filled bins; a bin's mean predicts the brightness and its most
frequent label the time of day, out of fold (five folds). Three other windows, and 24 bins, show how much the figures depend on that choice.
Reads the share; run from the repo root, on CPU, in about two minutes. Writes sun_or_clock.json beside itself.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
WINDOWS = {"5-9 and 17-21": ((5, 9), (17, 21)), "5-9 and 16-20": ((5, 9), (16, 20)), "6-9 and 17-20": ((6, 9), (17, 20)), "all day": ((0, 24),)}


def grey(name: str) -> float:
    image = Image.open(BDD / f"images/100k/train/{name}.jpg")
    image.draft("L", (160, 90))
    return float(np.asarray(image.convert("L"), np.float32).mean())


def explained(x: np.ndarray, brightness: np.ndarray, label: np.ndarray, bins: int) -> tuple[float, float]:
    """Out of fold: the share of the brightness's variance, and of the labels, that x's bins get right."""
    fold = np.random.default_rng(0).integers(0, 5, len(x))
    predicted, right = np.zeros(len(x)), np.zeros(len(x), bool)
    for f in range(5):
        train = fold != f
        at = np.searchsorted(np.quantile(x[train], np.linspace(0, 1, bins + 1)[1:-1]), x)
        for b in range(bins):
            inside, out = train & (at == b), ~train & (at == b)
            predicted[out] = brightness[inside].mean()
            names, count = np.unique(label[inside], return_counts=True)
            right[out] = label[out] == names[count.argmax()]
    return 1 - ((brightness - predicted) ** 2).sum() / ((brightness - brightness.mean()) ** 2).sum(), right.mean()


if __name__ == "__main__":
    clips = [c for c in map(json.loads, (BDD / "catalogue/clips_train.jsonl").open()) if c["place"] == "nyc" and c["sun_elevation"] is not None]
    with ProcessPoolExecutor(6) as pool:
        brightness = np.array(list(pool.map(grey, [c["name"] for c in clips], chunksize=100)))
    sun = np.array([c["sun_elevation"] for c in clips])
    hour = np.array([sum(int(p) / 60**i for i, p in enumerate(c["local_time"].split(":"))) for c in clips])
    label = np.array([c["timeofday"] for c in clips])
    out = {"about": "out of fold; brightness: share of its variance explained; label: share of time-of-day labels right", "clips": len(clips), "windows": {}}
    for name, spans in WINDOWS.items():
        keep = np.any([(hour >= a) & (hour < b) for a, b in spans], axis=0) & (label != "undefined")
        out["windows"][name] = {"clips": int(keep.sum())} | {
            f"{bins} bins": {
                by: dict(zip(("brightness", "label"), (round(float(v), 3) for v in explained(x[keep], brightness[keep], label[keep], bins)), strict=True))
                for by, x in (("sun", sun), ("clock", hour))
            }
            for bins in (48, 24)
        }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
