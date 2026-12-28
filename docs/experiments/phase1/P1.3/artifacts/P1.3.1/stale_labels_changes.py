"""Question 2, frozen DINO only: how much does a linear head lose when its labels come from before a change, for the changes P1.3's streams make?

BDD val features saved in outputs/p12tuned/ (no drive). Per change (before -> after) and task: *stale* fits the head on frames of the condition before,
*fresh* on as many frames of the condition after, both scored on the same frames of the condition after (five folds; C cross-validated inside each fit).
Room is fresh minus stale, at each side's better output (patch mean or class token); its margin counts test frames. Exploratory: it screens which changes
can carry a gain test. Usage: stale_labels_changes.py <workers>. Writes stale_labels_changes.json beside itself."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
OUT = Path("outputs/p12tuned")
TASKS = {
    "scene": "scene",
    "traffic light": "presence_cell:traffic light",
    "large vehicle": "large_cell:car,bus,truck:0.02",
    "pedestrian": "presence_cell:pedestrian",
}
Z = {k: v for k, v in np.load(OUT / "pools/val.npz").items() if k in ["stratum", "labels|weather", *(f"labels|{t}" for t in TASKS.values())]}
DAY, NIGHT = Z["stratum"] == 0, Z["stratum"] == 2
CLEAR, RAIN, SNOW = (Z["labels|weather"] == c for c in (0, 1, 2))
CHANGES = {
    "day to night": (DAY, NIGHT),
    "night to day": (NIGHT, DAY),
    "clear to rain, by day": (DAY & CLEAR, DAY & RAIN),
    "clear to snow, by day": (DAY & CLEAR, DAY & SNOW),
    "clear to rain, at night": (NIGHT & CLEAR, NIGHT & RAIN),
    "clear to snow, at night": (NIGHT & CLEAR, NIGHT & SNOW),
    "clear day to snowy night": (DAY & CLEAR, NIGHT & SNOW),
}
CS = [1e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1, 1.0]


def read(args: tuple[str, str]) -> dict:
    """One change and task: both heads' scores on the frames after the change."""
    change, task = args
    y = Z[f"labels|{TASKS[task]}"]
    before, after = (np.flatnonzero(m & (y >= 0)) for m in CHANGES[change])
    classes = np.unique(y[y >= 0])
    rare = min(int((y[after] == c).sum()) for c in classes)
    row = {"change": change, "task": task, "test_frames": int(after.size), "rarest_class": rare}
    if rare < 50:
        return {**row, "note": "too few frames"}
    rng = np.random.default_rng(0)
    cap = min(300, int(0.8 * rare), *(int((y[before] == c).sum()) for c in classes))
    even = lambda idx: np.concatenate([rng.permutation(idx[y[idx] == c])[:cap] for c in classes])  # noqa: E731
    hits = {}
    for out in ("mean", "cls"):
        x = np.load(OUT / f"features/val/dino/{out}.npy").astype(np.float32)

        def fit(train: np.ndarray, test: np.ndarray, c: float, x: np.ndarray = x) -> np.ndarray:
            m, d = x[train].mean(0), x[train].std(0) + 1e-9
            return LogisticRegression(C=c, max_iter=300).fit((x[train] - m) / d, y[train]).predict((x[test] - m) / d)

        def tuned(train: np.ndarray, test: np.ndarray, fit=fit) -> np.ndarray:  # noqa: ANN001
            folds = list(StratifiedKFold(3, shuffle=True, random_state=0).split(train, y[train]))
            cv = [np.mean([(fit(train[a], train[b], c) == y[train[b]]).mean() for a, b in folds]) for c in CS]
            return fit(train, test, CS[int(np.argmax(cv))]) == y[test]

        fresh, stale = np.zeros(after.size), np.zeros(after.size)
        for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(after, y[after]):
            fresh[b] = tuned(even(after[a]), after[b])
            stale[b] = tuned(even(before), after[b])
        hits[out] = (fresh, stale)
    ya = y[after]
    score = lambda h: 100 * np.mean([h[ya == c].mean() for c in classes])  # noqa: E731
    fresh, stale = (max((hits[o][i] for o in hits), key=score) for i in (0, 1))
    margin = 196 * np.sqrt(sum((fresh - stale)[ya == c].var(ddof=1) / (ya == c).sum() for c in classes)) / len(classes)
    room = {"fresh": round(score(fresh), 1), "stale": round(score(stale), 1), "room": round(score(fresh) - score(stale), 1)}
    return {**row, "labels_per_class": cap, **room, "margin_95": round(float(margin), 1)}


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        rows = list(ex.map(read, [(c, t) for c in CHANGES for t in TASKS]))
    for r in rows:
        print(*(r.get(k, "-") for k in ("change", "task", "test_frames", "labels_per_class", "fresh", "stale", "room", "margin_95", "note")), sep=" | ")
    Path(__file__).with_suffix(".json").write_text(json.dumps({"units": "points of balanced accuracy", "rows": rows}, indent=2) + "\n")
