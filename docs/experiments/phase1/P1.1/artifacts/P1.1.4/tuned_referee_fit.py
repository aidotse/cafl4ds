"""P1.1.4, tuned referee — step 2 (CPU): the linear probe on every state the referee read, 25 fits at C = 1 and 25 at
the C that P1.3.1's rule picks for that state and task.

Step 1 (``run_tuned_referee.sh``) saves the val features of P1.1.4's own states. P1.2.5's drives were extracted and
fitted for P1.2 (``outputs/p12tuned``, read only here). The rule and the probe are the reader's own
(``adaptation.choose_strength``, ``measurements.linear_predict_proba``), and so are the fit subsamples (seeds 0-24).

* ``mean`` readout, scene and cell-balanced traffic light, on every state of ``outputs/p114/ladder/*``;
* the breadth panel's four tasks on the walks' ends and the floors (Part 4b), at C = 1 over 25 fits as well;
* class probabilities, for the states P1.3.1's Question 1 reads. For P1.2.5's drives the C is the one already chosen.
  ``same`` in each file counts the predictions that differ from the saved fits', and how many were compared;
* with ``--cls``, the class token of Question 1's states, at both C.

One file per state and readout, written once and atomically, so the script resumes. With ``--follow`` it waits for the
extraction, and takes a state only when its last feature file is in place. Run from the repo root::

    .venv/bin/python docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_referee_fit.py --workers 16 --follow
    .venv/bin/python docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_referee_fit.py --workers 16 --cls
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO), str(REPO / "docs/experiments/phase1/P1.2/artifacts/tuned_probe")]

from names import fit_arrays, spec_id  # noqa: E402

from cafl4ds import adaptation, measurements  # noqa: E402

OUT = Path("outputs/p114_tuned/referee")
P12 = Path("outputs/p12tuned")
FEATURES = [Path("outputs/p114_tuned/card0"), Path("outputs/p114_tuned/card1"), P12]
LOGS = [Path(f"outputs/p114_tuned/extract_{c}.log") for c in (0, 1)]
GATE = ["scene", "presence_cell:traffic light"]
PANEL = ["weather", "large_cell:car,bus,truck:0.02", "presence_cell:bus", "presence_cell:pedestrian"]
LADDERS = [  # P1.1.4's own ladders, the arms whose natural loss is read first
    "mae_je_iid", "branch_dino_dino", "branch_mae_je", "branch_mae", "branch_dino_simsiam", "mae", "dino_simsiam_iid",
    "dino_dino_iid", "mae_fail", "mae_panel", "dino_simsiam_iid_p125",
]  # fmt: skip
WALKS = ["dino_simsiam_p9e-5", "mae_je", "dino_dino"]  # P1.2.5's ladders behind Part 4b, beside mae_panel
Q1 = ["dino_simsiam", "mae_je", "dino_dino", "mae", "mae_je_iid_mid"]
N_FITS = 25
RULE = adaptation.StrengthRule()
FRAMES: dict[str, np.ndarray] = {}  # loaded before the fork, shared by the workers


def reading(where: Path) -> dict[str, str]:
    """``{encoder name: state key}`` of one reader folder."""
    config = OmegaConf.load(where / ".hydra" / "config.yaml")
    encoders = json.loads((where / "summary.json").read_text())["encoders"]
    return {name: spec_id(entry["spec"], config) for name, entry in encoders.items()}


def feature_file(key: str, feature: str) -> Path | None:
    """The state's features, if its folder is complete (``cls.npy`` is the last file put in place)."""
    for root in FEATURES:
        folder = root / "features/val" / key
        if (folder / "cls.npy").is_file() and (folder / f"{feature}.npy").is_file():
            return folder / f"{feature}.npy"
    return None


def fits(x: np.ndarray, task: str, c: float) -> tuple[np.ndarray, np.ndarray]:
    """The 25 probe fits at one C: correct or not ``[25, N]`` and the class probabilities ``[25, N, classes]``."""
    y, query = torch.from_numpy(FRAMES[f"labels|{task}"]), torch.from_numpy(FRAMES[f"query|{task}"])
    features, classes = torch.from_numpy(x), int(y[y >= 0].max()) + 1
    right, proba = [], []
    for seed in range(N_FITS):
        rows = torch.from_numpy(FRAMES[f"sub{seed}|{task}"])
        pred, truth, p = measurements.linear_predict_proba(
            lambda v: v, (features[rows], y[rows]), (features[query], y[query]), classes, C=c
        )
        right.append(pred == truth)
        proba.append(p.astype(np.float16))
    return np.stack(right), np.stack(proba)


def job(key: str, feature: str, path: str, tasks: list[str], keep_proba: bool) -> str:
    """Every task of one state and readout, one file."""
    torch.set_num_threads(1)
    start, x, done, probas = time.time(), np.load(path), {}, {}
    for task in tasks:
        saved = fit_arrays(P12, "val", key, feature, task) if feature == "mean" else None
        if saved is None:
            subs = [FRAMES[f"sub{s}|{task}"] for s in range(N_FITS)]
            chosen = adaptation.choose_strength(x, FRAMES[f"labels|{task}"], subs, range(N_FITS), RULE)
        else:
            chosen = {"C": float(saved["C"]), "cv": saved["cv"]}
        for kind, c in (("tuned", chosen["C"]), ("fixed", 1.0)):
            right, proba = fits(x, task, c)
            done[f"{kind}|{task}"] = np.packbits(right, axis=1)
            probas[f"{kind}|{task}"] = proba
            if saved is not None:  # P1.2's fits of the same state: the frames where a prediction differs
                old = np.unpackbits(saved[kind], axis=1, count=int(saved["n"])).astype(bool)
                done[f"same|{kind}|{task}"] = np.array([int((old != right[: old.shape[0]]).sum()), old.size])
        done[f"C|{task}"] = np.array(chosen["C"])
        done[f"cv|{task}"] = np.array(chosen["cv"])
        done[f"n|{task}"] = np.array(right.shape[1])
    for folder, arrays in (("proba", probas if keep_proba else {}), ("fits", done)):  # the fits last: they mark it done
        if not arrays:
            continue
        target = OUT / folder / key / f"{feature}.npz"
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
        np.savez(tmp, **arrays)
        tmp.replace(target)
    return f"{key}/{feature} {time.time() - start:.0f} s"


def wanted(cls: bool) -> list[tuple[str, str, list[str], bool]]:
    """Every (state, readout, tasks, keep probabilities) to fit, once each, in reading order."""
    q1 = [key for a in Q1 for key in reading(Path("outputs/p131/q1") / a).values()]
    if cls:
        return [(key, "cls", GATE, True) for key in dict.fromkeys(q1)]
    ladders = {d: reading(Path("outputs/p114/ladder") / d) for d in LADDERS}
    panel = {key for key in ladders["mae_panel"].values()}
    for arm in WALKS:
        names = reading(Path("outputs/p125/ladder") / arm)
        panel |= {k for n, k in names.items() if n == "floor" or (n[:4] == "walk" and n[-3:] == "end")}  # fmt: skip
    keys = dict.fromkeys([key for by_name in ladders.values() for key in by_name.values()] + q1 + sorted(panel))
    return [(key, "mean", GATE + (PANEL if key in panel else []), key in set(q1)) for key in keys]


def main() -> None:
    """Fit every state whose features are there; with ``--follow``, until the extraction is done and none is left."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--follow", action="store_true")
    parser.add_argument("--cls", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    FRAMES.update({k: v for k, v in np.load(P12 / "pools/val.npz").items() if k.partition("|")[2] in GATE + PANEL})
    for card in FEATURES[:2]:  # the same frames, labels and fit subsamples in both extractions
        pool = np.load(card / "pools/val.npz")
        assert all(np.array_equal(pool[k], FRAMES[k]) for k in pool.files if "|" in k), card
    left = [w for w in wanted(args.cls) if not (OUT / "fits" / w[0] / f"{w[1]}.npz").is_file()][: args.limit]
    print(len(left), "states to fit", flush=True)
    running: dict[Future[str], str] = {}
    start: Any = time.time()
    with ProcessPoolExecutor(args.workers) as pool:  # forks at the first submit: FRAMES is in memory by then
        while left or running:
            extracted = all("EXTRACT_DONE" in log.read_text(errors="ignore") for log in LOGS)
            for w in list(left):
                path = feature_file(w[0], w[1])
                if path is not None:
                    running[pool.submit(job, w[0], w[1], str(path), w[2], w[3])] = w[0]
                    left.remove(w)
            if not running and (extracted or not args.follow):
                break
            finished, _ = wait(running, timeout=30, return_when=FIRST_COMPLETED) if running else (set(), None)
            for future in finished:
                print("FIT", future.result(), flush=True)
                del running[future]
            if not finished:
                time.sleep(5)
    print("FITS_DONE", f"{time.time() - start:.0f} s; without features:", [w[0] for w in left], flush=True)


if __name__ == "__main__":
    main()
