"""P1.3.1, Question 5: the probe fits that turn the in-drive canary's scene read into the referee's, step by step.

Two frame sets take part. T is the canary's own 1,800 train-side frames: 900 to fit on, 900 to score. V is val, the
referee's. Every probe scores both: ``right|knn`` and ``right|linear`` are ``[draws, 1800 + 5252]``, T's frames first
and val's query after them (1 right, 0 wrong, 2 not scored). One file per end state and *support set*, the frames a
probe fits on:

* ``canary`` — the canary's own 900; ``canary_swapped`` — its two halves change places;
* ``canary_resplit`` — other halves of the same 1,800 frames, 100 per scene and time of day;
* ``canary_thin`` — the canary's 900 thinned to the 833 that val's pool can match cell by cell (10 draws);
* ``val_cells`` — the same 833 drawn from val's pool: a *val canary*;
* ``val_mix`` — 833 from val at the pool's own mix of times of day and the referee's mix of scenes (25 draws);
* ``referee`` — the referee's 25 fits, on 1,449 frames each; ``val_pool`` — its whole pool of 3,501.

C is chosen by the page's rule inside each draw's own frames, as a canary would choose it, and by the referee's way (the
first three draws averaged) for ``referee``. ``val_mix`` is read both ways.

The features are P1.1.4's (``outputs/p114/features``, ``outputs/p114_tuned/card*``) and P1.2's (``outputs/p12tuned``).
Run from the repo root, on CPU. A state and support set whose file exists is skipped. All of it is 22 CPU hours, about
three on 8 workers (60 draws on the case arm, 12 on the others)::

    F=docs/experiments/phase1/P1.3/artifacts/P1.3.1/canary_gap_fit.py
    .venv/bin/python $F --arms mae_je --draws 60
    .venv/bin/python $F --arms dino_simsiam dino_dino mae --draws 12
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import argparse  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[6]))
from cafl4ds import measurements  # noqa: E402
from cafl4ds.adaptation import StrengthRule, choose_strength  # noqa: E402

FITS = Path("outputs/p114_tuned/q5/fits")
CANARY, P12, CARD = Path("outputs/p114/features"), Path("outputs/p12tuned"), Path("outputs/p114_tuned")
RULE = StrengthRule()
SETS = ("canary", "canary_swapped", "referee", "canary_thin", "val_mix", "val_cells", "canary_resplit", "val_pool")
# arm: walks on T, walks on V, IID drives on T, IID drives on V, the IID seeds with canary features, the start on V
ARMS = {
    "mae_je": (
        *("mae_je_walk", "p125__drive__mae_je_walk", "mae_je_iid_6to15", "p114__drive__mae_je_iid_6to15"),
        *(range(6, 16), "mae"),
    ),
    "dino_simsiam": (
        *("dino_simsiam_p9e-5_walk", "p125__partG__drive__dino_simsiam_p9e-5_walk"),
        *("dino_simsiam_iid_6to15", "p114__drive__dino_simsiam_iid_6to15", range(6, 16), "dino"),
    ),
    "dino_dino": (
        *("dino_dino_walk", "p125__drive__dino_dino_walk", "dino_dino_iid_4to15", "p114__drive__dino_dino_iid_4to15"),
        *(range(4, 16), "dino"),
    ),
    "mae": ("mae_walk", "p114__drive__mae_walk", "mae_iid", "p114__drive__mae_iid", range(1, 16), "mae"),
}
_val = np.load(P12 / "pools/val.npz")
Y, TOD, FIT, QUERY = _val["labels|scene"], _val["stratum"], _val["fit"], _val["query|scene"]
REFEREE = [_val[f"sub{d}|scene"] for d in range(25)]  # the referee's probe fits: up to 500 frames per scene
_probe = torch.load(CANARY / "mae_je/probe.pt", weights_only=False)
TY = _probe["labels"].numpy().astype(np.int64)
TQ = _probe["is_query"].numpy().astype(bool)  # the half the canary scores
TTOD = np.empty(TY.size, dtype=np.int64)  # 0 daytime, 1 dawn/dusk, 2 night, as in val's strata
TTOD[~TQ], TTOD[TQ] = _probe["support_groups"].numpy(), _probe["query_groups"].numpy()
CELLS = [(c, t) for c in range(3) for t in range(3)]  # scene x time of day
FULL = dict.fromkeys(CELLS, 100)
COUNT = {(c, t): min(100, int(((Y[FIT] == c) & (TOD[FIT] == t)).sum())) for c, t in CELLS}  # what val's pool can give


def states(arm: str) -> list[tuple[str, str, str]]:
    """``(name, canary-frame file, val file)`` of every end state, and of the frozen start."""
    walk_t, walk_v, iid_t, iid_v, seeds, start = ARMS[arm]
    root = CANARY / arm / "features"

    def val(key: str) -> str:
        for base in (CARD / "card0/features/val", CARD / "card1/features/val", P12 / "features/val"):
            if (base / key / "mean.npy").is_file():
                return str(base / key / "mean.npy")
        raise FileNotFoundError(key)

    out = [(f"walk_s{s}", str(root / walk_t / f"s{s}/final.pt"), val(f"{walk_v}__s{s}__final")) for s in range(1, 6)]
    out += [(f"iid_s{s}", str(root / iid_t / f"s{s}/final.pt"), val(f"{iid_v}__s{s}__final")) for s in seeds]
    return [*out, ("start", str(root / "well.pt"), val(start))]


def by_cell(
    seed: int, rows: np.ndarray, y: np.ndarray, tod: np.ndarray, count: dict[tuple[int, int], int]
) -> np.ndarray:
    """``count`` of ``rows`` from each scene and time of day."""
    rng = np.random.default_rng(seed)
    picks = [rng.choice(rows[(y[rows] == c) & (tod[rows] == t)], count[c, t], replace=False) for c, t in CELLS]
    return np.sort(np.concatenate(picks))


def supports(kind: str, draws: int) -> tuple[str, list[np.ndarray], list[np.ndarray]]:
    """The frame set a support comes from, its rows per draw, and the rows of T each draw may score."""
    half, other, every = np.flatnonzero(~TQ), np.flatnonzero(TQ), np.arange(TY.size)
    if kind == "canary":
        return "T", [half], [other]
    if kind == "canary_swapped":
        return "T", [other], [half]
    if kind == "canary_thin":
        return "T", [by_cell(1000 + d, half, TY, TTOD, COUNT) for d in range(10)], [other] * 10
    if kind == "canary_resplit":
        rows = [by_cell(4000 + d, every, TY, TTOD, FULL) for d in range(draws)]
        return "T", rows, [np.setdiff1d(every, r) for r in rows]
    if kind == "val_cells":
        return "V", [by_cell(2000 + d, FIT, Y, TOD, COUNT) for d in range(draws)], [every] * draws
    if kind == "val_mix":
        rows = []
        for d, sub in enumerate(REFEREE):
            rng, per_scene = np.random.default_rng(3000 + d), enumerate((287, 288, 258))
            rows.append(np.sort(np.concatenate([rng.choice(sub[Y[sub] == c], n, replace=False) for c, n in per_scene])))
        return "V", rows, [every] * len(rows)
    if kind == "referee":
        return "V", REFEREE, [every] * len(REFEREE)
    if kind == "val_pool":
        return "V", [FIT], [every]
    raise ValueError(kind)


def fit(out: str, arm: str, state: tuple[str, str, str], kind: str, draws: int) -> str:
    """Every probe of one end state and support set."""
    name, file_t, file_v = state
    target = Path(out) / arm / name / f"{kind}.npz"
    if target.is_file():
        return f"{arm}/{name}/{kind} there"
    torch.set_num_threads(1)
    began = time.time()
    xt = torch.load(file_t, weights_only=False)["backbone"].float().numpy()
    xv = np.load(file_v).astype(np.float32)
    source, rows, scored = supports(kind, draws)
    x, y = (xt, TY) if source == "T" else (xv, Y)
    query = (torch.from_numpy(np.concatenate([xt, xv[QUERY]])), torch.from_numpy(np.concatenate([TY, Y[QUERY]])))
    if kind == "referee":  # one C, from the first three draws
        got = [choose_strength(x, y, rows, range(len(rows)), RULE)]
        chosen = [got[0]["C"]] * len(rows)
    else:  # each draw its own, from three fold draws inside its frames
        got = [choose_strength(x, y, [r] * 3, range(3), RULE) for r in rows]
        chosen = [g["C"] for g in got]
    cv = np.array([g["cv"] for g in got])
    three = RULE.candidates[int(np.argmax(cv[:3].mean(axis=0)))]  # the referee's way, for val_mix

    def right(pred: tuple[torch.Tensor, torch.Tensor], keep: np.ndarray) -> np.ndarray:
        ok = (np.asarray(pred[0]) == np.asarray(pred[1])).astype(np.uint8)
        ok[: TY.size][~np.isin(np.arange(TY.size), keep)] = 2
        return ok

    def same(v: torch.Tensor) -> torch.Tensor:
        return v  # the features are already encoded

    reads: dict[str, list[np.ndarray]] = {"right|knn": [], "right|linear": [], "right|linear_c3": []}
    for r, keep, c in zip(rows, scored, chosen, strict=True):
        support = (torch.from_numpy(x[r]), torch.from_numpy(y[r]))
        reads["right|knn"].append(right(measurements.knn_predict(same, support, query, k=20), keep))
        reads["right|linear"].append(right(measurements.linear_predict(same, support, query, C=c), keep))
        if kind == "val_mix":
            reads["right|linear_c3"].append(right(measurements.linear_predict(same, support, query, C=three), keep))
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(f"{kind}.{os.getpid()}.tmp.npz")
    np.savez_compressed(
        part, C=np.array(chosen), cv=cv, C3=np.array(three), **{k: np.array(v) for k, v in reads.items() if v}
    )
    part.replace(target)
    return f"{arm}/{name}/{kind} {time.time() - began:.0f} s"


def main() -> None:
    """Fit what is asked for and not there yet."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--sets", nargs="+", choices=SETS, default=list(SETS))
    parser.add_argument("--states", nargs="+", help="e.g. walk_s1 iid_s6 start (default: all)")
    parser.add_argument("--draws", type=int, default=60, help="draws of val_cells and canary_resplit")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", default=str(FITS))
    a = parser.parse_args()
    for arm in a.arms:  # every arm's canary reads the same frames in the same order
        p = torch.load(CANARY / arm / "probe.pt", weights_only=False)
        for ours, theirs in (
            (TY, "labels"),
            (TQ, "is_query"),
            (TTOD[~TQ], "support_groups"),
            (TTOD[TQ], "query_groups"),
        ):
            if not np.array_equal(p[theirs].numpy(), ours):
                raise ValueError(f"{arm}'s canary frames differ from mae_je's ({theirs}).")
    with ProcessPoolExecutor(a.workers) as pool:
        for done in [
            pool.submit(fit, a.out, arm, s, kind, a.draws)
            for arm in a.arms
            for kind in a.sets
            for s in states(arm)
            if not a.states or s[0] in a.states
        ]:
            print(done.result(), flush=True)


if __name__ == "__main__":
    main()
