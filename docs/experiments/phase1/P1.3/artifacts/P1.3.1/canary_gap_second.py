"""P1.3.1, Question 5: a second implementation of the case (MAE-init JE, daytime scene, walk minus IID at the end).

It imports nothing from ``cafl4ds`` and nothing from the first implementation. The kNN vote, the logistic regression
(its own objective, solved with scipy), the choice of C, the frame draws and the permutation test are written again, and
the draws have other seeds. C is chosen once per state and support set, on the first two draws, where the first
implementation chooses it draw by draw.

``fit`` saves one file per state and support set under ``outputs/p114_tuned/q5/second`` and skips what is there.
``read`` writes ``canary_gap_second.json``: per rung, each contrast as ``[gap, p]``; the canaries drawn from val; the
chosen C; and, to show what the choice of C does, the linear excess at the first implementation's C for the canary (from
``canary_gap.json``). Run from the repo root, on CPU (75 files, about ten minutes on 8 workers;
``--limit 8`` fits eight, in about a minute)::

    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/canary_gap_second.py fit
    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/canary_gap_second.py read
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import logsumexp  # noqa: E402

HERE, OUT = Path(__file__).resolve().parent, Path("outputs/p114_tuned/q5/second")
GRID = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
N_DRAWS = 20
_val = np.load("outputs/p12tuned/pools/val.npz")
YV, SV, POOL, QV = _val["labels|scene"], _val["stratum"], _val["fit"], _val["query|scene"]
_probe = torch.load("outputs/p114/features/mae_je/probe.pt", weights_only=False)
YT, IS_Q = _probe["labels"].numpy(), _probe["is_query"].numpy().astype(bool)
ST = np.concatenate([_probe["support_groups"].numpy(), _probe["query_groups"].numpy()])  # the support comes first
OWN, QT, QD = np.flatnonzero(~IS_Q), np.flatnonzero(IS_Q & (ST == 0)), QV[SV[QV] == 0]  # QT, QD: scored, daytime
STATES = [("walk", s) for s in range(1, 6)] + [("iid", s) for s in range(6, 16)]
SETS = ("canary", "thin", "val_cells", "val_mix", "referee")


def load(group: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """One end state's features on the canary's frames and on val."""
    run = "mae_je_walk" if group == "walk" else "mae_je_iid_6to15"
    t = torch.load(f"outputs/p114/features/mae_je/features/{run}/s{seed}/final.pt", weights_only=False)[
        "backbone"
    ].numpy()
    v = "p12tuned/features/val/p125" if group == "walk" else "p114_tuned/card0/features/val/p114"
    return t.astype(np.float64), np.load(f"outputs/{v}__drive__{run}__s{seed}__final/mean.npy").astype(np.float64)


def logistic(x: np.ndarray, y: np.ndarray, c: float) -> tuple[np.ndarray, np.ndarray]:
    """Multinomial logistic regression: summed cross-entropy + ||W||^2 / (2C), the intercept free."""
    n, d = x.shape
    hot = np.eye(3)[y]

    def objective(theta: np.ndarray) -> tuple[float, np.ndarray]:
        w, b = theta[: 3 * d].reshape(d, 3), theta[3 * d :]
        z = x @ w + b
        lp = z - logsumexp(z, axis=1, keepdims=True)
        r = np.exp(lp) - hot
        grad = np.concatenate([(x.T @ r + w / c).ravel(), r.sum(axis=0)])
        return (-(hot * lp).sum() + (w**2).sum() / (2 * c)) / n, grad / n

    options = {"maxiter": 1000, "gtol": 1e-6}
    theta = minimize(objective, np.zeros(3 * d + 3), jac=True, method="L-BFGS-B", options=options).x
    return theta[: 3 * d].reshape(d, 3), theta[3 * d :]


def linear_right(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray, yq: np.ndarray, c: float) -> np.ndarray:
    """Right or wrong per scored frame, on features standardized by the support."""
    m, sd = xs.mean(axis=0), xs.std(axis=0)
    w, b = logistic((xs - m) / sd, ys, c)
    return ((xq - m) / sd @ w + b).argmax(axis=1) == yq


def knn_right(xs: np.ndarray, ys: np.ndarray, xq: np.ndarray, yq: np.ndarray, k: int = 20) -> np.ndarray:
    """The vote of the 20 nearest by cosine distance, each weighted by one over its distance."""
    a, b = xs / np.linalg.norm(xs, axis=1, keepdims=True), xq / np.linalg.norm(xq, axis=1, keepdims=True)
    dist = 1 - b @ a.T
    near = np.argpartition(dist, k, axis=1)[:, :k]
    weight = 1 / np.maximum(np.take_along_axis(dist, near, axis=1), 1e-12)
    votes = np.stack([(weight * (ys[near] == c)).sum(axis=1) for c in range(3)], axis=1)
    return votes.argmax(axis=1) == yq


def mean_recall(right: np.ndarray, y: np.ndarray) -> float:
    """Balanced accuracy in points."""
    return 100 * float(np.mean([right[y == c].mean() for c in range(3)]))


def pick_c(x: np.ndarray, y: np.ndarray, draws: list[np.ndarray]) -> float:
    """Five folds inside each of two draws, balanced by class."""
    total = np.zeros(len(GRID))
    for k, rows in enumerate(draws[:2]):
        rng, fold = np.random.default_rng(70 + k), np.empty(rows.size, dtype=int)
        for c in range(3):
            mine = np.flatnonzero(y[rows] == c)
            fold[rng.permutation(mine)] = np.arange(mine.size) % 5
        for f, (i, c) in itertools.product(range(5), enumerate(GRID)):
            tr, te = rows[fold != f], rows[fold == f]
            total[i] += mean_recall(linear_right(x[tr], y[tr], x[te], y[te], c), y[te])
    return GRID[int(total.argmax())]


def draw(rows: np.ndarray, y: np.ndarray, tod: np.ndarray, seed: int, kind: str) -> np.ndarray:
    """Support rows: one support set's frames.

    ``cells``: 100 per scene and time of day, 95 and 38 in val's two short cells. ``mix``: 833 at the pool's own mix.
    ``big``: the referee's size, 500, 500 and 449 per scene.
    """
    rng = np.random.default_rng(90_000 + seed)
    if kind == "cells":
        want = {(1, 1): 95, (2, 1): 38}
        cells = ((c, t, rows[(y[rows] == c) & (tod[rows] == t)]) for c in range(3) for t in range(3))
        return np.concatenate([rng.permutation(r)[: want.get((c, t), 100)] for c, t, r in cells])
    per = (287, 288, 258) if kind == "mix" else (500, 500, 449)
    return np.concatenate([rng.permutation(rows[y[rows] == c])[: per[c]] for c in range(3)])


def fit(job: tuple[tuple[str, int], str]) -> str:
    """One state and support set: kNN and linear, scored in daytime on the canary's frames (T) and on val's (V)."""
    state, name = job
    xt, xv = load(*state)
    x, y = (xt, YT) if name in ("canary", "thin") else (xv, YV)
    draws = {
        "canary": lambda: [OWN],
        "thin": lambda: [draw(OWN, YT, ST, k, "cells") for k in range(5)],
        "val_cells": lambda: [draw(POOL, YV, SV, k, "cells") for k in range(N_DRAWS)],
        "val_mix": lambda: [draw(POOL, YV, SV, k, "mix") for k in range(N_DRAWS)],
        "referee": lambda: [draw(POOL, YV, SV, k, "big") for k in range(N_DRAWS)],
    }[name]()
    c = pick_c(x, y, draws * 2 if len(draws) == 1 else draws)
    got: dict[str, list[np.ndarray]] = {f"{rung}|{w}": [] for rung in ("knn", "linear") for w in "TV"}
    for rows in draws:
        for w, xq, yq in (("T", xt[QT], YT[QT]), ("V", xv[QD], YV[QD])):
            got[f"knn|{w}"].append(knn_right(x[rows], y[rows], xq, yq))
            got[f"linear|{w}"].append(linear_right(x[rows], y[rows], xq, yq, c))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{state[0]}_s{state[1]}_{name}.npz", C=c, **{k: np.array(v) for k, v in got.items()})
    return f"{state[0]}_s{state[1]} {name}"


def exact(x: np.ndarray) -> list[float]:
    """The gap of the first five drives against the rest, and its exact two-sided p."""

    def of(walks: tuple[int, ...]) -> float:
        m = np.isin(np.arange(x.size), walks)
        return float(x[m].mean() - x[~m].mean())

    seen = of(tuple(range(5)))
    return [seen, float(np.mean([abs(of(i)) >= abs(seen) - 1e-9 for i in itertools.combinations(range(x.size), 5)]))]


def read() -> dict[str, Any]:
    """The case's numbers, per rung."""
    found = []
    for g, s in STATES:
        found.append({n: dict(np.load(OUT / f"{g}_s{s}_{n}.npz")) for n in SETS})
    truth, out = {"T": YT[QT], "V": YV[QD]}, {}
    for rung in ("knn", "linear"):
        s = {
            n + w: np.array([np.mean([mean_recall(r, truth[w]) for r in f[n][f"{rung}|{w}"]]) for f in found])
            for n, w in itertools.product(SETS, "TV")
        }
        contrasts = {
            "canary": s["canaryT"],
            "referee": s["refereeV"],
            "excess": s["canaryT"] - s["refereeV"],
            "frames": s["thinT"] - s["val_cellsV"],
            "protocol": s["canaryT"] - s["thinT"] + s["val_cellsV"] - s["refereeV"],
            "val's own cell mix": s["val_cellsV"] - s["val_mixV"],
            "support size": s["val_mixV"] - s["refereeV"],
        }
        e: dict[str, Any] = {k: exact(v) for k, v in contrasts.items()}
        rng, gaps = np.random.default_rng(12), []
        for k in range(N_DRAWS):
            r = np.stack([f["val_cells"][f"{rung}|V"][k] for f in found])
            frame = r[:5].mean(axis=0) - r[5:].mean(axis=0)
            for _ in range(200):
                picks = [rng.permutation(np.flatnonzero(truth["V"] == c))[:100] for c in range(3)]
                gaps.append(100 * np.mean([frame[p].mean() for p in picks]))
        e["val_canaries"] = {
            "mean": float(np.mean(gaps)),
            "sd": float(np.std(gaps)),
            "central_95": [float(v) for v in np.percentile(gaps, [2.5, 97.5])],
            "share_at_least_as_kind": float(np.mean(np.array(gaps) >= e["canary"][0])),
        }
        out[rung] = e
    out["linear"]["C"] = {n: [float(f[n]["C"]) for f in found] for n in ("canary", "val_cells", "referee")}
    first = json.loads((HERE / "canary_gap.json").read_text())["case"]["linear"]["C_of_the_canary"]
    at_first = []
    for g, k in STATES:
        x = load(g, k)[0]
        at_first.append(mean_recall(linear_right(x[OWN], YT[OWN], x[QT], YT[QT], first[f"{g}_s{k}"]), YT[QT]))
    referee = np.array([np.mean([mean_recall(r, truth["V"]) for r in f["referee"]["linear|V"]]) for f in found])
    out["linear"]["at_the_first_implementations_C"] = {
        "canary": exact(np.array(at_first)),
        "excess": exact(np.array(at_first) - referee),
    }
    return out


def rounded(v: Any) -> Any:
    """Four decimals."""
    if isinstance(v, dict):
        return {k: rounded(x) for k, x in v.items()}
    return [rounded(x) for x in v] if isinstance(v, list) else round(v, 4)


def main() -> None:
    """Fit what is missing, or read."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("fit", "read"))
    parser.add_argument("--limit", type=int, help="fit only so many of the missing files")
    parser.add_argument("--workers", type=int, default=8)
    a = parser.parse_args()
    if a.mode == "fit":
        jobs = [(s, n) for s in STATES for n in SETS if not (OUT / f"{s[0]}_s{s[1]}_{n}.npz").is_file()]
        with ProcessPoolExecutor(a.workers) as pool:
            for done in pool.map(fit, jobs[: a.limit]):
                print(done, flush=True)
        return
    out = rounded(read())
    (HERE / "canary_gap_second.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out))


if __name__ == "__main__":
    main()
