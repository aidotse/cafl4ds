"""P1.3.1, Question 5: why the in-drive canary reads a past regime more kindly than the referee.

It reads ``canary_gap_fit.py``'s probe fits and writes ``canary_gap.json`` beside this script. Every gap is the walks
minus the IID drives at the end of the drive, on scene, in points of balanced accuracy: ``[gap, low, high, p]``, with
the 95% Welch interval over the drives and the exact permutation *p*. The *excess* is the canary's gap minus the
referee's, drive by drive. The case is MAE-init JE's daytime scenes.

The reading rule was fixed before any of these results was computed:

* *The path.* The canary's read becomes the referee's one change at a time: (1) its support thinned to what val can
  match, (2) val's frames scored, (3) val's frames labelled, (4) val's own mix of cells, (5) C from three draws, (6)
  1,449 frames to fit on, (7) on kNN, one draw. The *frames* are steps 2 + 3, the *protocol* is all the others.
* *Rule A, which part carries the excess.* A part does if it is at least half the excess with p <= 0.05 while the other
  part is under half with p > 0.05. Both do if both have p <= 0.05 and the excess's sign. Anything else cannot be told
  apart at five walks.
* *Rule B, the train side or this draw of frames.* Canaries of the same size are drawn from val, every one shared by all
  drives. If the canary's gap lies inside their central 95%, a draw of this size explains it. Outside, it is a lead. The
  canary's own 1,800 frames are also split again: a gap that moves by more than half the excess leaned on one split.

Added after the results: both halves averaged, the standard error by the number of splits, and the counts over all arms.

``published`` — the gaps P1.1.4 reports, read back from these files and the drives' logs; ``case`` — the path, both
rules and what is beside them, per rung; ``all_arms`` — the main reads of every arm, rung and time of day (``pooled``
weights the three times of day alike); ``tally`` — the counts over the 24 reads at a single time of day.

Run from the repo root, on CPU (about a minute)::

    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/canary_gap.py
"""

import csv
import itertools
import json
import math
import sys
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[5]), str(HERE)]

from canary_gap_fit import ARMS, FITS, P12, QUERY, REFEREE, TOD, TQ, TTOD, TY, Y  # noqa: E402

from cafl4ds import measurements  # noqa: E402
from cafl4ds import resolution as rs  # noqa: E402

LABEL = {"T": TY, "V": Y[QUERY]}  # T: the canary's own frames; V: val's query
TIME = {"T": TTOD, "V": TOD[QUERY]}
TIMES = {"daytime": 0, "dawn_dusk": 1, "night": 2}
RUNGS = ("knn", "linear")
WALKS = 5
TUNED_REFEREE = Path("docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_referee.json")


def drives(arm: str) -> list[str]:
    """The walks, then the IID drives."""
    return [f"walk_s{s}" for s in range(1, WALKS + 1)] + [f"iid_s{s}" for s in ARMS[arm][4]]


@cache
def saved(arm: str, name: str, kind: str) -> dict[str, np.ndarray]:
    """One end state's probes on one support set."""
    with np.load(FITS / arm / name / f"{kind}.npz") as z:
        return {k: z[k] for k in z.files}


def right(arm: str, name: str, kind: str, rung: str, where: str) -> np.ndarray:
    """``[draws, frames]``: 1 right, 0 wrong, NaN not scored. Labelled on val, a probe scores the canary's 900 on T."""
    r = saved(arm, name, kind)[f"right|{rung}"]
    r = (r[:, : TY.size] if where == "T" else r[:, TY.size :]).astype(np.float32)
    r[r == 2] = np.nan
    if where == "T" and kind in ("val_cells", "val_mix", "referee", "val_pool"):
        r[:, ~TQ] = np.nan
    return r


def balanced(r: np.ndarray, where: str, cut: str) -> np.ndarray:
    """Balanced accuracy per draw, in points."""
    if cut == "pooled":
        return np.mean([balanced(r, where, c) for c in TIMES], axis=0)
    keep = TIME[where] == TIMES[cut]
    return 100 * np.mean([np.nanmean(r[:, keep & (LABEL[where] == c)], axis=1) for c in range(3)], axis=0)


def score(arm: str, kind: str, rung: str, where: str, cut: str, draw: int | None = None) -> np.ndarray:
    """One number per drive: the mean over the draws, or one draw."""
    s = np.stack([balanced(right(arm, n, kind, rung, where), where, cut) for n in drives(arm)])
    return s.mean(axis=1) if draw is None else s[:, draw]


def referee(arm: str, rung: str, cut: str) -> np.ndarray:
    """The referee's read: 25 fits averaged on the linear rung, one on kNN."""
    return score(arm, "referee", rung, "V", cut, 0 if rung == "knn" else None)


def permutation_p(x: np.ndarray) -> float:
    """Exact two-sided p of the walks against the rest, over every choice of five drives."""
    picks = np.array(list(itertools.combinations(range(x.size), WALKS)))
    inside = x[picks].sum(axis=1)
    gaps = np.abs(inside / WALKS - (x.sum() - inside) / (x.size - WALKS))
    return float(np.mean(gaps >= gaps[0] - 1e-9))


def gap(x: np.ndarray) -> list[float]:
    """Walks minus IID drives: ``[gap, low, high, p]``."""
    a, b = x[:WALKS], x[WALKS:]
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    d, se = float(a.mean() - b.mean()), math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1)) if se > 0 else 1.0
    half = float(student.ppf(0.975, df)) * se
    return [d, d - half, d + half, permutation_p(x)]


def across(s: np.ndarray) -> np.ndarray:
    """Walks minus IID drives, over the first axis."""
    return s[:WALKS].mean(axis=0) - s[WALKS:].mean(axis=0)


# --- Rule A: the path -------------------------------------------------------------------------------------------------


def path(arm: str, rung: str, cut: str) -> dict[str, np.ndarray]:
    """The protocols in order, each one change from the last."""
    at = {
        "0 canary": score(arm, "canary", rung, "T", cut),
        "1 support thinned to val's counts": score(arm, "canary_thin", rung, "T", cut),
        "2 scored on val": score(arm, "canary_thin", rung, "V", cut),
        "3 labelled on val": score(arm, "val_cells", rung, "V", cut),
        "4 val's own cell mix": score(arm, "val_mix", rung, "V", cut),
    }
    if rung == "linear":
        at["5 C from three draws"] = score(arm, "val_mix", "linear_c3", "V", cut)
    at["6 support of 1,449"] = score(arm, "referee", rung, "V", cut)
    if rung == "knn":
        at["7 one draw"] = referee(arm, rung, cut)
    return at


def parts(arm: str, rung: str, cut: str) -> dict[str, Any]:
    """The excess, the frames' part and the protocol's, and Rule A's verdict."""
    at = list(path(arm, rung, cut).values())
    first, thin, val, last = at[0], at[1], at[3], at[-1]
    excess, frames, protocol = gap(first - last), gap(thin - val), gap(first - thin + val - last)
    half, sign = abs(excess[0]) / 2, np.sign(excess[0])
    f, p = (g[3] <= 0.05 and np.sign(g[0]) == sign for g in (frames, protocol))
    verdict = "cannot be told apart"
    if f and p:
        verdict = "both"
    elif f and abs(frames[0]) >= half > abs(protocol[0]):
        verdict = "the frames"
    elif p and abs(protocol[0]) >= half > abs(frames[0]):
        verdict = "the protocol"
    return {"excess": excess, "frames": frames, "protocol": protocol, "rule_a": verdict}


def steps(arm: str, rung: str, cut: str) -> dict[str, Any]:
    """Every step of the path, and who carries the frames' part: the frames scored or the frames labelled."""
    at = path(arm, rung, cut)
    names, s = list(at), list(at.values())
    thin, scored, val = s[1:4]
    other = score(arm, "val_cells", rung, "T", cut)  # labelled on val, scored on the canary's frames
    return {
        "gaps": {n: gap(v) for n, v in at.items()},
        "taken_from_the_excess": {n: gap(a - b) for n, a, b in zip(names[1:], s, s[1:], strict=False)},
        "scored": {"canary's labels": gap(thin - scored), "val's labels": gap(other - val)},
        "labelled": {"on val": gap(scored - val), "on the canary's frames": gap(thin - other)},
        "val's labels, canary's frames": gap(other),
        "fitted on val's whole pool of 3,501": gap(score(arm, "val_pool", rung, "V", cut)),
    }


# --- Rule B: canaries drawn from val, and other splits of the canary's own frames -------------------------------------


def val_canaries(arm: str, rung: str, cut: str, n_query: int = 200) -> dict[str, Any]:
    """Every support draw with many draws of 100 scored frames per scene, each shared by all drives."""
    r = np.stack([right(arm, n, "val_cells", rung, "V") for n in drives(arm)])  # [drives, draws, frames]
    rng = np.random.default_rng(5000)
    picks = [np.flatnonzero((TIME["V"] == TIMES[cut]) & (LABEL["V"] == c)) for c in range(3)]
    s = np.empty((*r.shape[:2], n_query))
    for q in range(n_query):
        drawn = [rng.choice(p, min(100, p.size), replace=False) for p in picks]
        s[:, :, q] = 100 * np.mean([r[:, :, d].mean(axis=2) for d in drawn], axis=0)
    g, own = across(s), gap(score(arm, "canary", rung, "T", cut))[0]
    low, high = np.percentile(g, [2.5, 97.5])
    few = (s - referee(arm, rung, cut)[:, None, None])[:, :, :20].reshape(len(r), -1)
    every_frame = 100 * np.mean([r[:, :, p].mean(axis=2) for p in picks], axis=0)
    return {
        "canary": own,
        "mean": float(g.mean()),
        "sd": float(g.std()),
        "central_95": [float(low), float(high)],
        "canary_inside": bool(low <= own <= high),
        "share_at_least_as_kind": float((g >= own).mean()),
        "share_as_far_from_their_mean": float((np.abs(g - g.mean()) >= abs(own - g.mean())).mean()),
        "share_p05_against_the_referee": float(np.mean([permutation_p(x) <= 0.05 for x in few.T])),
        "sd_from_the_support_alone": float(across(every_frame).std(ddof=1)),
    }


def frames_counted(arm: str, rung: str, cut: str, sd_support: float) -> dict[str, Any]:
    """The excess with an interval of two standard errors that counts the drives, the frames scored and the support."""
    shared = 0.0
    for kind, where in (("canary", "T"), ("referee", "V")):
        r = np.stack([right(arm, n, kind, rung, where) for n in drives(arm)])
        r = r.mean(axis=1) if kind == "referee" and rung == "linear" else r[:, 0]
        keep = (TIME[where] == TIMES[cut]) & ~np.isnan(r[0])
        shared += 1e4 * rs.split_noise(r[:WALKS][:, keep], LABEL[where][keep], second=r[WALKS:][:, keep]).shared
    x = score(arm, "canary", rung, "T", cut) - referee(arm, rung, cut)
    seeds = x[:WALKS].var(ddof=1) / WALKS + x[WALKS:].var(ddof=1) / (x.size - WALKS)
    d, se = float(across(x)), math.sqrt(shared + seeds + sd_support**2)
    of = {"drives": math.sqrt(seeds), "frames_scored": math.sqrt(shared), "support": sd_support}
    return {"excess": d, "low": d - 2 * se, "high": d + 2 * se, "se": se, "se_of": of}


def splits(arm: str, rung: str, cut: str) -> dict[str, Any]:
    """The canary's own 1,800 frames, split again."""
    s = np.stack([balanced(right(arm, n, "canary_resplit", rung, "T"), "T", cut) for n in drives(arm)])
    one, swapped = (score(arm, k, rung, "T", cut) for k in ("canary", "canary_swapped"))
    ref, g = referee(arm, rung, cut), across(s)
    return {
        "splits": s.shape[1],
        "gap": gap(s.mean(axis=1)),
        "excess": gap(s.mean(axis=1) - ref),
        "sd": float(g.std(ddof=1)),
        "share_at_least_as_kind": float((g >= across(one)).mean()),
        "halves_swapped": {"gap": gap(swapped), "excess": gap(swapped - ref)},
        "both_halves_averaged": {"gap": gap((one + swapped) / 2), "excess": gap((one + swapped) / 2 - ref)},
    }


def sharpness(arm: str, rung: str, cut: str) -> dict[str, Any]:
    """The count-once standard error of the canary's gap, by how many splits of its frames are averaged."""
    many = np.stack([right(arm, n, "canary_resplit", rung, "T") for n in drives(arm)])
    rows = {"1": np.stack([right(arm, n, "canary", rung, "T")[0] for n in drives(arm)])}
    with np.errstate(invalid="ignore"):
        for k in (5, 10, 20, many.shape[1]):
            seen = ~np.isnan(many[:, :k])
            rows[str(k)] = np.where(seen, many[:, :k], 0).sum(axis=1) / seen.sum(axis=1)
    out = {}
    for k, r in rows.items():
        keep = (TIME["T"] == TIMES[cut]) & ~np.isnan(r).any(axis=0)
        noise = rs.split_noise(r[:WALKS][:, keep], LABEL["T"][keep], second=r[WALKS:][:, keep])
        se = 100 * rs.count_once_test(noise)["se"]
        out[k] = {"frames": int(keep.sum()), "se": se, "se_of_the_frames": 100 * noise.shared**0.5}
    return out


def against_the_start(arm: str, rung: str, cut: str) -> dict[str, Any]:
    """The walks and the IID drives, each minus the frozen start: which group moves."""
    out = {}
    for name, kind, where in (
        ("canary", "canary", "T"),
        ("canary, every split", "canary_resplit", "T"),
        ("val canary", "val_cells", "V"),
        ("referee", "referee", "V"),
    ):
        s, z = score(arm, kind, rung, where, cut), balanced(right(arm, "start", kind, rung, where), where, cut).mean()
        out[name] = {"walks": float(s[:WALKS].mean() - z), "iid": float(s[WALKS:].mean() - z)}
    return out


# --- The published gaps, read back ------------------------------------------------------------------------------------


def logged_knn(folder: str, last: int) -> dict[int, float]:
    """Per seed, the mean of the logged canary's last daytime kNN reads."""
    rows: dict[int, list[tuple[int, float]]] = {}
    with Path("outputs", folder, "corpus/health.csv").open() as f:
        for r in csv.DictReader(f):
            if r.get("arm") == "live" and r["knn_acc_daytime"] not in ("", "nan"):
                rows.setdefault(int(r["seed"]), []).append((int(r["step"]), float(r["knn_acc_daytime"])))
    return {s: 100 * float(np.mean([v for _, v in sorted(rows[s])[-last:]])) for s in sorted(rows)}


def referee_knn(state: str) -> float:
    """The referee's daytime kNN read of an IID drive that has no canary features."""
    x = torch.from_numpy(np.load(P12 / f"features/val/{state}/mean.npy").astype(np.float32))
    y = torch.from_numpy(Y)
    support, query = (x[REFEREE[0]], y[REFEREE[0]]), (x[QUERY], y[QUERY])
    pred, truth = measurements.knn_predict(lambda v: v, support, query, k=20)
    return float(balanced((np.asarray(pred) == np.asarray(truth))[None].astype(np.float32), "V", "daytime")[0])


def published() -> dict[str, Any]:
    """P1.1.4's gaps on the case, beside the same gaps from these files: linear on 10 IID drives, kNN on 15."""
    canary = json.loads(TUNED_REFEREE.read_text())["canary"]
    e = canary["end_state"]["mae_je"]["daytime"]
    c, r = score("mae_je", "canary", "linear", "T", "daytime"), referee("mae_je", "linear", "daytime")
    out = {"linear": {"here": {"canary": gap(c), "referee": gap(r), "excess": gap(c - r)}}}
    out["linear"]["P1.1.4"] = {
        "canary": e["canary"]["end_tuned"],
        "referee": e["referee"]["tuned_25_fits"],
        "excess": e["gap_of_gaps"]["end_tuned - tuned_25_fits"],
    }
    runs = ("p125/drive/mae_je_walk", "p125/drive/mae_je_iid", "p114/drive/mae_je_iid_6to15")
    c, end = (np.array([v for run in runs for v in logged_knn(run, last).values()]) for last in (5, 1))
    early = [referee_knn(f"p125__drive__mae_je_iid__s{s}__final") for s in range(1, 6)]
    r = referee("mae_je", "knn", "daytime")
    r = np.array([*r[:WALKS], *early, *r[WALKS:]])
    e = canary["part_1b"]["mae_je"]["knn|daytime"]["c1_one_fit"]
    out["knn"] = {
        "here": {"canary": gap(c), "referee": gap(r), "excess": gap(c - r)},
        "here, the canary's last reading alone": {"canary": gap(end), "excess": gap(end - r)},
        "P1.1.4": {"canary": e["canary_smoothed"], "referee": e["referee"], "excess": e["gap_of_gaps"]},
    }
    return out


def rounded(v: Any) -> Any:
    """Four decimals are enough for a file that is read by eye."""
    if isinstance(v, dict):
        return {str(k): rounded(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [rounded(x) for x in v]
    return round(float(v), 4) if isinstance(v, float | np.floating) else v


def main() -> None:
    """Read every arm, and the case in full."""
    case, arms = {}, {}
    for rung in RUNGS:
        e = parts("mae_je", rung, "daytime") | steps("mae_je", rung, "daytime")
        e["val_canaries"] = val_canaries("mae_je", rung, "daytime")
        e["frames_counted"] = frames_counted("mae_je", rung, "daytime", e["val_canaries"]["sd_from_the_support_alone"])
        e["other_splits"] = splits("mae_je", rung, "daytime")
        e["by_splits_averaged"] = sharpness("mae_je", rung, "daytime")
        e["against_the_start"] = against_the_start("mae_je", rung, "daytime")
        case[rung] = e
    case["linear"]["C_of_the_canary"] = {n: float(saved("mae_je", n, "canary")["C"][0]) for n in drives("mae_je")}
    back = published()
    singles = []
    for arm in ARMS:
        for rung, cut in itertools.product(RUNGS, (*TIMES, "pooled")):
            e = parts(arm, rung, cut) | {"excess_over_other_splits": splits(arm, rung, cut)["excess"]}
            if cut != "pooled":
                v = val_canaries(arm, rung, cut)
                e |= {k: v[k] for k in ("canary_inside", "share_p05_against_the_referee")}
                singles.append(e)
            arms.setdefault(arm, {}).setdefault(rung, {})[cut] = e
        saved.cache_clear()
    tally: dict[str, Any] = {"reads": len(singles)}
    for k in ("excess", "frames", "protocol", "excess_over_other_splits"):
        clear = [e[k][0] for e in singles if e[k][3] <= 0.05]
        tally[k] = {"clear": len(clear), "clear_and_favours_the_walk": sum(g > 0 for g in clear)}
        tally[k]["median_size"] = float(np.median([abs(e[k][0]) for e in singles]))
    tally["frames_larger_than_protocol"] = sum(abs(e["frames"][0]) > abs(e["protocol"][0]) for e in singles)
    tally["canary_outside_the_val_canaries"] = sum(not e["canary_inside"] for e in singles)
    out = {"published": back, "case": case, "all_arms": arms, "tally": tally}
    (HERE / "canary_gap.json").write_text(json.dumps(rounded(out), indent=2) + "\n")
    for rung in RUNGS:
        print(rung, case[rung]["rule_a"], rounded({k: case[rung][k] for k in ("excess", "frames", "protocol")}))
    print(json.dumps(rounded(tally)))


if __name__ == "__main__":
    main()
