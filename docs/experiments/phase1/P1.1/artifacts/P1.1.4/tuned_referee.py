"""P1.1.4, tuned referee — step 4 (CPU): every number the referee's linear rung gives P1.1.4, in three versions.

It reads the three mirrors that ``tuned_referee_mirror.py`` writes, with P1.1.4's own code and settings
(``scripts/analyze_p114*.py``, ``cafl4ds/configs/analyze_p114.yaml``). The versions, side by side under every entry:

* ``c1_one_fit`` — one probe fit at C = 1, as published;
* ``c1_25_fits`` — 25 fits at C = 1: what averaging the fits changes;
* ``tuned_25_fits`` — 25 fits at the C of P1.3.1's rule: what tuning C changes on top.

Sections of the output, in points of balanced accuracy unless stated:

* ``check`` — how far ``c1_one_fit`` is from the saved ladders, and from the tracked reports;
* ``damage`` — branch minus twin, the twins' SD, whether the ladder holds, the re-inits' reads under the one-twin-SD
  rule, and the restart (twin minus walk). The rule is ``READING.md``'s, fixed before the data;
* ``null`` — walk minus IID at every checkpoint, pooled and per time of day: P1.1.4's permutation tests and P1.3's
  count-once test (``cafl4ds.resolution``), with the range over single fits;
* ``canary`` — P1.1.4's canary-against-referee check, on its own seeds, and with the canary's tuned end state;
* ``start`` — walks and IID drives against the frozen start; ``trainability``; ``still`` — how many kNN and linear reads change late;
* ``reports`` — Part 4's ``power`` and 4b's ``breadth`` on the linear rung (``--power``, a few minutes), and
  ``tracked``, how far ``c1_one_fit`` is from the tracked reports.

* ``sweep`` — the natural loss with one C shared by every drive, over the rule's nine candidates (``--sweep``). A
  diagnostic scored on the query frames: it shows how the gap depends on C, and chooses nothing.

The reader screen and the drives' labels are not re-read: they rest on the in-drive panels, the fine-tunes and whether a
re-init is confirmed as a control. None is, in any version (``damage``, ``reinits``), so nothing there can move.

Run from the repo root::

    .venv/bin/python docs/experiments/phase1/P1.1/artifacts/P1.1.4/tuned_referee.py --power
"""

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO), str(HERE), str(REPO / "docs/experiments/phase1/P1.2/artifacts/tuned_probe")]

from names import spec_id  # noqa: E402
from tuned_referee_mirror import OUT, P12, cell  # noqa: E402

from cafl4ds import adaptation  # noqa: E402
from cafl4ds import resolution as rs  # noqa: E402
from scripts import analyze_p114 as p114  # noqa: E402
from scripts.analyze_adaptation import _slice_mask  # noqa: E402
from scripts.analyze_p114_branches import branch_kinds, control_verdict, paired_referee  # noqa: E402
from scripts.analyze_reading import _finite, skipped_steps  # noqa: E402

VERSIONS = {"c1_one_fit": "fixed0", "c1_25_fits": "fixed25", "tuned_25_fits": "tuned"}
TASKS = {"scene": "scene", "traffic_light": "presence_cell:traffic light"}
SLICES = {"pooled": "all", "daytime": "tod:daytime", "dawn_dusk": "tod:dawn/dusk", "night": "tod:night"}
RULE = adaptation.StrengthRule()
CHECKPOINTS = ["t00100", "t00212", "t00423", "t00846", "t01269", "end"]
IID_FULL = {"dino_simsiam": range(6, 16), "mae_je": range(6, 16), "dino_dino": range(4, 16), "mae": range(1, 16)}


def config(*overrides: str) -> DictConfig:
    """P1.1.4's own analysis config."""
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "cafl4ds/configs")):
        return compose("analyze_p114", overrides=list(overrides))


@cache
def ladders(kind: str, arm: str, arm_set: str = "arms_1b") -> p114.LadderSet:
    """One arm's walk and IID ladders in one version of the mirror."""
    return p114.LadderSet(OUT / "mirror" / kind, list(config()[arm_set][arm].ladders))


@cache
def branch_ladders(kind: str, arm: str) -> p114.LadderSet:
    """One arm's branch ladder in one version."""
    spec = {"dir": str(config().arms_1b[arm].branches.ladder), "names": "seed"}
    return p114.LadderSet(OUT / "mirror" / kind, [spec])


def row(at: p114.LadderSet, prefix: str, seed: int, checkpoint: str, key: str) -> np.ndarray:
    """One drive's per-frame correctness (the lookup of ``LadderSet.read``)."""
    for ladder, names in at.entries:
        name = "floor" if prefix == "floor" else f"{prefix}_s{seed - 1 if names == 'index' else seed}_{checkpoint}"
        if ladder.has(name) and (rows := ladder.rows([name], key)) is not None:
            return np.asarray(rows[0], dtype=np.float64)
    raise KeyError((prefix, seed, checkpoint, key))


def rows(at: p114.LadderSet, prefix: str, seeds: Any, checkpoint: str, key: str) -> np.ndarray:
    """``[seeds, frames]``."""
    return np.stack([row(at, prefix, s, checkpoint, key) for s in seeds])


def points(x: Any) -> Any:
    """Balanced accuracy to points, rounded for the file."""
    return np.round(100 * np.asarray(x, dtype=float), 4).tolist()


# --- a. the damage, the re-init controls and the restart --------------------------------------------------------------


def damage(arm: str) -> dict[str, Any]:
    """Branch minus twin on the linear rung in each version, and what the reading rule makes of it."""
    cfg = config()
    ab, ck = cfg.arms_1b[arm].branches, list(cfg.branches.checkpoints)
    kinds = branch_kinds(Path("outputs"), str(cfg.branches.dir), arm)
    doses = [k for k in kinds if k.startswith("noise")]
    out: dict[str, Any] = {"doses": doses, "checkpoints": ck}
    for version, kind in VERSIONS.items():
        keys = [f"{t}|{r}" for t in TASKS.values() for r in ("linear", "ft10", "ft100")]
        found = paired_referee(branch_ladders(kind, arm), ladders(kind, arm), kinds, [1, 2, 3], keys, ck)
        entry: dict[str, Any] = {}
        for name, task in TASKS.items():
            key = f"{task}|linear"
            means = {k: [found["damage"][k][key][c]["mean"] for c in ck] for k in kinds if k != "dose0"}
            sd = [found["twin_sd"][key][c] for c in ck]
            start = [means[k][0] for k in doses]
            entry[name] = {
                "damage": means,
                "per_seed": {k: [found["damage"][k][key][c]["per_seed"] for c in ck] for k in means},
                "twin_sd": sd,
                "ordered_at_start": all(a > b for a, b in zip(start, start[1:], strict=False)),
                "smallest_over_twin_sd": -start[0] / sd[0],
                "ladder_holds": all(a > b for a, b in zip(start, start[1:], strict=False)) and -start[0] > sd[0],
                "healed_share": {k: 1 - means[k][2] / means[k][0] for k in doses},
                "restart": [found["restart"][key][c]["mean"] for c in ck],
                "restart_per_seed": [found["restart"][key][c]["per_seed"] for c in ck],
            }
        entry["reinits"] = {}
        for k in (k for k in kinds if k.startswith("reinit")):
            verdict = control_verdict(found, k, float(cfg.branches.control_sd_multiple))
            seeds = [found["damage"][k][key][c]["per_seed"] for key in keys for c in ck]
            entry["reinits"][k] = {
                "designated_control": k == ab.get("control"),
                "linear_reads_below": [b for b in verdict["below"] if b["key"].endswith("|linear")],
                "other_reads_below": [b for b in verdict["below"] if not b["key"].endswith("|linear")],
                "passes_on_linear": not any(b["key"].endswith("|linear") for b in verdict["below"]),
                "confirmed": verdict["confirmed"],
                "reads_lower_on_every_seed": sum(all(x < 0 for x in read) for read in seeds),
                "reads_higher_on_every_seed": sum(all(x > 0 for x in read) for read in seeds),
                "reads": len(seeds),
            }
        out[version] = entry
    return out


# --- b. the referee's own null ---------------------------------------------------------------------------------------


def single_fits(arm: str, version: str, prefix: str, seeds: Any, checkpoint: str, task: str) -> np.ndarray:
    """``[seeds, fits, frames]``: each probe fit's correctness on its own, from the saved fits."""
    out = []
    for seed in seeds:
        for ladder, names in ladders("fixed0", arm).entries:
            name = f"{prefix}_s{seed - 1 if names == 'index' else seed}_{checkpoint}"
            if name in ladder.summary["encoders"]:
                source = Path("outputs") / ladder.path.relative_to(OUT / "mirror/fixed0")
                key = spec_id(ladder.summary["encoders"][name]["spec"], OmegaConf.load(source / ".hydra/config.yaml"))
                got = cell(key, "mean", task)
                assert got is not None, key
                bits = got["tuned" if version == "tuned_25_fits" else "fixed"]
                out.append(np.unpackbits(bits, axis=1, count=int(got["n"])).astype(np.float64))
                break
        else:
            raise KeyError((arm, prefix, seed, checkpoint))
    return np.stack(out)


def null(arm: str) -> dict[str, Any]:
    """Walk minus IID in each version: P1.1.4's tests, the count-once test, and how far single fits scatter."""
    walks, iid = list(range(1, 6)), list(IID_FULL[arm])
    out: dict[str, Any] = {"walk_seeds": walks, "iid_seeds": iid, "checkpoints": CHECKPOINTS}
    for version, kind in VERSIONS.items():
        cfg = config("referee_null.rungs=[linear]")
        at = ladders(kind, arm)
        found = p114.referee_null(at, walks, p114._seeds(_iid_rows(arm)), cfg)
        entry: dict[str, Any] = {}
        for (name, task), (where, spec) in ((t, s) for t in TASKS.items() for s in SLICES.items()):
            key = f"{task}|linear"
            block = found[key if where == "pooled" else f"{key}|{spec}"]
            keep, labels = _slice_mask(at.ladder, task, spec), at.ladder.labels[task]
            tests = []
            for c in CHECKPOINTS:
                w, i = rows(at, "walk", walks, c, key)[:, keep], rows(at, "iid", iid, c, key)[:, keep]
                noise = rs.split_noise(w, labels[keep], second=i)
                scores = rs.scores(w, labels[keep]), rs.scores(i, labels[keep])
                tests.append(
                    rs.count_once_test(noise)
                    | {"p_permutation": p114._perm_p(*scores), "iid_sd": float(scores[1].std(ddof=1))}
                )
                if version != "c1_one_fit":
                    fits = single_fits(arm, version, "walk", walks, c, task)[:, :, keep].mean(axis=0) - single_fits(
                        arm, version, "iid", iid, c, task
                    )[:, :, keep].mean(axis=0)
                    one = rs.scores(fits, labels[keep])
                    tests[-1]["single_fits"] = points([one.min(), one.max(), one.std(ddof=1)])
            entry[f"{name}|{where}"] = {
                "points": points([t["delta"] for t in tests]),
                "ci95_count_once": [points([t["lo"], t["hi"]]) for t in tests],
                "p_count_once": [t["p"] for t in tests],
                "p_permutation": [t["p_permutation"] for t in tests],
                "p_max_over_checkpoints": block["gap"]["p_max"],
                "iid_sd": points([t["iid_sd"] for t in tests]),
                **({"single_fits_min_max_sd": [t["single_fits"] for t in tests]} if version != "c1_one_fit" else {}),
            }
        out[version] = entry
    return out


@cache
def _iid_rows(arm: str, arm_set: str = "arms_1b") -> Any:
    return p114._load(Path("outputs"), list(config()[arm_set][arm].iid), None)


@cache
def _walk_rows(arm: str, arm_set: str = "arms_1b") -> Any:
    return p114._load(Path("outputs"), list(config()[arm_set][arm].walk), None)


def sweep_state(job: tuple[str, int, str]) -> tuple[tuple[str, int, str], np.ndarray]:
    """One MAE-init JE state's scene scores ``[C, fit, slice]`` at every candidate C, on the first five fits."""
    prefix, seed, checkpoint = job
    stem = "final" if checkpoint == "end" else f"step{checkpoint[1:]}"
    own = Path("outputs/p114_tuned/card0/features/val")
    path = {
        "walk": P12 / f"features/val/p125__drive__mae_je_walk__s{seed}__{stem}/mean.npy",
        "iid": own / f"p114__drive__mae_je_iid_6to15__s{seed}__{stem}/mean.npy",
    }[prefix]
    pool, x = np.load(P12 / "pools/val.npz"), np.load(path)
    y, query = pool["labels|scene"], pool["query|scene"]
    at = ladders("fixed0", "mae_je").ladder
    keep = [_slice_mask(at, "scene", spec) for spec in SLICES.values()]
    out = np.empty((len(RULE.candidates), 5, len(keep)))
    for (i, c), fit in itertools.product(enumerate(RULE.candidates), range(5)):
        right = adaptation.linear_correctness(x, y, pool[f"sub{fit}|scene"], query, c)
        out[i, fit] = [adaptation.balanced_accuracy(right[k], y[query][k]) for k in keep]
    return job, out


def sweep(states: dict[tuple[str, int, str], np.ndarray]) -> dict[str, Any]:
    """Per checkpoint, slice and candidate C: the walks' and IID drives' mean score, and the gap with its exact p."""
    out: dict[str, Any] = {"fits": 5, "C": list(RULE.candidates), "slices": list(SLICES)}
    for c in CHECKPOINTS[3:]:
        w, i = (
            np.stack([states[g, s, c].mean(axis=1) for s in seeds])
            for g, seeds in (("walk", range(1, 6)), ("iid", IID_FULL["mae_je"]))
        )
        for k, where in enumerate(SLICES):
            out.setdefault(c, {})[where] = {
                "walk": points(w[:, :, k].mean(axis=0)),
                "iid": points(i[:, :, k].mean(axis=0)),
                "gap": points(w[:, :, k].mean(axis=0) - i[:, :, k].mean(axis=0)),
                "p_permutation": [p114._perm_p(w[:, j, k], i[:, j, k]) for j in range(len(RULE.candidates))],
            }
    return out


# --- c. the canary against the referee -------------------------------------------------------------------------------


def as_published(arm: str, arm_set: str) -> dict[str, Any]:
    """P1.1.4's check on its own seeds, the canary as the harness logged it, the referee's linear rung in 3 versions."""
    cfg = config()
    skip = skipped_steps(Path("outputs") / str(cfg[arm_set][arm].walk[0]), cfg)
    out: dict[str, Any] = {}
    for version, kind in VERSIONS.items():
        found = p114.referee_check(
            _walk_rows(arm, arm_set), _iid_rows(arm, arm_set), ladders(kind, arm, arm_set), cfg, skip
        )
        for read, e in found.items():
            if read.startswith("knn") and version != "c1_one_fit":
                continue  # the kNN rung is the same read in every version
            out.setdefault(read, {})[version] = {
                k: {"points": points(e[k]["gap"]), "ci95": points(e[k]["ci95"]), "p": e[k]["p_perm"]}
                for k in ("referee", "canary_smoothed", "gap_of_gaps")
            } | {"r": e["r_across_drives"], "verdict": e["verdict"]}
    return out


def tuned_canary(arm: str) -> dict[str, Any]:
    """The same check with the canary read at the end state, at both C, on the drives whose features were saved."""
    cfg = config()
    fc = cfg.arms_1b[arm].branches.features
    table = json.loads((Path("outputs/p114_tuned/canary") / f"{arm}.json").read_text())
    skip = skipped_steps(Path("outputs") / str(cfg.arms_1b[arm].walk[0]), cfg)
    groups = {"walk": (str(fc.walk), list(range(1, 6))), "iid": (str(fc.iid), list(IID_FULL[arm]))}
    out: dict[str, Any] = {"iid_seeds": groups["iid"][1]}
    for where, spec in {**SLICES, "pooled_tod_balanced": "tod_balanced"}.items():
        suffix = "" if where.startswith("pooled") else f"_{where}"
        canary: dict[str, dict[str, np.ndarray]] = {}
        for group, (run, seeds) in groups.items():
            logged = _walk_rows(arm) if group == "walk" else _iid_rows(arm)
            m, order = p114._matrix(logged, f"linear_acc{suffix}", skip), p114._seeds(logged)
            last5 = [p114._last_finite(m[order.index(s)], int(cfg.window_canary)) for s in seeds]
            canary.setdefault("last5_c1", {})[group] = np.array(last5)
            for name, read in (("end_c1", "linear_c1"), ("end_tuned", "linear_tuned")):
                got = [table[f"{run}/s{s}/final"][read + suffix] for s in seeds]
                canary.setdefault(name, {})[group] = np.array(got)
        referee = {
            v: {g: np.array([p114.referee_read(ladders(k, arm), g, s, "scene|linear", spec) for s in seeds])
                for g, (_, seeds) in groups.items()}
            for v, k in VERSIONS.items()
        }  # fmt: skip
        entry: dict[str, Any] = {"canary": {}, "referee": {}, "gap_of_gaps": {}}
        for what, reads in (("canary", canary), ("referee", referee)):
            for name, r in reads.items():
                d, lo, hi = p114._welch_ci(r["walk"], r["iid"])
                entry[what][name] = {
                    "points": points(d),
                    "ci95": points([lo, hi]),
                    "p": p114._perm_p(r["walk"], r["iid"]),
                }
        old, new = "c1_one_fit", "tuned_25_fits"
        for c, v in (("last5_c1", old), ("end_c1", old), ("end_c1", new), ("end_tuned", new)):
            gap = {g: canary[c][g] - referee[v][g] for g in groups}
            both = [np.concatenate([x["walk"], x["iid"]]) for x in (canary[c], referee[v])]
            d, lo, hi = p114._welch_ci(gap["walk"], gap["iid"])
            entry["gap_of_gaps"][f"{c} - {v}"] = {
                "points": points(d), "ci95": points([lo, hi]), "p": p114._perm_p(gap["walk"], gap["iid"]),
                "r": float(np.corrcoef(*both)[0, 1]),
            }  # fmt: skip
        out[where] = entry
    return out


# --- d, e. the frozen start, trainability, stillness ------------------------------------------------------------------


def against_start(arm: str) -> dict[str, Any]:
    """Walks and IID drives minus the frozen start, at the end (every seed) and at every checkpoint."""
    out: dict[str, Any] = {}
    every = p114._seeds(_iid_rows(arm))
    for version, kind in VERSIONS.items():
        at = ladders(kind, arm)
        for name, task in TASKS.items():
            key, labels = f"{task}|linear", at.ladder.labels[task]
            floor = row(at, "floor", 0, "", key)
            base = float(rs.scores(floor[None], labels)[0])
            walk = {c: rows(at, "walk", range(1, 6), c, key) for c in CHECKPOINTS}
            iid = rs.scores(rows(at, "iid", every, "end", key), labels) - base
            mid = {c: rs.scores(rows(at, "iid", IID_FULL[arm], c, key), labels) - base for c in CHECKPOINTS}
            test = rs.count_once_test(rs.split_noise(walk["end"], labels, floor=floor))
            iid_test = rs.count_once_test(rs.split_noise(rows(at, "iid", every, "end", key), labels, floor=floor))
            out.setdefault(name, {})[version] = {
                "start": points(base),
                "walk": points(test["delta"]),
                "walk_se_seeds": points(rs.scores(walk["end"], labels).std(ddof=1) / math.sqrt(5)),
                "walk_ci95_count_once": points([test["lo"], test["hi"]]),
                "iid": points(iid.mean()),
                "iid_n": len(every),
                "iid_se_seeds": points(iid.std(ddof=1) / math.sqrt(len(every))),
                "iid_ci95_count_once": points([iid_test["lo"], iid_test["hi"]]),
                "walk_by_checkpoint": points([(rs.scores(walk[c], labels) - base).mean() for c in CHECKPOINTS]),
                "iid_by_checkpoint": points([mid[c].mean() for c in CHECKPOINTS]),
            }
    return out


def ranked(arm: str, seed: int) -> dict[str, Any]:
    """One healthy IID drive against its siblings at the end: gap to the others' mean, their SD, its rank from below."""
    out: dict[str, Any] = {}
    for version, kind in VERSIONS.items():
        at = ladders(kind, arm)
        for name, task in TASKS.items():
            seeds = list(IID_FULL[arm])
            x = rs.scores(rows(at, "iid", seeds, "end", f"{task}|linear"), at.ladder.labels[task])
            mine, others = x[seeds.index(seed)], np.delete(x, seeds.index(seed))
            out.setdefault(name, {})[version] = {
                "minus_all": points(mine - x.mean()),
                "minus_others": points(mine - others.mean()),
                "sd_all": points(x.std(ddof=1)),
                "sd_others": points(others.std(ddof=1)),
                "rank_from_below": int((x < mine).sum()) + 1,
                "of": len(seeds),
            }
    return out


def old_recipe() -> dict[str, Any]:
    """MAE's old recipe (3 walks) minus its own frozen start, at every checkpoint."""
    out: dict[str, Any] = {}
    for version, kind in VERSIONS.items():
        at = p114.LadderSet(OUT / "mirror" / kind, [{"dir": "p114/ladder/mae_fail", "names": "seed"}])
        for name, task in TASKS.items():
            key, labels = f"{task}|linear", at.ladder.labels[task]
            floor = row(at, "floor", 0, "", key)
            tests = [
                rs.count_once_test(rs.split_noise(rows(at, "walk", (1, 2, 3), c, key), labels, floor=floor))
                for c in CHECKPOINTS
            ]
            out.setdefault(name, {})[version] = {
                "points": points([t["delta"] for t in tests]),
                "ci95_count_once": [points([t["lo"], t["hi"]]) for t in tests],
            }
    return out


def still(arm: str) -> dict[str, Any]:
    """The share of the walks' reads that change between step 1,269 and the end, fit by fit, in percent."""
    out: dict[str, Any] = {}
    for name, task in TASKS.items():
        a, b = (rows(ladders("fixed0", arm), "walk", range(1, 6), c, f"{task}|knn") for c in ("t01269", "end"))
        out[name] = {"knn": points((a != b).mean())}
    for version in VERSIONS:
        for name, task in TASKS.items():
            a, b = (
                single_fits(arm, version, "walk", range(1, 6), c, task)[:, : 1 if version == "c1_one_fit" else None]
                for c in ("t01269", "end")
            )
            out[name][version] = points((a != b).mean())
    return out


# --- f. Part 4 and 4b ------------------------------------------------------------------------------------------------


def report(job: tuple[str, str]) -> dict[str, Any]:
    """One of P1.1.4's own modes on one version of the mirror (its full report stays on disk)."""
    mode, kind = job
    where = OUT / "reports" / kind
    where.mkdir(parents=True, exist_ok=True)
    more = {
        "power": ["power.rungs=[linear]"],
        "breadth": ["breadth.rungs=[linear]"],
    }[mode]
    cfg = config(
        f"mode={mode}", f"root={(OUT / 'mirror' / kind).resolve()}", f"out={(where / mode).resolve()}.json", *more
    )
    return p114.analyze(cfg)


def slim_power(found: dict[str, Any]) -> dict[str, Any]:
    """Part 4's cells: the detectable loss, the observed one and the pool two points need."""
    return {
        arm: {
            key.replace("|linear", ""): {
                "mdd": points(e["mdd"]["sustained"]),
                "observed_loss_at_end": points(e["observed_loss"][-1]),
                "largest_observed_loss": points(max(e["observed_loss"])),
                "n_images": e["n_images"],
                "pool_for_2_points": {
                    "5_seeds": e["pool_for"]["0.02@seeds_x1"],
                    "10_seeds": e["pool_for"]["0.02@seeds_x2"],
                },
            }
            for key, e in cells.items()
        }
        for arm, cells in found.items()
    }


def slim_breadth(found: dict[str, Any]) -> dict[str, Any]:
    """4b's cells: the gain, its detectable size, the two noise parts and the pool one point needs."""
    return {
        arm: {
            key.replace("|linear", ""): {
                "gain": points(e["delta"]),
                "mdd": points(e["mdd"]),
                "sd_seed": points(e["sd_seed"]),
                "sd_image": points(e["sd_image"]),
                "n_images": e["n_images"],
                "pool_for_1_point": {
                    "5_seeds": e["pool_for"]["0.01@seeds_x1"],
                    "10_seeds": e["pool_for"]["0.01@seeds_x2"],
                },
            }
            for key, e in cells.items()
        }
        for arm, cells in found.items()
    }


def tracked_gaps(found: dict[str, Any], tracked: dict[str, Any]) -> dict[str, Any]:
    """The rebuilt report's detectable effects against the tracked report's, in points."""

    def mdd(entry: dict[str, Any]) -> float:
        return float(entry["mdd"]["sustained"] if isinstance(entry["mdd"], dict) else entry["mdd"])

    gaps = {f"{a}|{k}": 100 * (mdd(e) - mdd(tracked[a][k])) for a, by in found.items() for k, e in by.items()}
    worst = max(gaps, key=lambda k: abs(gaps[k]))
    return {
        "compared": len(gaps),
        "median": float(np.median(np.abs(list(gaps.values())))),
        "largest": gaps[worst],
        "at": worst,
    }


def check() -> dict[str, Any]:
    """The published read rebuilt from the new features: frames that differ, and what that moves in a drive's score."""
    counts = json.loads((OUT / "mirror/fixed0/check.json").read_text())
    out: dict[str, Any] = {}
    for ladder, by_read in counts.items():
        gate = {k: v for k, v in by_read.items() if k.split(":", 1)[1] in {f"{t}|linear" for t in TASKS.values()}}
        new = json.loads((OUT / "mirror/fixed0" / ladder / "summary.json").read_text())["encoders"]
        old = json.loads((Path("outputs") / ladder / "summary.json").read_text())["encoders"]
        moved = [
            abs(new[n]["bacc"][r]["pooled"] - old[n]["bacc"][r]["pooled"]) for n, r in (k.split(":", 1) for k in gate)
        ]
        out[ladder] = {
            "reads": len(gate),
            "reads_that_differ": sum(v[0] > 0 for v in gate.values()),
            "frames": sum(v[1] for v in gate.values()),
            "frames_that_differ": sum(v[0] for v in gate.values()),
            "most_frames_in_one_read": max(v[0] for v in gate.values()),
            "largest_change_of_a_score": points(max(moved)),
            "mean_change_of_a_score": points(np.mean(moved)),
        }
    own = [v for k, v in out.items() if k.startswith("p114")]
    out["p114_total"] = {
        k: sum(v[k] for v in own) for k in ("reads", "reads_that_differ", "frames", "frames_that_differ")
    }
    return out


def chosen() -> dict[str, Any]:
    """The C the rule chose, per arm, group of states and task: how often each candidate, and the edges."""
    out: dict[str, Any] = {}
    for ladder in json.loads((OUT / "mirror/fixed0/check.json").read_text()):
        source = Path("outputs") / ladder
        conf = OmegaConf.load(source / ".hydra/config.yaml")
        for name, e in json.loads((source / "summary.json").read_text())["encoders"].items():
            group = name.split("_")[0]
            for task_name, task in TASKS.items():
                got = cell(spec_id(e["spec"], conf), "mean", task)
                assert got is not None, name
                counts = out.setdefault(ladder, {}).setdefault(group, {}).setdefault(task_name, {})
                counts[f"{float(got['C']):g}"] = counts.get(f"{float(got['C']):g}", 0) + 1
    return out


def main() -> None:
    """Every section; ``--arms`` and ``--sections`` restrict the read while states are still being fitted."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=list(IID_FULL))
    parser.add_argument("--sections", nargs="*", default=["damage", "null", "canary", "start", "rest"])
    parser.add_argument("--power", action="store_true")
    parser.add_argument("--sweep", action="store_true")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--out", type=Path, default=HERE / "tuned_referee.json")
    args = parser.parse_args()
    out: dict[str, Any] = json.loads(args.out.read_text()) if args.out.is_file() else {}
    jobs: dict[tuple[str, ...], Any] = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for arm in args.arms:
            if "damage" in args.sections:
                jobs["damage", arm] = pool.submit(damage, arm)
            if "null" in args.sections:
                jobs["null", arm] = pool.submit(null, arm)
            if "start" in args.sections:
                jobs["start", arm] = pool.submit(against_start, arm)
                jobs["still", arm] = pool.submit(still, arm)
            if "canary" in args.sections:
                jobs["canary", "part_1b", arm] = pool.submit(as_published, arm, "arms_1b")
                jobs["canary", "end_state", arm] = pool.submit(tuned_canary, arm)
        if "canary" in args.sections:
            for arm in ("dino_simsiam", "mae_je", "dino_dino", "dino_simsiam_3e-5"):
                jobs["canary", "part_1a", arm] = pool.submit(as_published, arm, "arms")
        if "rest" in args.sections:
            jobs["trainability", "dino_simsiam_iid_seed_11"] = pool.submit(ranked, "dino_simsiam", 11)
            jobs["trainability", "mae_je_iid_seed_7"] = pool.submit(ranked, "mae_je", 7)
            jobs["mae_old_recipe",] = pool.submit(old_recipe)
            jobs["check",] = pool.submit(check)
            jobs["chosen_c",] = pool.submit(chosen)
        modes = ["power", "breadth"] if args.power else []
        slim = {"power": slim_power, "breadth": slim_breadth}
        found = {(m, v): pool.submit(report, (m, k)) for m in modes for v, k in VERSIONS.items()}
        if args.sweep:
            groups = [("walk", s) for s in range(1, 6)] + [("iid", s) for s in IID_FULL["mae_je"]]
            out["sweep"] = sweep(dict(pool.map(sweep_state, [(g, s, c) for g, s in groups for c in CHECKPOINTS[3:]])))
        for path, future in jobs.items():
            at = out
            for part in path[:-1]:
                at = at.setdefault(part, {})
            at[path[-1]] = future.result()
        for (mode, version), future in found.items():
            full = future.result()
            out.setdefault("reports", {}).setdefault(mode, {})[version] = slim[mode](full)
            if version == "c1_one_fit":
                name = {"power": "power_4", "breadth": "breadth_4b"}[mode]
                out.setdefault("tracked", {})[mode] = tracked_gaps(
                    full, json.loads((HERE / f"{name}.json").read_text())
                )
    out["versions"] = VERSIONS
    args.out.write_text(json.dumps(_finite(out), indent=1, default=float, allow_nan=False) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
