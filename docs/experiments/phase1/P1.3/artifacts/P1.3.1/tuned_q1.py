"""P1.3.1, Question 1 at a C of each encoder's own: the score, the number of probe fits and the natural loss.

It applies the page's rules unchanged, with the page's own analysis (``scripts/analyze_p131_q1.py``), to its states.
Only the linear rung's reads differ. They come from ``P1.1/artifacts/P1.1.4/tuned_referee_fit.py``: 25 probe fits per
state, with class probabilities, at C = 1 and at the C the regularization rule picks. kNN is the saved read, unchanged.

``mirror`` writes ``outputs/p114_tuned/referee/q1/<version>/<arm>/``, a copy of Question 1's reads with the linear rung
replaced: ``c1`` or ``tuned``, with 10 fits (as the page has them) or 25. ``analyze`` runs the page's analysis on each
version, and writes ``tuned_q1.json`` beside this script:

* ``score`` — per version: the rule's averages on the linear rung and its verdict; per arm and task; the exploratory
  table (fits averaged, confidence rescaled);
* ``averaged_fits`` — the rule put to all the fits averaged instead of the first. The page reads this as exploratory;
* ``fits`` — accuracy's smallest detectable effect at 1, 10 and 25 fits, and the fits the rule asks for;
* ``natural_loss`` — MAE-init JE's daytime scene, walk minus IID: per step, one fit, the range over the fits, 10 and 25
  averaged, by the count-once test as ``cafl4ds.resolution`` has it and as ``check_natural_loss.py`` has it (its drives'
  spread never falls below their flips), and all three scores at the end;
* ``score.<version>.tracked`` — the C = 1 reads against P1.3.0's detectable effects and P1.1.4's damage.

Run from the repo root, on CPU (about 15 minutes)::

    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/tuned_q1.py mirror
    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.1/tuned_q1.py analyze
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from dataclasses import replace  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO), str(REPO / "docs/experiments/phase1/P1.2/artifacts/tuned_probe")]

from names import spec_id  # noqa: E402

from cafl4ds import resolution as rs  # noqa: E402
from cafl4ds import score_sensitivity as ss  # noqa: E402
from scripts import analyze_p131_q1 as q1  # noqa: E402
from scripts.analyze_adaptation import Ladder, _slice_mask  # noqa: E402
from scripts.analyze_p114 import _perm_p  # noqa: E402
from scripts.analyze_reading import _finite  # noqa: E402

READS, OUT = Path("outputs/p131/q1"), Path("outputs/p114_tuned/referee")
ARMS = ("dino_simsiam", "mae_je", "dino_dino", "mae")
VERSIONS = {"c1_10": ("fixed", 10), "c1_25": ("fixed", 25), "tuned_10": ("tuned", 10), "tuned_25": ("tuned", 25)}
READOUTS = {"mean": "", "cls": "@cls"}
STEPS = ("t00846", "t01269", "end")


def mirror_arm(job: tuple[str, str]) -> str:
    """One arm's reads with the linear rung replaced on every readout whose fits are there."""
    version, arm = job
    (kind, n_fits), source, target = VERSIONS[version], READS / arm, OUT / "q1" / version / arm
    target.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.load(source / ".hydra/config.yaml")
    encoders = json.loads((source / "summary.json").read_text())["encoders"]
    for name in ("pool.npz", "summary.json"):
        shutil.copy(source / name, target / name)
    for name, entry in encoders.items():
        key = spec_id(entry["spec"], config)
        with np.load(source / f"{name}.npz") as a, np.load(source / f"{name}.proba.npz") as b:
            correct, proba = {k: a[k] for k in a.files}, {k: b[k] for k in b.files}
        for readout, suffix in READOUTS.items():
            fits, probas = (OUT / folder / key / f"{readout}.npz" for folder in ("fits", "proba"))
            tasks = [k.split("|")[0] for k in correct if k.endswith(f"|linear{suffix}")]
            if not fits.is_file():
                for task in tasks:  # never carried over from C = 1
                    del correct[f"{task}|linear{suffix}"], proba[f"{task}|linear{suffix}"]
                continue
            with np.load(fits) as f, np.load(probas) as p:
                for task in tasks:
                    rows = np.unpackbits(f[f"{kind}|{task}"], axis=1, count=int(f[f"n|{task}"]))[:n_fits]
                    correct[f"{task}|linear{suffix}"] = rows.astype(np.float32)
                    proba[f"{task}|linear{suffix}"] = p[f"{kind}|{task}"][:n_fits]
        np.savez(target / f"{name}.npz", **correct)
        np.savez(target / f"{name}.proba.npz", **proba)
    return f"{version}/{arm}"


def config_of(version: str, mode: str, *more: str) -> DictConfig:
    """The page's own analysis config, pointed at one version."""
    root = (OUT / "q1" / version).resolve()
    with initialize_config_dir(version_base=None, config_dir=str(REPO / "cafl4ds/configs")):
        return compose("analyze_p131_q1", overrides=[f"mode={mode}", f"reads={root}", f"out={root}/analysis", *more])


def three(entry: dict[str, Any], keys: tuple[str, ...] = ("average", "lo", "hi")) -> dict[str, Any]:
    """Brier and log-loss over accuracy, and log-loss over Brier: the average and its interval only."""
    return {s: {k: e[k] for k in keys} for s, e in entry.items()}


def averaged_fits(version: str) -> dict[str, Any]:
    """The rule's steps on the linear rung with every fit averaged: its averages, per arm and task, and the verdict."""
    config = OmegaConf.create(OmegaConf.to_container(config_of(version, "analyze"), resolve=True))
    assert isinstance(config, DictConfig)
    cells: dict[tuple[str, ...], ss.Cells] = {}
    sizes = (len(config.damage_seeds), len(config.walk_seeds), len(config.iid_seeds))
    natural: dict[str, float] = {}
    for order, (name, arm) in enumerate(config.arms.items()):
        ladder, names = Ladder(OUT / "q1" / version / str(name)), q1.encoder_names(arm, config)
        images = ss.draw_images(np.random.default_rng([config.seed, 0]), int(config.n_boot), ladder.query.size)
        redraw = ss.draw_arm(np.random.default_rng([config.seed, 1, order]), images, sizes)
        for task in config.tasks:
            labels = ladder.labels[task].astype(int)
            every = [n for group in names.values() for n in group]
            scores, _ = q1.load_scores(ladder.path, every, f"{task}|linear", labels, float(config.eps))
            reads = q1.build_reads(scores, names, arm, labels, ladder.pos[task], None)
            cells[str(name), task] = ss.sensitivity_cells(reads, redraw, int(config.n_seeds))
            if name == config.rule.natural.arm and task == config.rule.natural.task:
                day = reads.keep(_slice_mask(ladder, task, "tod:daytime"))
                natural = {s: x.delta for s, x in zip(ss.SCORES, ss.contrast_noise(day, "walk_minus_iid"), strict=True)}
    total, two = len(next(iter(config.arms.values())).doses) + 1, int(config.rule.doses)
    deciding = q1.average(cells, [(a, t) for a in config.rule.arms for t in config.tasks], total, two, config)
    by_task = {f"{a}|{t}": q1.average(cells, [(a, t)], total, two, config) for a, t in cells}
    out: dict[str, Any] = {"natural_loss_at_the_end": natural}
    for how in ("joint", "count_once"):
        verdict = ss.decide(deciding[how], {k: v[how] for k, v in by_task.items()}, natural)
        out[how] = three(deciding[how]) | {
            "verdict": verdict["verdict"],
            "candidate": verdict["candidate"],
            "worse_on": verdict["worse_on"],
        }
        out[f"{how}_by_arm_and_task"] = {k: three(v[how]) for k, v in by_task.items()}
    return out


def detectable(version: str) -> dict[str, Any]:
    """Accuracy's smallest detectable effect at five drives, in points, by number of fits, and the fits asked for."""
    config = config_of(version, "analyze")
    out: dict[str, Any] = {}
    for name, arm in config.arms.items():
        ladder, names = Ladder(OUT / "q1" / version / str(name)), q1.encoder_names(arm, config)
        for task in config.tasks:
            labels, key = ladder.labels[task].astype(int), f"{task}|linear"
            walk, iid, floor = (
                np.stack([np.load(ladder.path / f"{n}.npz")[key].astype(np.float64) for n in names[g]])
                for g in ("walk@end", "iid", "floor")
            )
            for contrast in ss.CONTRASTS:
                gain = contrast == "gain"
                noise = ss.fit_noise(walk, floor if gain else iid, labels, gain=gain)
                at = {str(n): 100 * noise.detectable(n, int(config.n_seeds)) for n in (1, 3, 5, 10, 25)}
                bare = 100 * noise.detectable(np.inf, int(config.n_seeds), with_shift=False)
                out[f"{name}|{task}|{contrast}"] = {
                    "detectable_points": at | {"no_fit_noise": bare},
                    "contrast_points": 100 * float(noise.deltas.mean()),
                    "sd_across_fits_points": 100 * float(noise.deltas.std(ddof=1)),
                    "fits_needed": noise.fits_needed(
                        int(config.n_seeds), float(config.rule.fit_tolerance), against="all"
                    ),
                }
    deciding = [v["fits_needed"] or math.inf for k, v in out.items() if k.split("|")[0] in config.rule.arms]
    return {"cells": out, "fits_needed_deciding": {"most": max(deciding), "median": float(np.median(deciding))}}


def natural_loss(kind: str) -> dict[str, Any]:
    """MAE-init JE, daytime scene: the five walks minus the ten IID drives read at every checkpoint, in points."""
    version = f"{'c1' if kind == 'fixed' else 'tuned'}_25"
    root = OUT / "q1" / version
    ladder = Ladder(root / "mae_je")
    day = _slice_mask(ladder, "scene", "tod:daytime")
    labels = ladder.labels["scene"].astype(int)[day]

    def rows(prefix: str, seeds: range, step: str) -> np.ndarray:
        names = [f"{prefix}_s{s}_{step}.npz" for s in seeds]
        files = [next(p for p in (root / "mae_je" / n, root / "mae_je_iid_mid" / n) if p.is_file()) for n in names]
        return np.stack([np.load(f)["scene|linear"].astype(np.float64)[:, day] for f in files])

    def read(walk: np.ndarray, iid: np.ndarray) -> dict[str, float]:
        noise = rs.split_noise(walk, labels, second=iid)
        library = rs.count_once_test(noise)
        floored = rs.count_once_test(replace(noise, spread=tuple(noise.truth.tolist())))
        return {
            "points": 100 * noise.delta, "lo": 100 * library["lo"], "hi": 100 * library["hi"],
            "p_count_once": library["p"],
            "p_count_once_as_check_natural_loss": floored["p"],
            "p_permutation": _perm_p(rs.scores(walk, labels), rs.scores(iid, labels)),
        }  # fmt: skip

    out: dict[str, Any] = {}
    for step in STEPS:
        walk, iid = rows("walk", range(1, 6), step), rows("iid", range(6, 16), step)
        single = [read(walk[:, f], iid[:, f])["points"] for f in range(walk.shape[1])]
        out[step] = {
            "one_fit": read(walk[:, 0], iid[:, 0]),
            "range_over_10_fits": [min(single[:10]), max(single[:10])],
            "range_over_25_fits": [min(single), max(single)],
            "10_fits": read(walk[:, :10].mean(axis=1), iid[:, :10].mean(axis=1)),
            "25_fits": read(walk.mean(axis=1), iid.mean(axis=1)),
        }
    return out


def analyze_version(version: str, more: tuple[str, ...]) -> dict[str, Any]:
    """The page's two modes on one version, slimmed to what the page quotes."""
    report = q1.analyze(config_of(version, "analyze", *more))
    confidence = q1.analyze(config_of(version, "confidence", *more))
    linear = report["verdict"]["linear"]
    return {
        "rule": {how: three(linear["averages"][how]) for how in ("joint", "count_once", "pooled")},
        "verdict": linear["by_the_rule"],
        "verdict_counting_once": linear["counting_once"],
        "by_arm_and_task": {k: three(v["joint"]) for k, v in linear["by_arm_and_task"].items()},
        "other_averages": {k: three(v["joint"]) for k, v in report["averages"]["linear"].items()},
        "natural_loss_all_iid_drives_first_fit": report["natural_loss"],
        "confidence": {
            how: {
                over: {h: three(v[over][h]) for h in ("joint", "count_once")} for over in ("deciding", "all_four_arms")
            }
            for how, v in confidence["averages"].items()
        },
        "log_loss_levels": {
            a: {t: {k: e[k] for k in ("log_loss_of_a_guess", "temperature", "log_loss")} for t, e in by.items()}
            for a, by in confidence["arms"].items()
        },
        "sensitivity_of_accuracy": {  # damage over detectable effect: four doses on the gain, then on walk minus IID
            f"{a}|{t}": {how: e["sensitivity"][how]["accuracy"] for how in ("as_read|one_fit", "as_read|all_fits")}
            for a, by in confidence["arms"].items()
            for t, e in by.items()
        },
        "smallest_dose_detected_by_accuracy": {
            f"{a}|{key}": block["walk_minus_iid"]["accuracy"]["smallest_detected"]
            for a, arm in report["arms"].items()
            for key, block in arm["restated"].items()
            if key.endswith("|linear|pooled")
        },
        "damage_read_as_a_gain": [
            {"arm": a, "read": key, "dose": dose, "score": score, "accuracy_points_lost": 100 * signal["accuracy"]}
            for a, arm in report["arms"].items()
            for key, block in arm["cells"].items()
            if key.endswith("|linear|pooled")
            for dose, signal in block["signal"].items()
            for score in ("brier", "log_loss")
            if dose.startswith("noise") and signal["accuracy"] > 0 > signal[score]
        ],
        "tracked": report["checks"],
    }


def main() -> None:
    """Build the versions, or analyze them."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("mirror", "analyze"))
    parser.add_argument("--versions", nargs="*", default=list(VERSIONS))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--mean-only", action="store_true", help="leave the class token out (while its fits run)")
    parser.add_argument("--out", type=Path, default=HERE / "tuned_q1.json")
    args = parser.parse_args()
    if args.step == "mirror":
        jobs = list(itertools.product(args.versions, (*ARMS, "mae_je_iid_mid")))
        with ProcessPoolExecutor(args.workers) as pool:
            for done in pool.map(mirror_arm, jobs):
                print("MIRROR", done, flush=True)
        return
    out: dict[str, Any] = {
        "what": "P1.3.1's Question 1 on the linear rung, at C = 1 and at each encoder's own C, on 10 and 25 probe fits",
        "units": "sensitivities relative to accuracy; contrasts and detectable effects in points of balanced accuracy",
    }
    more = ("~readouts.cls",) if args.mean_only else ()
    out["score"] = {v: analyze_version(v, more) for v in args.versions}
    with ProcessPoolExecutor(args.workers) as pool:
        averaged = {v: pool.submit(averaged_fits, v) for v in args.versions}
        fits = {v: pool.submit(detectable, v) for v in args.versions if v.endswith("_25")}
        natural = {v: pool.submit(natural_loss, k) for v, k in (("c1", "fixed"), ("tuned", "tuned"))}
        out["averaged_fits"] = {v: f.result() for v, f in averaged.items()}
        out["fits"] = {v: f.result() for v, f in fits.items()}
        out["natural_loss"] = {v: f.result() for v, f in natural.items()}
    args.out.write_text(json.dumps(_finite(out), indent=1, default=float, allow_nan=False) + "\n")
    print("wrote", args.out)


if __name__ == "__main__":
    main()
