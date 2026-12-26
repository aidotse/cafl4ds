"""P1.3.1, Question 1 — does scoring each image continuously let the referee detect smaller effects than right/wrong?

The rule is in ``docs/experiments/phase1/P1.3/P1.3.1.md``, the method in :mod:`cafl4ds.score_sensitivity`. Reads the
frozen rungs' saved per-image correctness and probabilities (ten probe fits per encoder), and trains nothing.

``mode=analyze`` writes ``q1.json`` and ``cells.csv`` (one row per arm, task, rung, readout, slice, contrast and dose):

* ``verdict`` — per rung, the deciding averages with their joint-redraw intervals, the rule's steps and its answer.
  ``count_once`` beside each is the interval that counts every source of chance once, and the answer it would give;
* ``averages`` — the same average over other cells and other redraws: where the verdict holds and where it does not;
* ``arms`` — every cell: signals, detectable effects, sensitivities, and the healthy contrasts as each score reads them;
* ``restated`` — each score's smallest detected dose in accuracy points, and the accuracy loss it detects as well as
  accuracy detects its own limit;
* ``fits`` — the noise the choice of probe-fit subsample adds to each contrast, and the fits needed;
* ``checks`` — the accuracy path against P1.3.0's and P1.1.4's tracked numbers, and the probabilities' integrity.

Every score is oriented so that higher is better. Accuracy is in 0-1.

``mode=confidence`` was added after the results, and is no part of the rule. It asks why the log-loss reads more than
accuracy: the linear rung's averages again, with each probe's overall confidence rescaled by one temperature
(:func:`cafl4ds.score_sensitivity.rescale_confidence`), and with the ten fits averaged. It writes
``q1_confidence.json``.

``mode=validate`` runs the rule on simulated drives of known truth: how often it adopts a score, and how often its
intervals hold the true ratio.

Example::

    uv run python scripts/analyze_p131_q1.py
    uv run python scripts/analyze_p131_q1.py mode=confidence
    uv run python scripts/analyze_p131_q1.py mode=validate
"""

import csv
import itertools
import json
import math
import sys
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout, without the install

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from cafl4ds import resolution as rs
from cafl4ds import score_sensitivity as ss
from scripts.analyze_adaptation import Ladder, _slice_mask, _slice_ok
from scripts.analyze_reading import _finite

logger.remove()
logger.add(sys.stdout, level="INFO")

REPO = Path(__file__).resolve().parents[1]


def encoder_names(arm: DictConfig, config: DictConfig) -> dict[str, list[str]]:
    """The encoders behind each part of :class:`cafl4ds.score_sensitivity.Reads`, by the reader's names."""
    kinds = ["dose0", *arm.doses, arm.reinit]
    damage = {k: [f"dmg_{k}_s{s}_{config.damage_step}" for s in config.damage_seeds] for k in kinds}
    walks = {c: [f"walk_s{s}_{c}" for s in config.walk_seeds] for c in config.checkpoints}
    return {
        "floor": ["floor"],
        "iid": [f"iid_s{s}_end" for s in config.iid_seeds],
        **{f"walk@{c}": names for c, names in walks.items()},
        **damage,
    }


def load_scores(
    path: Path, names: list[str], key: str, labels: np.ndarray, eps: float
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Every encoder's per-image scores ``[K, fits, N]`` on ``task|rung``, and what checking the probabilities found."""
    out, wrong, untied, gap, clipped, total, off = {}, 0, 0, 0.0, 0, 0, 0.0
    for name in names:
        correct = np.load(path / f"{name}.npz")[key]
        proba = np.load(path / f"{name}.proba.npz")[key].astype(np.float64)
        if correct.shape != proba.shape[:2] or correct.shape[1] != labels.size:
            raise ValueError(f"{path / name}: {key} holds {correct.shape} reads for {labels.size} images.")
        out[name] = ss.image_scores(correct, proba, labels, eps)
        top = np.sort(proba, axis=-1)
        off = max(off, float(np.abs(proba.sum(axis=-1) - 1).max()))
        differs = (proba.argmax(axis=-1) == labels) != (correct > 0.5)
        lead = (top[..., -1] - top[..., -2])[differs]
        wrong += int(differs.sum())
        untied += int((lead > 1e-3).sum())  # float16 is 5e-4 apart just below 1
        gap = max(gap, float(lead.max(initial=0.0)))
        clipped += int((np.take_along_axis(proba, labels[None, :, None].astype(int), axis=-1) < eps).sum())
        total += correct.size
    return out, {
        "reads": total,
        "correct_differs_from_argmax": wrong,
        "of_which_not_tied": untied,
        "largest_lead_where_it_differs": gap,
        "share_clipped": clipped / total,
        "largest_error_of_the_sum": off,
    }


def build_reads(
    scores: dict[str, np.ndarray],
    names: dict[str, list[str]],
    arm: DictConfig,
    labels: np.ndarray,
    frames: np.ndarray,
    fit: int | None,
) -> ss.Reads:
    """One arm's reads at probe fit ``fit`` (``None``: averaged over the fits), the walks at their end."""

    def rows(group: str) -> np.ndarray:
        stacked = np.stack([scores[n] for n in names[group]], axis=1)  # [K, S, fits, N]
        return np.asarray(stacked.mean(axis=2) if fit is None else stacked[:, :, fit])

    return ss.Reads(
        labels=labels,
        frames=frames,
        floor=rows("floor")[:, 0],
        walk=rows("walk@end"),
        iid=rows("iid"),
        twin=rows("dose0"),
        damaged=np.stack([rows(k) for k in (*arm.doses, arm.reinit)], axis=1),
    )


def confidence_arm(name: str, config_yaml: str, root: Path) -> dict[str, Any]:
    """One arm's linear rung as read and with its confidence rescaled, at the rule's fit and over all fits."""
    config = OmegaConf.create(config_yaml)
    arm, rule, n_seeds = config.arms[name], config.rule, int(config.n_seeds)
    path, order = root / name, list(config.arms).index(name)
    ladder, names = Ladder(path), encoder_names(arm, config)
    names = {k: v for k, v in names.items() if k == "walk@end" or not k.startswith("walk@")}
    groups = {k: v for k, v in names.items() if k != arm.reinit}
    sizes = (len(config.damage_seeds), len(config.walk_seeds), len(config.iid_seeds))
    levels: dict[str, Any] = {}
    cells: dict[tuple[str, ...], ss.Cells] = {}
    with threadpool_limits(1):
        images = ss.draw_images(np.random.default_rng([config.seed, 0]), int(config.n_boot), ladder.query.size)
        redraw = ss.draw_arm(np.random.default_rng([config.seed, 1, order]), images, sizes)
        for task in config.tasks:
            key, labels = f"{task}|linear{config.readouts[rule.readout]}", ladder.labels[task].astype(int)
            scores: dict[str, dict[str, np.ndarray]] = {"as_read": {}, "rescaled": {}}
            temperature = {}
            for encoder in {n for group in names.values() for n in group}:
                correct = np.load(path / f"{encoder}.npz")[key]
                proba = np.load(path / f"{encoder}.proba.npz")[key].astype(np.float64)
                rescaled, temperature[encoder] = ss.rescale_confidence(proba, labels)
                for how, p in (("as_read", proba), ("rescaled", rescaled)):
                    scores[how][encoder] = ss.image_scores(correct, p, labels, float(config.eps))
            fit = int(rule.fit)
            levels[task] = {
                "log_loss_of_a_guess": math.log(np.unique(labels).size),
                "temperature": {g: float(np.mean([temperature[n][fit] for n in v])) for g, v in groups.items()},
                "log_loss": {
                    how: {
                        g: float(
                            np.mean([-rs.scores(by[n][ss.SCORES.index("log_loss"), fit][None], labels) for n in v])
                        )
                        for g, v in groups.items()
                    }
                    for how, by in scores.items()
                },
                "sensitivity": {},
            }
            for (how, by), (fits, at) in itertools.product(scores.items(), (("one_fit", fit), ("all_fits", None))):
                reads = build_reads(by, names, arm, labels, ladder.pos[task], at).doses(list(range(len(arm.doses))))
                found = ss.sensitivity_cells(reads, redraw, n_seeds)
                cells[name, task, how, fits] = found
                levels[task]["sensitivity"][f"{how}|{fits}"] = _by_score(found.point.tolist())
    return {"levels": levels, "cells": cells}


def confidence(found: dict[str, Any], config: DictConfig) -> dict[str, Any]:
    """The linear rung's averages as read and rescaled, over the deciding arms, all four, and each arm and task."""
    cells = {k: c for v in found.values() for k, c in v["cells"].items()}
    total, two = len(next(iter(config.arms.values())).doses), int(config.rule.doses)
    out: dict[str, Any] = {"arms": {k: v["levels"] for k, v in found.items()}, "averages": {}}
    for how, fits in itertools.product(("as_read", "rescaled"), ("one_fit", "all_fits")):

        def keys(arms: Iterable[str], how: str = how, fits: str = fits) -> list[tuple[str, ...]]:
            return [(a, t, how, fits) for a in arms for t in config.tasks]

        out["averages"][f"{how}|{fits}"] = {
            "deciding": average(cells, keys(config.rule.arms), total, two, config),
            "all_four_arms": average(cells, keys(config.arms), total, two, config),
            "all_four_arms_and_doses": average(cells, keys(config.arms), total, total, config),
            "by_arm_and_task": {f"{k[0]}|{k[1]}": average(cells, [k], total, two, config) for k in keys(config.arms)},
            "by_arm_and_task_all_doses": {
                f"{k[0]}|{k[1]}": average(cells, [k], total, total, config) for k in keys(config.arms)
            },
        }
    return out


def _by_score(values: Iterable[Any]) -> dict[str, Any]:
    return dict(zip(ss.SCORES, values, strict=True))


def _point_ratios(reads: ss.Reads, n_seeds: int, doses: int) -> np.ndarray:
    """Sensitivities ``[K, contrast × dose]`` on the ``doses`` smallest doses, without redraws."""
    kept = reads.doses(list(range(doses)))
    return ss.cells_of(ss.signals(kept), np.log(ss.detectable(kept, n_seeds)))


def read_cell(reads: ss.Reads, cells: ss.Cells, doses: list[str], config: DictConfig) -> dict[str, Any]:
    """One cell block of the report: every dose and contrast of one arm, task, rung, readout and slice."""
    n_seeds, level = int(config.n_seeds), float(config.level)
    signal, mdd = ss.signals(reads), ss.detectable(reads, n_seeds)
    per_seed = np.stack(
        [[rs.scores(x, reads.labels) for x in by_dose] for by_dose in reads.twin[:, None] - reads.damaged]
    )
    out: dict[str, Any] = {
        "n_images": int(reads.labels.size),
        "signal": {d: _by_score(signal[:, i]) for i, d in enumerate(doses)},
        "signal_per_seed": {d: _by_score(per_seed[:, i].tolist()) for i, d in enumerate(doses)},
        "contrasts": {},
    }
    for c, contrast in enumerate(ss.CONTRASTS):
        relative, noise = {}, ss.contrast_noise(reads, contrast)
        n = (n_seeds,) * len(noise[0].flips)
        for i, dose in enumerate(doses):
            cell = cells.pick([c * len(doses) + i])
            relative[dose] = {s: ss.average_ratio(cell, k, level=level) for k, s in enumerate(ss.SCORES) if k}
        out["contrasts"][contrast] = {
            "detectable": _by_score(mdd[:, c]),
            "observed": _by_score([rs.count_once_test(x) for x in noise]),
            "seeds_share_of_noise": _by_score([x.seeds_part(n) / (x.frames_part(n) + x.seeds_part(n)) for x in noise]),
            "sensitivity": {d: _by_score(signal[:, i] / mdd[:, c]) for i, d in enumerate(doses)},
            "relative_sensitivity": relative,
        }
    return out


def restate(block: dict[str, Any], doses: list[str]) -> dict[str, Any]:
    """Per contrast and score, the smallest detected dose in accuracy points, and the accuracy loss it detects.

    ``equivalent_loss`` is accuracy's own detectable effect over the score's relative sensitivity at each dose: the
    accuracy loss the score detects as well as accuracy detects its limit. ``None`` where accuracy reads no loss.
    """
    out: dict[str, Any] = {}
    for contrast, entry in block["contrasts"].items():
        accuracy = entry["detectable"]["accuracy"]
        out[contrast] = {}
        for score in ss.SCORES:
            sizes = [entry["sensitivity"][d][score] for d in doses]
            found = next((d for d, x in zip(doses, sizes, strict=True) if x >= 1), None)
            first = doses.index(found) if found else len(doses)
            out[contrast][score] = {
                "smallest_detected": found,
                "accuracy_loss": block["signal"][found]["accuracy"] if found else None,
                "missed_above_it": [d for d, x in zip(doses[first:], sizes[first:], strict=True) if x < 1],
                "equivalent_loss": {
                    d: accuracy * entry["sensitivity"][d]["accuracy"] / x
                    if x > 0 and entry["sensitivity"][d]["accuracy"] > 0
                    else None
                    for d, x in zip(doses, sizes, strict=True)
                },
            }
    return out


def read_fits(
    scores: dict[str, np.ndarray], names: dict[str, list[str]], labels: np.ndarray, config: DictConfig
) -> dict[str, Any]:
    """Per contrast and score, what the choice of probe-fit subsample adds, and the fits the rule asks for."""
    n_seeds, tolerance = int(config.n_seeds), float(config.rule.fit_tolerance)
    walk, iid, floor = (np.stack([scores[n] for n in names[g]], axis=1) for g in ("walk@end", "iid", "floor"))
    out: dict[str, Any] = {}
    for contrast in ss.CONTRASTS:
        gain = contrast == "gain"
        out[contrast] = {}
        for k, score in enumerate(ss.SCORES):
            noise = ss.fit_noise(walk[k], (floor if gain else iid)[k], labels, gain=gain)
            one, limit = noise.at(1), noise.limit
            n = (n_seeds,) * len(limit.flips)
            out[contrast][score] = {
                "sd_shift": math.sqrt(noise.shift),
                "sd_across_fits": float(noise.deltas.std(ddof=1)),
                "delta_per_fit": noise.deltas.tolist(),
                "variance_share_of_shift": noise.shift / (one.frames_part(n) + one.seeds_part(n)),
                "detectable": {
                    "counted_today": noise.detectable(1, n_seeds, with_shift=False),
                    "one_fit": noise.detectable(1, n_seeds),
                    "ten_fits": noise.detectable(10, n_seeds),
                    "without_the_noise": noise.detectable(np.inf, n_seeds, with_shift=False),
                },
                "fits_needed": {
                    against: noise.fits_needed(n_seeds, tolerance, against=against) for against in ("shift", "all")
                },
            }
    return out


def analyze_arm(name: str, config_yaml: str, root: Path) -> dict[str, Any]:  # noqa: C901
    """One arm's report and the cells its averages need (runs in its own process)."""
    config = OmegaConf.create(config_yaml)
    arm, rule, n_seeds = config.arms[name], config.rule, int(config.n_seeds)
    path = root / name
    ladder, names = Ladder(path), encoder_names(arm, config)
    doses, two = [*arm.doses, arm.reinit], int(rule.doses)
    order = list(config.arms).index(name)
    sizes = (len(config.damage_seeds), len(config.walk_seeds), len(config.iid_seeds))
    report: dict[str, Any] = {k: {} for k in ("cells", "restated", "fits", "checks", "per_fit", "detectable_elsewhere")}
    cells: dict[tuple[str, ...], ss.Cells] = {}
    with threadpool_limits(1):
        # the images' redraw is every arm's (they read the same val frames), the drives' is the arm's own
        images = ss.draw_images(np.random.default_rng([config.seed, 0]), int(config.n_boot), ladder.query.size)
        redraw = ss.draw_arm(np.random.default_rng([config.seed, 1, order]), images, sizes)
        others = {
            "all_drives_each_time": ss.draw_arm(
                np.random.default_rng([config.seed, 1, order]), images, sizes, one_fewer=False
            ),
            "damaged_seeds_follow_their_walks": replace(redraw, damaged=ss.couple_damaged(redraw.walk, sizes[0])),
        }
        for task, rung, (readout, suffix) in itertools.product(config.tasks, config.rungs, config.readouts.items()):
            key, labels = f"{task}|{rung}{suffix}", ladder.labels[task].astype(int)
            every = [n for group in names.values() for n in group]
            scores, report["checks"][key] = load_scores(path, every, key, labels, float(config.eps))
            whole = build_reads(scores, names, arm, labels, ladder.pos[task], int(rule.fit))
            for slice_name, spec in config.slices.items():
                keep = _slice_mask(ladder, task, str(spec))
                if not _slice_ok(labels, keep, np.unique(labels), int(config.min_per_class)):
                    continue
                reads = whole.keep(keep)
                headline = readout == rule.readout and slice_name == rule.slice
                found = ss.sensitivity_cells(reads, redraw, n_seeds, apart=headline)
                cells[name, task, rung, readout, slice_name] = found
                block = read_cell(reads, found, doses, config)
                report["cells"][f"{key}|{slice_name}"] = block
                report["restated"][f"{key}|{slice_name}"] = restate(block, list(arm.doses))
                if not headline:
                    continue
                for how, other in others.items():
                    cells[name, task, rung, how] = ss.sensitivity_cells(reads, other, n_seeds, apart=False)
                report["fits"][key] = read_fits(scores, names, labels, config)
                by_fit = [
                    _point_ratios(build_reads(scores, names, arm, labels, reads.frames, f), n_seeds, two)
                    for f in (*range(scores["floor"].shape[1]), None)
                ]
                report["per_fit"][key] = np.stack(by_fit).tolist()  # the last one: every fit averaged
                report["detectable_elsewhere"][key] = {
                    f"gain@{c}": _by_score(
                        ss.detectable(replace(reads, walk=_at_fit(scores, names[f"walk@{c}"], rule.fit)), n_seeds)[:, 0]
                    )
                    for c in config.checkpoints
                } | {
                    # drives that share no seed with the damage
                    "gain_iid_other_seeds": _by_score(
                        ss.detectable(replace(reads, walk=reads.iid[:, len(config.damage_seeds) :]), n_seeds)[:, 0]
                    )
                }
    logger.info(f"{name}: {len(report['cells'])} blocks read")
    return {"report": report, "cells": cells}


def _at_fit(scores: dict[str, np.ndarray], names: list[str], fit: int) -> np.ndarray:
    return np.stack([scores[n][:, fit] for n in names], axis=1)


def _smallest(cells: ss.Cells, doses: int, total: int, contrasts: tuple[int, ...] = (0, 1)) -> ss.Cells:
    """The cells of the ``doses`` smallest doses on ``contrasts`` (a block holds ``total`` doses per contrast)."""
    return cells.pick([c * total + d for c in contrasts for d in range(doses)])


def average(
    cells: dict[tuple[str, ...], ss.Cells],
    keys: list[tuple[str, ...]],
    total: int,
    doses: int,
    config: DictConfig,
    contrasts: tuple[int, ...] = (0, 1),
) -> dict[str, Any]:
    """The rule's average over the cells of ``keys``, with both intervals where the redraws allow both, and pooled."""
    level = float(config.level)
    joined = ss.Cells.join([_smallest(cells[k], doses, total, contrasts) for k in keys if k in cells])
    out: dict[str, Any] = {"joint": ss.compare_scores(joined, level=level)}
    df = len({k[0] for k in keys}) * (len(config.damage_seeds) - 1)
    pairs = {"brier": (1, 0), "log_loss": (2, 0), "log_loss_over_brier": (2, 1)}
    if joined.apart is not None:
        out["count_once"] = {s: ss.count_once_ratio(joined, a, b, df=df, level=level) for s, (a, b) in pairs.items()}
    out["pooled"] = {s: ss.pooled_ratio(joined, a, b, level=level) for s, (a, b) in pairs.items()}
    return out


def natural_loss(arms: dict[str, Any], config: DictConfig) -> dict[str, Any]:
    """Walk minus IID as each score reads it on the loss P1.1.4 confirmed without injection."""
    at = config.rule.natural
    suffix = config.readouts[config.rule.readout]
    block = arms[at.arm]["cells"][f"{at.task}|{at.rung}{suffix}|{at.slice}"]
    return dict(block["contrasts"]["walk_minus_iid"]["observed"])


def conclude(arms: dict[str, Any], cells: dict[tuple[str, ...], ss.Cells], config: DictConfig) -> dict[str, Any]:
    """The verdict per rung by the rule, and the average over other cells and redraws."""
    rule, natural = config.rule, natural_loss(arms, config)
    deltas = {s: e["delta"] for s, e in natural.items()}
    total = len(next(iter(config.arms.values())).doses) + 1  # the doses and the re-init
    out: dict[str, Any] = {"natural_loss": natural, "verdict": {}, "averages": {}, "per_fit": {}}
    for rung in config.rungs:

        def keys(
            chosen: list[str], readout: str = str(rule.readout), at: str = str(rule.slice), rung: str = str(rung)
        ) -> list[tuple[str, ...]]:
            return [(a, t, rung, readout, at) for a in chosen for t in config.tasks]

        two, deciding, every = int(rule.doses), list(rule.arms), list(config.arms)
        averages = average(cells, keys(deciding), total, two, config)
        by_task = {f"{k[0]}|{k[1]}": average(cells, [k], total, two, config) for k in keys(every)}
        out["verdict"][rung] = {
            "averages": averages,
            "by_arm_and_task": by_task,
            "by_the_rule": ss.decide(
                averages["joint"], {k: v["joint"] for k, v in by_task.items()}, deltas, adopt_at=float(rule.adopt_at)
            ),
            "counting_once": ss.decide(
                averages["count_once"],
                {k: v["count_once"] for k, v in by_task.items()},
                deltas,
                adopt_at=float(rule.adopt_at),
            ),
            "pooled": ss.decide(
                averages["pooled"], {k: v["pooled"] for k, v in by_task.items()}, deltas, adopt_at=float(rule.adopt_at)
            ),
        }
        out["averages"][rung] = {
            "gain_only": average(cells, keys(deciding), total, two, config, (0,)),
            "walk_minus_iid_only": average(cells, keys(deciding), total, two, config, (1,)),
            "all_four_doses": average(cells, keys(deciding), total, total - 1, config),
            "other_two_arms": average(cells, keys([a for a in every if a not in deciding]), total, two, config),
            "all_four_arms": average(cells, keys(every), total, two, config),
            **{
                f"readout_{r}": average(cells, keys(deciding, readout=r), total, two, config)
                for r in config.readouts
                if r != rule.readout
            },
            **{
                f"slice_{s}": average(cells, keys(deciding, at=s), total, two, config)
                for s in config.slices
                if s != rule.slice
            },
            **{
                how: average(cells, [(a, t, rung, how) for a in deciding for t in config.tasks], total, two, config)
                for how in ("all_drives_each_time", "damaged_seeds_follow_their_walks")
            },
        }
        suffix = config.readouts[rule.readout]
        points = np.concatenate(
            [np.asarray(arms[a]["per_fit"][f"{t}|{rung}{suffix}"]) for a in deciding for t in config.tasks], axis=-1
        )  # [fits + 1, K, cell]
        out["per_fit"][rung] = [
            {s: ss.average_ratio(ss.Cells(p, p[None]), k)["average"] for k, s in enumerate(ss.SCORES) if k}
            for p in points
        ]
    return out


def fits_summary(arms: dict[str, Any], config: DictConfig) -> dict[str, Any]:
    """The fits needed over the deciding cells: the most any cell asks for, and the median."""
    out: dict[str, Any] = {}
    suffix = config.readouts[config.rule.readout]
    for rung, score, against in itertools.product(config.rungs, ss.SCORES, ("shift", "all")):
        needed = {  # inf: more than the search allows
            f"{a}|{t}|{c}": arms[a]["fits"][f"{t}|{rung}{suffix}"][c][score]["fits_needed"][against] or math.inf
            for a in config.rule.arms
            for t in config.tasks
            for c in ss.CONTRASTS
        }
        out.setdefault(rung, {}).setdefault(score, {})[against] = {
            "most": max(needed.values()),
            "median": float(np.median(list(needed.values()))),
            "by_cell": needed,
        }
    return out


def _spread(differences: dict[str, float]) -> dict[str, Any]:
    worst = max(differences, key=lambda k: abs(differences[k]))
    sizes = np.abs(list(differences.values()))
    return {
        "compared": len(differences),
        "median": float(np.median(sizes)),
        "largest": differences[worst],
        "at": worst,
    }


def check_tracked(arms: dict[str, Any], config: DictConfig) -> dict[str, Any]:
    """The accuracy path at the rule's fit against the tracked numbers, in points (relative for detectable effects)."""
    baseline = json.loads((REPO / config.tracked.baseline).read_text(encoding="utf-8"))["arms"]
    damage = json.loads((REPO / config.tracked.damage).read_text(encoding="utf-8"))
    mdd, delta, lost, lost_seed = {}, {}, {}, {}
    for name, arm in arms.items():
        for task, rung in itertools.product(config.tasks, config.rungs):
            for slice_name, contrast in itertools.product(config.slices, ss.CONTRASTS):
                key = f"{contrast}|{task}|{rung}|{slice_name}"
                block = arm["cells"].get(f"{task}|{rung}|{slice_name}")
                if block is None or key not in baseline[name]["referee"]:
                    continue
                entry, old = block["contrasts"][contrast], baseline[name]["referee"][key]
                new = entry["detectable"]["accuracy"]
                mdd[f"{name}|{key}"] = new / old["at"][str(config.n_seeds)]["mdd"] - 1
                delta[f"{name}|{key}"] = 100 * (entry["observed"]["accuracy"]["delta"] - old["observed"]["delta"])
            block = arm["cells"][f"{task}|{rung}|{config.rule.slice}"]
            for dose, signal in block["signal"].items():
                old = damage[name]["referee"]["damage"][dose][f"{task}|{rung}"][str(config.damage_step)]
                lost[f"{name}|{task}|{rung}|{dose}"] = -100 * signal["accuracy"] - old["mean"]
                for s, (a, b) in enumerate(
                    zip(block["signal_per_seed"][dose]["accuracy"], old["per_seed"], strict=True), start=1
                ):
                    lost_seed[f"{name}|{task}|{rung}|{dose}|s{s}"] = -100 * a - b
    return {
        "detectable_effect_relative": _spread(mdd),
        "observed_contrast_points": _spread(delta),
        "damage_points": _spread(lost),
        "damage_points_per_seed": _spread(lost_seed),
    }


def write_cells(arms: dict[str, Any], out: Path) -> None:
    """The per-cell table: one row per arm, task, rung, readout, slice, contrast and dose. Accuracy in points."""
    header = ["arm", "task", "rung", "readout", "slice", "contrast", "dose", "n_images"]
    header += [f"{what}_{s}" for what in ("signal", "detectable", "sensitivity") for s in ss.SCORES]
    header += [f"relative_{s}{end}" for s in ss.SCORES[1:] for end in ("", "_lo", "_hi")]
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for name, arm in arms.items():
            for key, block in arm["cells"].items():
                task, rung, slice_name = key.split("|")
                rung, _, readout = rung.partition("@")
                for contrast, entry in block["contrasts"].items():
                    for dose, signal in block["signal"].items():
                        row = [name, task, rung, readout or "mean", slice_name, contrast, dose, block["n_images"]]
                        numbers = [signal[s] * (100 if s == "accuracy" else 1) for s in ss.SCORES]
                        numbers += [entry["detectable"][s] * (100 if s == "accuracy" else 1) for s in ss.SCORES]
                        numbers += [entry["sensitivity"][dose][s] for s in ss.SCORES]
                        for s in ss.SCORES[1:]:
                            numbers += [entry["relative_sensitivity"][dose][s][k] for k in ("average", "lo", "hi")]
                        writer.writerow(row + ["" if x is None else f"{x:.5g}" for x in numbers])


def _show(entry: dict[str, Any]) -> str:
    if entry["average"] is None:
        return "undefined" + (f" ({entry['lo']:.2f}-{entry['hi']:.2f})" if entry["lo"] is not None else "")
    return f"{entry['average']:.3f} ({entry['lo']:.3f}-{entry['hi']:.3f})"


def log_summary(report: dict[str, Any]) -> None:
    """The verdict and the averages, one line each."""
    for rung, entry in report["verdict"].items():
        lines = [f"[{rung}] rule: {entry['by_the_rule']['verdict']} ({entry['by_the_rule']['candidate']})"]
        if not all(entry["by_the_rule"]["averages_exist"].values()):
            lines.append("  the rule's average does not exist here: accuracy reads some damage as a gain")
        lines.append(f"  counting once: {entry['counting_once']['verdict']} ({entry['counting_once']['candidate']})")
        for how in ("joint", "count_once", "pooled"):
            shown = ", ".join(f"{s} {_show(e)}" for s, e in entry["averages"][how].items())
            lines.append(f"  deciding average, {how}: {shown}")
        for what, averages in (entry["by_arm_and_task"] | report["averages"][rung]).items():
            lines.append(f"  {what}: " + ", ".join(f"{s} {_show(averages['joint'][s])}" for s in ss.SCORES[1:]))
        logger.info("\n".join(lines))
    logger.info(f"natural loss: { {s: (e['delta'], e['p']) for s, e in report['natural_loss'].items()} }")
    logger.info(f"tracked numbers: {report['checks']}")


def simulate_case(job: tuple[int, dict[str, Any], dict[str, Any], int, float]) -> dict[str, Any]:
    """One simulated case put through the real code: adoption, the intervals' coverage, and the estimate's error."""
    index, case, v, n_seeds, adopt_at = job
    rng = np.random.default_rng([index, 7])
    tasks = [
        ss.Simulated(
            tuple(v["per_class"][t]),
            tuple(v["doses"][t]),
            sharpness_sd=case["calibration_sd"],
            **{k: case[k] for k in ("kind", "drive_sd", "flip_sd")},
        )
        for t in v["per_class"]
    ]
    n_images = max(sum(t.per_class) for t in tasks)
    with threadpool_limits(1):
        pairs = {"brier": (1, 0), "log_loss": (2, 0), "log_loss_over_brier": (2, 1)}
        truths = [
            np.log(np.concatenate([ss.true_sensitivity(t, n_seeds, seed=k) for t in tasks], axis=1)) for k in range(8)
        ]  # one is good to about 2%
        true_log = {
            s: 0.0 if case["kind"] == "equal" else float(np.mean([(x[a] - x[b]).mean() for x in truths]))
            for s, (a, b) in pairs.items()
        }
        runs: list[dict[str, Any]] = []
        for _ in range(int(v["n_sims"])):
            images, parts = ss.draw_images(rng, int(v["n_boot"]), n_images), []
            for _arm in range(2):
                redraw = ss.draw_arm(rng, images, (3, 5, 15))
                for t in tasks:
                    frames = np.sort(rng.permutation(n_images)[: sum(t.per_class)])
                    parts.append(ss.sensitivity_cells(ss.simulate_reads(rng, t, frames), redraw, n_seeds))
            cells = ss.Cells.join(parts)
            runs.append(
                {
                    "joint": ss.compare_scores(cells),
                    "count_once": {s: ss.count_once_ratio(cells, a, b, df=4) for s, (a, b) in pairs.items()},
                }
            )
    out: dict[str, Any] = {"case": case, "true_ratio": {s: math.exp(x) for s, x in true_log.items()}, "sims": len(runs)}
    estimates = np.array([[r["joint"][s]["average"] or np.nan for s in ss.SCORES[1:]] for r in runs])
    out["mean_estimate"] = dict(zip(ss.SCORES[1:], np.exp(np.nanmean(np.log(estimates), axis=0)).tolist(), strict=True))
    out["undefined"] = float(np.isnan(estimates).any(axis=1).mean())
    for how in ("joint", "count_once"):
        defined = [r[how] for r in runs if r["joint"]["brier"]["average"] and r["joint"]["log_loss"]["average"]]
        ends = {s: np.array([[r[s]["lo"], r[s]["hi"]] for r in defined], dtype=float) for s in ss.SCORES[1:]}
        natural = {"accuracy": -1.0, "brier": -1.0, "log_loss": -1.0}
        verdicts = [ss.decide(r, {}, natural, adopt_at=adopt_at) for r in defined]
        out[how] = {
            "covers": {
                s: float(np.mean((e[:, 0] <= math.exp(true_log[s])) & (math.exp(true_log[s]) <= e[:, 1])))
                for s, e in ends.items()
            },
            "true_ratio_below_the_interval": {
                s: float(np.mean(e[:, 0] > math.exp(true_log[s]))) for s, e in ends.items()
            },
            "adopts": {s: float(np.mean([d["passes"][s] for d in verdicts])) for s in ss.SCORES[1:]},  # type: ignore[index]
            "adopts_either": float(np.mean([d["candidate"] is not None for d in verdicts])),
        }
    return out


def analyze(config: DictConfig) -> dict[str, Any]:
    """Build the report for ``config.mode`` (Hydra-free core)."""
    config = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    config_yaml = OmegaConf.to_yaml(config)
    out = Path(to_absolute_path(str(config.out)))
    with ProcessPoolExecutor(int(config.workers)) as pool:
        if config.mode == "analyze":
            names, root = [str(a) for a in config.arms], Path(to_absolute_path(str(config.reads)))
            parts = pool.map(analyze_arm, names, [config_yaml] * len(names), [root] * len(names))
            found = dict(zip(names, parts, strict=True))
            arms = {k: v["report"] for k, v in found.items()}
            cells = {k: c for v in found.values() for k, c in v["cells"].items()}
            report = {
                "units": "accuracy 0-1; Brier and log-loss negated, so higher is better on every score",
                "settings": OmegaConf.to_container(config),
                **conclude(arms, cells, config),
                "fits": fits_summary(arms, config),
                "checks": check_tracked(arms, config),
                "arms": arms,
            }
            log_summary(report)
        elif config.mode == "confidence":
            names, root = [str(a) for a in config.arms], Path(to_absolute_path(str(config.reads)))
            parts = pool.map(confidence_arm, names, [config_yaml] * len(names), [root] * len(names))
            report = confidence(dict(zip(names, parts, strict=True)), config)
            for what, averages in report["averages"].items():
                for over in ("deciding", "all_four_arms", "all_four_arms_and_doses"):
                    for how in ("joint", "count_once", "pooled"):
                        shown = ", ".join(f"{s} {_show(averages[over][how][s])}" for s in ss.SCORES[1:])
                        logger.info(f"{what}, {over}, {how}: {shown}")
        elif config.mode == "validate":
            v: Any = OmegaConf.to_container(config.validate)
            jobs = [(i, c, v, int(config.n_seeds), float(config.rule.adopt_at)) for i, c in enumerate(v["cases"])]
            report = {"simulated": list(pool.map(simulate_case, jobs))}
            for c in report["simulated"]:
                logger.info(json.dumps(c))
        else:
            raise ValueError(f"unknown mode {config.mode!r}.")
    out.mkdir(parents=True, exist_ok=True)
    target = out / ("q1.json" if config.mode == "analyze" else f"q1_{config.mode}.json")
    target.write_text(json.dumps(_finite(report), indent=1, default=float, allow_nan=False) + "\n", encoding="utf-8")
    if config.mode == "analyze":
        write_cells(report["arms"], out / "cells.csv")
    logger.info(f"wrote {target}")
    return report


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="analyze_p131_q1")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Run Question 1's analysis or its validation."""
    analyze(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
