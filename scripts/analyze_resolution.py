"""P1.3.0 — the resolution baseline: the smallest effect today's referee and canary can detect.

The referee is P1.2's readout ladder on held-out val frames. The canary is the in-drive probe, logged every 25
steps. Both are read on the two contrasts P1.3 uses most: the *gain* (an arm minus its frozen floor) and *walk minus
IID* (the two stream orders, their seeds independent). Analysis of saved reads only; the method and its three noise
parts are in :mod:`cafl4ds.resolution`.

``mode=baseline`` writes, per arm, ``referee`` and ``canary``, each ``<contrast>|<task>|<rung>|<slice>`` (the gain
also at every saved checkpoint, ``gain@<checkpoint>``), in balanced accuracy (0–1):

* ``observed`` — the contrast, its count-once standard error, p and interval, and the image-and-seed bootstrap's
  interval;
* ``noise`` — one drive's three noise SDs: ``frame`` (shared by every drive), ``flip`` and ``drive``, per arm;
* ``at`` — per seed count: ``mdd`` (the headline: the ``count_once`` test at two-sided α = 0.05, 80% power) with its
  interval, ``mdd_holm`` (the same at Holm's strictest step over the time-of-day slices), ``sd_frames`` and
  ``sd_seeds`` (what more frames shrink, and what only more seeds shrink), ``mdd_standing`` (the rule P1.3
  started from: the bootstrap, and below 5 seeds the seed-level t-test too) with its true false-alarm rate, and
  ``mdd_double`` (P1.1.4's noise, which counts the flips twice, at normal quantiles);
* ``mdd_frames_fixed`` — the same frames every time: the canary's only possible read, given for the referee as well;
* ``draws`` — fine-tune rungs: the noise of the three label draws, which neither frames nor seeds shrink.

``checks`` compares the new image's three seeds with P1.2.5's five, and the IID drives of P1.2.5 with P1.1.4's.

``mode=validate`` measures false alarms and power on simulated drives with known noise, and on real healthy IID
drives split into two groups.

Example::

    uv run python scripts/analyze_resolution.py
    uv run python scripts/analyze_resolution.py mode=validate
"""

import itertools
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # run from a checkout, without the install

import hydra
import numpy as np
from hydra.utils import to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from scipy.stats import f as f_dist
from threadpoolctl import threadpool_limits

from cafl4ds import referee_power as rp
from cafl4ds import resolution as rs
from cafl4ds.adaptation import bootstrap_contrast, bootstrap_delta
from scripts.analyze_adaptation import _slice_mask, _slice_ok
from scripts.analyze_p114 import LadderSet, _last_finite, _load, _seeds
from scripts.analyze_reading import _finite, _matrix

logger.remove()
logger.add(sys.stdout, level="INFO")

CANARY_UNSPLIT = (
    "Only accuracies were logged, on query frames that never change. The seeds' spread holds the drive and the "
    "flips together, and the frames' own share is invisible. The MDD holds for these frames, not for new ones."
)


def gather(
    ladders: LadderSet, prefix: str, seeds: list[int], checkpoint: str, key: str, per_draw: bool = False
) -> tuple[list[int], np.ndarray | None]:
    """The drives of ``prefix`` read at ``checkpoint`` on ``task|rung``: their seeds, and rows ``[S, (D,) N]``."""
    found, rows = [], []
    for seed in seeds:
        for ladder, names in ladders.entries:
            name = f"{prefix}_s{seed - 1 if names == 'index' else seed}_{checkpoint}"
            if ladder.has(name) and (row := ladder.rows([name], key, per_draw)) is not None:
                found.append(seed)
                rows.append(row[0])
                break
    return found, np.stack(rows) if len(rows) >= 2 else None


def floor_row(ladders: LadderSet, key: str, per_draw: bool = False) -> np.ndarray:
    """The arm's frozen floor on ``task|rung``."""
    for ladder, _ in ladders.entries:
        if ladder.has("floor") and (row := ladder.rows(["floor"], key, per_draw)) is not None:
            return np.asarray(row[0])
    raise ValueError(f"no floor read of {key}.")


def at_seeds(noise: rs.Noise, config: DictConfig, *, in_family: bool) -> dict[str, Any]:
    """The contrast's minimum detectable effects at each seed count of the grid (``at`` in the report)."""
    alpha, power = float(config.alpha), float(config.power)
    strict = alpha / len(config.family)
    level = float(config.level)
    out: dict[str, Any] = {}
    for k in config.seed_grid:
        n = (int(k),) * len(noise.flips)
        entry = {
            "mdd": rs.rule_mdd(noise, n, alpha=alpha, power=power),
            "mdd_interval": rs.mdd_interval(noise, n, alpha=alpha, power=power, level=level),
            "mdd_holm": None,
            "mdd_holm_interval": None,
            "sd_frames": math.sqrt(noise.frames_part(n)),
            "sd_seeds": math.sqrt(noise.seeds_part(n)),
            "mdd_standing": rs.rule_mdd(noise, n, alpha=alpha, power=power, rule="standing"),
            "false_alarms_standing": rs.rule_power(noise, 0.0, n, alpha=alpha, rule="standing"),
            "mdd_double": rs.known_noise_mdd(noise.double_counted(n), alpha=alpha, power=power),
            "mdd_frames_fixed": rs.rule_mdd(noise.frames_fixed(), n, alpha=alpha, power=power),
        }
        if in_family:
            entry["mdd_holm"] = rs.rule_mdd(noise, n, alpha=strict, power=power)
            entry["mdd_holm_interval"] = rs.mdd_interval(noise, n, alpha=strict, power=power, level=level)
        out[str(k)] = entry
    return out


def _noise_entry(noise: rs.Noise) -> dict[str, Any]:
    return {
        "sd_frame": math.sqrt(noise.shared),
        "sd_flip": [math.sqrt(v) for v in noise.flips],
        "sd_drive": [math.sqrt(v) for v in noise.drive],
        "sd_scores": [math.sqrt(v) for v in noise.spread],
    }


def _draws_entry(
    noise: rs.Noise, arms: list[np.ndarray], labels: np.ndarray, keep: np.ndarray, config: DictConfig
) -> dict[str, Any]:
    """The label draws' noise on a fine-tune contrast (``arms`` per draw: ``[S, D, N]``, the floor ``[1, D, N]``)."""
    first, second = (a[:, :, keep] for a in arms)
    n_draws, y = first.shape[1], labels[keep]
    var = rs.draw_variance(first, second, y)
    return {
        "n_draws": n_draws,
        "delta_per_draw": rs.scores(first.mean(axis=0) - second.mean(axis=0), y).tolist(),
        "sd_draws": math.sqrt(var),
        "mdd_with_draws": {
            str(k): rs.mdd_with_draws(
                noise, var, n_draws, (int(k),) * len(noise.flips), alpha=float(config.alpha), power=float(config.power)
            )
            for k in config.seed_grid
        },
    }


def read_referee(ladders: LadderSet, arm: DictConfig, config: DictConfig) -> dict[str, Any]:  # noqa: C901
    """Every referee cell of one arm: the gain at each checkpoint, and walk minus IID at the end."""
    out: dict[str, Any] = {}
    main = ladders.ladder
    for task, rung in itertools.product(config.tasks, config.rungs):
        key, labels = f"{task}|{rung}", main.labels[task]
        floor, finetune = floor_row(ladders, key), str(rung).startswith("ft")
        iid_seeds, iid = gather(ladders, "iid", list(arm.iid_seeds), "end", key)
        for checkpoint in config.checkpoints:
            walk_seeds, walk = gather(ladders, "walk", list(arm.walk_seeds), checkpoint, key)
            end = checkpoint == "end"
            for name, spec in config.slices.items():
                keep = _slice_mask(main, task, str(spec))
                if not _slice_ok(labels, keep, np.unique(labels), int(config.min_per_class)):
                    continue
                y = labels[keep]
                for contrast in ("gain", "walk_minus_iid") if end else ("gain",):
                    if walk is None or (contrast == "walk_minus_iid" and iid is None):
                        continue
                    gain = contrast == "gain"
                    first = walk[:, keep]
                    second = None if gain or iid is None else iid[:, keep]
                    noise = rs.split_noise(first, y, floor=floor[keep] if gain else None, second=second)
                    entry: dict[str, Any] = {
                        "seeds": {"walk": walk_seeds} | ({} if gain else {"iid": iid_seeds}),
                        "n_frames": int(keep.sum()),
                        "min_class": int(np.unique(y, return_counts=True)[1].min()),
                        "observed": rs.count_once_test(noise, alpha=float(config.alpha)),
                        "noise": _noise_entry(noise),
                        "at": at_seeds(noise, config, in_family=name in config.family),
                    }
                    if end:
                        n_boot = int(config.n_boot)
                        boot = (
                            bootstrap_delta(first, floor[keep], y, n_boot=n_boot)
                            if second is None
                            else bootstrap_contrast(first, second, y, n_boot=n_boot)
                        )
                        entry["observed"]["bootstrap"] = [boot["lo"], boot["hi"]]
                        entry["scores"] = {"walk": rs.scores(first, y).tolist()} | (
                            {"floor": float(rs.scores(floor[keep][None], y)[0])}
                            if second is None
                            else {"iid": rs.scores(second, y).tolist()}
                        )
                        if second is None:  # P1.1.4's own code on the same contrast, two-sided
                            drawn = rp.change_noise(first, [np.repeat(floor[keep][None], len(first), axis=0)], y)
                            combined = rp.combined_noise(drawn["seed_noise"], drawn["image_noise"])
                            entry["mdd_p114_code"] = rp.mdd(combined, np.ones(1), alpha=float(config.alpha) / 2)["mdd"]
                        else:
                            entry["mdd_as_read"] = rs.rule_mdd(noise, noise.n_seeds, alpha=float(config.alpha))
                    if finetune:
                        arms = [gather(ladders, "walk", list(arm.walk_seeds), checkpoint, key, per_draw=True)[1]]
                        arms.append(
                            floor_row(ladders, key, per_draw=True)[None]
                            if gain
                            else gather(ladders, "iid", list(arm.iid_seeds), "end", key, per_draw=True)[1]
                        )
                        entry["draws"] = _draws_entry(noise, [a for a in arms if a is not None], labels, keep, config)
                    label = contrast if end else f"{contrast}@{checkpoint}"
                    out[f"{label}|{key}|{name}"] = entry
    return out


def _canary_channel(rung: str, name: str) -> str:
    return f"{rung}_acc" + ("" if name == "pooled" else f"_{name}")


def canary_ends(root: Path, dirs: list[str], channel: str, window: int, seeds: list[int] | None = None) -> np.ndarray:
    """Each drive's canary accuracy at its end: the mean of its last ``window`` readings, by seed."""
    matrix = _matrix(_load(root, dirs, seeds), channel, set())
    return np.array([_last_finite(row, window) for row in matrix])


def read_canary(root: Path, arm: DictConfig, config: DictConfig) -> dict[str, Any]:
    """Every canary cell of one arm: the same two contrasts on scene, from the logged accuracies."""
    out: dict[str, Any] = {"frames": CANARY_UNSPLIT}
    dirs = {"walk": list(arm.canary_walk), "iid": list(arm.canary_iid)}
    seeds = {k: _seeds(_load(root, d, None)) for k, d in dirs.items()}
    for (window_name, window), rung, name in itertools.product(
        config.canary.windows.items(), config.canary.rungs, config.slices
    ):
        channel = _canary_channel(rung, name)
        frozen = _matrix(_load(root, [str(arm.canary_floor)], None), channel, set())
        if np.unique(frozen).size != 1:
            raise ValueError(f"{arm.canary_floor}: the frozen canary moved ({channel}).")
        walk, iid = (canary_ends(root, dirs[k], channel, int(window)) for k in ("walk", "iid"))
        for contrast in ("gain", "walk_minus_iid"):
            gain = contrast == "gain"
            noise = rs.scores_noise(walk, floor=float(frozen[0, 0])) if gain else rs.scores_noise(walk, second=iid)
            cells = at_seeds(noise, config, in_family=name in config.family)
            kept = ("mdd", "mdd_interval", "mdd_holm", "mdd_holm_interval")
            out[f"{contrast}|scene|{rung}|{name}|{window_name}"] = {
                "seeds": {"walk": seeds["walk"]} | ({} if gain else {"iid": seeds["iid"]}),
                "observed": rs.count_once_test(noise, alpha=float(config.alpha)),
                "sd_scores": [math.sqrt(v) for v in noise.spread],
                "scores": {"walk": walk.tolist()} | ({"floor": float(frozen[0, 0])} if gain else {"iid": iid.tolist()}),
                "at": {k: {m: e[m] for m in kept} for k, e in cells.items()},
            }
    return out


def spread_ratio(new: dict[str, np.ndarray], old: dict[str, np.ndarray]) -> dict[str, Any]:
    """Between-seed SD of ``new`` over ``old``, per read and over all reads (each value: the drives' scores).

    One read's ratio is given with its 95% F interval. The reads share their drives, so their ratios are not
    independent: the summary (the root of the mean variance ratio's median, in log) is set against every
    relabelling of the pooled drives, each group centred and rescaled for its lost degree of freedom.
    """
    n_new, n_old = (len(next(iter(d.values()))) for d in (new, old))
    per_read = {
        k: float(new[k].std(ddof=1) / old[k].std(ddof=1)) for k in new if old[k].std(ddof=1) > 0 < new[k].std(ddof=1)
    }
    factors = [math.sqrt(1 / f_dist.ppf(q, n_new - 1, n_old - 1)) for q in (0.975, 0.025)]
    outside = [k for k, r in per_read.items() if not factors[0] * r <= 1 <= factors[1] * r]
    centred = np.array(
        [
            np.concatenate([(d[k] - d[k].mean()) * math.sqrt(len(d[k]) / (len(d[k]) - 1)) for d in (new, old)])
            for k in per_read
        ]
    )
    relabelled = []
    for chosen in itertools.combinations(range(n_new + n_old), n_new):
        mask = np.zeros(n_new + n_old, dtype=bool)
        mask[list(chosen)] = True
        a, b = centred[:, mask].std(axis=1, ddof=1), centred[:, ~mask].std(axis=1, ddof=1)
        ok = (a > 0) & (b > 0)
        relabelled.append(float(np.median(np.log(a[ok] / b[ok]))))
    observed = float(np.median(np.log(list(per_read.values()))))
    return {
        "n_new": n_new,
        "n_old": n_old,
        "per_read": per_read,
        "interval_factors": factors,
        "reads": len(per_read),
        "reads_excluding_1": outside,
        "median_ratio": math.exp(observed),
        "relabellings_as_extreme": float(np.mean(np.abs(relabelled) >= abs(observed) - 1e-12)),
        "median_ratio_95_of_relabellings": np.exp(np.quantile(relabelled, [0.025, 0.975])).tolist(),
    }


def detectable_spread_ratio(n_new: int, n_old: int, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """The between-seed SD ratio (above 1) one read's two-sided F test finds with ``power``."""
    critical = f_dist.ppf(1 - alpha / 2, n_new - 1, n_old - 1)
    return float(math.sqrt(critical / f_dist.ppf(1 - power, n_new - 1, n_old - 1)))


def read_checks(root: Path, ladders: LadderSet, arm: DictConfig, config: DictConfig) -> dict[str, Any]:  # noqa: C901
    """Whether the spread carries over: P1.2.5's IID drives against P1.1.4's, and the new image against P1.2.5."""
    main = ladders.ladder
    cells = [
        (f"{t}|{r}", name, main.labels[t], _slice_mask(main, t, str(spec)))
        for t, r, (name, spec) in itertools.product(config.tasks, config.rungs, config.slices.items())
    ]

    def reads(source: LadderSet, prefix: str, seeds: list[int]) -> tuple[dict[str, np.ndarray], dict[str, float]]:
        score, flips = {}, {}
        for key, name, labels, keep in cells:
            found, rows = gather(source, prefix, seeds, "end", key)
            if rows is not None and found == seeds:
                score[f"{key}|{name}"] = rs.scores(rows[:, keep], labels[keep])
                flips[f"{key}|{name}"] = rs.flip_variance(rows[:, keep], labels[keep])
        return score, flips

    def canary(dirs: list[str], seeds: list[int]) -> dict[str, np.ndarray]:
        return {
            f"scene|{rung}|{name}": canary_ends(root, dirs, _canary_channel(rung, name), 1, seeds)
            for rung, name in itertools.product(config.canary.rungs, config.slices)
        }

    out: dict[str, Any] = {}
    # the IID drives of one recipe came in two batches (P1.2.5's, then P1.1.4's): may they be pooled?
    batch = {"p125": [s for s in arm.iid_seeds if s <= 5], "p114": [s for s in arm.iid_seeds if s > 5]}
    if len(arm.canary_iid) == 2:
        first = _seeds(_load(root, [arm.canary_iid[0]], None))
        batch = {"p125": first, "p114": [s for s in arm.iid_seeds if s not in first]}
        old, new = (reads(ladders, "iid", batch[k])[0] for k in ("p125", "p114"))
        shared = sorted(set(old) & set(new))
        tests = {k: rs.count_once_test(rs.scores_noise(old[k], second=new[k])) for k in shared}
        out["iid_batches"] = batch | {
            "gap": {k: t["delta"] for k, t in tests.items()},
            "p_welch": {k: t["p"] for k, t in tests.items()},
            "reads_p_below_0.05": [k for k, t in tests.items() if t["p"] < 0.05],
            "spread": spread_ratio({k: old[k] for k in shared}, {k: new[k] for k in shared}),
        }
    if arm.get("new_image"):
        ni = arm.new_image
        new_ladder = LadderSet(root, [{"dir": str(ni.ladder), "names": "seed"}])
        if not np.array_equal(new_ladder.ladder.query, main.query):
            raise ValueError(f"{ni.ladder} does not share the val query.")
        new, new_flips = reads(new_ladder, "walk", list(ni.seeds))
        old, old_flips = reads(ladders, "walk", list(arm.walk_seeds))
        out["new_image"] = {
            "referee": spread_ratio(new, old),
            "canary": spread_ratio(
                canary([str(ni.canary)], list(ni.seeds)), canary(list(arm.canary_walk), list(arm.walk_seeds))
            ),
            "flip_sd_ratio": {k: math.sqrt(new_flips[k] / old_flips[k]) for k in new},
            "detectable_ratio_one_read": detectable_spread_ratio(len(ni.seeds), len(arm.walk_seeds)),
        }
    return out


def baseline_arm(name: str, config_yaml: str, root: Path) -> dict[str, Any]:
    """One arm's report (runs in its own process)."""
    config = OmegaConf.create(config_yaml)
    arm = config.arms[name]
    with threadpool_limits(1):
        ladders = LadderSet(root, list(arm.ladders))
        return {
            "files": OmegaConf.to_container(arm),
            "referee": read_referee(ladders, arm, config),
            "canary": read_canary(root, arm, config),
            "checks": read_checks(root, ladders, arm, config),
        }


def _rates(noises: list[rs.Noise], rejected_by_bootstrap: list[bool], alpha: float) -> dict[str, float]:
    """The share of simulated contrasts each rule rejects."""
    out = {}
    for rule in ("count_once", "seed_t"):
        hits = [
            abs(x.delta) > float(rs.rule_threshold(x, np.asarray(x.spread), x.n_seeds, alpha, rule)) for x in noises
        ]
        out[rule] = float(np.mean(hits))
    out["bootstrap"] = float(np.mean(rejected_by_bootstrap))
    return out


def simulate_cell(job: tuple[int, float, int, dict[str, Any]]) -> dict[str, Any]:
    """False alarms and power at one noise mix and seed count, on simulated reads put through the real code."""
    arms, drive_sd, k, v = job
    labels = np.repeat(np.arange(len(v["frames_per_class"])), v["frames_per_class"])
    truth = rs.simulated_noise(labels, arms=arms, drive_sd=drive_sd)
    n = (k,) * arms
    mdds = {rule: rs.rule_mdd(truth, n, rule=rule) for rule in ("count_once", "bootstrap")}
    rng = np.random.default_rng([v["seed"], arms, k, int(1e4 * drive_sd)])

    def contrasts(delta: float, count: int, booted: int) -> tuple[list[rs.Noise], list[bool]]:
        noises, rejected = [], []
        for b in range(count):
            drives, floor = rs.simulate_drives(rng, labels, seeds=n, drive_sd=drive_sd, delta=delta)
            second = drives[1] if arms == 2 else None
            noises.append(rs.split_noise(drives[0], labels, floor=floor if arms == 1 else None, second=second))
            if b < booted:
                boot = (
                    bootstrap_delta(drives[0], floor, labels, n_boot=v["n_boot"], seed=b)
                    if second is None
                    else bootstrap_contrast(drives[0], second, labels, n_boot=v["n_boot"], seed=b)
                )
                rejected.append(not boot["lo"] <= 0 <= boot["hi"])
        return noises, rejected

    with threadpool_limits(1):
        null, null_boot = contrasts(0.0, v["n_sims"], v["n_boot_sims"])
        at_count_once, _ = contrasts(mdds["count_once"], v["n_sims"], 0)
        _, at_boot = contrasts(mdds["bootstrap"], v["n_boot_sims"], v["n_boot_sims"])
        intervals = [rs.mdd_interval(x, n, seed=i) for i, x in enumerate(null[: v["n_interval_sims"]])]
    frames, seeds = truth.frames_part(n), truth.seeds_part(n)
    return {
        "contrast": "gain" if arms == 1 else "walk_minus_iid",
        "seeds": k,
        "drive_sd": drive_sd,
        "seeds_share_of_variance": seeds / (frames + seeds),
        "false_alarms": _rates(null, null_boot, 0.05),
        "false_alarms_expected": {
            r: rs.rule_power(truth, 0.0, n, rule=r) for r in ("count_once", "bootstrap", "seed_t")
        },
        "mdd": mdds,
        "power_at_mdd": {
            "count_once": _rates(at_count_once, [False], 0.05)["count_once"],
            "bootstrap": float(np.mean(at_boot)),
        },
        "mdd_interval_covers": float(np.mean([lo <= mdds["count_once"] <= hi for lo, hi in intervals])),
        "mdd_interval_upper_covers": float(np.mean([mdds["count_once"] <= hi for _, hi in intervals])),
        "recovered": {
            "sd_frame": [math.sqrt(truth.shared), math.sqrt(np.mean([x.shared for x in null]))],
            "sd_flip": [math.sqrt(truth.flips[0]), math.sqrt(np.mean([x.flips[0] for x in null]))],
            # the mean before clamping at zero: spread minus flips
            "var_drive": [drive_sd**2, float(np.mean([x.spread[0] - x.flips[0] for x in null]))],
            "var_delta": [frames + seeds, float(np.var([x.delta for x in null], ddof=1))],
        },
    }


def healthy_iid(name: str, config_yaml: str, root: Path) -> list[dict[str, Any]]:
    """Real healthy IID drives of one arm, split into two groups at random: no true difference between them.

    The share of splits the ``count_once`` rule calls (false alarms), and the share it calls once the first group is
    lowered by the MDD the arm's own IID spread gives (power).
    """
    config = OmegaConf.create(config_yaml)
    arm, v = config.arms[name], config.validate
    out = []
    with threadpool_limits(1):
        ladders = LadderSet(root, list(arm.ladders))
        rng = np.random.default_rng(int(v.seed))
        for task, rung, (slice_name, spec) in itertools.product(config.tasks, config.rungs, config.slices.items()):
            labels = ladders.ladder.labels[task]
            keep = _slice_mask(ladders.ladder, task, str(spec))
            _, rows = gather(ladders, "iid", list(arm.iid_seeds), "end", f"{task}|{rung}")
            if rows is None:
                continue
            rows, y = rows[:, keep], labels[keep]
            flip, spread = rs.flip_variance(rows, y), float(rs.scores(rows, y).var(ddof=1))
            for k in (3, 5):
                n = (k, k)
                truth = rs.Noise(0.0, 0.0, (flip, flip), (spread, spread), n)
                mdd = rs.rule_mdd(truth, n)
                false, power = [], []
                for _ in range(int(v.n_splits)):
                    drawn = rng.permutation(len(rows))[: 2 * k]
                    noise = rs.split_noise(rows[drawn[:k]], y, second=rows[drawn[k:]])
                    limit = float(rs.rule_threshold(noise, np.asarray(noise.spread), n, 0.05, "count_once"))
                    false.append(abs(noise.delta) > limit)
                    power.append(abs(noise.delta - mdd) > limit)
                out.append(
                    {
                        "arm": name,
                        "cell": f"{task}|{rung}|{slice_name}",
                        "seeds": k,
                        "false_alarms": float(np.mean(false)),
                        "mdd": mdd,
                        "power_at_mdd": float(np.mean(power)),
                    }
                )
    return out


def validate(config: DictConfig, config_yaml: str, root: Path, pool: ProcessPoolExecutor) -> dict[str, Any]:
    """``mode=validate``: the simulated grid, and the healthy IID splits with their means per seed count."""
    v = OmegaConf.to_container(config.validate)
    if not isinstance(v, dict):
        raise ValueError("validate must be a mapping.")
    jobs = [(a, float(sd), int(k), v) for a in (1, 2) for sd in config.validate.drive_sds for k in config.seed_grid]
    simulated = list(pool.map(simulate_cell, jobs))
    healthy = [c for part in pool.map(healthy_iid, *_per_arm(config, config_yaml, root)) for c in part]
    summary = {}
    for k in (3, 5):
        rates = [(c["false_alarms"], c["power_at_mdd"]) for c in healthy if c["seeds"] == k]
        summary[str(k)] = {
            "cells": len(rates),
            "false_alarms_mean": float(np.mean([r[0] for r in rates])),
            "power_at_mdd_mean": float(np.mean([r[1] for r in rates])),
        }
    for c in simulated:
        logger.info(
            f"{c['contrast']:<14} {c['seeds']:>2} seeds, seeds' share {c['seeds_share_of_variance']:.2f}: false alarms "
            + ", ".join(f"{r} {x:.3f}" for r, x in c["false_alarms"].items())
            + "; power at MDD "
            + ", ".join(f"{r} {x:.3f}" for r, x in c["power_at_mdd"].items())
            + f"; the MDD's interval covers {c['mdd_interval_covers']:.3f}, its upper end "
            f"{c['mdd_interval_upper_covers']:.3f}"
        )
    logger.info(f"healthy IID splits: {summary}")
    return {"simulated": simulated, "healthy_iid": {"summary": summary, "cells": healthy}}


def _per_arm(config: DictConfig, config_yaml: str, root: Path) -> tuple[list[str], list[str], list[Path]]:
    names = [str(a) for a in config.arms]
    return names, [config_yaml] * len(names), [root] * len(names)


def _log_arm(name: str, report: dict[str, Any]) -> None:
    lines = [f"[{name}] points: observed | MDD at 3 / 5 / 10 seeds (5-seed interval) | SD frames / seeds at 5"]
    for key, e in report["referee"].items():
        if "@" in key:
            continue
        mdd = " / ".join(f"{100 * e['at'][k]['mdd']:.1f}" for k in e["at"])
        lo, hi = (100 * x for x in e["at"]["5"]["mdd_interval"])
        five = e["at"]["5"]
        lines.append(
            f"  {key:<62} {100 * e['observed']['delta']:+5.1f} | {mdd} ({lo:.1f}-{hi:.1f}) | "
            f"{100 * five['sd_frames']:.2f} / {100 * five['sd_seeds']:.2f}"
        )
    logger.info("\n".join(lines))


def analyze(config: DictConfig) -> dict[str, Any]:
    """Build the report for ``config.mode`` (Hydra-free core)."""
    root = Path(to_absolute_path(str(config.root)))
    resolved = OmegaConf.create(OmegaConf.to_container(config, resolve=True))
    config_yaml = OmegaConf.to_yaml(resolved)
    with ProcessPoolExecutor(int(config.workers)) as pool:
        if config.mode == "baseline":
            parts = pool.map(baseline_arm, *_per_arm(config, config_yaml, root))
            arms = dict(zip([str(a) for a in config.arms], parts, strict=True))
            settings = {
                k: OmegaConf.to_container(resolved)[k] for k in ("alpha", "power", "seed_grid", "level", "family")
            }
            report: dict[str, Any] = {"units": "balanced accuracy, 0-1", "settings": settings, "arms": arms}
            for name, entry in arms.items():
                _log_arm(name, entry)
        elif config.mode == "validate":
            report = validate(config, config_yaml, root, pool)
        else:
            raise ValueError(f"unknown mode {config.mode!r}.")
    out = Path(to_absolute_path(str(config.out)))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_finite(report), indent=1, default=float, allow_nan=False) + "\n", encoding="utf-8")
    logger.info(f"wrote {out}")
    return report


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="analyze_resolution")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Run the resolution baseline or its validation."""
    analyze(config)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
