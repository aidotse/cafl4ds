"""P1.3.1, Question 1 — does a continuous score per image let the referee detect smaller effects than right/wrong?

The scores have different units, so each is read on damage of known size, against the noise of healthy drives::

    signal                damage: the undamaged twin minus the damaged encoder, over the damaged seeds
    detectable effect     the count-once test's minimum detectable effect at five seeds (:mod:`cafl4ds.resolution`)
    sensitivity           signal / detectable effect: unitless, above 1 the damage is detected
    relative sensitivity  a continuous score's sensitivity over accuracy's, at the same dose

Every score is oriented so that higher is better (:func:`image_scores`), so a loss is a positive signal on all three.

**The interval.** A relative sensitivity is a ratio of ratios, so it is redrawn in the log: images, damaged seeds and
healthy drives together, the same redraw for every score (:class:`Redraw`). Two corrections keep a redraw centred on
the estimate, without which few drives bias it (:func:`redrawn_logs`):

* A drive drawn twice shares its own noise with itself. The spread and the flips are therefore divided by
  ``1 − Σw²`` (``w`` a redraw's drive weights), and the flips the averaged row still holds are ``Σw²`` of a drive's.
* The spread between drives is taken from their scores on the images they were read on. Those scores already hold the
  frames each drive flipped, and redrawing the images would put them in a second time.

Each redraw draws one drive fewer than there are: drawing all ``n`` of ``n`` makes a mean vary ``(n − 1) / n`` as much
as it does (P1.3.0), and ``n − 1`` of ``n`` makes it exact.

**An undefined average.** The geometric mean exists only if every score loses on every cell. A cell where accuracy
reads the damage as a gain has no relative sensitivity, and then the average is reported as undefined, not computed on
the cells that are left. In a redraw, such a cell sits at the end it would run to: at infinity where only accuracy
reads no loss, at zero where only the continuous score does. A redraw with neither, or with both, counts at both ends of
the interval. :func:`pooled_ratio` is the alternative that stays defined: the ratio of the *mean* sensitivities.
"""

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, log_softmax, ndtri, stdtrit

from cafl4ds import resolution as rs
from cafl4ds.adaptation import proper_scores

SCORES = ("accuracy", "brier", "log_loss")
CONTRASTS = ("gain", "walk_minus_iid")
_CHUNK = 500  # redraws held in memory at once


def image_scores(correct: np.ndarray, proba: np.ndarray, labels: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Per-image :data:`SCORES`, higher is better: ``[3, ..., N]`` from ``[..., N]`` correctness, ``[..., N, C]`` proba.

    The probabilities are widened from their stored float16 first. A stored probability under 6e-8 is 0, and is
    clipped at ``eps`` like any other below it.
    """
    loss = proper_scores(np.asarray(proba, dtype=np.float64), labels, eps)
    return np.stack([np.asarray(correct, dtype=np.float64), -loss["brier"], -loss["nll"]])


def rescale_confidence(proba: np.ndarray, labels: np.ndarray, *, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """``[fits, N, C]`` probabilities with each probe's overall confidence set by one temperature, and the temperatures.

    A temperature ``T`` raises every probability to ``1 / T`` and renormalizes. It changes how sure a probe is, never
    which class it favours. It is chosen to minimize the class-balanced log-loss on one half of the images (split within
    each class) and applied to the other, so no image is scored at a temperature chosen on it. What a score still gains
    over accuracy afterwards does not come from the probe being over- or underconfident as a whole.

    Returns:
        The rescaled probabilities, and each fit's temperature (the mean of its halves'): above 1, it was overconfident.
    """
    rng, half = np.random.default_rng(seed), np.zeros(labels.size, dtype=int)
    for c in np.unique(labels):
        members = np.flatnonzero(labels == c)
        half[rng.permutation(members)] = np.arange(members.size) % 2
    logs = np.log(np.clip(np.asarray(proba, dtype=np.float64), 6e-8, 1.0))  # float16's smallest step above 0
    out, temperatures = np.empty_like(logs), np.empty((logs.shape[0], 2))
    for f, h in np.ndindex(temperatures.shape):
        fit, y = logs[f, half != h], labels[half != h].astype(int)
        weight = 1 / np.bincount(y)[y]

        def loss(log_t: float, fit: np.ndarray = fit, y: np.ndarray = y, weight: np.ndarray = weight) -> float:
            return float(-(weight * log_softmax(fit / np.exp(log_t), axis=1)[np.arange(y.size), y]).sum())

        temperatures[f, h] = np.exp(minimize_scalar(loss, bounds=(-1.5, 4.5), method="bounded").x)
        out[f, half == h] = np.exp(log_softmax(logs[f, half == h] / temperatures[f, h], axis=1))
    return out, temperatures.mean(axis=1)


@dataclass(frozen=True)
class Reads:
    """One arm's per-image scores on one task, rung, readout and slice. The first axis is the score.

    Attributes:
        labels: Class per image ``[N]``.
        frames: Each image's position in the val query every arm and task shares ``[N]``.
        floor: The frozen floor ``[K, N]``.
        walk: The healthy walks ``[K, S, N]``.
        iid: The healthy IID drives ``[K, S2, N]``.
        twin: The undamaged twins ``[K, D, N]``, one per damaged seed.
        damaged: The damaged encoders by dose, then seed ``[K, dose, D, N]``.
    """

    labels: np.ndarray
    frames: np.ndarray
    floor: np.ndarray
    walk: np.ndarray
    iid: np.ndarray
    twin: np.ndarray
    damaged: np.ndarray

    def keep(self, mask: np.ndarray) -> Reads:
        """The images of ``mask`` only."""
        return replace(self, **{k: v[..., mask] for k, v in vars(self).items()})

    def doses(self, index: list[int]) -> Reads:
        """The doses of ``index`` only."""
        return replace(self, damaged=self.damaged[:, index])


def signals(reads: Reads) -> np.ndarray:
    """The damage each score reads ``[K, dose]``: twin minus damaged, averaged over the seeds. Positive = a loss."""
    lost = (reads.twin[:, None] - reads.damaged).mean(axis=2)
    return np.stack([rs.scores(x, reads.labels) for x in lost])


def contrast_noise(reads: Reads, contrast: str) -> list[rs.Noise]:
    """Per score, the healthy drives' contrast and its noise parts."""
    if contrast == "gain":
        return [rs.split_noise(w, reads.labels, floor=f) for w, f in zip(reads.walk, reads.floor, strict=True)]
    return [rs.split_noise(w, reads.labels, second=i) for w, i in zip(reads.walk, reads.iid, strict=True)]


def detectable(reads: Reads, n_seeds: int, *, alpha: float = 0.05, power: float = 0.8) -> np.ndarray:
    """The smallest effect each score detects at ``n_seeds`` per order ``[K, contrast]``, in the score's own unit."""
    return np.stack(
        [
            [
                rs.rule_mdd(x, (n_seeds,) * len(x.flips), alpha=alpha, power=power)
                for x in contrast_noise(reads, contrast)
            ]
            for contrast in CONTRASTS
        ],
        axis=1,
    )


@dataclass(frozen=True)
class Redraw:
    """One set of redraws ``B``, shared by every score, task and rung of an arm (and its images by every arm).

    Attributes:
        frames: How often each image of the shared val query is drawn ``[B, Nq]``.
        damaged: The damaged seeds' weights ``[B, D]``, the twins' too. Rows sum to 1, here and below.
        walk: The walks' weights ``[B, S]``.
        iid: The IID drives' weights ``[B, S2]``.
    """

    frames: np.ndarray
    damaged: np.ndarray
    walk: np.ndarray
    iid: np.ndarray

    def drives_only(self) -> Redraw:
        """The same drives' redraws on the images as they are."""
        return replace(self, frames=np.ones_like(self.frames))

    def images_only(self) -> Redraw:
        """The same images' redraws with every drive once."""
        equal = {k: np.full_like(getattr(self, k), 1 / getattr(self, k).shape[1]) for k in ("damaged", "walk", "iid")}
        return replace(self, **equal)


def draw_images(rng: np.random.Generator, n_boot: int, n_images: int) -> np.ndarray:
    """How often each of ``n_images`` is drawn in each of ``n_boot`` resamples with replacement."""
    return rng.multinomial(n_images, np.full(n_images, 1 / n_images), size=n_boot).astype(np.float64)


def draw_drives(
    rng: np.random.Generator, n_boot: int, n: int, *, one_fewer: bool = True, distinct: bool = False
) -> np.ndarray:
    """Weights ``[n_boot, n]`` of ``n`` drives redrawn with replacement, ``n − 1`` at a time (or ``n``).

    With ``distinct``, a redraw of one drive alone, which has no spread, is drawn again.
    """
    size = n - 1 if one_fewer else n
    if distinct and size < 2:
        raise ValueError(f"{n} drives redrawn {size} at a time never hold two.")
    counts = rng.multinomial(size, np.full(n, 1 / n), size=n_boot)
    while distinct and (alone := counts.max(axis=1) == size).any():
        counts[alone] = rng.multinomial(size, np.full(n, 1 / n), size=int(alone.sum()))
    return np.asarray(counts / size)


def couple_damaged(walk: np.ndarray, n_damaged: int) -> np.ndarray:
    """The damaged seeds' weights if they follow their own walks' redraw (seeds 1..``n_damaged`` lead the walks).

    A redraw that holds none of them keeps equal weights.
    """
    own = walk[:, :n_damaged]
    total = own.sum(axis=1, keepdims=True)
    return np.where(total > 0, own / np.where(total > 0, total, 1), 1 / n_damaged)


def draw_arm(
    rng: np.random.Generator, frames: np.ndarray, sizes: tuple[int, int, int], *, one_fewer: bool = True
) -> Redraw:
    """One arm's redraws: its ``(damaged, walk, iid)`` drives, on images already drawn."""
    b = frames.shape[0]
    return Redraw(
        frames,
        draw_drives(rng, b, sizes[0], one_fewer=one_fewer),
        draw_drives(rng, b, sizes[1], one_fewer=one_fewer, distinct=True),
        draw_drives(rng, b, sizes[2], one_fewer=one_fewer, distinct=True),
    )


def _closed_form(shared: np.ndarray, per_arm: np.ndarray, n: int, alpha: float, power: float) -> np.ndarray:
    """The count-once MDD in closed form (:func:`cafl4ds.resolution.mdd_interval` ranks by it): within 3% of it."""
    var = shared + per_arm.sum(axis=-1)
    df = np.minimum(var**2 / np.maximum((per_arm**2).sum(axis=-1) / (n - 1), 1e-300), 1e6)
    return np.asarray((stdtrit(df, 1 - alpha / 2) + stdtrit(df, power)) * np.sqrt(var))


class _Weighted:
    """Balanced moments of one score's rows under a chunk of redrawn images."""

    def __init__(self, labels: np.ndarray, counts: np.ndarray) -> None:
        self.members = [np.flatnonzero(labels == c) for c in np.unique(labels)]
        self.weights = [counts[:, m] / counts[:, m].sum(axis=1, keepdims=True) for m in self.members]
        self.classes = len(self.members)

    def rows(self, values: np.ndarray) -> np.ndarray:
        """Balanced mean of each row of ``[R, N]`` under each redraw: ``[B, R]``."""
        parts = [w @ values[:, m].T for w, m in zip(self.weights, self.members, strict=True)]
        return np.asarray(np.sum(parts, axis=0) / self.classes)

    def per_frame(self, values: np.ndarray) -> np.ndarray:
        """Variance of a balanced mean whose frames carry the variances ``[B, N]``."""
        parts = [(w * values[:, m]).sum(axis=1) / m.size for w, m in zip(self.weights, self.members, strict=True)]
        return np.asarray(np.sum(parts, axis=0) / self.classes**2)

    def frame_variance(self, values: np.ndarray) -> np.ndarray:
        """Sampling variance of the balanced mean of ``[B, N]`` per-frame values (one row per redraw)."""
        out = np.zeros(values.shape[0])
        for w, m in zip(self.weights, self.members, strict=True):
            x = values[:, m]
            mean = (w * x).sum(axis=1)
            out += ((w * x**2).sum(axis=1) - mean**2) / (m.size - 1)
        return out / self.classes**2


def _arm_noise(
    at: _Weighted, rows: np.ndarray, scores: np.ndarray, weights: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One arm's averaged row ``[B, N]``, its flips and its drives' variance ``[B]``, unbiased at every redraw.

    ``scores`` are the drives' own ``[S]``, on the images as they were read.
    """
    lost = 1 - (weights**2).sum(axis=1)
    mean = weights @ rows
    flips = at.per_frame(np.maximum(weights @ rows**2 - mean**2, 0.0)) / lost
    spread = (weights @ scores**2 - (weights @ scores) ** 2) / lost
    return mean, flips, np.maximum(spread, flips)


def redrawn_logs(
    reads: Reads, redraw: Redraw, n_seeds: int, *, alpha: float = 0.05, power: float = 0.8
) -> tuple[np.ndarray, np.ndarray]:
    """Under each redraw, the signals ``[B, K, dose]`` and the log detectable effects ``[B, K, contrast]``.

    The detectable effect is redrawn in closed form and anchored at the exact one, so only its change is approximate.
    """
    n_scores, n_doses = reads.damaged.shape[:2]
    b = redraw.frames.shape[0]
    signal, log_mdd = np.empty((b, n_scores, n_doses)), np.empty((b, n_scores, len(CONTRASTS)))
    lost = reads.twin[:, None] - reads.damaged  # [K, dose, seed, N]
    walk_scores, iid_scores = ([rs.scores(x, reads.labels) for x in arm] for arm in (reads.walk, reads.iid))
    for start in range(0, b, _CHUNK):
        part = slice(start, start + _CHUNK)
        at = _Weighted(reads.labels, redraw.frames[part][:, reads.frames])
        ww, wi = redraw.walk[part], redraw.iid[part]
        for k in range(n_scores):
            for d in range(n_doses):
                signal[part, k, d] = (redraw.damaged[part] * at.rows(lost[k, d])).sum(axis=1)
            walk, walk_flips, walk_var = _arm_noise(at, reads.walk[k], walk_scores[k], ww)
            iid, iid_flips, iid_var = _arm_noise(at, reads.iid[k], iid_scores[k], wi)
            held = walk_flips * (ww**2).sum(axis=1)
            shared = np.maximum(at.frame_variance(walk - reads.floor[k]) - held, 0.0)
            log_mdd[part, k, 0] = np.log(_closed_form(shared, walk_var[:, None] / n_seeds, n_seeds, alpha, power))
            held = held + iid_flips * (wi**2).sum(axis=1)
            shared = np.maximum(at.frame_variance(walk - iid) - held, 0.0)
            per_arm = np.stack([walk_var, iid_var], axis=1) / n_seeds
            log_mdd[part, k, 1] = np.log(_closed_form(shared, per_arm, n_seeds, alpha, power))
    for c, contrast in enumerate(CONTRASTS):
        for k, noise in enumerate(contrast_noise(reads, contrast)):
            closed = _closed_form(np.asarray(noise.shared), noise.truth / n_seeds, n_seeds, alpha, power)
            exact = rs.rule_mdd(noise, (n_seeds,) * len(noise.flips), alpha=alpha, power=power)
            log_mdd[:, k, c] += np.log(exact / closed)
    return signal, log_mdd


@dataclass(frozen=True)
class Cells:
    """Sensitivities of every score over a set of cells, with their redraws: what an average is taken over.

    Attributes:
        point: ``[K, cell]``.
        redrawn: ``[B, K, cell]``, images and drives redrawn together.
        apart: The same with only the drives redrawn, then with only the images; ``None`` if not needed.
    """

    point: np.ndarray
    redrawn: np.ndarray
    apart: tuple[np.ndarray, np.ndarray] | None = None

    @staticmethod
    def join(parts: list[Cells]) -> Cells:
        """The cells of every part, the redraws matched one to one."""
        apart = [p.apart for p in parts if p.apart is not None]
        return Cells(
            np.concatenate([p.point for p in parts], axis=-1),
            np.concatenate([p.redrawn for p in parts], axis=-1),
            (np.concatenate([a[0] for a in apart], axis=-1), np.concatenate([a[1] for a in apart], axis=-1))
            if len(apart) == len(parts)
            else None,
        )

    def pick(self, index: np.ndarray | list[int]) -> Cells:
        """The cells of ``index`` (or of a mask)."""
        apart = None if self.apart is None else (self.apart[0][..., index], self.apart[1][..., index])
        return Cells(self.point[..., index], self.redrawn[..., index], apart)


def cells_of(signal: np.ndarray, log_mdd: np.ndarray) -> np.ndarray:
    """Sensitivities ``[..., K, contrast × dose]``, from signals ``[..., K, dose]``, log MDDs ``[..., K, contrast]``."""
    out = signal[..., None, :] / np.exp(log_mdd)[..., :, None]
    return np.asarray(out.reshape(*out.shape[:-2], -1))


def sensitivity_cells(reads: Reads, redraw: Redraw, n_seeds: int, *, apart: bool = True) -> Cells:
    """One arm × task × rung's sensitivities, the contrasts' doses in turn (``gain`` at each dose, then the other).

    ``apart`` also redraws the drives and the images one at a time, which :func:`count_once_ratio` needs.
    """
    point = cells_of(signals(reads), np.log(detectable(reads, n_seeds)))
    together, *alone = (
        cells_of(*redrawn_logs(reads, r, n_seeds))
        for r in ((redraw, redraw.drives_only(), redraw.images_only()) if apart else (redraw,))
    )
    return Cells(point, together, (alone[0], alone[1]) if apart else None)


def _log_ratio(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """``log(first / second)`` of two sensitivities. A score that reads no loss sits at the end it would run to.

    ``inf`` where only ``second`` reads no loss, ``-inf`` where only ``first`` does, ``nan`` where neither reads one.
    """
    a, b = first > 0, second > 0
    logs = np.log(np.where(a, first, 1.0)) - np.log(np.where(b, second, 1.0))
    return np.select([a & b, a, b], [logs, np.inf, -np.inf], np.nan)


def _interval(logs: np.ndarray, level: float) -> tuple[float, float]:
    """The central ``level`` of redrawn logs, on the ratio's scale. A redraw without a value counts at both ends."""
    tail, bad = (1 - level) / 2, np.isnan(logs)
    lo, hi = (
        np.quantile(np.where(bad, end, logs), q, method="nearest") for end, q in ((-np.inf, tail), (np.inf, 1 - tail))
    )
    return float(np.exp(lo)), float(np.exp(hi))


def average_ratio(cells: Cells, first: int, second: int = 0, *, level: float = 0.95) -> dict[str, float | None]:
    """The geometric mean over cells of score ``first``'s sensitivity over score ``second``'s, and its interval.

    ``average`` is ``None`` where the mean does not exist: a score reads the damage as no loss on some cell
    (``cells_undefined``). ``redraws_undefined`` is the share of redraws where that happens. A ``median_redraw`` away
    from the average shows the estimate's own bias: few drives make a spread look smaller than it is, more often than
    larger, which favours the score whose noise comes from the drives.
    """
    logs = _log_ratio(cells.point[first], cells.point[second])
    with np.errstate(invalid="ignore"):  # cells at opposite ends have no mean
        drawn = _log_ratio(cells.redrawn[:, first], cells.redrawn[:, second]).mean(axis=1)
    lo, hi = _interval(drawn, level)
    undefined = int((~np.isfinite(logs)).sum())
    return {
        "average": None if undefined else float(np.exp(logs.mean())),
        "lo": lo,
        "hi": hi,
        "median_redraw": float(np.exp(np.nanquantile(drawn, 0.5, method="nearest")))
        if np.isfinite(drawn).any()
        else None,
        "cells": int(logs.size),
        "cells_undefined": undefined,
        "redraws_undefined": float((~np.isfinite(drawn)).mean()),
    }


def count_once_ratio(
    cells: Cells, first: int, second: int = 0, *, df: int, level: float = 0.95
) -> dict[str, float | None]:
    """:func:`average_ratio`'s average with an interval that counts each source of chance once, as the test does.

    Redrawing images and drives together counts the frames that single drives flip about three times over: both
    redraws move them (P1.3.0). To first order the joint variance is ``drives + images + flips``, and the two apart
    each hold the flips once. So the variance with everything counted once is ``2 (drives + images) − joint``. It is
    taken on the relative changes of the sensitivities, which stay finite where a signal crosses zero. The interval is
    Student's *t* in the log, with Satterthwaite's degrees of freedom for the drives' share.

    Args:
        cells: The cells, with their redraws ``apart``.
        first: The score above.
        second: The score below.
        df: Degrees of freedom of the drives' part: the damaged seeds less one, over the arms averaged.
        level: The interval's level.
    """
    logs = _log_ratio(cells.point[first], cells.point[second])
    if cells.apart is None:
        raise ValueError("the count-once interval needs the drives and the images redrawn apart.")
    if not np.isfinite(logs).all():
        return {"average": None, "lo": None, "hi": None, "se": None, "df": None}

    def variance(drawn: np.ndarray) -> float:
        change = drawn[:, first] / cells.point[first] - drawn[:, second] / cells.point[second]
        return float(change.mean(axis=1).var(ddof=1))

    joint, drives, images = (variance(d) for d in (cells.redrawn, *cells.apart))
    var = max(2 * (drives + images) - joint, drives, images)  # neither source alone can hold more than both
    dof = min(var**2 * df / drives**2, 1e6) if drives > 0 else 1e6
    half = float(stdtrit(dof, (1 + level) / 2)) * np.sqrt(var)
    mean = float(logs.mean())
    return {
        "average": float(np.exp(mean)),
        "lo": float(np.exp(mean - half)),
        "hi": float(np.exp(mean + half)),
        "se": float(np.sqrt(var)),
        "df": float(dof),
    }


def pooled_ratio(cells: Cells, first: int, second: int = 0, *, level: float = 0.95) -> dict[str, float | None]:
    """The ratio of mean sensitivities over the cells: defined even where one cell's damage reads as no loss."""
    point = _log_ratio(cells.point[first].mean(keepdims=True), cells.point[second].mean(keepdims=True))
    drawn = _log_ratio(cells.redrawn[:, first].mean(axis=1), cells.redrawn[:, second].mean(axis=1))
    lo, hi = _interval(drawn, level)
    return {
        "average": float(np.exp(point[0])) if np.isfinite(point[0]) else None,
        "lo": lo,
        "hi": hi,
        "redraws_undefined": float((~np.isfinite(drawn)).mean()),
    }


def compare_scores(cells: Cells, *, level: float = 0.95) -> dict[str, dict[str, float | None]]:
    """Every average the rule reads on one rung: each continuous score over accuracy, and the log-loss over Brier."""
    brier, log_loss = SCORES.index("brier"), SCORES.index("log_loss")
    return {
        "brier": average_ratio(cells, brier, level=level),
        "log_loss": average_ratio(cells, log_loss, level=level),
        "log_loss_over_brier": average_ratio(cells, log_loss, brier, level=level),
    }


def decide(
    averages: dict[str, dict[str, float | None]],
    by_task: dict[str, dict[str, dict[str, float | None]]],
    natural: dict[str, float],
    *,
    adopt_at: float = 1.1,
) -> dict[str, object]:
    """P1.3.1's rule for one rung, from its averages.

    Args:
        averages: The deciding cells' :func:`compare_scores`.
        by_task: The same per ``arm|task``: where a winning score may still be worse than accuracy.
        natural: Per score, the walk minus IID on the loss confirmed without injection (oriented: a loss is negative).
        adopt_at: The least relative sensitivity worth a change of score.

    Returns:
        ``passes`` (step 1, per score), ``candidate`` (step 2), ``worse_on`` (step 3, per passing score),
        ``reads_natural_loss_as_gain``, ``averages_exist`` and ``verdict``: ``adopt``, ``raise as a decision``,
        ``wait for more evidence`` or ``keep accuracy``. Where an average does not exist its score cannot pass, so
        accuracy stays, but the rule has then not compared the two: ``averages_exist`` tells that apart from a score
        that lost.
    """
    continuous = SCORES[1:]

    def above(entry: dict[str, float | None], bar: float) -> bool:
        average, lo = entry["average"], entry["lo"]
        return average is not None and lo is not None and average >= bar and lo > 1

    passes = {s: above(averages[s], adopt_at) for s in continuous}
    winners = [s for s in continuous if passes[s]]
    candidate = winners[0] if winners else None  # Brier first
    if len(winners) == 2 and above(averages["log_loss_over_brier"], 1.0):
        candidate = "log_loss"
    worse_on = {
        s: [cell for cell, entry in by_task.items() if entry[s]["hi"] is not None and float(entry[s]["hi"] or 0) < 1]
        for s in winners
    }
    as_gain = {s: natural[s] > 0 for s in continuous}
    verdict = "keep accuracy"
    if candidate:
        verdict = "adopt"
        if worse_on[candidate]:
            verdict = "raise as a decision"
        if as_gain[candidate]:
            verdict = "wait for more evidence"
    return {
        "averages_exist": {s: averages[s]["average"] is not None for s in continuous},
        "passes": passes,
        "candidate": candidate,
        "worse_on": worse_on,
        "reads_natural_loss_as_gain": as_gain,
        "verdict": verdict,
    }


@dataclass(frozen=True)
class FitNoise:
    """How the choice of probe-fit subsample enters one contrast: its noise parts at any number of fits.

    Each part of the drives' and frames' noise is linear in one over the fits averaged, so two counts (one fit, and all
    those read) give it at every other. ``shift`` is the part no interval counts today: another subsample moving the
    contrast on every frame and drive alike.

    Attributes:
        limit: The noise with the fits averaged out entirely.
        extra: What one fit adds to its parts: ``(shared, flips per arm, spread per arm)``.
        shift: Variance of the contrast from the choice of one fit.
        deltas: The contrast at each fit read.
    """

    limit: rs.Noise
    extra: tuple[float, tuple[float, ...], tuple[float, ...]]
    shift: float
    deltas: np.ndarray

    def at(self, n_fits: float, *, with_shift: bool = True) -> rs.Noise:
        """The contrast's noise averaged over ``n_fits`` (``inf``: none of it from the fits)."""
        shared, flips, spread = self.extra
        return replace(
            self.limit,
            shared=self.limit.shared + (shared + (self.shift if with_shift else 0.0)) / n_fits,
            flips=tuple(a + b / n_fits for a, b in zip(self.limit.flips, flips, strict=True)),
            spread=tuple(a + b / n_fits for a, b in zip(self.limit.spread, spread, strict=True)),
        )

    def detectable(self, n_fits: float, n_seeds: int, *, with_shift: bool = True) -> float:
        """The detectable effect at ``n_fits`` fits and ``n_seeds`` drives per order."""
        noise = self.at(n_fits, with_shift=with_shift)
        return rs.rule_mdd(noise, (n_seeds,) * len(noise.flips))

    def fits_needed(self, n_seeds: int, tolerance: float, *, against: str, most: int = 200) -> int | None:
        """The fewest fits that leave the detectable effect within ``tolerance`` of what it would be without the noise.

        ``against="shift"`` takes out only what no interval counts today: at the same fits, without :attr:`shift`.
        ``against="all"`` takes out everything the choice of subsample moves, the frames it flips included. ``None`` if
        ``most`` fits are not enough.
        """
        if against not in ("shift", "all"):
            raise ValueError(f"unknown reference {against!r}; expected 'shift' or 'all'.")
        limit = self.detectable(np.inf, n_seeds, with_shift=False)

        def enough(n: int) -> bool:
            bare = self.detectable(n, n_seeds, with_shift=False) if against == "shift" else limit
            return self.detectable(n, n_seeds) <= (1 + tolerance) * bare

        found = bisect_left(range(1, most + 1), True, key=enough) + 1  # more fits never add noise
        return found if found <= most else None


def fit_noise(first: np.ndarray, second: np.ndarray, labels: np.ndarray, *, gain: bool) -> FitNoise:
    """One score's :class:`FitNoise` from every fit read.

    Args:
        first: The walks' per-image scores ``[S, fits, N]``.
        second: The IID drives' ``[S2, fits, N]``, or the frozen floor's ``[1, fits, N]`` with ``gain``. The fits pair.
        labels: Class per image ``[N]``.
        gain: Whether ``second`` is the frozen floor.
    """
    n_fits = first.shape[1]

    def noise(a: np.ndarray, b: np.ndarray) -> rs.Noise:
        return rs.split_noise(a, labels, floor=b[0]) if gain else rs.split_noise(a, labels, second=b)

    single = [noise(first[:, f], second[:, f]) for f in range(n_fits)]
    every = noise(first.mean(axis=1), second.mean(axis=1))

    def split(one: float, all_: float) -> tuple[float, float]:
        """A part's limit and what one fit adds to it, neither below zero."""
        extra = max((one - all_) / (1 - 1 / n_fits), 0.0)
        return max(all_ - extra / n_fits, 0.0), extra

    shared = split(float(np.mean([x.shared for x in single])), every.shared)
    flips = [split(float(np.mean([x.flips[a] for x in single])), v) for a, v in enumerate(every.flips)]
    spread = [split(float(np.mean([x.spread[a] for x in single])), v) for a, v in enumerate(every.spread)]
    return FitNoise(
        limit=replace(every, shared=shared[0], flips=tuple(f[0] for f in flips), spread=tuple(s[0] for s in spread)),
        extra=(shared[1], tuple(f[1] for f in flips), tuple(s[1] for s in spread)),
        shift=rs.draw_variance(first, second, labels) * n_fits,
        deltas=np.array([x.delta for x in single]),
    )


def _quantiles(n: int) -> np.ndarray:
    """``n`` standard-normal values at even quantiles, scaled to variance 1."""
    values = ndtri((np.arange(n) + 0.5) / n)
    return np.asarray(values / values.std())


@dataclass(frozen=True)
class Simulated:
    """Simulated drives on one task, whose relative sensitivity is known (:func:`true_sensitivity`).

    Every encoder gives each image a margin: how far the true class is ahead, in SDs of the images' own difficulty. The
    image is read correctly where the margin is above zero.

    Attributes:
        per_class: Images per class.
        doses: What each dose takes off the margin.
        kind: What the continuous scores are. ``confidence``: the Brier score and the log-loss of a probability that
            grows with the margin. ``noisy``: accuracy plus noise on every image. ``equal``: three right/wrong scores
            of the same margins, each with noise of its own, so none carries more than another.
        drive_sd: How much a whole drive is better or worse, on the margin.
        flip_sd: How much drives of one recipe disagree on a single image.
        sharpness_sd: How much an encoder's confidence varies from another's at the same accuracy (log scale).
        margin: The mean margin.
        damage_sd: How much a dose varies between seeds, as a share of it.
        score_noise: The noise of ``noisy`` and ``equal``.
    """

    per_class: tuple[int, ...]
    doses: tuple[float, ...]
    kind: str = "confidence"
    drive_sd: float = 0.0
    flip_sd: float = 0.6
    sharpness_sd: float = 0.0
    margin: float = 0.5
    damage_sd: float = 0.15
    score_noise: float = 0.5

    def score(
        self, rng: np.random.Generator, margin: np.ndarray, *, even: bool = False, eps: float = 1e-6
    ) -> np.ndarray:
        """The three scores ``[3, ..., N]`` of ``[..., N]`` margins. ``even``: sharpness at even quantiles, shuffled."""
        right = (margin > 0).astype(np.float64)
        if self.kind == "confidence":
            draws = rng.normal(size=(*margin.shape[:-1], 1))
            if even and margin.ndim > 1:
                n = margin.shape[-2]
                draws = rng.permuted(np.broadcast_to(_quantiles(n)[:, None], draws.shape), axis=-2)
            sharpness = 1.5 * np.exp(self.sharpness_sd * draws)
            p = expit(sharpness * margin)
            return np.stack([right, -2 * (1 - p) ** 2, np.log(np.clip(p, eps, 1.0))])
        noise = self.score_noise * rng.normal(size=(3, *margin.shape))
        if self.kind == "noisy":
            return np.stack([right, right + noise[1], right + noise[2]])
        if self.kind == "equal":
            return (margin + noise > 0).astype(np.float64)
        raise ValueError(f"unknown kind {self.kind!r}; expected 'confidence', 'noisy' or 'equal'.")


def simulate_reads(
    rng: np.random.Generator,
    task: Simulated,
    frames: np.ndarray | None = None,
    *,
    drives: tuple[int, int, int] = (3, 5, 15),
    even: bool = False,
) -> Reads:
    """One arm's :class:`Reads` on ``task``, with ``(damaged seeds, walks, IID drives)``.

    ``even`` puts the drives, and their confidence, at even quantiles instead of drawing them, gives the floor the mean
    confidence, and gives each dose its mean size.
    """
    labels = np.repeat(np.arange(len(task.per_class)), task.per_class)
    difficulty = task.margin + rng.normal(size=labels.size)

    def encoders(n: int) -> np.ndarray:
        shift = _quantiles(n) if even else rng.normal(size=n)
        return np.asarray(
            difficulty + task.drive_sd * shift[:, None] + rng.normal(0, task.flip_sd, size=(n, labels.size))
        )

    twin = encoders(drives[0])
    size = 1 + (0.0 if even else task.damage_sd) * rng.normal(size=(len(task.doses), drives[0], 1))
    lost = np.asarray(task.doses)[:, None, None] * size
    damaged = twin - lost + rng.normal(0, 0.7 * task.flip_sd, size=(len(task.doses), *twin.shape))
    floor = difficulty - 0.1 + rng.normal(0, task.flip_sd, size=labels.size)

    def score(margin: np.ndarray) -> np.ndarray:
        return task.score(rng, margin, even=even)

    return Reads(
        labels=labels,
        frames=np.arange(labels.size) if frames is None else frames,
        floor=replace(task, sharpness_sd=0.0 if even else task.sharpness_sd).score(rng, floor),
        walk=score(encoders(drives[1])),
        iid=score(encoders(drives[2])),
        twin=score(twin),
        damaged=score(damaged),
    )


def true_sensitivity(task: Simulated, n_seeds: int, *, scale: int = 12, drives: int = 120, seed: int = 0) -> np.ndarray:
    """The sensitivities ``[K, contrast × dose]`` :func:`simulate_reads` has in truth.

    Read off ``scale`` times the images, on drives at even quantiles; the frames' noise is then put back to
    ``per_class``'s size.
    """
    many = replace(task, per_class=tuple(scale * n for n in task.per_class))
    reads = simulate_reads(np.random.default_rng(seed), many, drives=(drives, drives, drives), even=True)
    mdd = []
    for contrast in CONTRASTS:
        row = []
        for x in contrast_noise(reads, contrast):
            flips = tuple(scale * v for v in x.flips)
            # even quantiles hold their variance in full: no degree of freedom is spent on their mean
            spread = tuple(
                f + max(s * (drives - 1) / drives - v, 0.0) for f, s, v in zip(flips, x.spread, x.flips, strict=True)
            )
            noise = rs.Noise(0.0, scale * x.shared, flips, spread, x.n_seeds)
            row.append(rs.rule_mdd(noise, (n_seeds,) * len(flips)))
        mdd.append(row)
    return cells_of(signals(reads), np.log(np.stack(mdd, axis=1)))
