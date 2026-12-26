"""P1.3.0 — the smallest effect an instrument can detect, from per-frame reads of a few drives.

Two contrasts, both on balanced accuracy: an arm minus its frozen floor (the gain), and one stream order minus
the other (walk minus IID, the two orders' seeds independent). A drive's per-frame correctness is modelled as::

    x[s, i] = mean + drive[s] + frame[i] + flip[s, i]

* ``drive`` — a whole drive being better on every frame alike. Only more seeds shrink it.
* ``frame`` — what every drive of the contrast shares on a frame, after the subtraction. More frames shrink it.
* ``flip`` — drives of one recipe disagreeing frame by frame. More frames *or* more seeds shrink it.

The spread between seeds' scores holds ``drive`` and ``flip`` together, and so does the variance over frames of the
seed-averaged row hold ``frame`` and ``flip``. Adding the two counts ``flip`` twice (P1.2.5). :func:`split_noise`
separates the three, so that each enters once.

A detectable effect belongs to a test, so three decision rules are compared (:func:`rule_threshold`):

* ``count_once`` — the count-once test, which decides in P1.3 (design L3): Δ over a standard error that holds each
  noise part once, against Student's t with Satterthwaite's degrees of freedom. It pays for the spread being
  estimated from a few seeds.
* ``bootstrap`` — P1.2's rule, reported beside it: the 95% percentile interval of the seed × image bootstrap
  (:func:`cafl4ds.adaptation.bootstrap_delta`, :func:`~cafl4ds.adaptation.bootstrap_contrast`) excludes zero. At
  ``S`` seeds it counts ``flip`` ``(3S − 2) / S`` times (2.6 at five) and ``drive`` ``(S − 1) / S`` times (0.8).
* ``seed_t`` — a *t*-test on the seeds' scores alone. It holds the frames fixed, so it says nothing about new ones.

:func:`rule_power` integrates a rule's rejection rate over the sampling distribution of the seeds' spread, so it
gives the rule's true false-alarm rate (at Δ = 0) as well as its power. Everything is in balanced accuracy (0–1).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr, ndtri
from scipy.stats import chi2
from scipy.stats import t as student_t

RULES = ("count_once", "bootstrap", "seed_t", "standing")
_NODES = {1: 2000, 2: 96}  # quadrature nodes per arm


def frame_variance(values: np.ndarray, labels: np.ndarray) -> float:
    """Sampling variance of the balanced mean of per-frame ``values`` ``[N]``, the frames drawn within each class."""
    classes = np.unique(labels)
    return float(sum(values[labels == c].var(ddof=1) / (labels == c).sum() for c in classes) / classes.size**2)


def _squared_deviations(values: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Each frame's squared deviation from its class's mean."""
    out = np.zeros(values.shape[0])
    for c in np.unique(labels):
        out[labels == c] = (values[labels == c] - values[labels == c].mean()) ** 2
    return out


def _frame_mean(variances: np.ndarray, labels: np.ndarray) -> float:
    """Variance of a balanced mean whose frames carry independent ``variances`` ``[N]``."""
    classes = np.unique(labels)
    return float(sum(variances[labels == c].mean() / (labels == c).sum() for c in classes) / classes.size**2)


def _frame_mean_se(variances: np.ndarray, labels: np.ndarray) -> float:
    """Standard error of :func:`_frame_mean`, from how unevenly the frames carry the variance."""
    classes = np.unique(labels)
    per_class = [variances[labels == c].var(ddof=1) / (labels == c).sum() ** 3 for c in classes]
    return float(np.sqrt(sum(per_class)) / classes.size**2)


def flip_variance(rows: np.ndarray, labels: np.ndarray) -> float:
    """The share of one drive's score variance that is frame-by-frame disagreement between drives (``[S, N]`` rows)."""
    return _frame_mean(rows.var(axis=0, ddof=1), labels)


def scores(rows: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Balanced mean of each row of per-frame values ``[S, N]``."""
    return np.asarray(np.mean([rows[:, labels == c].mean(axis=1) for c in np.unique(labels)], axis=0))


@dataclass(frozen=True)
class Noise:
    """A contrast's estimate and its noise, as variances of balanced accuracy. One entry per arm that drives.

    Attributes:
        delta: The observed contrast.
        shared: Variance from the frames, common to every drive (``frame``): shrinks with frames only.
        flips: Per arm, one drive's ``flip`` variance: shrinks with frames or seeds.
        spread: Per arm, the variance of the seeds' scores (``drive`` and ``flip`` together).
        n_seeds: Per arm, the seeds behind the estimates.
        shared_se: Standard error of ``shared``, from the finite frames.
        flips_se: Per arm, the standard error of ``flips``, from the finite frames.
    """

    delta: float
    shared: float
    flips: tuple[float, ...]
    spread: tuple[float, ...]
    n_seeds: tuple[int, ...]
    shared_se: float = 0.0
    flips_se: tuple[float, ...] = ()

    @property
    def truth(self) -> np.ndarray:
        """Per arm, one drive's variance: the seeds' spread, never below the flips it must contain."""
        return np.maximum(self.spread, self.flips)

    @property
    def drive(self) -> np.ndarray:
        """Per arm, the ``drive`` variance: what only more seeds shrink."""
        return self.truth - np.asarray(self.flips)

    def frames_part(self, n: tuple[int, ...]) -> float:
        """Variance of the contrast at ``n`` seeds per arm that more frames shrink."""
        return float(self.shared + np.sum(np.asarray(self.flips) / np.asarray(n)))

    def seeds_part(self, n: tuple[int, ...]) -> float:
        """Variance of the contrast at ``n`` seeds per arm that only more seeds shrink."""
        return float(np.sum(self.drive / np.asarray(n)))

    def double_counted(self, n: tuple[int, ...]) -> float:
        """The variance as P1.1.4 adds it: seeds resampled plus frames resampled, the flips in both."""
        return float(self.shared + np.sum((np.asarray(self.flips) + np.asarray(self.spread)) / np.asarray(n)))

    def frames_fixed(self) -> Noise:
        """The same contrast with its frames held fixed: only the seeds' spread is noise."""
        return replace(self, shared=0.0, shared_se=0.0, flips=tuple(0.0 for _ in self.flips), flips_se=())


def split_noise(
    first: np.ndarray, labels: np.ndarray, *, floor: np.ndarray | None = None, second: np.ndarray | None = None
) -> Noise:
    """The contrast ``first`` minus ``floor`` (one frozen row ``[N]``) or minus ``second`` (``[S2, N]``), and its noise.

    Raises:
        ValueError: If not exactly one of ``floor`` and ``second`` is given, or an arm has fewer than 2 seeds.
    """
    if (floor is None) == (second is None):
        raise ValueError("give exactly one of floor and second.")
    arms = [np.asarray(a, dtype=np.float64) for a in (first, second) if a is not None]
    if any(a.ndim != 2 or a.shape[0] < 2 or a.shape[1] != labels.shape[0] for a in arms):
        raise ValueError("each arm must be [seeds, frames] with at least 2 seeds, on the labels' frames.")
    reference = np.asarray(floor, dtype=np.float64) if second is None else arms[1].mean(axis=0)
    diff = arms[0].mean(axis=0) - reference
    flips = [flip_variance(a, labels) for a in arms]
    # the seed-averaged row still holds each arm's flips over its seeds: leave them out of the shared part
    shared = frame_variance(diff, labels) - sum(f / a.shape[0] for f, a in zip(flips, arms, strict=True))
    return Noise(
        delta=float(scores(diff[None], labels)[0]),
        shared=max(shared, 0.0),
        flips=tuple(flips),
        spread=tuple(float(scores(a, labels).var(ddof=1)) for a in arms),
        n_seeds=tuple(a.shape[0] for a in arms),
        shared_se=_frame_mean_se(_squared_deviations(diff, labels), labels),
        flips_se=tuple(_frame_mean_se(a.var(axis=0, ddof=1), labels) for a in arms),
    )


def scores_noise(first: np.ndarray, *, floor: float | None = None, second: np.ndarray | None = None) -> Noise:
    """As :func:`split_noise` from the drives' scores alone: frames fixed, the spread not split (the canary's logs)."""
    arms = [np.asarray(a, dtype=np.float64) for a in (first, second) if a is not None]
    reference = float(floor) if floor is not None else float(arms[1].mean())
    return Noise(
        delta=float(arms[0].mean()) - reference,
        shared=0.0,
        flips=tuple(0.0 for _ in arms),
        spread=tuple(float(a.var(ddof=1)) for a in arms),
        n_seeds=tuple(a.size for a in arms),
    )


def _satterthwaite(noise: Noise, spread: np.ndarray, n: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split variance and degrees of freedom at estimated ``spread`` ``[..., arms]`` (the frames' share is known)."""
    per_arm = spread / n
    var = noise.shared + per_arm.sum(axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        df = np.where(var > 0, var**2 / (per_arm**2 / (n - 1)).sum(axis=-1), n.min() - 1)
    return var, df


def rule_threshold(noise: Noise, spread: np.ndarray, n: tuple[int, ...], alpha: float, rule: str) -> np.ndarray:
    """The ``|Δ|`` above which ``rule`` rejects, given the seeds' estimated ``spread`` ``[..., arms]``.

    ``bootstrap`` is the percentile interval's normal limit. Its variance follows from the resampling itself: a
    seed drawn ``c`` times weighs ``c / S``, so the flips enter the frame resample at ``(2S − 1) / S²`` rather than
    ``1 / S``, and the seed resample adds ``(S − 1) / S²`` of the spread. ``standing`` is the rule P1.3 started from:
    the bootstrap, and below five seeds the seed-level *t*-test as well.
    """
    size = np.asarray(n, dtype=float)
    spread = np.asarray(spread, dtype=float)
    if rule == "count_once":
        var, df = _satterthwaite(noise, spread, size)
        return np.asarray(student_t.ppf(1 - alpha / 2, df) * np.sqrt(var))
    if rule == "bootstrap":
        flips = (np.asarray(noise.flips) * (2 * size - 1) / size**2).sum()
        var = noise.shared + flips + (spread * (size - 1) / size**2).sum(axis=-1)
        return np.asarray(ndtri(1 - alpha / 2) * np.sqrt(var))
    if rule == "seed_t":
        var, df = _satterthwaite(noise.frames_fixed(), spread, size)
        return np.asarray(student_t.ppf(1 - alpha / 2, df) * np.sqrt(var))
    if rule == "standing":
        boot = rule_threshold(noise, spread, n, alpha, "bootstrap")
        return boot if min(n) >= 5 else np.maximum(boot, rule_threshold(noise, spread, n, alpha, "seed_t"))
    raise ValueError(f"unknown rule {rule!r}; expected one of {RULES}.")


@lru_cache(maxsize=64)
def _chi2_nodes(df: int, nodes: int) -> np.ndarray:
    """Equal-probability nodes of a variance estimate over its truth at ``df`` degrees of freedom."""
    return np.asarray(chi2.ppf((np.arange(nodes) + 0.5) / nodes, df) / df)


def _rejection(noise: Noise, n: tuple[int, ...], alpha: float, rule: str) -> tuple[np.ndarray, float]:
    """The rule's threshold at each quadrature node of the seeds' spread, and Δ's true standard error."""
    truth = noise.truth
    nodes = [t * _chi2_nodes(k - 1, _NODES[len(n)]) for t, k in zip(truth, n, strict=True)]
    spread = np.stack(np.meshgrid(*nodes, indexing="ij"), axis=-1).reshape(-1, len(n))
    se = float(np.sqrt(noise.frames_part(n) + noise.seeds_part(n)))
    return rule_threshold(noise, spread, n, alpha, rule), se


def rule_power(
    noise: Noise, delta: float, n: tuple[int, ...], *, alpha: float = 0.05, rule: str = "count_once"
) -> float:
    """How often ``rule`` rejects (two-sided) at ``n`` seeds per arm when the true effect is ``delta``."""
    threshold, se = _rejection(noise, n, alpha, rule)
    return float(np.mean(ndtr((delta - threshold) / se) + ndtr((-delta - threshold) / se)))


def rule_mdd(
    noise: Noise, n: tuple[int, ...], *, alpha: float = 0.05, power: float = 0.8, rule: str = "count_once"
) -> float:
    """The smallest true effect ``rule`` detects with ``power`` at ``n`` seeds per arm (two-sided ``alpha``)."""
    threshold, se = _rejection(noise, n, alpha, rule)
    if se == 0.0:
        return 0.0

    def excess(delta: float) -> float:
        return float(np.mean(ndtr((delta - threshold) / se) + ndtr((-delta - threshold) / se))) - power

    hi = 4 * se
    while excess(hi) < 0:
        hi *= 2
    return float(brentq(excess, 0.0, hi, xtol=1e-6))


def known_noise_mdd(variance: float, *, alpha: float = 0.05, power: float = 0.8) -> float:
    """The textbook MDD at a known variance: ``z(1 − α/2) + z(power)`` standard errors. No charge for estimating it."""
    return float((ndtri(1 - alpha / 2) + ndtri(power)) * np.sqrt(variance))


def mdd_interval(  # noqa: PLR0913
    noise: Noise,
    n: tuple[int, ...],
    *,
    alpha: float = 0.05,
    power: float = 0.8,
    level: float = 0.95,
    n_draws: int = 4000,
    seed: int = 0,
) -> tuple[float, float]:
    """How well the ``count_once`` MDD is itself known: its ``level`` interval.

    The noise is redrawn as its estimates allow: each arm's spread by chi-square on its seeds, never below the
    flips it must contain, and the frames' two variances by their standard errors. The draws are ranked by a
    closed-form MDD, and the exact one is computed at the two that bound the interval.
    """
    rng = np.random.default_rng(seed)
    dof, size = np.asarray(noise.n_seeds) - 1, np.asarray(n, dtype=float)
    flips_se = np.asarray(noise.flips_se or (0.0,) * len(dof))
    flips = np.maximum(noise.flips + flips_se * rng.standard_normal((n_draws, len(dof))), 0.0)
    spread = np.maximum(np.asarray(noise.spread) * dof / rng.chisquare(dof, size=(n_draws, len(dof))), flips)
    shared = np.maximum(noise.shared + noise.shared_se * rng.standard_normal(n_draws), 0.0)
    var = shared + (spread / size).sum(axis=1)
    if not var.any():
        return 0.0, 0.0
    df = var**2 / ((spread / size) ** 2 / (size - 1)).sum(axis=1).clip(1e-30)
    df = df.clip(None, 1e6)
    order = np.argsort((student_t.ppf(1 - alpha / 2, df) + student_t.ppf(power, df)) * np.sqrt(var))
    tail = (1 - level) / 2
    ends = [order[round(q * (n_draws - 1))] for q in (tail, 1 - tail)]
    drawn = [
        replace(noise, shared=float(shared[i]), flips=tuple(flips[i].tolist()), spread=tuple(spread[i].tolist()))
        for i in ends
    ]
    lo, hi = (rule_mdd(x, n, alpha=alpha, power=power) for x in drawn)
    return lo, hi


def count_once_test(noise: Noise, *, alpha: float = 0.05) -> dict[str, float]:
    """The count-once test on the observed contrast: standard error, df, two-sided p and the ``1 − alpha`` interval."""
    var, df = _satterthwaite(noise, np.asarray(noise.spread), np.asarray(noise.n_seeds, dtype=float))
    se, dof = float(np.sqrt(var)), float(df)
    half = float(student_t.ppf(1 - alpha / 2, dof)) * se
    p = float(2 * student_t.sf(abs(noise.delta) / se, dof)) if se > 0 else float(noise.delta == 0)
    return {"delta": noise.delta, "se": se, "df": dof, "p": p, "lo": noise.delta - half, "hi": noise.delta + half}


def draw_variance(first: np.ndarray, second: np.ndarray, labels: np.ndarray) -> float:
    """Variance of Δ from the choice of label draws, over the draws read (what neither frames nor seeds shrink).

    The draws' scores differ for two more reasons, which are taken out because the other parts hold them: draws
    flipping different frames, and seeds responding differently to a draw.

    Args:
        first: Per-frame correctness per seed and label draw ``[S, D, N]``.
        second: The same for the other arm ``[S2, D, N]``, or the frozen floor's ``[1, D, N]``. The draws pair.
        labels: Class per frame ``[N]``.

    Returns:
        The draws' main effect on Δ, over ``D``. It rests on ``D − 1`` degrees of freedom: three draws give two.
    """
    n_draws = first.shape[1]
    diff = first.mean(axis=0) - second.mean(axis=0)  # [D, N]
    observed = float(scores(diff, labels).var(ddof=1)) - flip_variance(diff, labels)
    for arm in (first, second):
        if arm.shape[0] > 1:
            seeds = arm - arm.mean(axis=0) - arm.mean(axis=1, keepdims=True) + arm.mean(axis=(0, 1))  # [S, D, N]
            dof = (arm.shape[0] - 1) * (n_draws - 1)
            by_score = float(np.sum([scores(s, labels) ** 2 for s in seeds])) / dof
            by_frame = _frame_mean((seeds**2).sum(axis=(0, 1)) / dof, labels)
            observed -= max(by_score - by_frame, 0.0) / arm.shape[0]
    return float(max(observed, 0.0) / n_draws)


def mdd_with_draws(
    noise: Noise, draws: float, n_draws: int, n: tuple[int, ...], *, alpha: float = 0.05, power: float = 0.8
) -> float:
    """The ``count_once`` MDD with the label draws' variance added, at its own ``n_draws − 1`` degrees of freedom."""
    size = np.asarray(n, dtype=float)
    per_arm = noise.truth / size
    var = noise.shared + per_arm.sum() + draws
    if var == 0:
        return 0.0
    inv_df = float(((per_arm**2 / (size - 1)).sum() + draws**2 / (n_draws - 1)) / var**2)
    df = 1 / max(inv_df, 1e-9)
    nodes = np.sqrt(chi2.ppf((np.arange(2000) + 0.5) / 2000, df) / df)
    threshold = student_t.ppf(1 - alpha / 2, df) * nodes

    def excess(shift: float) -> float:
        return float(np.mean(ndtr(shift - threshold) + ndtr(-shift - threshold))) - power

    hi = 4.0
    while excess(hi) < 0:
        hi *= 2
    return float(brentq(excess, 0.0, hi, xtol=1e-6) * np.sqrt(var))


def simulate_drives(
    rng: np.random.Generator,
    labels: np.ndarray,
    *,
    seeds: tuple[int, ...],
    drive_sd: float,
    delta: float = 0.0,
    spread_p: float = 0.35,
) -> tuple[list[np.ndarray], np.ndarray]:
    """Correct / incorrect reads of drives with known noise, one ``[S, N]`` array per arm, and a frozen floor ``[N]``.

    Each frame has a chance ``p`` of being read correctly (uniform within ``0.5 ± spread_p``), shared by every
    drive and by the floor. A drive shifts every frame's chance by its own ``Normal(0, drive_sd)``, and the first
    arm by ``delta`` as well. So the drive variance is ``drive_sd²``, a flip's is ``E[p(1 − p)]``, and at
    ``delta = 0`` no contrast has a true effect.
    """
    p = 0.5 + rng.uniform(-spread_p, spread_p, size=labels.shape[0])
    arms = []
    for a, k in enumerate(seeds):
        shift = rng.normal(0.0, drive_sd, size=(k, 1)) + (delta if a == 0 else 0.0)
        arms.append((rng.random((k, labels.shape[0])) < np.clip(p + shift, 0, 1)).astype(float))
    return arms, (rng.random(labels.shape[0]) < p).astype(float)


def simulated_noise(labels: np.ndarray, *, arms: int, drive_sd: float, spread_p: float = 0.35) -> Noise:
    """The true :class:`Noise` of :func:`simulate_drives`: gain against the floor (1 arm) or two arms' contrast."""
    var_p = spread_p**2 / 3
    unit = frame_variance_unit(labels)
    flip = (0.25 - var_p) * unit
    return Noise(
        delta=0.0,
        # the floor is one fixed draw of the same chances: its own flips are common to every drive's contrast
        shared=flip if arms == 1 else 0.0,
        flips=(flip,) * arms,
        spread=(flip + drive_sd**2,) * arms,
        n_seeds=(2,) * arms,
    )


def frame_variance_unit(labels: np.ndarray) -> float:
    """Variance of a balanced mean when every frame's value has variance 1."""
    counts = np.unique(labels, return_counts=True)[1]
    return float((1.0 / counts).sum() / counts.size**2)
