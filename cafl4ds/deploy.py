"""The P1.0.2 deployment-prototype harness — multivariate, trust-annotated health logging.

Where the P1.0.0 harness (:mod:`cafl4ds.harness`) logs a *directional* smoke on toy data, the
deployment prototype logs the **full multivariate health vector** of one config-selected backbone on
the BDD regime diet, partitioned into two self-describing channels — a **label-free** vector (what a
real deployment would see) and a **labelled canary** (kNN / linear probes, ground truth available
because we control the eval set) — with every signal annotated by its Phase-0 calibrated status
(:mod:`cafl4ds.health_trust`) so the corpus is safe to mine without the code.

It reads **no degradation**. The acceptance bar is a **two-tier validation**: Tier A (the anyone-can-
run wiring check) asserts the pipeline is wired — every configured signal present at every checkpoint,
both channels populated, the trust map complete, nothing non-finite, memory flat; Tier B (our
sanity-of-readings pass) confirms the readings are plausible. This module owns the report the harness
writes; the arm execution reuses :mod:`cafl4ds.harness` untouched.
"""

from __future__ import annotations

import math
from typing import Any

from loguru import logger

from cafl4ds.harness import Arm, all_finite
from cafl4ds.health_trust import Backbone, annotate, canary_base

# The deploy-corpus schema version (independent of the P1.0.0 comparison schema).
SCHEMA_VERSION = 1

# Health-record bookkeeping fields that are not instrument signals.
_BOOKKEEPING = frozenset({"step", "era", "loss", "run", "series"})

# Drift keys in preference order — the first present in the series is the Tier-B drift read (the
# projector current-stream reader when logged, else the backbone drift).
_TIER_B_DRIFT_KEYS = ("cosine_drift_proj", "cosine_drift", "cka_drift_proj", "cka_drift")

# The Tier-B plausibility floor — loose by design (see :func:`tier_b_report`).
DEFAULT_TIER_B_THRESHOLDS: dict[str, float] = {
    "rankme_lo": 0.5,  # RankMe must stay above near-collapse ...
    "rankme_hi": 1000.0,  # ... and bounded (not blown up to a degenerate value)
    "min_final_drift": 0.0,  # representation drift must accumulate off zero
    "canary_margin": 0.0,  # the mean canary must clear chance by at least this
    # Warn when the encoder's RankMe falls under this share of its own first reading. RankMe also falls on drives that
    # learn, so the line sits where Phase 1's drives part. Counted on the corpora under outputs/p121 to
    # p125 and p130, over drives with at least ten readings, without the off-domain, zero-rate and resume-check ones: of
    # 139, 33 fell under a third of their start, and the canary's kNN ended lower on 32 of them (its last five readings
    # averaged, against its first). None had its lowest reading between 0.31 and 0.39 of the start.
    "rankme_warn_share": 0.33,
    # The same for the projector, where a collapse is called (P1.1.1, "How collapse is read"). A weaker line: it asks
    # for a look and proves nothing, since a projector compresses on healthy drives too. Of the 120 of those
    # drives with a projector, 48 fell under a third of their start; the encoder's stayed quiet on 21 of those. Among
    # the 21 are P1.2.5's two full-length forced collapses and P1.3.0's long DINO drive, but also DINO-init SimSiam at
    # 1e-5 and 3e-5 with its kNN intact. Bands fitted on the arm's own healthy walks replace this line where they exist.
    "rankme_proj_warn_share": 0.33,
}

# What a method logs at every step beside its loss that the corpus carries too: how even DINO's target and its student's
# output are (cafl4ds.ssl.dino). The names start like no canary probe and end like no projector signal, so a reader that
# goes by a column's name takes them for label-free signals without a Phase-0 verdict, which they are.
_STEP_SIGNALS = ("target_entropy", "student_entropy")


def _finite_series(health: list[dict[str, Any]], key: str) -> list[float]:
    """The finite numeric values of one signal across a health series (bools/NaN excluded)."""
    out: list[float] = []
    for record in health:
        value = record.get(key)
        if isinstance(value, bool) or not isinstance(value, int | float):
            continue
        if math.isfinite(float(value)):
            out.append(float(value))
    return out


def _rankme_fall(health: list[dict[str, Any]], key: str, warn_share: float, name: str) -> dict[str, float | None]:
    """The first RankMe reading, the lowest as a share of it, and the first step under ``warn_share`` of it.

    ``name`` starts the reported keys: ``rankme`` for the encoder's, ``rankme_proj`` for the projector's.

    A fixed range cannot see a collapse on its way: P1.3.0's long SimSiam drive went from 276 to 2.4 inside it.
    """
    readings = [(float(r["step"]), value) for r in health for value in _finite_series([r], key)]
    start = readings[0][1] if readings else 0.0
    if start <= 0:
        return {f"{name}_start": None, f"{name}_lowest_share": None, f"{name}_fell_at_step": None}
    return {
        f"{name}_start": start,
        f"{name}_lowest_share": min(value for _, value in readings) / start,
        f"{name}_fell_at_step": next((step for step, value in readings if value < warn_share * start), None),
    }


def tier_b_report(
    live_health: list[dict[str, Any]],
    *,
    canary_chance: float,
    thresholds: dict[str, float] | None = None,
    canary_key: str = "knn_acc",
    rankme_key: str = "rankme",
) -> dict[str, Any]:
    """The Tier-B sanity-of-readings verdict — a reproducible, *loose* plausibility floor.

    Not a degradation read, and not the Tier-A wiring gate: it confirms the logged trajectory is
    *plausible* the way P1.0.2's acceptance bar describes — RankMe stays in a sane range, drift
    accumulates off zero, and the labelled canary sits above chance. Deliberately loose (floors on
    *aggregates*, never a per-checkpoint gate): the canary is the thin channel — its mean clears
    chance by only a few points and *individual* checkpoints dip below chance — so a per-step canary
    gate would flap ``passed=false`` on a perfectly healthy drive (RankMe stays comfortably in range
    and the projector drift accumulates fine; the canary is the one that needs the aggregate floor —
    audit P1.0 B1 / C2). Downstream studies can tighten the thresholds as their diets bite harder.

    Two checks only *warn*, and are no part of ``passed``: the encoder's RankMe and the projector's, each against its
    own first reading (``rankme_warn_share``, ``rankme_proj_warn_share``). They are logged and stand under ``warnings``;
    no reading and no verdict changes. An arm without a projector (MAE) gets no projector warning.

    Args:
        live_health: The live arm's (projected) health records.
        canary_chance: Random-guess accuracy for the canary probe (``1 / #canary classes``).
        thresholds: Overrides for :data:`DEFAULT_TIER_B_THRESHOLDS` (``rankme_lo`` / ``rankme_hi`` /
            ``min_final_drift`` / ``canary_margin`` / ``rankme_warn_share`` / ``rankme_proj_warn_share``).
        canary_key: The labelled-probe key averaged for the above-chance check.
        rankme_key: The RankMe key range-checked (the backbone surface, logged for both families).

    Returns:
        The Tier-B report: per-criterion booleans, the warnings, the reported aggregates, the thresholds, and
        the overall ``passed``.
    """
    t = {**DEFAULT_TIER_B_THRESHOLDS, **(thresholds or {})}
    rankme = _finite_series(live_health, rankme_key)
    rankme_in_range = bool(rankme) and all(t["rankme_lo"] <= v <= t["rankme_hi"] for v in rankme)

    drift_key, drift_final = None, None
    for key in _TIER_B_DRIFT_KEYS:
        series = _finite_series(live_health, key)
        if series:
            drift_key, drift_final = key, series[-1]
            break
    drift_accumulated = drift_final is not None and drift_final > t["min_final_drift"]

    canary = _finite_series(live_health, canary_key)
    canary_mean = (sum(canary) / len(canary)) if canary else None
    canary_above_chance = canary_mean is not None and canary_mean > canary_chance + t["canary_margin"]

    fall = _rankme_fall(live_health, rankme_key, t["rankme_warn_share"], "rankme")
    fell = fall["rankme_fell_at_step"] is not None
    if fell:
        logger.warning(
            f"the encoder's {rankme_key} fell to {fall['rankme_lowest_share']:.1%} of its start "
            f"({fall['rankme_start']:.1f}), and was first under {t['rankme_warn_share']:.0%} of it at step "
            f"{fall['rankme_fell_at_step']:.0f}: read this drive as a possible collapse, whatever Tier B says."
        )
    fall_proj = _rankme_fall(live_health, "rankme_proj", t["rankme_proj_warn_share"], "rankme_proj")
    fell_proj = fall_proj["rankme_proj_fell_at_step"] is not None
    if fell_proj:
        logger.warning(
            f"the projector's rankme_proj fell to {fall_proj['rankme_proj_lowest_share']:.1%} of its start "
            f"({fall_proj['rankme_proj_start']:.1f}), and was first under {t['rankme_proj_warn_share']:.0%} of it at "
            f"step {fall_proj['rankme_proj_fell_at_step']:.0f}: a collapse shows here, and so can a healthy walk. Read "
            "it against the arm's own healthy walks, with the encoder's RankMe beside it."
        )

    return {
        "passed": bool(rankme_in_range and drift_accumulated and canary_above_chance),
        "checks": {
            "rankme_in_range": rankme_in_range,
            "drift_accumulated": bool(drift_accumulated),
            "canary_above_chance": bool(canary_above_chance),
        },
        "warnings": {"rankme_fell": fell, "rankme_proj_fell": fell_proj},
        "reported": {
            "rankme_min": min(rankme) if rankme else None,
            "rankme_max": max(rankme) if rankme else None,
            **fall,
            **fall_proj,
            "drift_key": drift_key,
            "final_drift": drift_final,
            "canary_key": canary_key,
            "canary_mean": canary_mean,
            "canary_chance": canary_chance,
        },
        "thresholds": t,
    }


def emitted_signals(health: list[dict[str, Any]]) -> list[str]:
    """The instrument signals present across a health series (bookkeeping fields excluded).

    Args:
        health: The arm's health records (one per checkpoint).

    Returns:
        The sorted union of signal keys logged over the checkpoints.
    """
    keys: set[str] = set()
    for record in health:
        keys |= {k for k in record if k not in _BOOKKEEPING}
    return sorted(keys)


def split_channels(signals: list[str]) -> dict[str, list[str]]:
    """Partition signals into the label-free vector and the labelled canary channel.

    Args:
        signals: The emitted signal keys.

    Returns:
        ``{"label_free": [...], "canary": [...]}`` — the canary holds the labelled probes
        (``knn_acc`` / ``linear_acc`` and their per-stratum slices), the label-free vector holds the
        rest.
    """
    canary = sorted(s for s in signals if canary_base(s) is not None)
    label_free = sorted(s for s in signals if canary_base(s) is None)
    return {"label_free": label_free, "canary": canary}


def with_grad_norm(arm: Arm) -> list[dict[str, Any]]:
    """The arm's health records with the per-step ``grad_norm`` joined on (the instability reader).

    The loop logs the pre-clip gradient norm on the *loss* series, one value per step; the monitor's
    health dict does not carry it. Each checkpoint gets the **max** grad norm over the steps since the
    previous checkpoint (inclusive of its own step) — so a spike between sparse checkpoints is not
    lost; at ``eval_every=1`` this is simply that step's norm. Arms with no loss series (the frozen
    B5) pass through unchanged.

    Args:
        arm: A completed harness arm.

    Returns:
        New health records (the originals are not mutated).
    """
    norms = sorted((int(r["step"]), float(r["grad_norm"])) for r in arm.loss_records if r.get("grad_norm") is not None)
    if not norms:
        return arm.health
    out: list[dict[str, Any]] = []
    i = 0  # one sweep over the sorted norms: checkpoint steps ascend, so each window starts where the last ended
    for record in arm.health:
        step = int(record["step"])
        window_max: float | None = None
        while i < len(norms) and norms[i][0] <= step:
            window_max = norms[i][1] if window_max is None else max(window_max, norms[i][1])
            i += 1
        out.append({**record, "grad_norm": window_max} if window_max is not None else dict(record))
    return out


def with_step_signals(arm: Arm, health: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``health`` with the per-step signals of :data:`_STEP_SIGNALS` joined on, when the arm's method logs them.

    Each checkpoint gets the **mean** over the steps since the previous one (its own included), since a single batch's
    value is noisy. The per-step values stay in the run log's ``terms`` series.

    Args:
        arm: A completed harness arm.
        health: Its health records, in checkpoint order.

    Returns:
        New health records; ``health`` itself for a method that logs none of these signals.
    """
    logged = sorted((r for r in arm.terms if any(s in r for s in _STEP_SIGNALS)), key=lambda r: int(r["step"]))
    if not logged:
        return health
    out: list[dict[str, Any]] = []
    i = 0
    for record in health:
        window: list[dict[str, Any]] = []
        while i < len(logged) and int(logged[i]["step"]) <= int(record["step"]):
            window.append(logged[i])
            i += 1
        means = {s: sum(float(r[s]) for r in window) / len(window) for s in _STEP_SIGNALS} if window else {}
        out.append({**record, **means})
    return out


def project_health(health: list[dict[str, Any]], keep: list[str] | None) -> list[dict[str, Any]]:
    """Restrict each health record to the configured signals (plus bookkeeping), or pass through.

    This is the log/un-log lever: ``keep=None`` logs everything the monitor emitted; a list keeps
    only those signals (the bookkeeping fields are always retained).

    Args:
        health: The arm's health records.
        keep: The signals to keep, or ``None`` to keep all.

    Returns:
        The (possibly projected) health records.
    """
    if keep is None:
        return health
    allowed = _BOOKKEEPING | set(keep)
    return [{k: v for k, v in record.items() if k in allowed} for record in health]


def channel_completeness(health: list[dict[str, Any]], expected: list[str]) -> dict[str, Any]:
    """Check every expected signal is present (non-``None``) at every checkpoint.

    Args:
        health: The (projected) health records.
        expected: The signals that must appear at every checkpoint.

    Returns:
        The completeness report: the ``complete`` verdict, the expected set, and any per-step gaps.
    """
    missing: dict[str, list[str]] = {}
    for record in health:
        absent = [s for s in expected if record.get(s) is None]
        if absent:
            missing[str(int(record["step"]))] = absent
    return {
        "complete": not missing,
        "expected": sorted(expected),
        "missing": missing,
        "num_checkpoints": len(health),
    }


def build_deploy_report(
    *,
    config_header: dict[str, Any],
    family: Backbone,
    live: Arm,
    expected_signals: list[str],
    pc: Arm | None = None,
    b5: Arm | None = None,
    leak: dict[str, Any] | None = None,
    log_signals: list[str] | None = None,
    canary_chance: float | None = None,
    tier_b_thresholds: dict[str, float] | None = None,
    study: str = "P1.0.2",
) -> dict[str, Any]:
    """Assemble the deploy corpus — the config, the trust-annotated channels, the arms, the validation.

    Args:
        config_header: The run's factor levels (backbone, diet, seed, device, …).
        family: The backbone family (drives the trust annotation).
        live: The live arm (the system under test — its health series is the corpus).
        expected_signals: The signals Tier-A completeness requires at every checkpoint.
        pc: Optional manufactured-pathology gate arm.
        b5: Optional frozen-floor gate arm.
        leak: Optional long-horizon leak report (adds the flat-memory check to the verdict).
        log_signals: Optional restriction of the logged signals (``None`` logs all emitted).
        canary_chance: Random-guess accuracy for the canary probe (``1 / #canary classes``). When
            given, the reproducible **Tier-B** sanity-of-readings verdict is computed and attached
            under ``tier_b`` — separate from the Tier-A ``validation.passed`` wiring gate.
        tier_b_thresholds: Optional overrides for the loose Tier-B plausibility floor.
        study: The study the corpus is produced for (the harness serves P1.0.2 and P1.1).

    Returns:
        The deploy-corpus dict, ready to serialize.
    """
    arms = [a for a in (live, pc, b5) if a is not None]
    projected = {a.role: project_health(with_step_signals(a, with_grad_norm(a)), log_signals) for a in arms}
    live_health = projected[live.role]

    signals = emitted_signals(live_health)
    channels = split_channels(signals)
    trust = annotate(signals, family)
    completeness = channel_completeness(live_health, expected_signals)

    finite = all_finite(*arms)
    channels_present = bool(channels["label_free"] and channels["canary"])
    trust_complete = all(any(v["status"] != "uncalibrated" for v in trust.get(s, [])) for s in expected_signals)

    checks = [finite, channels_present, completeness["complete"], trust_complete]
    if leak is not None:
        checks.append(bool(leak["flat"]))
    validation = {
        "finite": finite,
        "channels_present": channels_present,
        "channel_complete": completeness["complete"],
        "trust_complete": trust_complete,
        "memory_flat": (bool(leak["flat"]) if leak is not None else None),
        "passed": all(checks),
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "study": study,
        "config": config_header,
        "backbone_family": family.value,
        "channels": channels,
        "trust": trust,
        "arms": {
            role: {"run_name": next(a.name for a in arms if a.role == role), "health": h}
            for role, h in projected.items()
        },
        "completeness": completeness,
        "validation": validation,
    }
    if leak is not None:
        report["leak_check"] = leak
    if canary_chance is not None:
        report["tier_b"] = tier_b_report(live_health, canary_chance=canary_chance, thresholds=tier_b_thresholds)
    return report
