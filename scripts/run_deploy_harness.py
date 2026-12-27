"""P1.0.2 deployment-prototype de-risker harness entry point.

Streams a configurable BDD driving diet (the :class:`~cafl4ds.data.regime.RegimeStream`) through a
config-selected backbone (``backbone=mae|je``) and logs a Phase-0-informed **multivariate** health
signal — a label-free vector plus a labelled canary channel, every signal annotated with its Phase-0
calibrated status (:mod:`cafl4ds.health_trust`) — into a self-describing deploy corpus. It reads **no
degradation**: the acceptance bar is the two-tier validation (Tier-A wiring check + Tier-B
sanity-of-readings). The corpus + the exact config are the primary hand-off; the pipeline is the means.

Examples:
    Tier-A wiring check (fresh clone, no dataset needed)::

        uv run python scripts/run_deploy_harness.py data=attr_synthetic img_size=32 eval_every=3

    The default BDD diet, joint-embedding backbone::

        uv run python scripts/run_deploy_harness.py data=bdd bdd_root=/abs/path/to/bdd backbone=je

    MAE backbone, downscaled for a low-memory box, gate arms off::

        uv run python scripts/run_deploy_harness.py data=bdd bdd_root=/abs/p backbone=mae img_size=128 gate_arms=false
"""

import copy
import json
import shutil
import subprocess
import sys
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import hydra
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from cafl4ds import branch, deploy, deploy_corpus, drive_state, harness, optim_groups, warmup
from cafl4ds.data.attributes import AttributeSource
from cafl4ds.data.regime import RegimeStream
from cafl4ds.data.streams import StreamBatch
from cafl4ds.health_trust import CANARY_SIGNALS, DEFAULT_LABEL_FREE_SIGNALS, Backbone, backbone_family
from cafl4ds.leg_checkpoints import AveragingStream, CheckpointingStream
from cafl4ds.monitor import HealthMonitor, group_key
from cafl4ds.run_log import read_run
from cafl4ds.ssl.base import SSLMethod, apply_encoder_init
from cafl4ds.ssl.vicreg import NeighbourFeed, VICReg, begin_drive

logger.remove()
logger.add(sys.stdout, level="INFO")


def _live_method(config: DictConfig) -> SSLMethod:
    """Instantiate the selected backbone and apply its initialization.

    Precedence: a ``well`` (a full-method warm well from ``scripts/warm_well.py``) resumes the model
    intact — encoder *and* head — so a warm drive starts from genuine competence with no fresh-head
    transient (P0.3.9). With no well, the ``init`` factor applies (``from_scratch`` / encoder-only
    ``pretrained``) exactly as the Phase-0 harness.
    """
    method: SSLMethod = instantiate(config.ssl, encoder=instantiate(config.encoder))
    checkpoint = config.init.checkpoint
    if config.init.mode == "pretrained" and not checkpoint:
        checkpoint = str(Path(to_absolute_path(config.pretrain_dir)) / f"{method.name}.pt")
    apply_encoder_init(method.encoder, config.init.mode, checkpoint)
    if config.get("well"):
        warmup.load_well(method, to_absolute_path(str(config.well)))
    return method


def _anchor_method(config: DictConfig) -> SSLMethod:
    """Build the frozen drift-anchor model — the selected backbone resumed from the ``anchor`` well.

    It is placed on ``config.device``, the device the live model is read on, so drift measures the
    model moving and carries no CPU-vs-accelerator numerical floor.
    """
    anchor: SSLMethod = instantiate(config.ssl, encoder=instantiate(config.encoder))
    warmup.load_well(anchor, to_absolute_path(str(config.anchor)))
    anchor.to(config.device)
    return anchor


@dataclass
class _Feed:
    """What the live arm drives, and what it continues from."""

    stream: Iterable[StreamBatch]
    branch: dict[str, Any] | None = None  # the branch record (P1.1.1; None on a plain drive)
    saver: drive_state.StateSaver | None = None
    resumed: dict[str, Any] | None = None  # the full state to continue from (P1.3.0)


def _state_dir(config: DictConfig, out_dir: Path) -> Path:
    """Where a seed's checkpoints and full states land."""
    return out_dir / "checkpoints" / f"s{config.seed}"


def _length_free(config: DictConfig, method: SSLMethod) -> bool:
    """Whether nothing in the drive depends on its length: no learning-rate schedule that spans it, nor the method's."""
    schedule = config.get("schedule")
    return method.length_free and (not schedule or schedule.get("warmup_steps") is not None)


def _dent(config: DictConfig, method: SSLMethod, monitor: HealthMonitor, step: int) -> dict[str, Any]:
    """Apply ``damage.*`` to a branch's start, with a canary reading just before and just after it."""
    damage: DictConfig = config.get("damage") or OmegaConf.create({})
    pre = monitor.measure(method, step)
    dent = branch.damage_method(
        method,
        str(damage.get("mode", "none")),
        int(damage.get("k", 0)),
        scale=float(damage.get("scale", 0.0)),
        seed=int(damage.get("seed", 0)),
    )
    return {
        "damage": {**{k: damage.get(k) for k in ("mode", "k", "scale", "seed")}, **dent},
        "pre": pre,
        "post": monitor.measure(method, step),
    }


def _from_checkpoint(
    config: DictConfig, stream: RegimeStream, method: SSLMethod, monitor: HealthMonitor
) -> dict[str, Any]:
    """Start a P1.1.1 branch from a saved model (``resume.checkpoint``), its optimizer fresh; returns its record."""
    path = to_absolute_path(str(config.resume.checkpoint).format(seed=int(config.seed)))
    start = 0 if config.get("recovery_steps") else int(config.resume.get("step") or 0)
    warmup.load_well(method, path)
    # A drive branch continues the drive's schedules from `start` (DINO's teacher momentum; P1.1.4):
    # restarting them would give the branch, and its dose-0 twin, a different drive from the original.
    method.set_horizon(len(stream), start=start)
    method.to(config.device)
    dent = _dent(config, method, monitor, start - 1)
    phase = "recover" if config.get("recovery_steps") else "drive"
    return {"checkpoint": path, "phase": phase, "start_step": start, **dent}


def _from_state(
    config: DictConfig, stream: RegimeStream, method: SSLMethod, monitor: HealthMonitor
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Start a branch from a full state (``resume.state``, P1.3.0); returns the state and the branch record.

    The optimizer, the schedules, the random draws and the log go on from the state, so an unchanged, undamaged branch
    is the saved drive continued. The canary readings around the damage leave the drift reference as it was saved.
    """
    path = to_absolute_path(str(config.resume.state).format(seed=int(config.seed)))
    state = drive_state.load_state(path)
    free = _length_free(config, method)
    changed = drive_state.check_resume(state, _settings(config), stream, length_free=free, branch=True)
    drive_state.restore_model(method, monitor, state)
    method.to(config.device)
    start = int(state["step"])
    dent = _dent(config, method, monitor, start - 1)
    monitor.load_state_dict(state["monitor"])
    record = {"state": path, "phase": "drive", "start_step": start, "changed": changed, "parent": state["branch"]}
    return state, {**record, **dent}


def _checkpoint_steps(config: DictConfig, stream: RegimeStream, start: int, stop: int) -> list[int] | None:
    """The steps a drive over ``[start, stop)`` saves its model before (``None``: it saves none, not even its end)."""
    resume, recovery = config.get("resume") or {}, config.get("recovery_steps")
    legs, every = config.get("checkpoint_legs"), config.get("checkpoint_every")
    if not legs and not every:
        return None
    steps: list[int] = []
    if legs and str(legs) != "final" and not recovery:
        steps = [s for s in stream.leg_boundary_steps if s > start]
    if str(legs) == "steps":  # P1.2.1: a handful of chosen steps — a long drive has too many legs to keep
        # a value in (0, 1) is a fraction of the drive's batches (its exact length is known only here)
        chosen = [round(float(s) * len(stream)) if 0 < float(s) < 1 else int(s) for s in config.checkpoint_steps]
        steps = [s for s in chosen if s > start]
    if every:  # P1.3.0: a steady cadence, on the drive's own step grid
        if int(every) <= 0:
            raise ValueError(f"checkpoint_every must be > 0; got {every}.")
        steps = sorted({*steps, *(s for s in range(int(every), stop, int(every)) if s > start)})
    if (resume.get("checkpoint") or resume.get("state")) and not recovery and resume.get("save_start"):
        # P1.1.4: the branch's own start state, after the damage and before its first step, for the ladder
        steps = sorted({*steps, start})
    if config.get("checkpoint_start") and not recovery:
        # P1.3.0: the drive's own start state, before its first step (step00000.pt for a drive), so a zero-lr drive
        # can be certified against it on every arm, DINO's included (its start is built, not loaded from a well)
        steps = sorted({*steps, start})
    return steps


def _start(
    config: DictConfig, stream: RegimeStream, method: SSLMethod, monitor: HealthMonitor, latest: dict[str, Any] | None
) -> tuple[int, dict[str, Any] | None, dict[str, Any] | None]:
    """Put the model in the state the command starts from.

    Returns:
        The step the command starts at, its branch record (``None`` on a plain drive), and the full state it goes on
        from: the ``latest`` one of a killed drive, or a ``resume.state``'s (``None``: neither).
    """
    resume: DictConfig = config.get("resume") or OmegaConf.create({})
    if config.get("recovery_steps") and not resume.get("checkpoint"):
        raise ValueError("recovery_steps needs resume.checkpoint (the state to recover from).")
    if resume.get("checkpoint") and resume.get("state"):
        raise ValueError("give resume.checkpoint (the model alone) or resume.state (the full state), not both.")
    if latest is not None:
        free = _length_free(config, method)
        drive_state.check_resume(latest, _settings(config), stream, length_free=free, branch=False)
        drive_state.restore_model(method, monitor, latest)
        record: dict[str, Any] | None = latest["branch"]
        return int(record["start_step"]) if record else 0, record, latest
    state = None
    if resume.get("checkpoint"):
        record = _from_checkpoint(config, stream, method, monitor)
    elif resume.get("state"):
        state, record = _from_state(config, stream, method, monitor)
    else:
        return 0, None, None
    source = record.get("checkpoint") or record.get("state")
    logger.info(f"branch from {source}: {record['phase']} at step {record['start_step']}, damage={record['damage']}")
    return int(record["start_step"]), record, state


def _feed(
    config: DictConfig,
    stream: RegimeStream,
    method: SSLMethod,
    monitor: HealthMonitor,
    out_dir: Path,
    latest: dict[str, Any] | None = None,
    git_sha: str | None = None,
) -> _Feed:
    """The stream the live arm drives, with its checkpoints, and where the arm starts.

    A plain drive streams the walk (or its IID control). A **branch** (P1.1.1) starts from a saved
    checkpoint instead of the well (``resume.checkpoint``): it either continues the drive from
    ``resume.step`` — optionally after damaging the encoder (``damage.*``) — or, with
    ``recovery_steps``, runs the recovery pass over the well's stationary pool. A branch reads the
    canary just before and just after the damage (identical at dose 0), so the immediate dent is on
    record and every dose consumes the same RNG. A branch from a full state (``resume.state``, P1.3.0) keeps the
    optimizer, the schedules and the random draws too. ``checkpoint_legs`` saves every remaining leg
    boundary (``true``), only the end state (``final``), or before each ``checkpoint_steps`` step and at
    the end (``steps``); ``checkpoint_every`` adds a steady cadence.

    ``latest`` is the state a killed drive left (``full_state.every``). The drive then goes on from there, over the
    batches and checkpoints its command would have covered, and whatever started it (a well, a branch and its damage)
    is already in that state.
    """
    start, record, resumed = _start(config, stream, method, monitor, latest)
    first = start if latest is None else int(latest["step"])
    whole = bool((config.get("resume") or {}).get("state"))  # a branch from a full state counts as its own drive does
    recovery, limit = config.get("recovery_steps"), config.get("max_steps")
    base: Iterable[StreamBatch] = branch.recovery_batches(stream, int(recovery)) if recovery else stream
    length = len(base)  # type: ignore[arg-type]
    # P1.2.5 Part E: the drive's first steps, its schedules still set by the full drive
    stop = min(length, int(limit) + (0 if whole else start)) if limit else length
    fed = base if first == 0 and stop == length else branch.ResumedStream(base, first, stop)
    checkpoints = None
    steps = _checkpoint_steps(config, stream, start, stop)
    if steps is not None:
        saved = latest["index"] if latest is not None else []
        seen = first if whole else first - start
        checkpoints = fed = CheckpointingStream(fed, method, steps, _state_dir(config, out_dir), saved, seen)
    saver = _saver(config, stream, fed, out_dir, record, checkpoints, first, git_sha)
    return _Feed(saver if saver is not None else fed, record, saver, resumed)


def _saver(
    config: DictConfig,
    stream: RegimeStream,
    fed: Iterable[StreamBatch],
    out_dir: Path,
    record: dict[str, Any] | None,
    checkpoints: CheckpointingStream | None,
    first: int,
    git_sha: str | None,
) -> drive_state.StateSaver | None:
    """The wrapper that saves the drive's full state (``full_state.*``), or ``None`` when nothing asks for one."""
    options: DictConfig = config.get("full_state") or OmegaConf.create({})
    chosen = options.get("steps") or []
    if not (chosen or options.get("every") or options.get("final")):
        return None
    return drive_state.StateSaver(
        fed,
        _state_dir(config, out_dir),
        {"config": _settings(config), "branch": record, "git_sha": git_sha},
        stream,
        start=first,
        steps=[round(float(s) * len(stream)) if 0 < float(s) < 1 else int(s) for s in chosen],
        every=int(options.every) if options.get("every") else None,
        final=bool(options.get("final")),
        checkpoints=checkpoints,
    )


def _latest_state(config: DictConfig, out_dir: Path, git_sha: str | None) -> dict[str, Any] | None:
    """The state a killed run of this command left in its run directory (``None``: start from the beginning)."""
    path = _state_dir(config, out_dir) / drive_state.LATEST
    if not (config.get("full_state") or {}).get("every") or not path.is_file():
        return None
    state = drive_state.load_state(path)
    logger.info(f"seed {config.seed}: going on from step {state['step']} ({path})")
    if state["git_sha"] != git_sha:
        logger.warning(f"the drive began on commit {state['git_sha']} and goes on on {git_sha}.")
    return state


def _record_resume(config: DictConfig, out_dir: Path, state: dict[str, Any], git_sha: str | None) -> None:
    """Note in ``resumes.json``, beside the checkpoints, that a killed drive went on: the step, and both commits.

    It is the only trace: the report and the corpus stay those of an uninterrupted drive.
    """
    log = _state_dir(config, out_dir) / "resumes.json"
    entries = json.loads(log.read_text(encoding="utf-8")) if log.is_file() else []
    entries.append({"step": state["step"], "saved_by": state["git_sha"], "resumed_by": git_sha})
    log.write_text(json.dumps(entries, indent=2), encoding="utf-8")


def _well_frames(stream: RegimeStream) -> Iterator[torch.Tensor]:
    """The well's frames in batches — the unlabelled pool a method primes on before step 0 (built only if consumed)."""
    images = stream.labelled_pool("well").images
    if len(images):
        yield from images.split(stream.batch_size)


def _run_live(
    config: DictConfig, out_dir: Path, name: str, source: AttributeSource, git_sha: str | None = None
) -> tuple[harness.Arm, RegimeStream, dict[str, Any] | None]:
    """Run the live backbone over the regime diet, logging the full multivariate health vector.

    Returns the completed arm, the stream it drove (its era names, leg composition, realized
    familiarity and probe sizes describe the corpus), and the branch record (P1.1.1; ``None`` on a
    plain drive). ``source`` is the one decoded attribute source threaded through every arm, so the
    corpus is decoded once per drive (not re-decoded per arm).

    Raises:
        ValueError: If the ``well`` or ``anchor`` was reserved with a different split than this
            drive (:func:`cafl4ds.warmup.check_split`).
    """
    latest = _latest_state(config, out_dir, git_sha)
    torch.manual_seed(int(config.seed))
    method = _live_method(config)
    if backbone_family(method.name) is not Backbone(str(config.family)):
        logger.warning(
            f"config family={config.family!r} disagrees with the instantiated backbone "
            f"{method.name!r} ({backbone_family(method.name).value}) — check the backbone override."
        )
    stream = instantiate(config.stream, source=source)
    method.set_horizon(len(stream))  # DINO's teacher momentum is scheduled over the drive
    resume = config.get("resume") or {}
    if not (config.get("well") or resume.get("checkpoint") or resume.get("state") or latest):
        # (a resumed state carries its own)
        with torch.random.fork_rng():  # the estimate's crops must not shift the drive's RNG draws
            method.to(torch.device(str(config.device))).prime(_well_frames(stream))
    # P1.2.4's off-domain drives resume a BDD well on another source, whose split cannot match: the one
    # deliberate exception (resume_check_split=false).
    for path in {
        str(p) for p in (config.get("well"), config.get("anchor")) if p and config.get("resume_check_split", True)
    }:
        warmup.check_split(to_absolute_path(path), stream.split_fingerprint())
    if not config.get("resume", {}).get("checkpoint"):  # P1.3.0, VICReg: a resumed state is in its checkpoint
        begin_drive(method, stream, str(config.device))
    logger.info(
        f"deploy '{name}': backbone={method.name}, order={stream.order}, {stream.num_eras} eras, "
        f"{len(stream)} batches, dev={config.device}"
    )
    monitor = instantiate(config.monitor, eval_sets=stream.eval_sets)
    if config.get("anchor"):
        with torch.random.fork_rng():  # building the anchor must not shift the arm's RNG draws
            monitor.anchor_drift(_anchor_method(config))
    feed = _feed(config, stream, method, monitor, out_dir, latest, git_sha)
    if latest is not None:
        _record_resume(config, out_dir, latest, git_sha)
    fed = feed.stream
    if config.get("ema"):  # P1.2.4: a weight average beside the drive, saved as checkpoints/s<seed>/ema_final.pt
        fed = AveragingStream(
            fed,
            method,
            float(config.ema),
            _state_dir(config, out_dir) / "ema_final.pt",
            bias_correction=bool(config.get("ema_bias_correction", False)),
        )
        if feed.saver is not None:
            feed.saver.averaging = fed
    optimizer = _optimizer(config, method)
    schedule = config.get("schedule")
    if isinstance(method, VICReg) and method.wants_neighbours:  # P1.3.0: hand it each batch's neighbours
        fed = NeighbourFeed(fed, method)
    arm = harness.run_stream_arm(
        name=f"{name}_live",
        role="live",
        method=method,
        stream=fed,
        optimizer=optimizer,
        selection_filter=instantiate(config.filter),
        monitor=monitor,
        out_dir=out_dir,
        eval_every=config.eval_every,
        scheduler=instantiate(schedule, optimizer=optimizer, total_steps=len(stream)) if schedule else None,
        device=config.device,
        log_diversity=bool(config.get("batch_diversity", False)),
        saver=feed.saver,
        resumed=feed.resumed,
    )
    return arm, stream, feed.branch


def _optimizer(config: DictConfig, method: SSLMethod) -> torch.optim.Optimizer:
    """The live arm's optimizer: one group, or P1.2.2's protections (``param_groups``) when asked for."""
    groups = config.get("param_groups") or {}
    if groups.get("layer_decay") is None and not groups.get("no_decay"):
        return instantiate(config.optim, params=method.parameters())
    params = optim_groups.param_groups(
        method,
        lr=float(config.optim.lr),
        weight_decay=float(config.optim.weight_decay),
        layer_decay=groups.get("layer_decay"),
        no_decay=bool(groups.get("no_decay")),
        decoder_pos_embed_no_decay=bool(groups.get("decoder_pos_embed_no_decay", False)),
    )
    return instantiate(config.optim, _partial_=True)(params)  # plain dicts: instantiate would wrap them in DictConfig


def _probe_query_counts(stream: RegimeStream) -> dict[str, int]:
    """Query images behind each canary reading: ``pooled``, plus one per probe group (its metric suffix)."""
    query = stream.eval_sets.probe_query
    counts = {"pooled": int(query.labels.shape[0])}
    if query.groups is not None:
        for gid in sorted(set(query.groups.tolist())):
            name = group_key(stream.eval_sets.group_names.get(gid, str(gid)))
            counts[name] = int((query.groups == gid).sum().item())
    return counts


def _run_gate_arms(
    config: DictConfig, out_dir: Path, name: str, grid: list[tuple[int, int]], source: AttributeSource
) -> tuple[harness.Arm, harness.Arm]:
    """Run the optional PC (manufactured collapse) and B5 (frozen floor) gate arms on the diet.

    Args:
        config: The composed deploy config.
        out_dir: Directory the arm logs are written to.
        name: The run name prefix.
        grid: The live arm's ``(step, era)`` checkpoints — B5 is stamped onto them (measured only).
        source: The one decoded attribute source (shared with the live arm — the gate streams reuse
            its cached decode rather than re-decoding the corpus).

    Returns:
        The ``(pc, b5)`` gate arms.
    """
    # B5: the frozen, init-matched floor — re-seeded to the live arm's init, measured only.
    torch.manual_seed(int(config.seed))
    b5_method = _live_method(config)
    b5 = harness.run_frozen_arm(
        name=f"{name}_b5",
        frozen_method=copy.deepcopy(b5_method),
        monitor=instantiate(config.monitor, eval_sets=instantiate(config.stream, source=source).eval_sets),
        grid=grid,
        device=config.device,
    )
    # PC: the manufactured-collapse control (anti-collapse-off SimSiam), from scratch, multi-epoch.
    torch.manual_seed(int(config.seed))
    pc_method = instantiate(config.pc.ssl, encoder=instantiate(config.encoder))
    apply_encoder_init(pc_method.encoder, "from_scratch")
    pc_stream = instantiate(config.stream, source=source)
    pc = harness.run_stream_arm(
        name=f"{pc_method.name}_pc",
        role="pc",
        method=pc_method,
        stream=pc_stream,
        optimizer=instantiate(config.optim, params=pc_method.parameters()),
        selection_filter=instantiate(config.filter),
        monitor=instantiate(config.monitor, eval_sets=pc_stream.eval_sets),
        out_dir=out_dir,
        eval_every=config.eval_every,
        epochs=config.pc.epochs,
        device=config.device,
    )
    return pc, b5


def _run_leak_check(config: DictConfig, out_dir: Path, name: str, source: AttributeSource) -> dict[str, Any]:
    """Repeat the live arm over the diet, sampling RSS per pass — the Tier-A flat-memory check."""
    torch.manual_seed(int(config.seed))
    method = _live_method(config)
    optimizer = instantiate(config.optim, params=method.parameters())
    rss_samples: list[float] = []
    for p in range(int(config.long_horizon_passes)):
        stream = instantiate(config.stream, source=source)
        harness.run_stream_arm(
            name=f"{name}_leak_p{p}",
            role="live",
            method=method,  # one model, repeated passes = a longer horizon
            stream=stream,
            optimizer=optimizer,
            selection_filter=instantiate(config.filter),
            monitor=instantiate(config.monitor, eval_sets=stream.eval_sets),
            out_dir=out_dir,
            eval_every=config.eval_every,
            device=config.device,
        )
        rss_samples.append(harness.rss_mb())
        logger.info(f"leak-check pass {p}: RSS {rss_samples[-1]:.1f} MiB")
    return harness.leak_report(rss_samples, growth_frac_max=float(config.long_horizon_growth_frac_max))


def _run_name(config: DictConfig, seed: int) -> str:
    """The prefix of a seed's run logs."""
    return f"{config.run_name or f'{config.family}_deploy'}_s{seed}"


def _build(
    config: DictConfig, out_dir: Path, seed: int, source: AttributeSource | None = None, git_sha: str | None = None
) -> tuple[dict[str, Any], dict[int, str], dict[int, Any]]:
    """Run the arms for one seed, read the multivariate signal, and assemble the deploy report."""
    config.seed = seed  # drive per-seed determinism (the held-out reservation is fixed by canary_seed)
    name = _run_name(config, seed)
    if source is None:
        source = instantiate(config.data)  # decode once, thread through every arm (cached — see A2)
    live, stream, branched = _run_live(config, out_dir, name, source, git_sha)
    family = Backbone(str(config.family))

    grid = harness.health_grid(live)
    pc, b5 = _run_gate_arms(config, out_dir, name, grid, source) if config.gate_arms else (None, None)
    leak = _run_leak_check(config, out_dir, name, source) if config.long_horizon else None

    log_signals = list(config.log_signals) if config.log_signals else None
    expected = log_signals or [*DEFAULT_LABEL_FREE_SIGNALS[family], *CANARY_SIGNALS]

    # Tier-B sanity-of-readings inputs: chance is 1/(#canary scenes); the loose plausibility floor
    # comes from the `tier_b` config block. Computed on the live series, kept separate from the
    # Tier-A `passed` wiring verdict.
    canary_chance = (1.0 / source.num_canary_classes) if source.num_canary_classes else None
    tier_b = {k: float(v) for k, v in config.tier_b.items()} if config.get("tier_b") else None

    header = {
        "backbone": config.family,
        "I": config.init.mode,
        "warm": bool(config.get("well")),
        "diet": "regime",
        "order": str(config.stream.get("order", "walk")),
        "block_size": config.stream.get("block_size"),
        "stratified_canary": bool(config.stream.get("stratify_canary", False)),
        "well_fraction": float(config.stream.get("well_fraction", 0.0)),
        "well_overlap": float(config.stream.get("well_overlap", 0.0)),
        "anchor": (str(config.anchor) if config.get("anchor") else None),
        "familiarity": stream.familiarity,
        "n_probe_query": _probe_query_counts(stream),
        "A": _target_leaf(config.filter),
        "seed": int(seed),
        "img_size": int(config.img_size),
        "device": str(config.device),
        "gate_arms": bool(config.gate_arms),
        "branch": branched,
    }
    if hasattr(
        stream, "describe"
    ):  # P1.3.0's video stream: its path, its batch rule, and what it held out and streamed
        header |= {"diet": "video", "video": stream.describe()}
    report = deploy.build_deploy_report(
        config_header=header,
        family=family,
        live=live,
        expected_signals=list(expected),
        pc=pc,
        b5=b5,
        leak=leak,
        log_signals=log_signals,
        canary_chance=canary_chance,
        tier_b_thresholds=tier_b,
        study=str(config.study),
    )
    _log_verdict(report)
    return report, stream.era_names, stream.era_composition()


def _head_commit(git_dir: Path) -> str | None:
    """The commit ``git_dir``'s HEAD points at, read from the files (no subprocess; ``None`` if unreadable).

    In a linked worktree ``.git`` is a file naming the worktree's own directory, which holds its HEAD, and the
    branches live in the main checkout's.
    """
    try:
        if git_dir.is_file():
            git_dir = git_dir.parent / git_dir.read_text(encoding="utf-8").strip().removeprefix("gitdir: ")
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref: "):
            return head or None
        ref = head[len("ref: ") :]
        common = git_dir / "commondir"
        shared = git_dir / common.read_text(encoding="utf-8").strip() if common.is_file() else git_dir
        loose = shared / ref
        if loose.is_file():
            return loose.read_text(encoding="utf-8").strip() or None
        packed = shared / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                if line.endswith(f" {ref}") and not line.startswith(("#", "^")):
                    return line.split(" ", 1)[0]
    except OSError:
        return None
    return None


def _repo_root(repo: Path | None = None) -> Path:
    """The checkout the harness runs from (``repo`` if given): the repo root above ``scripts/``."""
    return repo if repo is not None else Path(__file__).resolve().parents[1]


def _git_sha(repo: Path | None = None) -> str | None:
    """The code's git commit: the checkout's HEAD, else the hatch-vcs version's local segment, else ``None``.

    The checkout comes first. The version is fixed when the package is installed, so on an editable
    install it goes stale with every commit; and in the Gaudi container the package comes from the
    image, whose version carries no local segment at all (the P1.1 audit's G11: every P1.1.4 manifest
    had recorded ``null``). Uncommitted changes are read separately, by :func:`_git_changes`.
    """
    root = _repo_root(repo)
    sha = _head_commit(root / ".git")
    if sha is not None:
        return sha
    try:
        local = version("cafl4ds").split("+", 1)
        if len(local) > 1:
            return local[1]
    except PackageNotFoundError:
        pass
    return None


def _git_changes(repo: Path | None = None) -> list[str] | None:
    """The checkout's uncommitted changes, tracked and untracked (``git status --porcelain``).

    ``[]`` for a clean tree; ``None`` when git cannot tell (no git binary, or not a checkout). The repo
    is marked a safe directory for this one call, since in the container it belongs to another user.
    """
    root = _repo_root(repo)
    git = shutil.which("git")
    if git is None:
        return None
    try:
        status = subprocess.run(  # noqa: S603 — fixed arguments; only the repo path varies
            [git, "-c", f"safe.directory={root}", "-C", str(root), "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
            timeout=120,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return [line[3:] for line in status.stdout.splitlines() if line.strip()]


def _provenance(repo: Path | None = None, max_paths: int = 50) -> dict[str, Any]:
    """The run's code provenance for its manifest, read at launch: the commit, and whether the tree was dirty.

    Raises:
        RuntimeError: If no commit can be read, so a run never starts without provenance (P1.1 audit G11).
    """
    root = _repo_root(repo)
    sha = _git_sha(root)
    if sha is None:
        raise RuntimeError(
            f"no git provenance: {root / '.git'} is unreadable and the installed version has no commit. "
            "Run from a checkout so the manifest can record the code."
        )
    changes = _git_changes(root)
    if changes is None:
        logger.warning(f"git could not read {root}'s working tree; git_dirty is recorded as unknown.")
    elif changes:
        logger.warning(f"running on {sha} with {len(changes)} uncommitted change(s); recorded in the manifest.")
    return {
        "git_sha": sha,
        "git_dirty": None if changes is None else bool(changes),
        "git_dirty_paths": (changes or [])[:max_paths],
    }


def _target_leaf(node: DictConfig) -> str:
    """The filter's short name — the ``_target_`` class leaf (the ``A`` factor label)."""
    return str(node.get("_target_", "filter")).rsplit(".", 1)[-1]


def _log_verdict(report: dict[str, Any]) -> None:
    """Log the human-readable Tier-A wiring verdict and (when computed) the Tier-B sanity verdict."""
    val, chan = report["validation"], report["channels"]
    logger.info(
        f"{report['study']} deploy corpus (Tier-A wiring):\n"
        f"  channels: label_free={len(chan['label_free'])} signals, canary={len(chan['canary'])} signals\n"
        f"  channel_complete={val['channel_complete']}  trust_complete={val['trust_complete']}  "
        f"finite={val['finite']}  memory_flat={val['memory_flat']}\n"
        f"  Tier-A passed: {val['passed']}"
    )
    tier_b = report.get("tier_b")
    if tier_b is not None:
        rep, checks = tier_b["reported"], tier_b["checks"]
        logger.info(
            f"{report['study']} deploy corpus (Tier-B sanity-of-readings):\n"
            f"  rankme in [{rep['rankme_min']}, {rep['rankme_max']}] -> in_range={checks['rankme_in_range']}\n"
            f"  final {rep['drift_key']}={rep['final_drift']} -> accumulated={checks['drift_accumulated']}\n"
            f"  canary({rep['canary_key']}) mean={rep['canary_mean']} vs chance {rep['canary_chance']} -> "
            f"above_chance={checks['canary_above_chance']}\n"
            f"  Tier-B passed: {tier_b['passed']}"
        )


def _finished(
    config: DictConfig, out_dir: Path, seed: int
) -> tuple[dict[str, Any], dict[int, str], dict[int, Any]] | None:
    """What :func:`_build` returned for a seed that an earlier launch of this command finished (``None`` if none did).

    Only drives that keep a latest state (``full_state.every``) leave the mark this reads.

    Raises:
        ValueError: If the run directory holds a finished drive of another config, which a relaunch would overwrite.
    """
    config.seed = seed
    mark = _state_dir(config, out_dir) / "finished.json"
    if not (config.get("full_state") or {}).get("every") or not mark.is_file():
        return None
    done = json.loads(mark.read_text(encoding="utf-8"))
    if done["config"] != json.loads(json.dumps(_settings(config))):
        raise ValueError(f"{out_dir} holds a finished drive of seed {seed} under another config: use a new directory.")
    logger.info(f"seed {seed} was finished by an earlier launch: its report is read back.")
    names, composition = ({int(k): v for k, v in done[key].items()} for key in ("era_names", "composition"))
    return done["report"], names, composition


def _finish(
    config: DictConfig, out_dir: Path, report: dict[str, Any], era_names: dict[int, str], composition: dict[int, Any]
) -> None:
    """Mark the seed finished, for a relaunch of its ensemble, and drop the latest state it no longer needs."""
    if not (config.get("full_state") or {}).get("every"):
        return
    states = _state_dir(config, out_dir)
    done = {"config": _settings(config), "report": report, "era_names": era_names, "composition": composition}
    partial = states / "finished.json.tmp"
    partial.write_text(json.dumps(done), encoding="utf-8")
    partial.replace(states / "finished.json")
    (states / drive_state.LATEST).unlink(missing_ok=True)


def _settings(config: DictConfig) -> dict[str, Any]:
    """The resolved config of the current seed's drive (the ensemble it belongs to left out)."""
    settings: dict[str, Any] = OmegaConf.to_container(config, resolve=True)
    return {k: v for k, v in settings.items() if k != "seeds"}


def _diversity_rows(config: DictConfig, out_dir: Path, seed: int, era_names: dict[int, str]) -> list[dict[str, Any]]:
    """A seed's batch-diversity record, one row per step (empty when it was not logged)."""
    if not config.get("batch_diversity"):
        return []
    log = read_run(out_dir / f"{_run_name(config, seed)}_live.jsonl")
    return [
        {
            "seed": seed,
            "era_name": era_names.get(r["era"]),
            **{k: v for k, v in r.items() if k not in ("run", "series")},
        }
        for r in log
        if r["series"] == "diversity"
    ]


def run_deploy(config: DictConfig, out_dir: Path) -> dict[str, Path]:
    """Drive the seed ensemble, write the per-seed reports, and assemble the hand-off corpus.

    The Hydra-free core (so it is unit-testable on the synthetic source): runs :func:`_build` per
    seed, writes each seed's report, then unions them into the corpus under ``out_dir/corpus``.

    Args:
        config: The composed deploy config.
        out_dir: The run directory the ``reports/`` and ``corpus/`` land in.

    Returns:
        The written corpus paths (from :func:`cafl4ds.deploy_corpus.write_corpus`).
    """
    provenance = _provenance()  # read at launch: fails before any training, and before the code can change
    seeds = [int(s) for s in config.seeds] if config.get("seeds") else [int(config.seed)]
    reports_dir = out_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    reports: list[tuple[int, dict[str, Any]]] = []
    era_names: dict[int, str] = {}
    composition: dict[int, Any] = {}
    # A source that does not draw from the seed (BDD — its reservation is fixed by canary_seed) is
    # decoded once for the whole ensemble, not per seed; a seeded one (the synthetic sources) is rebuilt.
    source = None if "seed" in config.data else instantiate(config.data)
    diversity: list[dict[str, Any]] = []
    for seed in seeds:
        done = _finished(config, out_dir, seed)
        report, era_names, composition = done or _build(config, out_dir, seed, source, provenance["git_sha"])
        (reports_dir / f"{config.family}_deploy_s{seed}.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        reports.append((seed, report))
        diversity += _diversity_rows(config, out_dir, seed, era_names)
        if done is None:
            _finish(config, out_dir, report, era_names, composition)

    manifest = {
        **provenance,
        "n_seeds": len(seeds),
        "warm": bool(config.get("well")),
        "eval_every": int(config.eval_every),
    }
    paths = deploy_corpus.write_corpus(
        out_dir / "corpus",
        reports=reports,
        era_names=era_names,
        composition=composition,
        manifest=manifest,
        diversity=diversity,
    )
    logger.info(f"wrote deploy corpus ({len(reports)} seed(s)) to {paths['manifest'].parent}")

    if not all(report["validation"]["passed"] for _, report in reports):
        logger.error("Tier-A validation did NOT pass for a seed — the pipeline is mis-wired; investigate before use.")
    return paths


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="deploy")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Run the P1.0.2 deployment harness over the seed ensemble and write the hand-off corpus."""
    run_deploy(config, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
