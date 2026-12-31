r"""P1.2 readout ladder — score encoders on held-out frames for the adapted-vs-frozen (B5) contrast.

Reads any list of encoders — the off-the-shelf weights (``pretrained``, B5), a random init
(``random``), a saved well (``well``) or a drive checkpoint (``checkpoint``) — on one held-out pool,
on the plan's ascending-label ladder: frozen kNN and linear probes, and a few-shot fine-tune at each
``fewshot.ks`` labels per class (``fewshot.draws`` label draws, the same images for every encoder).
Every reading is saved as **per-image correctness** (``<out>/<encoder>.npz``) beside the shared query
metadata (``<out>/pool.npz``) and a balanced-accuracy summary (``<out>/summary.json``), so
``cafl4ds.adaptation.bootstrap_delta`` can resample seeds and images.

The pool (``pool.kind``):

* ``heldout`` — frames from a BDD split none of the encoders trained on (``pool.split``; the first
  ``pool.max_images`` attribute-valid frames of the canary scenes), split once by ``pool.seed`` into a
  fit pool and a query set. P1.2.0 reads BDD *train* for the val-trained P1.1 models; P1.2.1 reads
  BDD *val* for its train-driven models.
* ``canary`` — the regime stream's reserved canary probes (support = fit, query = query), for
  continuity with P1.1's in-run canary. Pass the drive's diet overrides so the reservation matches.
* ``selection`` — the stream's train-side selection set (``stream.select_*_per_canary``), never trained
  on: where P1.2.2 / P1.2.4 / P1.2.5 choose their recipes without reading val. Rebuilt from the source, so it
  carries every label the source does (P1.2.5 reads its whole task panel there). On the video stream it is that
  stream's own reservation (``data=bdd_clips stream=video``, P1.3.0; no drivable maps there).

``readout`` chooses what each encoder is read on (its own ``embed``, the patch-token ``mean`` or the ``cls``
token), and ``cls_rungs`` adds frozen rungs on the ``cls`` token beside it (P1.2.5). The per-patch task
(``drivable``) is read on patch tokens (``patch.*``).

``probe_strength`` sets how the linear rungs are read. ``rule: fixed`` reads every encoder at one C, as P1.2 ran.
``rule: cv`` is P1.3.1's rule: each encoder, task, readout and layer gets its own C, chosen by cross-validation inside
the probe's fit frames (:func:`cafl4ds.adaptation.choose_strength`) and used for every probe fit. The summary then
holds each choice under ``probe_strength``.

Modes: ``read`` (the ladder), ``select_lr`` (the few-shot learning-rate pick, on the first encoder —
the frozen start — against a validation reservation from the fit pool), ``screen`` (the task screen:
headroom and overlap with the scene, and the pre-registered choice or panel) and ``ceiling`` (P1.3: the room each
task leaves above the best frozen read, with the ceiling's learning rate and stopping step chosen on reserved frames).

Example::

    uv run python scripts/read_adaptation.py data=bdd bdd_root=/abs/path encoder=vit_b16_mae \\
        img_size=224 device=hpu backbone=mae encoders_file=encoders.yaml
"""

import json
import sys
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from threadpoolctl import threadpool_limits

from cafl4ds import adaptation, warmup
from cafl4ds.adaptation import FineTuneRecipe, HeldOutPool, StrengthRule
from cafl4ds.data.attributes import AttributedImages
from cafl4ds.data.video_stream import VideoStream
from cafl4ds.models.vit import TinyViTEncoder

logger.remove()
logger.add(sys.stdout, level="INFO")


def _attributed_pool(data: AttributedImages, index: torch.Tensor | None = None) -> HeldOutPool:
    """A :class:`HeldOutPool` over ``data`` (or its ``index`` frames, in that order) with every label it carries."""
    pick = index if index is not None else torch.arange(data.canary.shape[0])
    rows = pick.tolist()
    return HeldOutPool(
        images=data.images[pick],
        scene=data.canary[pick],
        stratum=data.stratum[pick] if data.stratum is not None else torch.zeros_like(data.canary[pick]),
        regime=data.era_key[pick],
        categories=[data.object_categories[i] for i in rows] if data.object_categories is not None else None,
        stratum_names=dict(data.stratum_names),
        regime_names=dict(data.regime_names),
        boxes=[data.object_boxes[i] for i in rows] if data.object_boxes is not None else None,
        drivable=data.drivable[pick] if data.drivable is not None else None,
    )


def build_pool(config: DictConfig) -> tuple[HeldOutPool, np.ndarray, np.ndarray]:
    """The held-out pool and its disjoint ``(fit, query)`` indices (see the module docstring)."""
    kind = str(config.pool.kind)
    if kind == "heldout":
        overrides = {k: config.pool[k] for k in ("split", "max_images") if config.pool.get(k) is not None}
        pool = _attributed_pool(instantiate(config.data, **overrides).load())
        fit, query = adaptation.split_pool(len(pool), float(config.pool.fit_fraction), int(config.pool.seed))
        return pool, fit, query
    if kind == "selection":  # rebuilt from the source, so every task it labels can be read (P1.2.5)
        source = instantiate(config.data)
        stream = instantiate(config.stream, source=source)
        if isinstance(stream, VideoStream):
            _check_selection_split(config, stream.split_fingerprint())
            frames, n_support = stream.selection_frames()
            pool = _attributed_pool(frames)
            return pool, np.arange(n_support), np.arange(n_support, len(pool))
        indices = stream.selection_indices
        if indices is None:
            raise ValueError("pool.kind=selection needs the drive's stream.select_*_per_canary reservation.")
        _check_selection_split(config, stream.split_fingerprint())
        support, probe = indices
        pool = _attributed_pool(source.load(), torch.cat([support, probe]))
        return pool, np.arange(support.numel()), np.arange(support.numel(), len(pool))
    if kind == "canary":
        sets = instantiate(config.stream).eval_sets
        support, probe = sets.probe_support, sets.probe_query
        groups = [s.groups if s.groups is not None else torch.zeros_like(s.labels) for s in (support, probe)]
        pool = HeldOutPool(
            images=torch.cat([support.images, probe.images]),
            scene=torch.cat([support.labels, probe.labels]),
            stratum=torch.cat(groups),
            regime=torch.full((support.labels.numel() + probe.labels.numel(),), -1, dtype=torch.long),
            stratum_names=dict(sets.group_names),
        )
        n_fit = support.labels.numel()
        return pool, np.arange(n_fit), np.arange(n_fit, len(pool))
    raise ValueError(f"pool.kind must be 'heldout', 'canary' or 'selection'; got {kind!r}.")


def _split_owners(spec: dict[str, Any]) -> list[Path]:
    """The wells whose split fingerprint describes ``spec``'s training: a well itself; a drive checkpoint's well.

    A checkpoint (``<run>/checkpoints/s<k>/<file>.pt``) names its drive's well in ``<run>/.hydra/config.yaml``
    (the drive refused a well reserved otherwise). An interpolation answers for both its ends.
    """
    kind = str(spec["kind"])
    if kind == "interp":
        return [*_split_owners(dict(spec["a"])), *_split_owners(dict(spec["b"]))]
    path = Path(to_absolute_path(str(spec.get("path", ""))))
    if kind == "well":
        return [path]
    if kind == "checkpoint":
        if _drive_reservations(path) is not None:
            return []  # the drive recorded what it held out: compared directly
        drive_config = path.parents[2] / ".hydra" / "config.yaml" if len(path.parents) > 2 else None
        if drive_config is not None and drive_config.is_file():
            drive = OmegaConf.load(drive_config)
            if drive.get("well") and drive.get("resume_check_split", True):
                return [Path(to_absolute_path(str(drive.well)))]
        logger.warning(f"no recorded well for checkpoint {path}: its split cannot be checked against the selection set")
    return []


def _drive_reservations(checkpoint: Path) -> str | None:
    """The digest of what a video drive held out, from its report (``None``: another kind of drive, or no report)."""
    run_dir = checkpoint.parents[2] if len(checkpoint.parents) > 2 else checkpoint.parent
    for report in sorted((run_dir / "reports").glob("*.json")):
        video = json.loads(report.read_text(encoding="utf-8")).get("config", {}).get("video")
        if video:
            return str(video["reservations"])
    return None


def _checkpoints(spec: dict[str, Any]) -> list[Path]:
    """The drive checkpoints ``spec`` is built from (both ends of an interpolation)."""
    if spec["kind"] == "interp":
        return [*_checkpoints(dict(spec["a"])), *_checkpoints(dict(spec["b"]))]
    return [Path(to_absolute_path(str(spec["path"])))] if spec["kind"] == "checkpoint" else []


def _check_selection_split(config: DictConfig, fingerprint: dict[str, Any]) -> None:
    """Refuse a selection set reserved unlike the drives read on it (P1.2 audit, A5).

    The selection set is rebuilt from this reader's own stream config; were it reserved otherwise than the drive's
    (e.g. other ``stream.select_*`` overrides), it could overlap frames the drive trained on. Each well and each
    checkpoint's drive well is held to this stream's split fingerprint, as a drive holds its well
    (:func:`cafl4ds.warmup.check_split`; a well saved without a fingerprint is only warned about). A video drive's
    report records what the drive itself held out, so it is held to that instead.
    """
    for path in dict.fromkeys(p for spec in _encoder_specs(config) for p in _checkpoints(spec)):
        held = _drive_reservations(path)
        if held is not None and held != fingerprint["digest"]:
            raise ValueError(f"the drive of {path} held out other clips than this stream: it may have trained on some.")
    for well in dict.fromkeys(w for spec in _encoder_specs(config) for w in _split_owners(spec)):
        warmup.check_split(well, fingerprint)


def _encoder_specs(config: DictConfig) -> list[dict[str, Any]]:
    """The encoders to read: ``encoders`` from the config, then any listed in ``encoders_file``."""
    listed = OmegaConf.create(list(config.get("encoders") or []))
    if config.get("encoders_file"):
        listed = OmegaConf.create([*listed, *OmegaConf.load(to_absolute_path(str(config.encoders_file)))])
    specs: list[dict[str, Any]] = [dict(e) for e in OmegaConf.to_container(listed, resolve=True)]
    names = [s["name"] for s in specs]
    if len(set(names)) != len(names):
        raise ValueError(f"encoder names must be unique; got {names}.")
    return specs


def load_encoder(config: DictConfig, spec: dict[str, Any]) -> torch.nn.Module:
    """Build one encoder from its spec.

    ``pretrained`` is the encoder as configured; ``random`` the same architecture at the from-scratch
    init (the input resize / normalization kept); ``well`` / ``checkpoint`` a saved full method of the
    configured SSL family, whose encoder is returned; ``interp`` the weight interpolation
    ``(1 - alpha) * a + alpha * b`` of two encoder specs (P1.2.4's WiSE-FT arm; non-float buffers from ``b``).
    """
    kind = str(spec["kind"])
    if kind == "interp":
        alpha = float(spec["alpha"])
        start, end = (load_encoder(config, dict(spec[k])).state_dict() for k in ("a", "b"))
        mixed = {k: torch.lerp(start[k], v, alpha) if v.is_floating_point() else v for k, v in end.items()}
        encoder = instantiate(config.encoder)
        encoder.load_state_dict(mixed)
        return encoder
    encoder = instantiate(config.encoder)
    if kind == "pretrained":
        return encoder
    if kind == "random":
        with torch.random.fork_rng(devices=[], enabled=_isolate_rng(config)):
            if _isolate_rng(config):  # its own seed, wherever it sits in the list (P1.2 audit, A5)
                torch.manual_seed(int(spec.get("seed", config.seed)))
            fresh = TinyViTEncoder(
                img_size=int(config.img_size),
                patch_size=int(encoder.patch_size),
                embed_dim=int(encoder.embed_dim),
                depth=len(encoder.blocks),
                num_heads=int(config.encoder.num_heads),
                mlp_ratio=float(config.encoder.mlp_ratio),
            )
        missing, unexpected = encoder.load_state_dict(fresh.state_dict(), strict=False)
        if unexpected or any(not k.startswith("_") for k in missing):
            raise ValueError(f"random re-init mismatch: missing={missing} unexpected={unexpected}")
        return encoder
    if kind in ("well", "checkpoint"):
        method = instantiate(config.ssl, encoder=encoder)
        warmup.load_well(method, to_absolute_path(str(spec["path"])))
        return method.encoder
    raise ValueError(f"encoder kind must be pretrained | random | well | checkpoint | interp; got {kind!r}.")


def _isolate_rng(config: DictConfig) -> bool:
    """Whether fine-tunes and random inits run on their own RNG (``isolate_rng``; off = P1.2 as run)."""
    return bool(config.get("isolate_rng", False))


def _recipe(config: DictConfig, lr: float | None = None) -> FineTuneRecipe:
    fs = config.fewshot
    return FineTuneRecipe(
        lr=float(lr if lr is not None else fs.lr),
        head_lr_mult=float(fs.head_lr_mult),
        weight_decay=float(fs.weight_decay),
        steps=int(fs.steps),
        batch_size=int(fs.batch_size),
        probe_steps=int(fs.get("probe_steps", 0) or 0),
    )


def _fit_subsample(labels: np.ndarray, fit: np.ndarray, config: DictConfig, seed: int | None = None) -> np.ndarray:
    """The task's probe-fit subsample (class-balanced, fixed by the pool seed — the same for every encoder)."""
    draw = int(config.pool.seed) if seed is None else int(seed)
    return adaptation.balanced_indices(labels, fit, int(config.probe_per_class), draw)


def _fit_seeds(config: DictConfig) -> list[int]:
    """The probe-fit subsamples' seeds (``pool.fit_seeds``; null = the pool seed alone, P1.2 as run)."""
    seeds = config.pool.get("fit_seeds")
    return [int(s) for s in seeds] if seeds else [int(config.pool.seed)]


def _strength_rule(config: DictConfig) -> StrengthRule | None:
    """P1.3.1's rule for the linear probe's strength (``probe_strength.rule: cv``), or ``None`` at a fixed C."""
    ps = config.probe_strength
    if str(ps.rule) not in ("fixed", "cv"):
        raise ValueError(f"probe_strength.rule must be 'fixed' or 'cv'; got {ps.rule!r}.")
    if str(ps.rule) == "fixed":
        return None
    return StrengthRule(tuple(float(c) for c in ps.candidates), int(ps.n_folds), int(ps.n_fits))


def _block_features(config: DictConfig, read_as: torch.nn.Module, images: torch.Tensor) -> dict[str, np.ndarray]:
    """The per-block probes' features: ``@blockNN`` (patch-token mean) and, if asked, ``@cls@blockNN`` (class token)."""
    readouts = [str(r) for r in (config.get("block_readouts") or ["mean"])]
    if readouts == ["mean"]:  # P1.2.2's path, as run
        blocks = adaptation.encode_blocks(read_as, images, str(config.device), list(config.blocks))
        return {f"@block{b:02d}": f for b, f in blocks.items()}
    pooled = adaptation.encode_block_readouts(read_as, images, str(config.device), list(config.blocks), readouts)
    return {(f"@block{b:02d}" if r == "mean" else f"@cls@block{b:02d}"): f for (r, b), f in pooled.items()}


def _num_classes(labels: np.ndarray, *index: np.ndarray) -> int:
    """A task's class count, from the labelled frames it reads (``-1`` marks a frame the task does not read)."""
    return int(labels[np.concatenate(index)].max()) + 1


def _summarize(
    correct: np.ndarray,
    labels: np.ndarray,
    strata: np.ndarray,
    names: dict[int, str],
    counts: np.ndarray | None = None,
) -> dict[str, float]:
    """Pooled and per-stratum balanced accuracy of per-image correctness (draws averaged).

    With ``counts`` (the per-patch task) ``correct`` holds correct patches per class per frame, and the
    accuracy is patch-level.
    """
    mean = correct.mean(axis=0)
    if counts is not None:
        out = {"pooled": adaptation.patch_balanced_accuracy(mean, counts)}
        for sid in np.unique(strata):
            keep = strata == sid
            out[names.get(int(sid), str(sid))] = adaptation.patch_balanced_accuracy(mean[keep], counts[keep])
        return out
    out = {"pooled": adaptation.balanced_accuracy(mean, labels)}
    for sid in np.unique(strata):
        keep = strata == sid
        if np.unique(labels[keep]).size == np.unique(labels).size:
            out[names.get(int(sid), str(sid))] = adaptation.balanced_accuracy(mean[keep], labels[keep])
    return out


def _readout_encoder(config: DictConfig, encoder: torch.nn.Module) -> torch.nn.Module:
    """``encoder`` as read on ``config.readout``: its own ``embed``, or wrapped to read the ``mean`` / ``cls``."""
    readout = str(config.readout)
    return encoder if readout == "embed" else adaptation.Readout(encoder, readout)


def _frozen_features(config: DictConfig, encoder: torch.nn.Module, images: torch.Tensor) -> dict[str, np.ndarray]:
    """The frozen rungs' features: the configured readout (key ``""``), plus the ``cls`` token (``@cls``) if asked."""
    device, readout = str(config.device), str(config.readout)
    if readout == "embed" and not config.cls_rungs:
        return {"": adaptation.encode(encoder, images, device)}
    pooled = adaptation.encode_readouts(encoder, images, device)
    features = {"": adaptation.encode(encoder, images, device) if readout == "embed" else pooled[readout]}
    if config.cls_rungs:
        features["@cls"] = pooled["cls"]
    return features


def _patch_frames(pool: HeldOutPool, fit: np.ndarray, query: np.ndarray, config: DictConfig) -> tuple[np.ndarray, ...]:
    """The per-patch task's frames: seed-fixed subsets of the fit and query frames that have a drivable map."""
    labelled = adaptation.task_labels(pool, adaptation.DRIVABLE).numpy() >= 0
    rng = np.random.default_rng(int(config.pool.seed))
    picks = []
    for frames, size in ((fit, int(config.patch.fit_frames)), (query, int(config.patch.query_frames))):
        usable = frames[labelled[frames]]
        picks.append(np.sort(rng.permutation(usable)[:size]))
    return picks[0], picks[1]


def _patch_setup(pool: HeldOutPool, fit: np.ndarray, query: np.ndarray, config: DictConfig) -> dict[str, Any]:
    """The per-patch task's frames (pool indices), their patch labels, fit / query positions and query patch counts."""
    p_fit, p_query = _patch_frames(pool, fit, query, config)
    frames = np.concatenate([p_fit, p_query])
    labels = adaptation.patch_labels(pool).numpy()[frames]
    at_query = np.arange(p_fit.size, frames.size)
    return {
        "frames": frames,
        "query_frames": p_query,
        "labels": labels,
        "fit": np.arange(p_fit.size),
        "query": at_query,
        "counts": adaptation.patch_counts(labels[at_query]),
    }


def _read_patches(
    config: DictConfig, encoder: torch.nn.Module, pool: HeldOutPool, patch: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The frozen per-patch rungs on one encoder, and the linear probe's chosen strength (empty at a fixed C).

    Each rung holds correct patches per class per query frame, one row per probe-fit seed ``[F, frames, 2]``.
    """
    tokens = adaptation.encode_patches(encoder, pool.images[patch["frames"]], str(config.device))
    seeds, per_class = _fit_seeds(config), int(config.patch.per_class)
    rule, strength, chosen = _strength_rule(config), float(config.probe_strength.C), {}
    if rule is not None:
        choice = adaptation.choose_patch_strength(tokens, patch["labels"], patch["fit"], per_class, seeds, rule)
        strength, chosen = float(choice["C"]), {"linear": choice}
    fits = [
        adaptation.patch_correctness(
            tokens,
            patch["labels"],
            patch["fit"],
            patch["query"],
            int(config.knn_k),
            per_class,
            seed,
            rungs=("knn", "linear") if config.patch.knn else ("linear",),
            strength=strength,
        )
        for seed in seeds
    ]
    return {rung: np.stack([f[rung] for f in fits]) for rung in fits[0]}, chosen


# A task's rungs: (key, (correctness [rows, N], probabilities [rows, N, C] or None)).
Rows = list[tuple[str, tuple[np.ndarray, np.ndarray | None]]]


def _frozen_rows(
    config: DictConfig,
    features: dict[str, np.ndarray],
    labels: np.ndarray,
    subs: list[np.ndarray],
    fit: np.ndarray,
    query: np.ndarray,
    save_proba: bool,
) -> tuple[Rows, dict[str, Any]]:
    """The frozen kNN and linear rungs of one task, at every readout, one row per probe-fit subsample.

    With them, the linear probe's chosen strength per linear rung (empty at a fixed C).
    """
    n_classes = _num_classes(labels, fit, query)
    out: Rows = []
    rule, chosen = _strength_rule(config), {}
    for at, feats in features.items():
        rows: dict[str, list[tuple[np.ndarray, np.ndarray | None]]] = {}
        strength = float(config.probe_strength.C)
        if rule is not None:
            chosen[f"linear{at}"] = adaptation.choose_strength(feats, labels, subs, _fit_seeds(config), rule)
            strength = float(chosen[f"linear{at}"]["C"])
        for sub in subs:
            if save_proba:
                reads = adaptation.frozen_reads(feats, labels, sub, query, int(config.knn_k), n_classes, strength)
                for rung, (correct, proba) in reads.items():
                    rows.setdefault(rung, []).append((correct, proba))
            else:
                for rung, correct in adaptation.frozen_correctness(
                    feats, labels, sub, query, int(config.knn_k), strength
                ).items():
                    rows.setdefault(rung, []).append((correct, None))
        for rung, pairs in rows.items():
            probas = [p for _, p in pairs if p is not None]
            out.append(
                (
                    f"{rung}{at}",
                    (np.stack([c for c, _ in pairs]), np.stack(probas).astype(np.float16) if probas else None),
                )
            )
    return out, chosen


def _fine_tune_rows(
    config: DictConfig,
    read_as: torch.nn.Module,
    images: torch.Tensor,
    labels: np.ndarray,
    sub: np.ndarray,
    query: np.ndarray,
    save_proba: bool,
) -> Rows:
    """The fine-tune rungs of one task, one row per label draw (draw ``d`` = the same frames for every encoder)."""
    recipe = _recipe(config)
    out: Rows = []
    for k in config.fewshot.ks:
        rows, probas = [], []
        for draw in range(int(config.fewshot.draws)):
            train = adaptation.balanced_indices(labels, sub, int(k), seed=draw)
            train_images, train_labels = images[train], torch.from_numpy(labels[train])
            if save_proba:
                pred, proba = adaptation.fine_tune_predict_proba(
                    read_as,
                    train_images,
                    train_labels,
                    images[query],
                    recipe,
                    seed=draw,
                    device=str(config.device),
                    isolate_rng=_isolate_rng(config),
                )
                probas.append(proba)
            else:
                pred = adaptation.fine_tune_predict(
                    read_as,
                    train_images,
                    train_labels,
                    images[query],
                    recipe,
                    seed=draw,
                    device=str(config.device),
                    isolate_rng=_isolate_rng(config),
                )
            rows.append((pred == labels[query]).astype(np.float32))
        out.append((f"ft{k}", (np.stack(rows), np.stack(probas).astype(np.float16) if probas else None)))
    return out


def _scores(
    probas: dict[str, np.ndarray], labels: dict[str, np.ndarray], t_query: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Pooled class-balanced log-loss and Brier score per rung (rows averaged per image), from saved probabilities."""
    out = {}
    for key, proba in probas.items():
        truth = labels[key.split("|")[0]][t_query[key.split("|")[0]]]
        scores = adaptation.proper_scores(proba.astype(np.float64), truth)
        out[key] = {name: adaptation.balanced_mean(value.mean(axis=0), truth) for name, value in scores.items()}
    return out


def read(config: DictConfig, out_dir: Path) -> dict[str, Any]:
    """Score every encoder on the ladder; write per-image correctness and a summary.

    Each task reads the frames it uses (:func:`cafl4ds.adaptation.task_indices`): all of them for the scene
    and full-frame presence, a labelled or cell-balanced subset otherwise. ``pool.npz`` records each task's
    positions within the shared query (``pos|<task>``), so the analysis aligns correctness to its frames.

    The per-patch task (``drivable``) reads patch tokens on seed-fixed subsets of the fit and query frames
    (``patch.*``). Its arrays hold correct patches per class per query frame, and ``pool.npz`` holds the
    patch counts beside them (``counts|drivable``), from which the analysis scores patch-level balanced accuracy.
    """
    pool, fit, query = build_pool(config)
    seed = int(config.pool.seed)
    tasks = [t for t in config.tasks if not adaptation.is_patch_task(t)]
    patch_tasks = [t for t in config.tasks if adaptation.is_patch_task(t)]
    labels = {t: adaptation.task_labels(pool, t).numpy() for t in [*tasks, *patch_tasks]}
    t_fit = {t: adaptation.task_indices(pool, t, fit, seed) for t in tasks}
    t_query = {t: adaptation.task_indices(pool, t, query, seed) for t in tasks}
    patch = _patch_setup(pool, fit, query, config) if patch_tasks else {}
    t_query |= dict.fromkeys(patch_tasks, patch.get("query_frames"))
    pos = {t: np.searchsorted(query, t_query[t]) for t in t_query}
    strata = pool.stratum.numpy()[query]
    np.savez_compressed(
        out_dir / "pool.npz",
        query_index=query,
        stratum=strata,
        regime=pool.regime.numpy()[query],
        **{f"labels|{t}": labels[t][query] for t in labels},
        **{f"pos|{t}": pos[t] for t in pos},
        **{f"counts|{t}": patch["counts"] for t in patch_tasks},
    )
    summary: dict[str, Any] = {
        "pool": {"kind": str(config.pool.kind), "n_fit": int(fit.size), "n_query": int(query.size)},
        "readout": str(config.readout),
        "n_query_by_task": {t: int(t_query[t].size) for t in t_query},
        "stratum_names": pool.stratum_names,
        "regime_names": pool.regime_names,
        "encoders": {},
    }
    save_proba = bool(config.get("save_proba", False))
    ft_tasks = config.fewshot.get("tasks")
    for spec in _encoder_specs(config):
        name = spec["name"]
        encoder = load_encoder(config, spec).to(config.device)
        read_as = _readout_encoder(config, encoder)
        features = _frozen_features(config, encoder, pool.images)
        if config.get("blocks"):  # P1.2.2's per-block probes: frozen rungs on each listed block too
            features |= _block_features(config, read_as, pool.images)
        arrays: dict[str, np.ndarray] = {}
        probas: dict[str, np.ndarray] = {}
        strengths: dict[str, Any] = {}  # the linear probe's chosen C per task, readout and layer
        for task in tasks:
            subs = [_fit_subsample(labels[task], t_fit[task], config, s) for s in _fit_seeds(config)]
            got, chosen = _frozen_rows(config, features, labels[task], subs, t_fit[task], t_query[task], save_proba)
            strengths |= {f"{task}|{rung}": choice for rung, choice in chosen.items()}
            if spec.get("fewshot", bool(config.fewshot.enabled)) and (ft_tasks is None or task in ft_tasks):
                # the fine-tunes draw their label sets from the first probe-fit subsample
                got += _fine_tune_rows(config, read_as, pool.images, labels[task], subs[0], t_query[task], save_proba)
            for key, (correct, proba) in got:
                arrays[f"{task}|{key}"] = correct
                if proba is not None:
                    probas[f"{task}|{key}"] = proba
        if patch_tasks:
            rungs, chosen = _read_patches(config, encoder, pool, patch)
            arrays |= {f"{t}|{rung}": counts for t in patch_tasks for rung, counts in rungs.items()}
            strengths |= {f"{t}|{rung}": choice for t in patch_tasks for rung, choice in chosen.items()}
        np.savez_compressed(out_dir / f"{name.replace('/', '__')}.npz", **arrays)
        if probas:
            np.savez_compressed(out_dir / f"{name.replace('/', '__')}.proba.npz", **probas)
        summary["encoders"][name] = {
            "spec": spec,
            "bacc": {
                key: _summarize(
                    arr,
                    labels[key.split("|")[0]][t_query[key.split("|")[0]]],
                    strata[pos[key.split("|")[0]]],
                    pool.stratum_names,
                    patch.get("counts") if adaptation.is_patch_task(key.split("|")[0]) else None,
                )
                for key, arr in arrays.items()
            },
            **({"score": _scores(probas, labels, t_query)} if probas else {}),
            **({"probe_strength": strengths} if strengths else {}),
        }
        at_edge = {key: choice["C"] for key, choice in strengths.items() if choice["edge"]}
        if at_edge:
            logger.warning(f"{name}: the linear probe's strength sits at the edge of its candidates: {at_edge}")
        logger.info(f"{name}: { {k: round(v['pooled'], 4) for k, v in summary['encoders'][name]['bacc'].items()} }")
        del encoder, read_as
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def select_lr(config: DictConfig, out_dir: Path) -> dict[str, Any]:
    """Pick the few-shot learning rate on the first encoder (B5) against a validation reservation."""
    pool, fit, _ = build_pool(config)
    task = str(config.fewshot.select_task)
    labels = adaptation.task_labels(pool, task).numpy()
    sub = _fit_subsample(labels, fit, config)
    val = adaptation.balanced_indices(
        labels, np.setdiff1d(fit, sub), int(config.fewshot.val_per_class), int(config.pool.seed) + 1
    )
    spec = _encoder_specs(config)[0]
    encoder = _readout_encoder(config, load_encoder(config, spec).to(config.device))
    k = int(config.fewshot.select_k)
    scores: dict[str, list[float]] = {}
    for lr in config.fewshot.lr_grid:
        scores[str(lr)] = []
        for draw in range(int(config.fewshot.draws)):
            train = adaptation.balanced_indices(labels, sub, k, seed=draw)
            pred = adaptation.fine_tune_predict(
                encoder,
                pool.images[train],
                torch.from_numpy(labels[train]),
                pool.images[val],
                _recipe(config, float(lr)),
                seed=draw,
                device=str(config.device),
                isolate_rng=_isolate_rng(config),
            )
            scores[str(lr)].append(adaptation.balanced_accuracy((pred == labels[val]).astype(float), labels[val]))
        logger.info(f"lr {lr}: val bacc {scores[str(lr)]}")
    best = max(scores, key=lambda lr: float(np.mean(scores[lr])))
    report = {
        "encoder": spec,
        "readout": str(config.readout),
        "task": task,
        "k": k,
        "n_val": int(val.size),
        "scores": scores,
        "best_lr": float(best),
    }
    (out_dir / "lr_select.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"few-shot lr: {best}")
    return report


def _tuned_bacc(
    config: DictConfig,
    encoder: torch.nn.Module,
    pool: HeldOutPool,
    labels: np.ndarray,
    train: np.ndarray,
    query: np.ndarray,
    recipe: FineTuneRecipe,
    draw: int,
) -> float:
    """Balanced accuracy on ``query`` of ``encoder`` fine-tuned on ``train`` (a copy; the encoder is untouched)."""
    pred = adaptation.fine_tune_predict(
        encoder,
        pool.images[train],
        torch.from_numpy(labels[train]),
        pool.images[query],
        recipe,
        seed=draw,
        device=str(config.device),
        isolate_rng=_isolate_rng(config),
    )
    truth = labels[query]
    return adaptation.balanced_accuracy((pred == truth).astype(float), truth)


def _screen_patch_task(
    config: DictConfig, encoder: torch.nn.Module, pool: HeldOutPool, fit: np.ndarray, query: np.ndarray
) -> dict[str, Any]:
    """The screen's row for the per-patch task: frozen patch probes, the context overlap and a fine-tuned ceiling.

    Read at patch level throughout. The overlap fits scene + time of day (one-hot, repeated on every patch of a
    frame) to the patch labels; the ceiling fine-tunes the encoder with a per-patch head on
    ``2 * screen.ceiling_per_class`` fit frames. There is no few-shot read (its *k* counts frames per class).
    """
    sc, seed = config.screen, int(config.pool.seed)
    p_fit, p_query = _patch_frames(pool, fit, query, config)
    frames = np.concatenate([p_fit, p_query])
    labels = adaptation.patch_labels(pool).numpy()
    at_fit, at_query = np.arange(p_fit.size), np.arange(p_fit.size, frames.size)
    counts = adaptation.patch_counts(labels[p_query])
    tokens = adaptation.encode_patches(encoder, pool.images[frames], str(config.device))
    frozen = adaptation.patch_correctness(
        tokens,
        labels[frames],
        at_fit,
        at_query,
        int(config.knn_k),
        int(config.patch.per_class),
        seed,
        strength=float(config.probe_strength.C),
    )
    context = torch.stack([pool.scene, pool.stratum], dim=1).numpy()[frames]
    onehot = np.concatenate(
        [(context[:, [k]] == np.unique(context[:, k])).astype(np.float32) for k in range(2)], axis=1
    )
    overlap = adaptation.patch_correctness(
        np.repeat(onehot[:, None, :], labels.shape[1], axis=1),
        labels[frames],
        at_fit,
        at_query,
        1,
        int(config.patch.per_class),
        seed,
        rungs=("linear",),
    )["linear"]
    usable = fit[adaptation.task_labels(pool, adaptation.DRIVABLE).numpy()[fit] >= 0]
    train = np.sort(np.random.default_rng(seed).permutation(usable)[: 2 * int(sc.ceiling_per_class)])
    recipe = FineTuneRecipe(**{**_recipe(config).__dict__, "steps": int(sc.ceiling_steps)})
    pred = adaptation.fine_tune_patch_predict(
        encoder,
        pool.images[train],
        torch.from_numpy(labels[train]),
        pool.images[p_query],
        recipe,
        seed=0,
        device=str(config.device),
        isolate_rng=_isolate_rng(config),
    )
    truth = labels[p_query]
    correct = np.stack([((pred == truth) & (truth == c)).sum(axis=1) for c in (0, 1)], axis=1).astype(np.float32)
    row: dict[str, Any] = {
        "n_fit": int(p_fit.size),
        "n_query": int(p_query.size),
        "class_share": {str(c): float(counts[:, c].sum() / counts.sum()) for c in (0, 1)},
        "overlap": adaptation.patch_balanced_accuracy(overlap, counts),
        "b5_knn": adaptation.patch_balanced_accuracy(frozen["knn"], counts),
        "b5_linear": adaptation.patch_balanced_accuracy(frozen["linear"], counts),
        f"b5_ft{int(config.fewshot.select_k)}": None,
        "ceiling": adaptation.patch_balanced_accuracy(correct, counts),
    }
    row["headroom"] = row["ceiling"] - row["b5_linear"]
    return row


def screen(config: DictConfig, out_dir: Path) -> dict[str, Any]:
    """The readout-task screen (P1.2.0 part 4; P1.2.5 Part C) on the first encoder (the frozen start).

    Per task — the ``screen.reference`` (the scene canary) and each ``screen.candidates`` — on the frames
    the task uses (:func:`cafl4ds.adaptation.task_indices`): the encoder's frozen kNN / linear and few-shot
    (``fewshot.select_k`` per class, ``fewshot.draws`` draws) reads, a full-label fine-tune ceiling, the
    overlap with scene + time of day, and the headroom (ceiling − frozen linear). The per-patch task is read
    at patch level (:func:`_screen_patch_task`). The rule keeps the candidates with overlap ≤ ``max_overlap``
    and headroom ≥ ``min_headroom``, ranks them by headroom, and picks up to ``max_tasks`` (P1.2.0 picked one;
    P1.2.5's panel takes up to four). The ``b5_*`` keys name the first encoder's reads, whatever it is. Its linear reads
    use the fixed C: the headroom bar was set on them.
    """
    if _strength_rule(config) is not None:
        raise ValueError("mode=screen reads its linear rung at a fixed C; run it with probe_strength.rule=fixed.")
    pool, fit, query = build_pool(config)
    spec = _encoder_specs(config)[0]
    encoder = load_encoder(config, spec).to(config.device)
    read_as = _readout_encoder(config, encoder)
    features = _frozen_features(config, encoder, pool.images)[""]
    context = torch.stack([pool.scene, pool.stratum], dim=1).numpy()
    sc = config.screen
    seed = int(config.pool.seed)
    ceiling_recipe = FineTuneRecipe(**{**_recipe(config).__dict__, "steps": int(sc.ceiling_steps)})
    rows: dict[str, dict[str, Any]] = {}
    for task in [str(sc.reference), *[str(c) for c in sc.candidates]]:
        if adaptation.is_patch_task(task):
            rows[task] = _screen_patch_task(config, encoder, pool, fit, query)
            logger.info(f"{task}: {rows[task]}")
            continue
        labels = adaptation.task_labels(pool, task).numpy()
        t_fit, t_query = (adaptation.task_indices(pool, task, idx, seed) for idx in (fit, query))
        sub = _fit_subsample(labels, t_fit, config)
        truth = labels[t_query]
        frozen = adaptation.frozen_correctness(
            features, labels, sub, t_query, int(config.knn_k), float(config.probe_strength.C)
        )

        k = int(config.fewshot.select_k)
        fewshot = [
            _tuned_bacc(
                config,
                read_as,
                pool,
                labels,
                adaptation.balanced_indices(labels, sub, k, seed=d),
                t_query,
                _recipe(config),
                d,
            )
            for d in range(int(config.fewshot.draws))
        ]
        ceiling_train = adaptation.balanced_indices(labels, t_fit, int(sc.ceiling_per_class), seed)
        ceiling = _tuned_bacc(config, read_as, pool, labels, ceiling_train, t_query, ceiling_recipe, 0)
        row: dict[str, Any] = {
            "n_fit": int(t_fit.size),
            "n_query": int(t_query.size),
            "class_share": {str(c): float((truth == c).mean()) for c in np.unique(truth)},
            "overlap": adaptation.scene_overlap(context, labels, sub, t_query),
            "b5_knn": adaptation.balanced_accuracy(frozen["knn"], truth),
            "b5_linear": adaptation.balanced_accuracy(frozen["linear"], truth),
            f"b5_ft{k}": float(np.mean(fewshot)),
            "ceiling": ceiling,
        }
        row["headroom"] = row["ceiling"] - row["b5_linear"]
        rows[task] = row
        logger.info(f"{task}: {row}")
    eligible = [
        c
        for c in map(str, sc.candidates)
        if rows[c]["overlap"] <= float(sc.max_overlap) and rows[c]["headroom"] >= float(sc.min_headroom)
    ]
    ranked = sorted(eligible, key=lambda c: rows[c]["headroom"], reverse=True)
    panel = ranked[: int(sc.max_tasks)] if sc.get("max_tasks") else ranked
    report = {
        "encoder": spec,
        "readout": str(config.readout),
        "rule": OmegaConf.to_container(sc),
        "tasks": rows,
        "choice": panel[0] if panel else None,
        "panel": panel,
    }
    (out_dir / "screen.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info(f"screen choice: {report['choice']}; panel: {panel}")
    return report


def _group_reads(
    pool: HeldOutPool, query: np.ndarray, truth: np.ndarray, reads: dict[str, np.ndarray]
) -> dict[str, Any]:
    """Each read's balanced accuracy per time of day and per regime, with the frames of the rarest class."""
    out: dict[str, Any] = {}
    for axis, ids, names in (
        ("time of day", pool.stratum.numpy()[query], pool.stratum_names),
        ("regime", pool.regime.numpy()[query], pool.regime_names),
    ):
        for g in np.unique(ids):
            at = ids == g
            classes, counts = np.unique(truth[at], return_counts=True)
            if classes.size < np.unique(truth).size:
                continue  # a class is missing here: no balanced accuracy
            row = {name: adaptation.balanced_accuracy(np.asarray(c)[at], truth[at]) for name, c in reads.items()}
            out[f"{axis}: {names.get(int(g), int(g))}"] = {"n": int(at.sum()), "rarest": int(counts.min()), **row}
    return out


def _best_frozen(
    features: dict[str, np.ndarray], labels: np.ndarray, fits: list[np.ndarray], query: np.ndarray, rule: StrengthRule
) -> tuple[str, dict[str, Any], np.ndarray]:
    """The frozen linear read whose cross-validation inside the fit frames is best, over every readout and layer.

    Returns:
        The readout's key, every readout's choice of C with its query score, and the best one's correctness per query
        frame, averaged over ``fits``.
    """
    seeds = list(range(len(fits)))
    rows: dict[str, Any] = {}
    correct: dict[str, np.ndarray] = {}
    for at, feats in features.items():
        choice = adaptation.choose_strength(feats, labels, fits, seeds, rule)
        hits = [adaptation.linear_correctness(feats, labels, f, query, float(choice["C"])) for f in fits]
        correct[at] = np.mean(hits, axis=0)
        score = adaptation.balanced_accuracy(correct[at], labels[query])
        rows[at or "output"] = {"C": choice["C"], "edge": choice["edge"], "cv": max(choice["cv"]), "query": score}
    best = max(features, key=lambda at: float(rows[at or "output"]["cv"]))
    return best or "output", rows, correct[best]


def ceiling(config: DictConfig, out_dir: Path) -> dict[str, Any]:
    """How much room each task leaves above the best frozen read, on the first encoder.

    The ceiling is a full-label fine-tune. Its learning rate and its stopping step are chosen on frames reserved inside
    the fit pool (``ceiling.val_per_class`` per class). The frozen side is the linear probe at the readout, layer and C
    that cross-validate best inside the fit frames, at two label budgets: the referee's ``probe_per_class``, and the
    ceiling's own training frames (as many of each class as the rarest has), so that a difference in labels is not taken
    for room. No query frame takes part in
    a choice.
    """
    cc, seed, ps = config.ceiling, int(config.pool.seed), config.probe_strength
    rule = StrengthRule(tuple(float(c) for c in ps.candidates), int(ps.n_folds), int(ps.n_fits))
    if int(cc.n_fits) < rule.n_fits:  # refused here, not after a task's fine-tunes have run
        raise ValueError(f"ceiling.n_fits ({cc.n_fits}) must be at least probe_strength.n_fits ({rule.n_fits}).")
    pool, fit, query = build_pool(config)
    encoder = load_encoder(config, _encoder_specs(config)[0]).to(config.device)
    read_as = _readout_encoder(config, encoder)
    features = _frozen_features(config, encoder, pool.images)
    if config.blocks:
        features |= _block_features(config, read_as, pool.images)
    report: dict[str, Any] = {"encoder": _encoder_specs(config)[0], "readout": str(config.readout), "tasks": {}}
    for task in map(str, config.tasks):
        labels = adaptation.task_labels(pool, task).numpy()
        t_fit, t_query = (adaptation.task_indices(pool, task, idx, seed) for idx in (fit, query))
        reserved = adaptation.balanced_indices(labels, t_fit, int(cc.val_per_class), seed + 1)
        rest, truth = np.setdiff1d(t_fit, reserved), labels[t_query]
        train = adaptation.balanced_indices(labels, rest, int(cc.per_class), seed)
        curves: dict[str, Any] = {}
        hits: dict[str, np.ndarray] = {}
        for lr in cc.lr_grid:
            keep = adaptation.KeepBest(pool.images[reserved], labels[reserved], int(cc.eval_every))
            pred = adaptation.fine_tune_keep_best(
                read_as,
                pool.images[train],
                torch.from_numpy(labels[train]),
                pool.images[t_query],
                FineTuneRecipe(**{**_recipe(config, float(lr)).__dict__, "steps": int(cc.steps)}),
                keep,
                seed=seed,
                device=str(config.device),
            )
            hits[str(lr)] = (pred == truth).astype(np.float32)
            score = adaptation.balanced_accuracy(hits[str(lr)], truth)
            curves[str(lr)] = {"best_step": keep.best_step, "reserved": keep.curve, "query": score}
            logger.info(f"{task}, lr {lr}: kept step {keep.best_step}, reserved {max(keep.curve.values()):.4f}")
        best_lr = max(curves, key=lambda k: max(curves[k]["reserved"].values()))
        fits = [
            adaptation.balanced_indices(labels, rest, int(config.probe_per_class), s) for s in range(int(cc.n_fits))
        ]
        few_at, few_rows, few = _best_frozen(features, labels, fits, t_query, rule)
        full_rule = StrengthRule(rule.candidates, rule.n_folds, 1)
        # the fine-tune draws balanced batches; the probe has no such weighting, so it fits as many frames of each class
        even = adaptation.balanced_indices(
            labels, train, int(np.unique(labels[train], return_counts=True)[1].min()), seed
        )
        full_at, full_rows, full = _best_frozen(features, labels, [even], t_query, full_rule)
        reads = {"ceiling": hits[best_lr], "frozen": few, "frozen, ceiling's labels": full}
        scores = {name: adaptation.balanced_accuracy(c, truth) for name, c in reads.items()}
        per_class = {str(c): int((labels[train] == c).sum()) for c in np.unique(truth)}
        report["tasks"][task] = {
            "n_query": int(t_query.size),
            "train_per_class": per_class,
            "best_lr": float(best_lr),
            "lr_edge": best_lr in (str(cc.lr_grid[0]), str(cc.lr_grid[-1])),
            "scores": scores,
            "room": scores["ceiling"] - scores["frozen"],
            "room at equal labels": scores["ceiling"] - scores["frozen, ceiling's labels"],
            "frozen_readout": {"frozen": few_at, "frozen, ceiling's labels": full_at},
            "groups": _group_reads(pool, t_query, truth, reads),
            "fine_tunes": curves,
            "frozen_reads": {"frozen": few_rows, "frozen, ceiling's labels": full_rows},
        }
        name = "".join(c if c.isalnum() else "_" for c in task)
        arrays = {**{f"ceiling|{lr}": h for lr, h in hits.items()}, "frozen": few, "frozen_full": full}
        np.savez_compressed(out_dir / f"{name}.npz", query=t_query, labels=truth, **arrays)
        (out_dir / "ceiling.json").write_text(json.dumps(report, indent=2), encoding="utf-8")  # after every task
        logger.info(f"{task}: done")
    return report


def run(config: DictConfig, out_dir: Path) -> dict[str, Any]:
    """Dispatch on ``mode`` (Hydra-free core, unit-testable on the synthetic source)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(int(config.seed))
    torch.set_num_threads(int(config.threads))
    modes = {"read": read, "select_lr": select_lr, "screen": screen, "ceiling": ceiling}
    if str(config.mode) not in modes:
        raise ValueError(f"mode must be one of {sorted(modes)}; got {config.mode!r}.")
    with threadpool_limits(int(config.threads)):
        return modes[str(config.mode)](config, out_dir)


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="read_adaptation")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Run the readout ladder in the configured mode."""
    run(config, Path(HydraConfig.get().runtime.output_dir))


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
