"""P1.2 — the readout ladder and the adapted-vs-frozen contrast (leg (a): does adaptation beat B5?).

Leg (a) of the Phase-1 exit gate compares an encoder that kept learning on the stream against the
same encoder frozen (**B5**). This module owns the pieces that comparison needs, as pure functions
the reader (``scripts/read_adaptation.py``) wires together:

* the **held-out pool** — labelled frames no compared encoder trained on, split once by a fixed seed
  into a fit pool (probes and fine-tunes train on class-balanced subsamples of it) and a query set
  (every reading scores it);
* the **tasks** — the scene canary, and binary object-presence tasks from BDD's per-image category
  counts (the secondary, higher-headroom readout); P1.2.5 adds large-object presence from box areas and a
  **per-patch** task (is each patch mostly drivable?), read on patch tokens and scored per patch;
* the **ladder** — frozen kNN and linear probes, and a few-shot fine-tune of the encoder plus a
  linear head, each returning *per-image correctness* so a contrast can resample images;
* the **contrast** — Δ = adapted − reference in **balanced accuracy** (mean per-class recall), with
  a hierarchical bootstrap over seeds and query images. The image level matters here as it did not
  for P1.1's walk-vs-IID contrasts: B5 and an adapted encoder can disagree on many images, and the
  claim is about the population, not one probe set.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from torch import nn

from cafl4ds import measurements
from cafl4ds.data.attributes import as_float

SCENE = "scene"
WEATHER = "weather"
WEATHER_CLASSES = ("clear", "rainy", "snowy")  # BDD's unambiguous, well-populated weathers
PRESENCE_PREFIX = "presence:"
PRESENCE_CELL_PREFIX = "presence_cell:"
LARGE_CELL_PREFIX = "large_cell:"
SIZE_CELL_PREFIX = "size_cell:"
DRIVABLE = "drivable"  # the per-patch task: is each patch mostly (> half) drivable area?
_CELL_BALANCED = (PRESENCE_CELL_PREFIX, LARGE_CELL_PREFIX, SIZE_CELL_PREFIX)
_ENCODE_CHUNK = 128  # a ViT-B/16 at 224 px: features are read in chunks, then probed on CPU


@dataclass
class HeldOutPool:
    """Labelled frames for reading encoders — never trained on by any compared encoder.

    Attributes:
        images: ``[N, C, H, W]`` frames — float in ``[0, 1]`` or uint8 in ``[0, 255]`` (converted per batch).
        scene: Scene (canary) label per image ``[N]``.
        stratum: Time-of-day stratum per image ``[N]``.
        regime: Regime id per image ``[N]`` (shift-walk order), for regime-relative reads.
        categories: Per-image object-category counts (BDD's labels), or ``None`` when absent.
        stratum_names: Name per stratum id.
        regime_names: Name per regime id.
        boxes: Per-image ``(category, frame share)`` boxes, or ``None`` when absent (P1.2.5's large objects).
        drivable: Per-image drivable share of each patch-grid cell ``[N, g, g]`` (``NaN`` = no map), or ``None``.
    """

    images: torch.Tensor
    scene: torch.Tensor
    stratum: torch.Tensor
    regime: torch.Tensor
    categories: list[dict[str, int]] | None = None
    stratum_names: dict[int, str] = field(default_factory=dict)
    regime_names: dict[int, str] = field(default_factory=dict)
    boxes: list[list[tuple[str, float]]] | None = None
    drivable: torch.Tensor | None = None

    def __len__(self) -> int:
        """The number of frames."""
        return int(self.scene.shape[0])


def is_patch_task(task: str) -> bool:
    """Whether ``task`` is labelled per patch (read on patch tokens) rather than per frame."""
    return task == DRIVABLE


def task_labels(pool: HeldOutPool, task: str) -> torch.Tensor:
    """Integer labels for ``task``; ``-1`` marks a frame the task does not use.

    * ``"scene"`` — the canary.
    * ``"weather"`` — clear / rainy / snowy, read off the regime name (``"<timeofday>·<weather>"``);
      other weathers are ``-1``.
    * ``"presence:<category>"`` / ``"presence_cell:<category>"`` — 1 if any box of the category. The
      ``_cell`` form uses the same labels; :func:`task_indices` then balances them within each
      (scene × time-of-day) cell, so scene and time of day carry no information about the label.
    * ``"large_cell:<category>[,<category>...]:<min_area>"`` — 1 if any box of those categories covers at
      least ``min_area`` of the frame (e.g. ``large_cell:car,bus,truck:0.02``), cell-balanced as above.
    * ``"size_cell:<category>:<min_area>:<max_area>"`` — P1.2.5's Part F size bins: 1 if the frame's *largest* box
      of the category has a frame share in ``[min_area, max_area)``, 0 if the frame has no box of it, ``-1`` if its
      largest box falls outside the bin; cell-balanced as above.
    * ``"drivable"`` — the per-patch task; per frame, 0 where it has a drivable map and ``-1`` where not
      (its patch labels are :func:`patch_labels`).

    Raises:
        ValueError: If the task is unknown or malformed, or asks for labels the pool does not carry.
    """
    if task == SCENE:
        return pool.scene
    if task == WEATHER:
        weather = {rid: name.split("·")[-1] for rid, name in pool.regime_names.items()}
        code = {w: i for i, w in enumerate(WEATHER_CLASSES)}
        return torch.tensor([code.get(weather.get(int(r), ""), -1) for r in pool.regime], dtype=torch.long)
    if task == DRIVABLE or task.startswith((LARGE_CELL_PREFIX, SIZE_CELL_PREFIX)):
        return _geometry_labels(pool, task)
    for prefix in (PRESENCE_PREFIX, PRESENCE_CELL_PREFIX):
        if task.startswith(prefix):
            if pool.categories is None:
                raise ValueError(f"task {task!r} needs per-image object categories; this pool has none.")
            category = task[len(prefix) :]
            return torch.tensor([int(c.get(category, 0) > 0) for c in pool.categories], dtype=torch.long)
    raise ValueError(
        f"unknown task {task!r}; expected {SCENE!r}, {WEATHER!r}, {DRIVABLE!r}, '{PRESENCE_PREFIX}<category>', "
        f"'{PRESENCE_CELL_PREFIX}<category>', '{LARGE_CELL_PREFIX}<categories>:<min_area>' or "
        f"'{SIZE_CELL_PREFIX}<category>:<min_area>:<max_area>'."
    )


def _geometry_labels(pool: HeldOutPool, task: str) -> torch.Tensor:
    """:func:`task_labels` for P1.2.5's geometry tasks (``drivable``, ``large_cell:…``, ``size_cell:…``)."""
    if task == DRIVABLE:
        if pool.drivable is None:
            raise ValueError(f"task {task!r} needs drivable-area maps; this pool has none.")
        has_map = ~torch.isnan(pool.drivable.flatten(1)).any(dim=1)
        return torch.where(has_map, 0, -1).long()
    if pool.boxes is None:
        raise ValueError(f"task {task!r} needs per-image box areas; this pool has none.")
    if task.startswith(SIZE_CELL_PREFIX):
        return _size_labels(pool.boxes, task)
    spec = task[len(LARGE_CELL_PREFIX) :].rsplit(":", 1)
    if len(spec) != 2:
        raise ValueError(f"task {task!r} must read '{LARGE_CELL_PREFIX}<categories>:<min_area>'.")
    wanted, min_area = set(spec[0].split(",")), float(spec[1])
    return torch.tensor(
        [int(any(c in wanted and a >= min_area for c, a in boxes)) for boxes in pool.boxes], dtype=torch.long
    )


def _size_labels(boxes: list[list[tuple[str, float]]], task: str) -> torch.Tensor:
    """``size_cell:<category>:<min_area>:<max_area>`` labels: the largest box's bin, no box, or neither (``-1``)."""
    spec = task[len(SIZE_CELL_PREFIX) :].rsplit(":", 2)
    if len(spec) != 3:
        raise ValueError(f"task {task!r} must read '{SIZE_CELL_PREFIX}<category>:<min_area>:<max_area>'.")
    category, low, high = spec[0], float(spec[1]), float(spec[2])
    if not 0.0 <= low < high:
        raise ValueError(f"task {task!r} needs 0 <= min_area < max_area.")
    out = []
    for frame in boxes:
        areas = [a for c, a in frame if c == category]
        if not areas:
            out.append(0)
        else:
            out.append(1 if low <= max(areas) < high else -1)
    return torch.tensor(out, dtype=torch.long)


def patch_labels(pool: HeldOutPool) -> torch.Tensor:
    """The per-patch task's labels ``[N, g * g]``: 1 where a patch is mostly (> ½) drivable, ``-1`` without a map."""
    if pool.drivable is None:
        raise ValueError("the per-patch task needs drivable-area maps; this pool has none.")
    share = pool.drivable.flatten(1)
    return torch.where(torch.isnan(share), -1, (share > 0.5).long()).long()


def task_indices(pool: HeldOutPool, task: str, candidates: np.ndarray, seed: int) -> np.ndarray:
    """The frames of ``candidates`` the task uses.

    Those labelled (``>= 0``); for ``presence_cell``, ``large_cell`` and ``size_cell`` tasks, further balanced — equal
    positives and negatives drawn within every (scene × time-of-day) cell.
    """
    labels = task_labels(pool, task).numpy()
    keep = candidates[labels[candidates] >= 0]
    if not task.startswith(_CELL_BALANCED):
        return keep
    rng = np.random.default_rng(seed)
    cells = pool.scene.numpy() * 1000 + pool.stratum.numpy()
    out = []
    for cell in np.unique(cells[keep]):
        members = keep[cells[keep] == cell]
        pos, neg = members[labels[members] == 1], members[labels[members] == 0]
        n = min(pos.size, neg.size)
        out += [rng.permutation(pos)[:n], rng.permutation(neg)[:n]]
    return np.sort(np.concatenate(out)) if out else keep[:0]


def split_pool(n: int, fit_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split ``range(n)`` once into disjoint, sorted ``(fit, query)`` index arrays by a fixed seed."""
    if not 0.0 < fit_fraction < 1.0:
        raise ValueError(f"fit_fraction must lie in (0, 1); got {fit_fraction}.")
    order = np.random.default_rng(seed).permutation(n)
    cut = int(round(fit_fraction * n))
    return np.sort(order[:cut]), np.sort(order[cut:])


def balanced_indices(labels: np.ndarray, candidates: np.ndarray, per_class: int, seed: int) -> np.ndarray:
    """Up to ``per_class`` of ``candidates`` per class of ``labels``, drawn without replacement."""
    rng = np.random.default_rng(seed)
    keep = []
    for cls in np.unique(labels[candidates]):
        members = candidates[labels[candidates] == cls]
        keep.append(rng.permutation(members)[:per_class])
    return np.sort(np.concatenate(keep))


def balanced_accuracy(correct: np.ndarray, labels: np.ndarray) -> float:
    """Mean per-class recall from per-image correctness (chance = 1 / #classes)."""
    return float(np.mean([correct[labels == c].mean() for c in np.unique(labels)]))


def encode(encoder: nn.Module, images: torch.Tensor, device: str) -> np.ndarray:
    """``encoder.embed`` over ``images`` in chunks — no gradient, eval mode (restored after), on CPU."""
    was_training = encoder.training
    encoder.eval()
    try:
        with torch.no_grad():
            parts = [encoder.embed(as_float(chunk).to(device)).float().cpu() for chunk in images.split(_ENCODE_CHUNK)]
    finally:
        encoder.train(was_training)
    return torch.cat(parts).numpy()


def encode_blocks(encoder: nn.Module, images: torch.Tensor, device: str, blocks: list[int]) -> dict[int, np.ndarray]:
    """Pooled features after each of ``blocks`` (1-based, pre final norm) — P1.2.2's per-block probes.

    Pooled as :func:`cafl4ds.block_features.block_features` pools them (patch-token mean, ``cls`` dropped),
    captured by hooks on ``encoder.blocks`` during :func:`encode`'s forward.
    """
    captured: dict[int, list[torch.Tensor]] = {b: [] for b in blocks}
    handles = [
        encoder.blocks[b - 1].register_forward_hook(
            lambda _m, _i, out, b=b: captured[b].append(out[:, 1:, :].mean(dim=1).float().cpu())
        )
        for b in blocks
    ]
    try:
        encode(encoder, images, device)
    finally:
        for handle in handles:
            handle.remove()
    return {b: torch.cat(parts).numpy() for b, parts in captured.items()}


def encode_block_readouts(
    encoder: nn.Module, images: torch.Tensor, device: str, blocks: list[int], readouts: list[str]
) -> dict[tuple[str, int], np.ndarray]:
    """:func:`encode_blocks` on several token readouts in one pass: ``(readout, block) -> [N, d]`` (P1.3.0).

    ``mean`` is the patch-token mean (as :func:`encode_blocks`), ``cls`` the class token, both before the final norm.
    """
    if not set(readouts) <= {"mean", "cls"}:
        raise ValueError(f"block readouts must be 'mean' and/or 'cls'; got {readouts}.")
    captured: dict[tuple[str, int], list[torch.Tensor]] = {(r, b): [] for r in readouts for b in blocks}

    def hook(block: int) -> Callable[[nn.Module, object, torch.Tensor], None]:
        def capture(_module: nn.Module, _inputs: object, out: torch.Tensor) -> None:
            for readout in readouts:
                pooled = out[:, 1:, :].mean(dim=1) if readout == "mean" else out[:, 0, :]
                captured[(readout, block)].append(pooled.float().cpu())

        return capture

    handles = [encoder.blocks[b - 1].register_forward_hook(hook(b)) for b in blocks]
    try:
        encode(encoder, images, device)
    finally:
        for handle in handles:
            handle.remove()
    return {key: torch.cat(parts).numpy() for key, parts in captured.items()}


class Readout(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """An encoder read on a chosen pooling of its final tokens: the patch-token ``mean`` or the ``cls`` token.

    P1.2.5 reads every encoder on both. An encoder's own ``embed`` is the mean for the cafl4ds ViTs and the
    ``cls`` token for the torchvision ViT-B, so this wrapper is how each is read on the other. Every encoder it
    wraps exposes ``tokens(imgs) -> [B, 1 + N, d]`` (final-normed, ``cls`` first).
    """

    def __init__(self, encoder: nn.Module, readout: str) -> None:
        """Wrap ``encoder`` to read its ``readout`` (``"mean"`` or ``"cls"``)."""
        super().__init__()
        if readout not in ("mean", "cls"):
            raise ValueError(f"readout must be 'mean' or 'cls'; got {readout!r}.")
        self.encoder = encoder
        self.readout = readout
        self.embed_dim = int(encoder.embed_dim)

    @property
    def blocks(self) -> nn.ModuleList:
        """The wrapped encoder's blocks (for the per-block probes)."""
        return self.encoder.blocks

    def tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        """The wrapped encoder's final tokens."""
        return self.encoder.tokens(imgs)

    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        """The chosen pooling of the final tokens ``[B, d]``."""
        tokens = self.encoder.tokens(imgs)
        return tokens[:, 0] if self.readout == "cls" else tokens[:, 1:].mean(dim=1)


def encode_readouts(encoder: nn.Module, images: torch.Tensor, device: str) -> dict[str, np.ndarray]:
    """Both poolings of the final tokens, ``{"mean": [N, d], "cls": [N, d]}``, in one pass (as :func:`encode`)."""
    was_training = encoder.training
    encoder.eval()
    parts: dict[str, list[torch.Tensor]] = {"mean": [], "cls": []}
    try:
        with torch.no_grad():
            for chunk in images.split(_ENCODE_CHUNK):
                tokens = encoder.tokens(as_float(chunk).to(device)).float().cpu()
                parts["mean"].append(tokens[:, 1:].mean(dim=1))
                parts["cls"].append(tokens[:, 0])
    finally:
        encoder.train(was_training)
    return {k: torch.cat(v).numpy() for k, v in parts.items()}


def encode_patches(encoder: nn.Module, images: torch.Tensor, device: str) -> np.ndarray:
    """Patch tokens ``[N, P, d]`` (``cls`` dropped, float16 to halve the memory), as :func:`encode`."""
    was_training = encoder.training
    encoder.eval()
    try:
        with torch.no_grad():
            parts = [
                encoder.tokens(as_float(chunk).to(device))[:, 1:].half().cpu() for chunk in images.split(_ENCODE_CHUNK)
            ]
    finally:
        encoder.train(was_training)
    return torch.cat(parts).numpy()


def patch_counts(labels: np.ndarray) -> np.ndarray:
    """Patches per class per frame ``[N, 2]`` of per-patch labels ``[N, P]`` (``-1`` patches not counted)."""
    return np.stack([(labels == c).sum(axis=1) for c in (0, 1)], axis=1).astype(np.float32)


@dataclass(frozen=True)
class StrengthRule:
    """How the linear probe's strength C is chosen (P1.3.1): cross-validation inside the frames the probes fit on.

    Attributes:
        candidates: The values of C tried (a small C is a strong penalty).
        n_folds: Folds per probe fit.
        n_fits: The first probe fits the score is averaged over.
    """

    candidates: tuple[float, ...] = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0)
    n_folds: int = 5
    n_fits: int = 3

    def __post_init__(self) -> None:
        """Order the candidates, and refuse a rule with nothing to choose from."""
        object.__setattr__(self, "candidates", tuple(sorted(float(c) for c in self.candidates)))
        if not self.candidates or self.candidates[0] <= 0 or self.n_folds < 2 or self.n_fits < 1:
            raise ValueError(f"a strength rule needs positive candidates, 2+ folds and 1+ fits; got {self}.")


def choose_strength(
    features: np.ndarray,
    labels: np.ndarray,
    fits: Sequence[np.ndarray],
    seeds: Sequence[int],
    rule: StrengthRule,
    groups: np.ndarray | None = None,
) -> dict[str, Any]:
    """The linear probe's C for one encoder, task, readout and layer, chosen without any frame that scores it.

    Each of the first ``rule.n_fits`` probe fits is split into class-stratified folds (seeded by the fit's own seed).
    Each fold is scored by a probe fitted, and standardized, on that fit's other folds. The candidate with the highest
    balanced accuracy, averaged over folds and fits, wins; a tie goes to the smaller C. Only ``fits``' rows are read.

    Args:
        features: Features ``[N, d]``.
        labels: Labels ``[N]``.
        fits: The row indices each probe fit trains on, one array per fit.
        seeds: The fits' seeds, beside ``fits``.
        rule: The candidates, folds and fits.
        groups: Rows that must share a fold ``[N]`` (the per-patch task: a patch's frame).

    Returns:
        ``C``; ``edge`` (``"lowest"`` / ``"highest"`` if that candidate won, else ``None``); ``cv``, the score per
        candidate, in ``candidates``' order.

    Raises:
        ValueError: If fewer than ``rule.n_fits`` fits are given.
    """
    if len(fits) < rule.n_fits or len(seeds) < rule.n_fits:
        raise ValueError(f"the rule averages {rule.n_fits} probe fits; only {len(fits)} given (pool.fit_seeds).")
    scores = np.zeros((rule.n_fits, rule.n_folds, len(rule.candidates)))
    for i, (rows, seed) in enumerate(zip(fits[: rule.n_fits], seeds, strict=False)):
        x, y = features[rows].astype(np.float32), labels[rows]
        splitter = StratifiedKFold if groups is None else StratifiedGroupKFold
        folds = splitter(rule.n_folds, shuffle=True, random_state=int(seed))
        for j, (train, held) in enumerate(folds.split(x, y, None if groups is None else groups[rows])):
            for k, c in enumerate(rule.candidates):
                scores[i, j, k] = balanced_accuracy(linear_correctness(x, y, train, held, c), y[held])
    mean = scores.mean(axis=(0, 1))
    best = int(np.flatnonzero(mean >= mean.max() - 1e-9)[0])  # a tie up to rounding: the smaller C
    edge = "lowest" if best == 0 else "highest" if best == len(rule.candidates) - 1 else None
    return {"C": rule.candidates[best], "edge": edge, "cv": [float(v) for v in mean]}


def linear_correctness(
    features: np.ndarray, labels: np.ndarray, fit: np.ndarray, query: np.ndarray, strength: float = 1.0
) -> np.ndarray:
    """Per-query correctness ``[len(query)]`` of the frozen linear probe fit on ``fit`` at C = ``strength``."""
    identity: Callable[[torch.Tensor], torch.Tensor] = lambda x: x  # noqa: E731 — features are pre-encoded
    support = (torch.from_numpy(features[fit]), torch.from_numpy(labels[fit]))
    target = (torch.from_numpy(features[query]), torch.from_numpy(labels[query]))
    pred, truth = measurements.linear_predict(identity, support, target, C=strength)
    return (pred == truth).astype(np.float32)


def _patch_rows(
    tokens: np.ndarray, labels: np.ndarray, fit: np.ndarray, per_class: int, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fit frames' patches as rows ``[P', d]``, their labels, and the rows one per-patch probe fits on."""
    xs, ys = tokens[fit].reshape(-1, tokens.shape[-1]), labels[fit].reshape(-1)
    return xs, ys, balanced_indices(ys, np.flatnonzero(ys >= 0), per_class, seed)


def choose_patch_strength(
    tokens: np.ndarray, labels: np.ndarray, fit: np.ndarray, per_class: int, seeds: Sequence[int], rule: StrengthRule
) -> dict[str, Any]:
    """:func:`choose_strength` for the per-patch task: a frame's patches share a fold, since they are alike."""
    rows = [_patch_rows(tokens, labels, fit, per_class, seed) for seed in seeds[: rule.n_fits]]
    frame = np.repeat(np.arange(fit.size), labels.shape[1])
    return choose_strength(rows[0][0], rows[0][1], [keep for _, _, keep in rows], seeds, rule, groups=frame)


def patch_correctness(  # noqa: PLR0913
    tokens: np.ndarray,
    labels: np.ndarray,
    fit: np.ndarray,
    query: np.ndarray,
    knn_k: int,
    per_class: int,
    seed: int,
    rungs: tuple[str, ...] = ("knn", "linear"),
    strength: float = 1.0,
) -> dict[str, np.ndarray]:
    """The frozen per-patch kNN and linear probes, fit on ``fit``'s patches, as correct-patch counts per query frame.

    The probes fit on up to ``per_class`` patches of each class drawn (``seed``) from the ``fit`` frames, and
    score every labelled patch of the ``query`` frames. ``tokens`` / ``labels`` are ``[N, P, d]`` / ``[N, P]``,
    indexed by ``fit`` and ``query``. ``rungs`` picks the probes (the kNN over every query patch is the slow one), and
    ``strength`` is the linear probe's C.

    Returns:
        ``rung -> [len(query), 2]``, the correct patches of each class (0, 1) per query frame; with
        :func:`patch_counts` they give the patch-level balanced accuracy (:func:`patch_balanced_accuracy`).
    """
    if tokens.shape[1] != labels.shape[1]:
        raise ValueError(
            f"{tokens.shape[1]} patch tokens per frame but {labels.shape[1]} patch labels: the label grid "
            "must be the encoder's patch grid (data.drivable_grid)."
        )
    xs, ys, keep = _patch_rows(tokens, labels, fit, per_class, seed)
    xq, yq = tokens[query].reshape(-1, tokens.shape[-1]), labels[query].reshape(-1)
    valid = yq >= 0
    frame = np.repeat(np.arange(query.size), labels.shape[1])[valid]
    identity: Callable[[torch.Tensor], torch.Tensor] = lambda x: x  # noqa: E731 — features are pre-encoded
    support = (torch.from_numpy(xs[keep].astype(np.float32)), torch.from_numpy(ys[keep]))
    target = (torch.from_numpy(xq[valid].astype(np.float32)), torch.from_numpy(yq[valid]))
    out = {}
    for rung in rungs:
        if rung == "knn":
            pred, truth = measurements.knn_predict(identity, support, target, k=knn_k)
        else:
            pred, truth = measurements.linear_predict(identity, support, target, C=strength)
        counts = np.zeros((query.size, 2), dtype=np.float32)
        np.add.at(counts, (frame, truth), (pred == truth).astype(np.float32))
        out[rung] = counts
    return out


def patch_balanced_accuracy(correct: np.ndarray, counts: np.ndarray) -> float:
    """Patch-level balanced accuracy from per-frame correct-patch counts ``[N, 2]`` and patch counts ``[N, 2]``."""
    return float(np.mean(correct.sum(axis=0) / counts.sum(axis=0)))


def frozen_correctness(
    features: np.ndarray, labels: np.ndarray, fit: np.ndarray, query: np.ndarray, knn_k: int, strength: float = 1.0
) -> dict[str, np.ndarray]:
    """Per-query correctness of the frozen kNN and linear probes fit on ``fit`` (the linear one at C = ``strength``)."""
    identity: Callable[[torch.Tensor], torch.Tensor] = lambda x: x  # noqa: E731 — features are pre-encoded
    support = (torch.from_numpy(features[fit]), torch.from_numpy(labels[fit]))
    target = (torch.from_numpy(features[query]), torch.from_numpy(labels[query]))
    knn, yq = measurements.knn_predict(identity, support, target, k=knn_k)
    linear = linear_correctness(features, labels, fit, query, strength)
    return {"knn": (knn == yq).astype(np.float32), "linear": linear}


def frozen_reads(
    features: np.ndarray,
    labels: np.ndarray,
    fit: np.ndarray,
    query: np.ndarray,
    knn_k: int,
    num_classes: int,
    strength: float = 1.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """:func:`frozen_correctness` with each probe's class probabilities (P1.3.0: a continuous score per image).

    The same fits as :func:`frozen_correctness`, so the correctness is identical to it.

    Returns:
        ``rung -> (correctness [N], probabilities [N, num_classes])`` for ``knn`` and ``linear``.
    """
    identity: Callable[[torch.Tensor], torch.Tensor] = lambda x: x  # noqa: E731 — features are pre-encoded
    support = (torch.from_numpy(features[fit]), torch.from_numpy(labels[fit]))
    target = (torch.from_numpy(features[query]), torch.from_numpy(labels[query]))
    knn, yq, knn_proba = measurements.knn_predict_proba(identity, support, target, num_classes, k=knn_k)
    linear, _, linear_proba = measurements.linear_predict_proba(identity, support, target, num_classes, C=strength)
    return {
        "knn": ((knn == yq).astype(np.float32), knn_proba.astype(np.float32)),
        "linear": ((linear == yq).astype(np.float32), linear_proba.astype(np.float32)),
    }


def proper_scores(proba: np.ndarray, labels: np.ndarray, eps: float = 1e-6) -> dict[str, np.ndarray]:
    """Per-image proper scores of class probabilities ``[..., N, C]`` against ``labels`` ``[N]`` (lower is better).

    ``nll``: the negative log-probability of the true class (clipped at ``eps``). ``brier``: the squared distance
    between the probability vector and the one-hot label, summed over classes.
    """
    picked = np.take_along_axis(proba, labels.reshape((1,) * (proba.ndim - 2) + (-1, 1)).astype(int), axis=-1)[..., 0]
    onehot = np.eye(proba.shape[-1])[labels.astype(int)]
    return {"nll": -np.log(np.clip(picked, eps, 1.0)), "brier": ((proba - onehot) ** 2).sum(axis=-1)}


def balanced_mean(values: np.ndarray, labels: np.ndarray) -> float:
    """The class-balanced mean of a per-image score (each class weighted equally, as balanced accuracy is)."""
    return float(np.mean([values[..., labels == c].mean() for c in np.unique(labels)]))


def crossfit_layer(
    correct_by_layer: dict[str, np.ndarray], labels: np.ndarray, *, n_folds: int = 2, seed: int = 0
) -> tuple[np.ndarray, list[str]]:
    """Score an encoder at a layer chosen out of sample, by cross-fitting over the query images.

    The query images are split into ``n_folds`` class-stratified folds (``seed``). Each fold is scored at the layer
    whose balanced accuracy is best on the other folds, so no image is scored at a layer chosen on itself (P1.2.5's
    rule; every encoder, adapted and frozen, is read by it with the same folds). Ties go to the first layer listed.

    Args:
        correct_by_layer: Per-image correctness per layer, each ``[N]`` or ``[D, N]`` (label draws, chosen on their
            mean).
        labels: Class label per query image ``[N]``.
        n_folds: How many folds.
        seed: The fold split's seed.

    Returns:
        The cross-fit correctness (the input's shape, each image taken from its fold's chosen layer) and the layer
        chosen for each fold.
    """
    layers = list(correct_by_layer)
    if not layers:
        raise ValueError("no layers to choose from")
    rng = np.random.default_rng(seed)
    fold = np.empty(labels.shape[0], dtype=int)
    for cls in np.unique(labels):
        members = np.flatnonzero(labels == cls)
        fold[rng.permutation(members)] = np.arange(members.size) % n_folds
    out = np.array(correct_by_layer[layers[0]], dtype=np.float32, copy=True)
    chosen = []
    for f in range(n_folds):
        rest = fold != f
        scores = [
            balanced_accuracy(
                np.asarray(correct_by_layer[layer]).reshape(-1, labels.size).mean(axis=0)[rest], labels[rest]
            )
            for layer in layers
        ]
        best = layers[int(np.argmax(scores))]
        chosen.append(best)
        out[..., fold == f] = np.asarray(correct_by_layer[best])[..., fold == f]
    return out, chosen


@dataclass(frozen=True)
class FineTuneRecipe:
    """The few-shot fine-tune: encoder + linear head, AdamW, cosine schedule, horizontal flips."""

    lr: float = 3e-5
    head_lr_mult: float = 10.0
    weight_decay: float = 0.05
    steps: int = 150
    batch_size: int = 32
    # P1.3.0: the two-stage option (linear probe, then fine-tune; Kumar et al. 2022). This many steps train the head
    # alone first, the encoder frozen, at the head's rate; then the full fine-tune runs its ``steps``. 0 = one stage.
    probe_steps: int = 0


class _Classifier(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """An encoder with a linear head on its pooled embedding."""

    def __init__(self, encoder: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(int(encoder.embed_dim), num_classes)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder.embed(imgs))


def fine_tune_predict(
    encoder: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    query_images: torch.Tensor,
    recipe: FineTuneRecipe,
    *,
    seed: int,
    device: str,
    isolate_rng: bool = False,
) -> np.ndarray:
    """Fine-tune a *copy* of ``encoder`` with a fresh linear head; return its predictions on the query.

    Batches are drawn class-balanced with replacement (so a 10-shot set and a 1,500-per-class set run
    the same step count), each image flipped horizontally with probability ½. The copy is always fully
    trainable, even if ``encoder`` arrives frozen; the encoder passed in is never modified.

    The head's init reseeds the global RNG with ``seed``, so whatever the caller draws next (P1.2's reader:
    a random encoder's init) depends on the fine-tunes run before it. ``isolate_rng`` runs the fine-tune on a
    forked RNG instead: the same seeded draws, so the same predictions, and the caller's CPU RNG left as it
    was (P1.2 audit, A5; off = P1.2 as run).

    With ``recipe.probe_steps`` > 0 the head trains alone first, the encoder frozen, for that many steps at the head's
    rate (the two-stage option); the full fine-tune follows.
    """
    logits = _fine_tune_logits(
        encoder, train_images, train_labels, query_images, recipe, seed=seed, device=device, isolate_rng=isolate_rng
    )
    return logits.argmax(dim=1).numpy()


def fine_tune_predict_proba(
    encoder: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    query_images: torch.Tensor,
    recipe: FineTuneRecipe,
    *,
    seed: int,
    device: str,
    isolate_rng: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`fine_tune_predict` with the query's softmax probabilities ``[N, C]`` (P1.3.0: a continuous score).

    The same run as :func:`fine_tune_predict`'s, so the same predictions.
    """
    logits = _fine_tune_logits(
        encoder, train_images, train_labels, query_images, recipe, seed=seed, device=device, isolate_rng=isolate_rng
    )
    return logits.argmax(dim=1).numpy(), torch.softmax(logits, dim=1).numpy()


@dataclass
class KeepBest:
    """Early stopping for a fine-tune: the weights that score best on reserved frames are the ones it predicts with.

    Attributes:
        images: The reserved frames, in neither the training set nor the query.
        labels: Their labels.
        every: Steps between two scores; the last step is always scored.
        curve: Filled by the run: the reserved frames' balanced accuracy per scored step.
        best_step: Filled by the run: the step kept (the earliest of equals).
    """

    images: torch.Tensor
    labels: np.ndarray
    every: int
    curve: dict[int, float] = field(default_factory=dict)
    best_step: int = 0
    _state: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)

    def look(self, model: nn.Module, step: int, device: str) -> None:
        """Score ``model`` on the reserved frames, and keep its weights if no earlier step did as well."""
        model.eval()
        score = balanced_accuracy((_logits(model, self.images, device).argmax(1).numpy() == self.labels), self.labels)
        model.train()
        if not self.curve or score > max(self.curve.values()):
            self.best_step, self._state = step, {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.curve[step] = score

    def restore(self, model: nn.Module) -> None:
        """Load the kept weights into ``model``, and let go of them."""
        model.load_state_dict(self._state)
        self._state = {}


def fine_tune_keep_best(
    encoder: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    query_images: torch.Tensor,
    recipe: FineTuneRecipe,
    keep: KeepBest,
    *,
    seed: int,
    device: str,
) -> np.ndarray:
    """:func:`fine_tune_predict` (on its own RNG) from the step that scores best on ``keep``'s reserved frames."""
    logits = _fine_tune_logits(
        encoder, train_images, train_labels, query_images, recipe, seed=seed, device=device, isolate_rng=True, keep=keep
    )
    return logits.argmax(dim=1).numpy()


def _logits(model: nn.Module, images: torch.Tensor, device: str) -> torch.Tensor:
    """``model``'s logits on ``images``, in chunks, on the CPU."""
    with torch.no_grad():
        return torch.cat([model(as_float(chunk).to(device)).float().cpu() for chunk in images.split(_ENCODE_CHUNK)])


def _fine_tune_logits(  # noqa: PLR0913
    encoder: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    query_images: torch.Tensor,
    recipe: FineTuneRecipe,
    *,
    seed: int,
    device: str,
    isolate_rng: bool,
    keep: KeepBest | None = None,
) -> torch.Tensor:
    """The fine-tune behind :func:`fine_tune_predict`: the query's logits ``[N, C]`` on the CPU."""
    if isolate_rng:
        with torch.random.fork_rng(devices=[]):
            return _fine_tune_logits(
                encoder,
                train_images,
                train_labels,
                query_images,
                recipe,
                seed=seed,
                device=device,
                isolate_rng=False,
                keep=keep,
            )
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)  # the head's init
    num_classes = int(train_labels.max()) + 1
    model = _Classifier(copy.deepcopy(encoder), num_classes).to(device)
    model.requires_grad_(True)  # a method may hand over a frozen encoder (DINO's moving-average teacher)
    model.train()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": recipe.lr},
            {"params": model.head.parameters(), "lr": recipe.lr * recipe.head_lr_mult},
        ],
        weight_decay=recipe.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe.steps)
    by_class = [(train_labels == c).nonzero(as_tuple=True)[0] for c in range(num_classes)]
    per_class = max(1, recipe.batch_size // num_classes)
    loss_fn = nn.CrossEntropyLoss()

    def batch_step(opt: torch.optim.Optimizer) -> None:
        batch = torch.cat([idx[torch.randint(idx.numel(), (per_class,), generator=generator)] for idx in by_class])
        imgs = as_float(train_images[batch])
        flip = torch.rand(imgs.shape[0], generator=generator) < 0.5
        imgs = torch.where(flip[:, None, None, None], imgs.flip(-1), imgs)
        opt.zero_grad()
        loss = loss_fn(model(imgs.to(device)), train_labels[batch].to(device))
        loss.backward()
        opt.step()

    if recipe.probe_steps > 0:  # the two-stage option: the head alone first, the encoder frozen
        model.encoder.requires_grad_(False)
        head_only = torch.optim.AdamW(
            model.head.parameters(), lr=recipe.lr * recipe.head_lr_mult, weight_decay=recipe.weight_decay
        )
        for _ in range(recipe.probe_steps):
            batch_step(head_only)
        model.encoder.requires_grad_(True)
    for step in range(1, recipe.steps + 1):
        batch_step(optimizer)
        schedule.step()
        if keep is not None and (step % keep.every == 0 or step == recipe.steps):
            keep.look(model, step, device)
    if keep is not None:
        keep.restore(model)
    model.eval()
    return _logits(model, query_images, device)


class _PatchClassifier(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """An encoder with a linear head on every patch token."""

    def __init__(self, encoder: nn.Module, num_classes: int) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(int(encoder.embed_dim), num_classes)

    def forward(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.head(self.encoder.tokens(imgs)[:, 1:])  # [B, P, classes]


def fine_tune_patch_predict(
    encoder: nn.Module,
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    query_images: torch.Tensor,
    recipe: FineTuneRecipe,
    *,
    seed: int,
    device: str,
    isolate_rng: bool = False,
) -> np.ndarray:
    """The per-patch version of :func:`fine_tune_predict`: a copy of ``encoder`` plus a linear head on every patch.

    ``train_labels`` is ``[n, P]`` (``-1`` patches ignored). Batches are drawn uniformly (both classes share
    frames), the loss is weighted by inverse class frequency (the read is balanced accuracy), and a horizontal
    flip mirrors the label grid with the image. ``isolate_rng`` as :func:`fine_tune_predict`.

    Returns:
        Per-patch predictions on the query ``[n_query, P]``.
    """
    if isolate_rng:
        with torch.random.fork_rng(devices=[]):
            return fine_tune_patch_predict(
                encoder, train_images, train_labels, query_images, recipe, seed=seed, device=device
            )
    generator = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)  # the head's init
    model = _PatchClassifier(copy.deepcopy(encoder), 2).to(device)
    model.requires_grad_(True)
    model.train()
    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": recipe.lr},
            {"params": model.head.parameters(), "lr": recipe.lr * recipe.head_lr_mult},
        ],
        weight_decay=recipe.weight_decay,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=recipe.steps)
    counts = torch.stack([(train_labels == c).sum() for c in (0, 1)]).float()
    loss_fn = nn.CrossEntropyLoss(weight=(counts.sum() / (2 * counts.clamp(min=1))).to(device), ignore_index=-1)
    side = int(round(train_labels.shape[1] ** 0.5))
    for _ in range(recipe.steps):
        batch = torch.randint(train_labels.shape[0], (recipe.batch_size,), generator=generator)
        imgs, labels = as_float(train_images[batch]), train_labels[batch].view(-1, side, side)
        flip = torch.rand(imgs.shape[0], generator=generator) < 0.5
        imgs = torch.where(flip[:, None, None, None], imgs.flip(-1), imgs)
        labels = torch.where(flip[:, None, None], labels.flip(-1), labels).reshape(imgs.shape[0], -1)
        optimizer.zero_grad()
        loss = loss_fn(model(imgs.to(device)).flatten(0, 1), labels.flatten().to(device))
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    with torch.no_grad():
        preds = [model(as_float(chunk).to(device)).argmax(dim=2).cpu() for chunk in query_images.split(_ENCODE_CHUNK)]
    return torch.cat(preds).numpy()


def bootstrap_delta(
    adapted: np.ndarray,
    reference: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """Δ = mean-over-seeds balanced accuracy of ``adapted`` minus ``reference``'s, with a bootstrap.

    The bootstrap is hierarchical: each resample draws the seeds with replacement and the query
    images with replacement *within each class* (so every class keeps its size and balanced accuracy
    stays defined), and applies the same image draw to both encoders — the contrast is paired.

    **The label-draw level** (P1.2 audit, A3). A fine-tune rung averages a few label draws, shared by every
    encoder. Passed per draw (``adapted`` ``[S, D, N]``), each resample also draws the ``D`` label draws with
    replacement, the same draws for both encoders (paired), so the interval counts the draw noise of both
    arms — the floor's own fine-tune included — instead of conditioning on the draws read. Inputs without a
    draws axis take the original path, bit for bit (the same RNG consumption).

    Args:
        adapted: Per-image correctness ``[S, N]`` (one row per seed; few-shot rows already averaged
            over their label draws, so values may be fractional), or ``[S, D, N]`` per label draw.
        reference: Per-image correctness ``[N]`` (a frozen, deterministic reference) or ``[S_r, N]``
            (averaged over its rows); with a per-draw ``adapted``, ``[D, N]`` or ``[S_r, D, N]`` (averaged
            over its rows), the same ``D`` draws.
        labels: Class label per query image ``[N]``.
        n_boot: Number of bootstrap resamples.
        seed: Bootstrap RNG seed.

    Returns:
        ``delta`` (the point estimate), ``lo`` / ``hi`` (the two-sided 95% percentile interval),
        ``p_one_sided`` (the share of resamples with Δ ≤ 0, add-one corrected — small means
        adapted > reference), ``n_seeds`` and ``n_images``; per draw, also ``n_draws``.
    """
    if np.ndim(adapted) == 3:
        return _bootstrap_delta_draws(adapted, reference, labels, n_boot=n_boot, seed=seed)
    adapted = np.atleast_2d(np.asarray(adapted, dtype=np.float64))
    reference = np.asarray(reference, dtype=np.float64)
    reference = reference.mean(axis=0) if reference.ndim == 2 else reference
    if adapted.shape[1] != labels.shape[0] or reference.shape[0] != labels.shape[0]:
        raise ValueError("adapted, reference and labels must share the query-image axis.")
    rng = np.random.default_rng(seed)
    n_seeds = adapted.shape[0]
    classes = np.unique(labels)
    recall_adapted = np.zeros((n_boot, n_seeds))
    recall_reference = np.zeros(n_boot)
    for cls in classes:
        members = np.flatnonzero(labels == cls)
        # Multinomial image counts per resample: weights[b] @ correctness = that resample's class recall.
        weights = rng.multinomial(members.size, np.full(members.size, 1.0 / members.size), size=n_boot)
        recall_adapted += weights @ adapted[:, members].T / members.size
        recall_reference += weights @ reference[members] / members.size
    bacc_adapted = recall_adapted / classes.size
    bacc_reference = recall_reference / classes.size
    seed_draw = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    deltas = np.take_along_axis(bacc_adapted, seed_draw, axis=1).mean(axis=1) - bacc_reference
    point = float(np.mean([balanced_accuracy(row, labels) for row in adapted]) - balanced_accuracy(reference, labels))
    return {
        "delta": point,
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((1 + np.sum(deltas <= 0)) / (1 + n_boot)),
        "n_seeds": float(n_seeds),
        "n_images": float(labels.shape[0]),
    }


def _class_weights(labels: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """Per-resample image weights ``[n_boot, N]``: multinomial counts within each class, scaled to class means.

    ``weights @ correctness`` is a resample's balanced accuracy. Classes are drawn in sorted order, as the
    draw-free paths draw them.
    """
    classes = np.unique(labels)
    weights = np.zeros((n_boot, labels.shape[0]))
    for cls in classes:
        members = np.flatnonzero(labels == cls)
        counts = rng.multinomial(members.size, np.full(members.size, 1.0 / members.size), size=n_boot)
        weights[:, members] = counts / members.size / classes.size
    return weights


def _resample_draws(
    bacc: np.ndarray, draws: np.ndarray, rng: np.random.Generator, seeds: np.ndarray | None = None
) -> np.ndarray:
    """Mean over resampled seeds and the shared draw resample of per-resample balanced accuracies ``[B, S, D]``.

    ``seeds`` (``[B, S]``) fixes the seed resample (a paired contrast shares it between arms); ``None`` draws it here.
    """
    n_boot, n_seeds, n_draws = bacc.shape
    if seeds is None:
        seeds = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    picked = np.take_along_axis(bacc, np.repeat(seeds[:, :, None], n_draws, axis=2), axis=1)
    return np.take_along_axis(picked, np.repeat(draws[:, None, :], n_seeds, axis=1), axis=2).mean(axis=(1, 2))


def _per_draw(arm: np.ndarray, name: str) -> np.ndarray:
    arm = np.asarray(arm, dtype=np.float64)
    arm = arm[None] if arm.ndim == 2 else arm
    if arm.ndim != 3:
        raise ValueError(f"{name} must be [draws, images] or [seeds, draws, images] beside a per-draw arm.")
    return arm


def _draw_result(deltas: np.ndarray, point: float, n_boot: int, labels: np.ndarray) -> dict[str, float]:
    return {
        "delta": point,
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((1 + np.sum(deltas <= 0)) / (1 + n_boot)),
        "n_images": float(labels.shape[0]),
    }


def _bootstrap_delta_draws(
    adapted: np.ndarray, reference: np.ndarray, labels: np.ndarray, *, n_boot: int, seed: int
) -> dict[str, float]:
    """:func:`bootstrap_delta` with the label-draw level: ``adapted`` ``[S, D, N]``, ``reference`` ``[(S_r,) D, N]``.

    Each resample draws the images within each class (shared by both encoders), the ``D`` draws with replacement
    (shared by both: the draws are paired) and the adapted seeds with replacement; the reference's rows are
    averaged, as on the draw-free path.
    """
    arm = _per_draw(adapted, "adapted")
    ref = _per_draw(reference, "reference").mean(axis=0)  # [D, N]
    if arm.shape[2] != labels.shape[0] or ref.shape[1] != labels.shape[0]:
        raise ValueError("adapted, reference and labels must share the query-image axis.")
    if arm.shape[1] != ref.shape[0]:
        raise ValueError(f"adapted has {arm.shape[1]} label draws but reference {ref.shape[0]}: they must pair.")
    rng = np.random.default_rng(seed)
    weights = _class_weights(labels, n_boot, rng)
    draws = rng.integers(0, arm.shape[1], size=(n_boot, arm.shape[1]))
    adapted_boot = _resample_draws(np.einsum("bn,sdn->bsd", weights, arm), draws, rng)
    reference_boot = np.take_along_axis(weights @ ref.T, draws, axis=1).mean(axis=1)
    point = float(
        np.mean([balanced_accuracy(row.mean(axis=0), labels) for row in arm])
        - balanced_accuracy(ref.mean(axis=0), labels)
    )
    return {
        **_draw_result(adapted_boot - reference_boot, point, n_boot, labels),
        "n_seeds": float(arm.shape[0]),
        "n_draws": float(arm.shape[1]),
    }


def bootstrap_contrast(
    first: np.ndarray,
    second: np.ndarray,
    labels: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 0,
    paired: bool = False,
) -> dict[str, float]:
    """The two-sample version of :func:`bootstrap_delta`: both arms are adapted, so both carry seed spread.

    Δ = mean-over-seeds balanced accuracy of ``first`` minus ``second``'s (P1.2.4's adapted-vs-adapted
    contrasts, e.g. the BDD IID drive against an off-domain control). Each resample draws the query
    images within each class, shared by both arms (paired), and each arm's seeds with replacement,
    independently (the arms' seeds are unrelated runs). Per label draw (``[S, D, N]`` both), the draws are
    resampled too, shared by both arms, as in :func:`bootstrap_delta`.

    **Paired by seed** (``paired``; P1.3.0). Walk and IID drives with the same seed share their random draws, so
    their seeds are not unrelated runs. Paired, each resample draws one set of seed indices and applies it to both
    arms (row ``i`` of ``first`` pairs with row ``i`` of ``second``), so the seed-to-seed variation the arms share
    cancels in the contrast. Unpaired (the default) is the conservative, independent resample, bit for bit as before.

    Args:
        first: Per-image correctness ``[S1, N]``, or ``[S1, D, N]`` per label draw.
        second: Per-image correctness ``[S2, N]``, or ``[S2, D, N]`` (the same ``D`` draws).
        labels: Class label per query image ``[N]``.
        n_boot: Number of bootstrap resamples.
        seed: Bootstrap RNG seed.
        paired: Resample the two arms' seeds jointly (row ``i`` with row ``i``); both arms need the same seed count.

    Returns:
        As :func:`bootstrap_delta`, with ``n_seeds`` for ``first`` and ``n_seeds_second`` for ``second`` (and
        ``paired``: 1.0 when paired).
    """
    if np.ndim(first) == 3 or np.ndim(second) == 3:
        return _bootstrap_contrast_draws(first, second, labels, n_boot=n_boot, seed=seed, paired=paired)
    arms = [np.atleast_2d(np.asarray(a, dtype=np.float64)) for a in (first, second)]
    if any(a.shape[1] != labels.shape[0] for a in arms):
        raise ValueError("first, second and labels must share the query-image axis.")
    if paired and arms[0].shape[0] != arms[1].shape[0]:
        raise ValueError(
            f"a paired contrast needs the same seeds in both arms; got {arms[0].shape[0]} and {arms[1].shape[0]}."
        )
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    recalls = [np.zeros((n_boot, a.shape[0])) for a in arms]
    for cls in classes:
        members = np.flatnonzero(labels == cls)
        weights = rng.multinomial(members.size, np.full(members.size, 1.0 / members.size), size=n_boot)
        for i, arm in enumerate(arms):
            recalls[i] += weights @ arm[:, members].T / members.size
    means = []
    shared = rng.integers(0, arms[0].shape[0], size=(n_boot, arms[0].shape[0])) if paired else None
    for recall, arm in zip(recalls, arms, strict=True):
        draw = shared if shared is not None else rng.integers(0, arm.shape[0], size=(n_boot, arm.shape[0]))
        means.append(np.take_along_axis(recall / classes.size, draw, axis=1).mean(axis=1))
    deltas = means[0] - means[1]
    point = float(
        np.mean([balanced_accuracy(r, labels) for r in arms[0]])
        - np.mean([balanced_accuracy(r, labels) for r in arms[1]])
    )
    return {
        "delta": point,
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((1 + np.sum(deltas <= 0)) / (1 + n_boot)),
        "n_seeds": float(arms[0].shape[0]),
        "n_seeds_second": float(arms[1].shape[0]),
        "n_images": float(labels.shape[0]),
        **({"paired": 1.0} if paired else {}),
    }


def _bootstrap_contrast_draws(
    first: np.ndarray, second: np.ndarray, labels: np.ndarray, *, n_boot: int, seed: int, paired: bool = False
) -> dict[str, float]:
    """:func:`bootstrap_contrast` with the label-draw level (both arms ``[S, D, N]``, the same draws)."""
    arms = [np.asarray(a, dtype=np.float64) for a in (first, second)]
    if any(a.ndim != 3 for a in arms):
        raise ValueError("both arms must be [seeds, draws, images] for a per-draw contrast.")
    if any(a.shape[2] != labels.shape[0] for a in arms):
        raise ValueError("first, second and labels must share the query-image axis.")
    if arms[0].shape[1] != arms[1].shape[1]:
        raise ValueError(f"the arms have {arms[0].shape[1]} and {arms[1].shape[1]} label draws: they must pair.")
    if paired and arms[0].shape[0] != arms[1].shape[0]:
        raise ValueError(
            f"a paired contrast needs the same seeds in both arms; got {arms[0].shape[0]} and {arms[1].shape[0]}."
        )
    rng = np.random.default_rng(seed)
    weights = _class_weights(labels, n_boot, rng)
    draws = rng.integers(0, arms[0].shape[1], size=(n_boot, arms[0].shape[1]))
    shared = rng.integers(0, arms[0].shape[0], size=(n_boot, arms[0].shape[0])) if paired else None
    boots = [_resample_draws(np.einsum("bn,sdn->bsd", weights, a), draws, rng, seeds=shared) for a in arms]
    point = float(
        np.mean([balanced_accuracy(r.mean(axis=0), labels) for r in arms[0]])
        - np.mean([balanced_accuracy(r.mean(axis=0), labels) for r in arms[1]])
    )
    return {
        **_draw_result(boots[0] - boots[1], point, n_boot, labels),
        "n_seeds": float(arms[0].shape[0]),
        "n_seeds_second": float(arms[1].shape[0]),
        "n_draws": float(arms[0].shape[1]),
        **({"paired": 1.0} if paired else {}),
    }


def bootstrap_combination(
    terms: list[tuple[float, np.ndarray, np.ndarray]],
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """A signed sum of balanced accuracies over disjoint image slices, bootstrapped over shared seeds and images.

    P1.2.5's Part F reads change *within a slice* (e.g. the night frames' Δ at the walk's end minus at step 846)
    and differences of such changes between slices (rainy minus clear). Balanced accuracy is linear in per-image
    correctness, so a change between two checkpoints of the same seed is the balanced accuracy of their
    per-image difference; each term carries such a row per seed. The statistic is
    ``mean over seeds of sum_i weight_i * bacc(rows_i[seed])``.

    Each resample draws the seeds once with replacement, shared by every term (the terms' rows are the same
    seeds' runs), and the images with replacement within each class *of each term* (the slices are disjoint
    frames; within a term the draw is shared by everything its row was differenced from).

    Args:
        terms: ``(weight, rows [S, N_i], labels [N_i])`` per slice; every ``rows`` has the same ``S``.
        n_boot: Number of bootstrap resamples.
        seed: Bootstrap RNG seed.

    Returns:
        As :func:`bootstrap_delta` (``n_images`` sums the terms' images).
    """
    if not terms:
        raise ValueError("bootstrap_combination needs at least one term.")
    rows = [np.atleast_2d(np.asarray(r, dtype=np.float64)) for _, r, _ in terms]
    n_seeds = rows[0].shape[0]
    if any(r.shape[0] != n_seeds for r in rows):
        raise ValueError("every term must carry the same seeds.")
    if any(r.shape[1] != lab.shape[0] for r, (_, _, lab) in zip(rows, terms, strict=True)):
        raise ValueError("each term's rows and labels must share the image axis.")
    rng = np.random.default_rng(seed)
    total = np.zeros((n_boot, n_seeds))
    point = 0.0
    for (weight, _, labels), row in zip(terms, rows, strict=True):
        classes = np.unique(labels)
        recall = np.zeros((n_boot, n_seeds))
        for cls in classes:
            members = np.flatnonzero(labels == cls)
            weights = rng.multinomial(members.size, np.full(members.size, 1.0 / members.size), size=n_boot)
            recall += weights @ row[:, members].T / members.size
        total += float(weight) * recall / classes.size
        point += float(weight) * float(np.mean([balanced_accuracy(r, labels) for r in row]))
    draw = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    stats = np.take_along_axis(total, draw, axis=1).mean(axis=1)
    return {
        "delta": point,
        "lo": float(np.quantile(stats, 0.025)),
        "hi": float(np.quantile(stats, 0.975)),
        "p_one_sided": float((1 + np.sum(stats <= 0)) / (1 + n_boot)),
        "n_seeds": float(n_seeds),
        "n_images": float(sum(lab.shape[0] for _, _, lab in terms)),
    }


def bootstrap_delta_patches(
    adapted: np.ndarray,
    reference: np.ndarray,
    counts: np.ndarray,
    *,
    n_boot: int = 4000,
    seed: int = 0,
) -> dict[str, float]:
    """:func:`bootstrap_delta` for the per-patch task: Δ in patch-level balanced accuracy.

    The resampled unit is still the query frame — patches of one frame are not independent — so each resample
    draws frames with replacement (every frame holds patches of both classes, so there is no class stratum)
    and each class's recall is its correct patches over its patches, summed over the drawn frames. Seeds are
    drawn with replacement as in :func:`bootstrap_delta`; the frame draw is shared by both encoders (paired).

    Args:
        adapted: Correct patches per class per frame ``[S, N, 2]`` (or ``[N, 2]`` for one seed).
        reference: The same for the frozen reference, ``[N, 2]`` (or ``[S_r, N, 2]``, averaged).
        counts: Patches per class per frame ``[N, 2]`` (:func:`patch_counts`).
        n_boot: Number of bootstrap resamples.
        seed: Bootstrap RNG seed.

    Returns:
        As :func:`bootstrap_delta` (``n_images`` counts query frames).
    """
    adapted = np.asarray(adapted, dtype=np.float64)
    adapted = adapted[None] if adapted.ndim == 2 else adapted
    reference = np.asarray(reference, dtype=np.float64)
    reference = reference.mean(axis=0) if reference.ndim == 3 else reference
    counts = np.asarray(counts, dtype=np.float64)
    if adapted.shape[1:] != counts.shape or reference.shape != counts.shape:
        raise ValueError("adapted, reference and counts must share the [frame, class] axes.")
    rng = np.random.default_rng(seed)
    n_seeds, n_frames = adapted.shape[0], counts.shape[0]
    weights = rng.multinomial(n_frames, np.full(n_frames, 1.0 / n_frames), size=n_boot).astype(np.float64)
    totals = weights @ counts  # [B, 2]
    bacc_adapted = (np.einsum("bn,snc->bsc", weights, adapted) / totals[:, None, :]).mean(axis=2)  # [B, S]
    bacc_reference = ((weights @ reference) / totals).mean(axis=1)
    seed_draw = rng.integers(0, n_seeds, size=(n_boot, n_seeds))
    deltas = np.take_along_axis(bacc_adapted, seed_draw, axis=1).mean(axis=1) - bacc_reference
    point = float(
        np.mean([patch_balanced_accuracy(row, counts) for row in adapted]) - patch_balanced_accuracy(reference, counts)
    )
    return {
        "delta": point,
        "lo": float(np.quantile(deltas, 0.025)),
        "hi": float(np.quantile(deltas, 0.975)),
        "p_one_sided": float((1 + np.sum(deltas <= 0)) / (1 + n_boot)),
        "n_seeds": float(n_seeds),
        "n_images": float(n_frames),
    }


def _betainc(a: float, b: float, x: float) -> float:
    """The regularized incomplete beta function I_x(a, b), by its continued fraction (Numerical Recipes 6.4)."""
    if x <= 0.0 or x >= 1.0:
        return 0.0 if x <= 0.0 else 1.0
    if x > (a + 1.0) / (a + b + 2.0):  # the fraction converges fast only below the mean; use the symmetry
        return 1.0 - _betainc(b, a, 1.0 - x)
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log1p(-x)) / a
    tiny = 1e-300
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1.0)
    d = 1.0 / (d if abs(d) > tiny else tiny)
    result = d
    for m in range(1, 300):
        for numerator in (
            m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
            -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1)),
        ):
            d = 1.0 + numerator * d
            d = 1.0 / (d if abs(d) > tiny else tiny)
            c = 1.0 + numerator / c
            c = c if abs(c) > tiny else tiny
            result *= c * d
        if abs(c * d - 1.0) < 1e-14:
            break
    return front * result


def t_upper_tail(t: float, df: float) -> float:
    """P(T > t) for Student's t with ``df`` degrees of freedom (``df`` may be fractional, as Welch's)."""
    tail = 0.5 * _betainc(df / 2.0, 0.5, df / (df + t * t))
    return tail if t > 0 else 1.0 - tail


def _t_result(mean: float, se: float, df: float, n: float) -> dict[str, float]:
    if se == 0.0:  # every seed agrees: the sign alone decides
        return {
            "mean": mean,
            "t": math.copysign(math.inf, mean) if mean else 0.0,
            "df": df,
            "p_one_sided": float(mean <= 0),
            "n": n,
        }
    t = mean / se
    return {"mean": mean, "t": t, "df": df, "p_one_sided": t_upper_tail(t, df), "n": n}


def seed_ttest(per_seed: np.ndarray, reference: float) -> dict[str, float]:
    """The seed-level test beside :func:`bootstrap_delta`: a one-sample *t*-test that the per-seed Δ exceeds 0.

    Args:
        per_seed: Each seed's balanced accuracy.
        reference: The frozen reference's balanced accuracy.

    Returns:
        The mean Δ, ``t``, ``df``, the one-sided ``p_one_sided`` and the seed count ``n``.
    """
    delta = np.asarray(per_seed, dtype=np.float64) - reference
    if delta.size < 2:
        raise ValueError("a seed-level test needs at least two seeds.")
    return _t_result(
        float(delta.mean()), float(delta.std(ddof=1) / math.sqrt(delta.size)), delta.size - 1.0, delta.size
    )


def seed_welch(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    """The seed-level test beside :func:`bootstrap_contrast`: one-sided Welch that ``first``'s seeds read higher.

    Returns:
        As :func:`seed_ttest`, with Welch–Satterthwaite ``df`` and ``n`` the first arm's seeds.
    """
    a, b = np.asarray(first, dtype=np.float64), np.asarray(second, dtype=np.float64)
    if a.size < 2 or b.size < 2:
        raise ValueError("Welch's test needs at least two seeds per arm.")
    va, vb = a.var(ddof=1) / a.size, b.var(ddof=1) / b.size
    df = (va + vb) ** 2 / (va**2 / (a.size - 1) + vb**2 / (b.size - 1)) if va + vb > 0 else a.size + b.size - 2.0
    return _t_result(float(a.mean() - b.mean()), float(math.sqrt(va + vb)), float(df), a.size)


def holm(p_values: dict[str, float], alpha: float) -> dict[str, bool]:
    """Holm's step-down rejections at family-wise ``alpha`` (``True`` = rejected)."""
    ordered = sorted(p_values, key=p_values.__getitem__)
    rejected = dict.fromkeys(p_values, False)
    for rank, key in enumerate(ordered):
        if p_values[key] > alpha / (len(ordered) - rank):
            break
        rejected[key] = True
    return rejected


def scene_overlap(context: np.ndarray, labels: np.ndarray, fit: np.ndarray, query: np.ndarray) -> float:
    """Balanced accuracy of predicting ``labels`` from categorical ``context`` alone (one-hot, logistic).

    The presence-task screen's *overlap* read: how much of an object-presence task the scene and time
    of day already give away. ``context`` is ``[N, K]`` integer codes (e.g. scene and stratum).
    """
    codes = [np.unique(context[:, k]) for k in range(context.shape[1])]
    onehot = np.concatenate(
        [(context[:, [k]] == values[None, :]).astype(np.float32) for k, values in enumerate(codes)], axis=1
    )
    correct = frozen_correctness(onehot, labels, fit, query, knn_k=1)["linear"]
    return balanced_accuracy(correct, labels[query])


PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"


def gate_verdict(
    contrasts: dict[str, dict[str, dict[str, float]]],
    primary_rung: str,
    *,
    delta_floor: float = 0.02,
    alpha: float = 0.05,
) -> dict[str, object]:
    """P1.2.1's pre-registered leg-(a) verdict for one backbone, from its end-of-walk contrasts vs B5.

    * **PASS** — on at least one task, the primary rung's one-sided p clears Holm over the tasks at
      family-wise ``alpha`` (with two tasks: the smaller p ≤ ``alpha`` / 2).
    * **FAIL** — on every task and every rung, the upper bound of Δ's 95% interval is below
      ``delta_floor``: every reading rules out a gain that large.
    * **INCONCLUSIVE** — anything else.

    Args:
        contrasts: ``task -> rung -> bootstrap_delta`` result (Δ = adapted − B5).
        primary_rung: The backbone's pre-registered primary rung (JE ``linear``, MAE ``ft100``).
        delta_floor: The smallest gain a FAIL must rule out.
        alpha: Family-wise one-sided level over the tasks.

    Returns:
        ``verdict``, the per-task primary-rung ``holm`` rejections, and the ``max_upper`` bound seen.

    Raises:
        ValueError: If a task lacks the primary rung.
    """
    missing = [t for t, rungs in contrasts.items() if primary_rung not in rungs]
    if missing:
        raise ValueError(f"tasks {missing} lack the primary rung {primary_rung!r}.")
    rejected = holm({t: rungs[primary_rung]["p_one_sided"] for t, rungs in contrasts.items()}, alpha)
    max_upper = max(c["hi"] for rungs in contrasts.values() for c in rungs.values())
    if any(rejected.values()):
        verdict = PASS
    elif max_upper < delta_floor:
        verdict = FAIL
    else:
        verdict = INCONCLUSIVE
    return {"verdict": verdict, "holm": rejected, "max_upper": max_upper, "primary_rung": primary_rung}


STREAM_SPECIFIC, MIXED, GENERIC = "STREAM-SPECIFIC", "MIXED", "GENERIC"


def attribution_verdict(
    contrasts: dict[str, dict[str, float]], *, generic_ceiling: float = 0.01, alpha: float = 0.05
) -> dict[str, object]:
    """P1.2.4's pre-registered attribution verdict for one off-domain control.

    The contrast per task is D_c = Δ_BDD − Δ_c, the BDD-trained arm's gain over the control's (B5 cancels,
    so it is :func:`bootstrap_contrast` of the two arms).

    * **STREAM-SPECIFIC** — on at least one task, D_c's one-sided p clears Holm over the tasks at ``alpha``.
    * **GENERIC** — on every task, D_c's upper bound is below ``generic_ceiling``: the control gets
      essentially all of the gain.
    * **MIXED** — anything else.

    Args:
        contrasts: ``task -> bootstrap_contrast`` result (BDD arm first, the control second).
        generic_ceiling: The upper bound a GENERIC verdict needs D_c to stay below on every task.
        alpha: Family-wise one-sided level over the tasks.

    Returns:
        ``verdict``, the per-task ``holm`` rejections, and the ``max_upper`` bound seen.
    """
    rejected = holm({t: c["p_one_sided"] for t, c in contrasts.items()}, alpha)
    max_upper = max(c["hi"] for c in contrasts.values())
    if any(rejected.values()):
        verdict = STREAM_SPECIFIC
    elif max_upper < generic_ceiling:
        verdict = GENERIC
    else:
        verdict = MIXED
    return {"verdict": verdict, "holm": rejected, "max_upper": max_upper}


def weakest_attribution(verdicts: list[str]) -> str:
    """The attribution claim over several controls: their weakest verdict (GENERIC < MIXED < STREAM-SPECIFIC)."""
    order = [GENERIC, MIXED, STREAM_SPECIFIC]
    return min(verdicts, key=order.index)


STRONG, QUALIFIED, WEAK = "Strong", "Qualified", "Weak"


def floor_claim(attribution: str, beats_best_floor: bool) -> str | None:
    """P1.2.4's pre-registered claim table: the attribution claim and the floor test, combined.

    * STREAM-SPECIFIC attribution (the weakest control's), beats the best floor — **Strong**;
    * STREAM-SPECIFIC, does not beat it — **Qualified**;
    * GENERIC or MIXED, beats it — **Qualified**;
    * GENERIC, does not beat it — **Weak**.

    Returns:
        The claim level, or ``None`` for MIXED against a floor not beaten — the table has no row for it (a gap
        recorded since P1.2.4's design), so no level is invented here.
    """
    if attribution not in (STREAM_SPECIFIC, MIXED, GENERIC):
        raise ValueError(f"unknown attribution {attribution!r}.")
    if beats_best_floor:
        return STRONG if attribution == STREAM_SPECIFIC else QUALIFIED
    return {STREAM_SPECIFIC: QUALIFIED, GENERIC: WEAK}.get(attribution)


def breadth_claim(arms: dict[str, tuple[str, int, int]]) -> dict[str, str | None]:
    """P1.2.5's pre-registered claim table, from each strong-start arm's gate and breadth.

    ``arms`` maps an arm to ``(gate verdict, panel gains, panel size)``. If any arm PASSes, the claim uses the
    broadest passing arm (most gains; the first on a tie): **Strong** if it gains on most (more than half) of the
    panel, else **Qualified**. If none passes, **Weak** for strong starts.

    Returns:
        ``level`` and ``backbone`` (the arm the level rests on, ``None`` when Weak).
    """
    passing = [a for a, (verdict, _, _) in arms.items() if verdict == PASS]
    if not passing:
        return {"level": WEAK, "backbone": None}
    broadest = max(passing, key=lambda a: arms[a][1])
    _, gains, of = arms[broadest]
    return {"level": STRONG if gains > of / 2 else QUALIFIED, "backbone": broadest}
