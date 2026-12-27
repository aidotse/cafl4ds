"""How varied one batch is: what its frame keys say, and one label-free number read off its images (P1.3.0).

How a batch is formed sets how varied it is, and with it every batch statistic a method leans on. Phase 1 logs this at
every step of drives with no filter: the baseline for Phase 2's question of whether selection steers batch diversity,
and through it health.

**From the keys** (a :class:`~cafl4ds.data.video_stream.FrameKey` per frame): ``n_clips``, ``n_sessions`` and
``n_regimes``, the distinct clips, recording sessions (linked rides) and regimes among the batch's frames. They describe
the batch as the stream *delivered* it, since a filter returns images without their keys. A stream without keys (the
keyframe streams) gives ``None``.

**From the images**: ``n_images``, the frames the update *trains on* (after any filter), and ``effective_images``, how
many of them are effectively different (:func:`effective_images`).

Everything is computed on the CPU, from the batch and nothing else. It draws no random number, runs no model and puts
nothing on the accelerator, so a drive is the same with it on or off.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias

THUMBNAIL = 16  # the side images are averaged down to before they are compared
_FLAT = 1e-3  # an image whose thumbnail varies less than this (of the 0-1 pixel range) counts as blank


def effective_images(images: torch.Tensor, side: int = THUMBNAIL) -> float:
    """How many of ``images`` are effectively different, from 1 (all alike) to their number (all unrelated).

    Each image is averaged down to a ``side`` x ``side`` colour thumbnail, and two images are compared by the
    correlation ``r`` of their thumbnails, each channel's mean removed. So a frame's layout counts, and its overall
    brightness, tint and contrast do not: a night batch is not less varied for being dark. The number is one over the
    mean of ``r ** 2`` over all pairs, each image with itself included. That is the order-2 Vendi score of the batch
    (Friedman & Dieng 2023; Pasarkar & Dieng 2024), the participation ratio of its similarity matrix's eigenvalues.
    ``k`` groups of identical images, equal in size and unrelated to each other, give ``k``.

    It is a coarse measure. It sees where light, dark and colour lie in the frame, not what the objects are, and road
    scenes share a layout, so even unrelated ones stay well below their number.

    Args:
        images: ``[N, C, H, W]``, float in ``[0, 1]`` (``N >= 1``).
        side: The thumbnail's side (an image already smaller keeps its size).

    Returns:
        The effective number of different images, in ``[1, N]``.
    """
    size = (min(side, images.shape[-2]), min(side, images.shape[-1]))
    small = F.adaptive_avg_pool2d(images.detach().cpu().float(), size).double().flatten(2)  # [N, C, pixels]
    centred = (small - small.mean(dim=2, keepdim=True)).flatten(1)
    # One small constant coordinate: negligible for any real image, it makes blank images equal to each other and
    # unrelated to the rest, where their correlation would be undefined.
    blank = torch.full((centred.shape[0], 1), _FLAT * centred.shape[1] ** 0.5, dtype=centred.dtype)
    unit = F.normalize(torch.cat([centred, blank], dim=1), dim=1)
    return float(1.0 / (unit @ unit.T).pow(2).mean())


def batch_diversity(images: torch.Tensor, keys: Sequence[Any] | None = None) -> dict[str, Any]:
    """One step's record (see the module docstring): the images trained on, and the delivered batch's keys, if any."""
    return {
        "n_images": int(images.shape[0]),
        "n_clips": len({key.clip for key in keys}) if keys else None,
        "n_sessions": len({key.session for key in keys}) if keys else None,
        "n_regimes": len({key.regime for key in keys}) if keys else None,
        "effective_images": effective_images(images),
    }
