"""Augmentation pipelines for the SSL methods.

Joint-embedding methods (SimSiam here, BYOL/SimCLR later) learn by pulling together two
*augmented views* of the same image, so :class:`TwoView` returns an independent pair. MAE
needs only light spatial augmentation (its learning signal comes from masking), so it uses a
single view.

Simplification for the Phase-0 harness: a transform draws its random parameters **once per
call** and applies them to the whole batch (fast on CPU). Two views therefore differ from
each other (two independent draws) but samples within a view share a crop/jitter. That is
enough to exercise the joint-embedding mechanics; per-sample augmentation can replace this
without touching the method code.
"""

from __future__ import annotations

import torch
from torch import nn
from torchvision.transforms import v2


def view_size(encoder: nn.Module) -> int | tuple[int, int]:
    """The size a method's augmented views are cropped to: the encoder's input size, as a side when it is square."""
    size = getattr(encoder, "input_size", None)
    if size is None:  # an encoder with a fixed square grid (the torchvision ViT)
        return int(round(encoder.num_patches**0.5)) * int(encoder.patch_size)
    height, width = size
    return height if height == width else (height, width)


def local_crop_size(encoder: nn.Module) -> int | tuple[int, int]:
    """DINO's local crops at the encoder's input size: 96/224 of each side, the released share, in whole patches."""
    size, patch = view_size(encoder), int(encoder.patch_size)
    sides = (size, size) if isinstance(size, int) else size
    height, width = (max(1, round(side * 96 / 224 / patch)) * patch for side in sides)
    return height if height == width else (height, width)


def _crop(size: int | tuple[int, int], scale: tuple[float, float]) -> v2.Transform:
    """A random resized crop to ``size``, its aspect ratio drawn from 3/4–4/3 *relative to* that of ``size``.

    So a crop is never stretched more than on a square input. On a square input this is torchvision's default.
    """
    aspect = 1.0 if isinstance(size, int) else size[1] / size[0]
    ratio = (3.0 / 4.0 * aspect, 4.0 / 3.0 * aspect)
    return v2.RandomResizedCrop(size=size, scale=scale, ratio=ratio, antialias=True)


def make_ssl_augment(
    img_size: int | tuple[int, int], min_scale: float = 0.4, jitter_strength: float = 1.0
) -> v2.Transform:
    """Build a standard joint-embedding augmentation pipeline.

    Args:
        img_size: Output image side length, or ``(height, width)``.
        min_scale: Lower bound of the random-resized-crop area fraction. A *smaller* value crops
            more aggressively (stronger views).
        jitter_strength: Multiplier on the ColorJitter magnitudes (brightness/contrast/saturation
            base 0.4, hue base 0.1). ``1.0`` reproduces the published SimSiam-style jitter; larger
            values are stronger colour distortion. The P0.2.4 heavy-augmentation stressor turns
            both this and a low ``min_scale`` up to make *over-strong* (but still healthy) views.

    Returns:
        A composed transform mapping a float image batch ``[B, C, H, W]`` in ``[0, 1]`` to an
        augmented batch of the same shape.
    """
    bcs = 0.4 * jitter_strength  # brightness / contrast / saturation
    hue = min(0.5, 0.1 * jitter_strength)  # ColorJitter caps hue at 0.5
    return v2.Compose(
        [
            _crop(img_size, (min_scale, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([v2.ColorJitter(bcs, bcs, bcs, hue)], p=0.8),
            v2.RandomGrayscale(p=0.2),
        ]
    )


def make_light_augment(img_size: int | tuple[int, int], min_scale: float = 0.6) -> v2.Transform:
    """Build a light spatial augmentation pipeline (for MAE).

    Args:
        img_size: Output image side length, or ``(height, width)``.
        min_scale: Lower bound of the random-resized-crop area fraction.

    Returns:
        A composed transform mapping a float image batch to an augmented batch.
    """
    return v2.Compose(
        [
            _crop(img_size, (min_scale, 1.0)),
            v2.RandomHorizontalFlip(p=0.5),
        ]
    )


def make_dino_crop(
    size: int | tuple[int, int], scale: tuple[float, float], blur: float, solarize: float
) -> v2.Transform:
    """One of DINO's crops (flip, colour jitter, grayscale, blur, solarization), at any size, a non-square one included.

    The blur's kernel follows the shorter side.

    Args:
        size: The crop's side, or ``(height, width)``.
        scale: The range of the image's area a crop covers.
        blur: The probability of a Gaussian blur.
        solarize: The probability of a solarization.

    Returns:
        A transform of a float image batch in ``[0, 1]``.
    """
    side = size if isinstance(size, int) else min(size)
    return v2.Compose(
        [
            _crop(size, scale),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomApply([v2.ColorJitter(0.4, 0.4, 0.2, 0.1)], p=0.8),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([v2.GaussianBlur(kernel_size=2 * (side // 20) + 1, sigma=(0.1, 2.0))], p=blur),
            v2.RandomSolarize(threshold=0.5, p=solarize),
        ]
    )


class TwoView(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """Produce two independently augmented views of an image batch."""

    def __init__(self, augment: v2.Transform) -> None:
        """Wrap an augmentation transform to emit a positive-pair.

        Args:
            augment: The per-view augmentation to apply twice (independently).
        """
        super().__init__()
        self.augment = augment

    def forward(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return two independently augmented views of ``imgs``.

        Args:
            imgs: Image batch ``[B, C, H, W]``.

        Returns:
            A ``(view_1, view_2)`` pair, each ``[B, C, H, W]``.
        """
        return self.augment(imgs), self.augment(imgs)
