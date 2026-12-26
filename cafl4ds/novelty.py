"""How new a dataset is to an ImageNet-pretrained model — P1.2.4's novelty yardstick (A4).

P1.2.4's attribution controls recover less of JE's gain than BDD does, in an order that fits two readings: driving
relevance, or distance from the ImageNet pretraining (novelty). A4 adds a control that is novel but unrelated to
driving, and this module measures the novelty it must match.

The yardstick is the released MAE ViT-B *with its decoder* (``mae_visualize_vit_base.pth``, trained on ImageNet-1k
with a plain pixel loss). Each image is masked (75% of patches) and reconstructed. Its score is the **normalised
reconstruction error**: the MAE's mean squared error on the masked patches, in ImageNet-normalised pixels, divided by
the error of a trivial predictor that fills every masked patch with the image's mean visible pixel (per channel). Raw
error alone confounds novelty with texture: a dark or blurred image is easy to reconstruct whether or not the model has
seen its like. The ratio is the share of the image's own structure the pretrained model cannot explain. Masks are fixed
by seed, so every dataset is scored on the same draws.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from cafl4ds.models.heads import MAEDecoder
from cafl4ds.models.vit import patchify
from cafl4ds.models.vit_mae_pretrained import _IMAGENET_MEAN, _IMAGENET_STD, MAEPretrainedViTEncoder

_DECODER_PREFIX = {"decoder_blocks.": "blocks.", "decoder_norm.": "norm.", "decoder_pred.": "pred."}
_DECODER_KEYS = ("decoder_embed.", "decoder_pos_embed", "mask_token")


def split_checkpoint(state: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Split a full MAE checkpoint into the encoder's and the decoder's state dicts (decoder keys renamed to ours).

    Args:
        state: The checkpoint's ``model`` state dict (official MAE names).

    Returns:
        ``(encoder_state, decoder_state)``; the encoder's keep the official names the encoder loader expects.
    """
    enc, dec = {}, {}
    for k, v in state.items():
        renamed = next((new + k[len(old) :] for old, new in _DECODER_PREFIX.items() if k.startswith(old)), None)
        if renamed is not None:
            dec[renamed] = v
        elif k.startswith(_DECODER_KEYS):
            dec[k] = v
        else:
            enc[k] = v
    return enc, dec


@dataclass
class MAEWithDecoder:
    """The pretrained encoder and its decoder, in eval mode."""

    encoder: MAEPretrainedViTEncoder
    decoder: MAEDecoder


def load_mae_with_decoder(
    path: str, decoder_depth: int = 8, decoder_dim: int = 512, decoder_heads: int = 16
) -> MAEWithDecoder:
    """Build the MAE ViT-B and its decoder from a full released checkpoint (``{"model": state_dict}``).

    Args:
        path: The checkpoint (``mae_visualize_vit_base.pth``).
        decoder_depth: Decoder blocks (8 for the release).
        decoder_dim: Decoder width (512).
        decoder_heads: Decoder heads (16).

    Returns:
        The two modules, in eval mode.

    Raises:
        ValueError: If the decoder's weights do not map cleanly.
    """
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    enc_state, dec_state = split_checkpoint(ckpt.get("model", ckpt))
    with tempfile.TemporaryDirectory() as tmp:
        enc_path = Path(tmp) / "encoder.pth"
        torch.save({"model": enc_state}, enc_path)
        encoder = MAEPretrainedViTEncoder(state_dict_path=str(enc_path))
    decoder = MAEDecoder(
        num_patches=encoder.num_patches,
        encoder_dim=int(enc_state["cls_token"].shape[-1]),
        patch_size=encoder.patch_size,
        decoder_dim=decoder_dim,
        depth=decoder_depth,
        num_heads=decoder_heads,
        mlp_ratio=4.0,
    )
    missing, unexpected = decoder.load_state_dict(dec_state, strict=False)
    if missing or unexpected:
        raise ValueError(f"MAE decoder load mismatch: missing={list(missing)} unexpected={list(unexpected)}")
    return MAEWithDecoder(encoder.eval(), decoder.eval())


def masked_errors(
    pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, channels: int = 3
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-image masked MSE of ``pred`` and of the mean-visible-pixel predictor.

    Args:
        pred: Predicted patches ``[B, N, p * p * C]`` (channel last within a patch, as :func:`patchify`).
        target: Target patches, the same shape.
        mask: ``[B, N]``, 1 on masked patches.
        channels: ``C``.

    Returns:
        ``(mae_mse, trivial_mse)``, each ``[B]``.
    """
    b, n, d = target.shape
    m = mask.unsqueeze(-1)
    model = ((pred - target).pow(2).mean(-1) * mask).sum(1) / mask.sum(1)
    pix = target.reshape(b, n, d // channels, channels)
    visible = (1 - mask).reshape(b, n, 1, 1)
    mean = (pix * visible).sum((1, 2)) / (visible.sum((1, 2)) * (d // channels))  # [B, C]
    trivial_pred = mean.reshape(b, 1, 1, channels).expand_as(pix).reshape(b, n, d)
    trivial = ((trivial_pred - target).pow(2).mean(-1) * m.squeeze(-1)).sum(1) / mask.sum(1)
    return model, trivial


def novelty_scores(
    model: MAEWithDecoder,
    images: torch.Tensor,
    *,
    mask_ratio: float = 0.75,
    n_masks: int = 4,
    batch_size: int = 64,
    seed: int = 0,
    device: str = "cpu",
) -> dict[str, np.ndarray]:
    """Per-image novelty: the normalised reconstruction error, averaged over ``n_masks`` fixed masks.

    Args:
        model: :func:`load_mae_with_decoder`'s modules.
        images: ``[N, 3, H, W]``, uint8 or float in ``[0, 1]``, already in the source's geometry.
        mask_ratio: Fraction of patches masked.
        n_masks: Masks per image.
        batch_size: Images per forward pass.
        seed: Mask seed (mask ``k`` of batch ``i`` is drawn from ``seed + 1000 * k + i``).
        device: Torch device.

    Returns:
        ``nre`` (normalised error), ``mse`` (the MAE's raw masked error) and ``trivial`` (the mean predictor's), each
        ``[N]``.
    """
    with torch.no_grad():
        return _novelty_scores(model, images, mask_ratio, n_masks, batch_size, seed, device)


def _novelty_scores(
    model: MAEWithDecoder,
    images: torch.Tensor,
    mask_ratio: float,
    n_masks: int,
    batch_size: int,
    seed: int,
    device: str,
) -> dict[str, np.ndarray]:
    enc, dec = model.encoder.to(device), model.decoder.to(device)
    mean = torch.tensor(_IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(_IMAGENET_STD, device=device).view(1, 3, 1, 1)
    size = enc.input_size
    out = {k: np.zeros((n_masks, images.shape[0])) for k in ("nre", "mse", "trivial")}
    for i, start in enumerate(range(0, images.shape[0], batch_size)):
        x = images[start : start + batch_size].to(device)
        x = x.float().div(255) if x.dtype == torch.uint8 else x.float()
        if (x.shape[-2], x.shape[-1]) != size:
            x = torch.nn.functional.interpolate(x, size=size, mode="bilinear", align_corners=False)
        target = patchify((x - mean) / std, enc.patch_size)
        for k in range(n_masks):
            torch.manual_seed(seed + 1000 * k + i)
            latent, mask, ids_restore = enc.forward_encoder(x, mask_ratio=mask_ratio)
            assert mask is not None and ids_restore is not None  # noqa: S101 - mask_ratio > 0
            mse, trivial = masked_errors(dec(latent, ids_restore), target, mask)
            sl = slice(start, start + x.shape[0])
            out["mse"][k, sl] = mse.cpu().numpy()
            out["trivial"][k, sl] = trivial.cpu().numpy()
            out["nre"][k, sl] = (mse / trivial).cpu().numpy()
    return {k: v.mean(0) for k, v in out.items()}
