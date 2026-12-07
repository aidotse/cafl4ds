"""Optimizer parameter groups for adapting a pretrained encoder (P1.2.2 / P1.2.4).

A drive's optimizer otherwise sees ``method.parameters()`` as one group: every weight moves at the same
rate and AdamW's decoupled decay pulls every pretrained weight toward zero. Fine-tuning practice
(BEiT, MAE) protects a pretrained encoder in two ways, both selectable here:

* **Layer-wise lr decay** — the encoder's blocks are numbered from the input (embeddings 0, block *i*
  as *i* + 1, the final norm and every non-encoder parameter — the SSL heads — as depth + 1), and a
  parameter at layer *l* trains at ``lr * layer_decay ** (depth + 1 - l)``. Early blocks move least.
* **A no-decay group** — biases, norm weights (every parameter with ≤ 1 dimension), position
  embeddings and the ``cls`` / ``mask`` tokens get no weight decay. The MAE decoder's position embedding
  (``decoder_pos_embed``) joins them only with ``decoder_pos_embed_no_decay`` (P1.2 audit, A5): P1.2 ran with
  it decayed.

With neither option the result is a single group equal to ``method.parameters()``, so a drive that
does not ask for groups is unchanged.

The trained backbone is ``encoder`` for every method but DINO, whose ``encoder`` is its frozen moving-average
teacher (the encoder read) and whose ``student`` trains; both prefixes count as the backbone here.
"""

from __future__ import annotations

import re
from typing import Any

from torch import nn

_NO_DECAY_NAMES = ("pos_embed", "cls_token", "mask_token")
_DECODER_POS_EMBED = "decoder_pos_embed"
_BACKBONES = ("encoder.", "student.")
_BLOCK = re.compile(r"^(?:encoder|student)\.blocks\.(\d+)\.")


def layer_id(name: str, depth: int) -> int:
    """The layer a method parameter belongs to, counted from the input.

    0 for the backbone's embeddings, ``i + 1`` for its block ``i``, and ``depth + 1`` for the backbone's
    final norm and everything outside it (the backbone is ``encoder``, or DINO's ``student``).
    """
    match = _BLOCK.match(name)
    if match:
        return int(match.group(1)) + 1
    if name.startswith(_BACKBONES) and not name.split(".", 1)[1].startswith("norm."):
        return 0
    return depth + 1


def _no_decay(name: str, param: nn.Parameter, decoder_pos_embed: bool = False) -> bool:
    leaf = name.rsplit(".", 1)[-1]
    return param.ndim <= 1 or leaf in _NO_DECAY_NAMES or (decoder_pos_embed and leaf == _DECODER_POS_EMBED)


def param_groups(
    method: nn.Module,
    lr: float,
    weight_decay: float,
    layer_decay: float | None = None,
    no_decay: bool = False,
    decoder_pos_embed_no_decay: bool = False,
) -> list[dict[str, Any]]:
    """Group ``method``'s trainable parameters by lr scale and decay.

    Args:
        method: The SSL method (its encoder at ``method.encoder``, blocks at ``encoder.blocks``).
        lr: The base learning rate (the top layer's).
        weight_decay: The decay of the decayed group.
        layer_decay: Per-block lr decay factor in ``(0, 1]``, or ``None`` for a flat lr.
        no_decay: Exempt biases, norms, position embeddings and tokens from weight decay.
        decoder_pos_embed_no_decay: With ``no_decay``, exempt the MAE decoder's position embedding too
            (``False`` = P1.2 as run).

    Returns:
        Optimizer parameter groups, each with its own ``lr`` and ``weight_decay`` (empty groups dropped).

    Raises:
        ValueError: If ``layer_decay`` is outside ``(0, 1]``.
    """
    if layer_decay is not None and not 0.0 < layer_decay <= 1.0:
        raise ValueError(f"layer_decay must be in (0, 1], got {layer_decay}.")
    depth = len(method.encoder.blocks) if layer_decay is not None else 0
    groups: dict[tuple[int, bool], list[nn.Parameter]] = {}
    for name, param in method.named_parameters():
        if not param.requires_grad:
            continue
        layer = layer_id(name, depth) if layer_decay is not None else 0
        exempt = no_decay and _no_decay(name, param, decoder_pos_embed_no_decay)
        groups.setdefault((layer, exempt), []).append(param)
    return [
        {
            "params": params,
            "lr": lr * (layer_decay ** (depth + 1 - layer) if layer_decay is not None else 1.0),
            "weight_decay": 0.0 if exempt else weight_decay,
        }
        for (layer, exempt), params in sorted(groups.items())
    ]
