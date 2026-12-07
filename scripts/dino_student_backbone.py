r"""Extract the released DINO ViT-B/16 *student* backbone, a frozen floor beside the released teacher (P1.2 audit, A2).

DINO's full training checkpoint holds a student and a teacher; the released backbone (``encoder=vit_b16_dino``, B5-DINO)
is the teacher. A DINO-objective drive reads the teacher, which follows the student by a moving average whose momentum
ramps 0.996 -> 1 over the drive, so by the end the read encoder has moved most of the way to the *released* student,
whatever the learning rate. Reading that student frozen separates the drift from what the objective learns on BDD.

The student backbone is written with the released backbone's own keys, so it loads through ``encoder=vit_b16_dino``
with ``encoder.state_dict_path=<out>``. The teacher is checked against the released backbone bit for bit first.

    uv run python scripts/dino_student_backbone.py \
      /mnt/pr_2018_scaleout_workdir/cafl4ds/data/weights/dino_vitbase16_pretrain_full_checkpoint.pth \
      /mnt/pr_2018_scaleout_workdir/cafl4ds/data/weights/dino_vitbase16_pretrain.pth \
      /mnt/pr_2018_scaleout_workdir/cafl4ds/data/weights/dino_vitbase16_student_backbone.pth
"""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import torch
from loguru import logger


def backbone(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """The ``prefix``-ed backbone entries of a DINO training state dict, with the prefix stripped."""
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def student_backbone(full: dict[str, Any], released: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], float]:
    """The student backbone in the released keys, and its relative L2 distance from the released teacher.

    Raises:
        ValueError: if the teacher backbone is not the released one bit for bit, or the key sets differ.
    """
    teacher = backbone(full["teacher"], "backbone.")
    student = backbone(full["student"], "module.backbone.")
    if set(teacher) != set(released) or set(student) != set(released):
        raise ValueError("the checkpoint's backbones do not carry the released backbone's keys.")
    if not all(torch.equal(teacher[k], released[k]) for k in released):
        raise ValueError("the checkpoint's teacher is not the released backbone.")
    num = sum(float(((student[k].double() - released[k].double()) ** 2).sum()) for k in released)
    den = sum(float((released[k].double() ** 2).sum()) for k in released)
    return student, math.sqrt(num / den)


def main(full_path: str, released_path: str, out_path: str) -> None:
    """Write the student backbone to ``out_path``."""
    full = torch.load(full_path, map_location="cpu", weights_only=False)
    released = torch.load(released_path, map_location="cpu")
    student, distance = student_backbone(full, released)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(student, out_path)
    logger.info(
        f"wrote the student backbone ({len(student)} tensors, rel. L2 from the teacher {distance:.4f}) to {out_path}"
    )


if __name__ == "__main__":
    main(*sys.argv[1:4])
