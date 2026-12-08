# ruff: noqa: INP001  # a one-off check beside its launcher, not a package module
"""P1.2 audit A2's zero-lr certificate check (CPU): did the read encoder stay at B5-DINO?

Compares a DINO drive's end checkpoint (``run_p12audit_a2cert.sh``) with its start. The read encoder is the teacher,
saved under ``encoder.*``; its start is B5-DINO, the released backbone, built here exactly as the drive builds it
(``encoder=vit_b16_dino``; the drive refused a checkpoint whose teacher differs from it). Prints the max abs and the
relative L2 difference of the teacher from its start, and of the student from the teacher. The certificate passes
when the teacher's max abs difference is 0.0.

    uv run python outputs/p12audit/check_a2cert.py outputs/p12audit/a2cert/cert/checkpoints/s0/final.pt
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

ENCODER = Path("cafl4ds/configs/encoder/vit_b16_dino.yaml")


def difference(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> tuple[float, float]:
    """Max abs and relative L2 (of ``a`` from ``b``) over the float tensors both hold."""
    keys = [k for k in b if k in a and b[k].is_floating_point()]
    if not keys:
        raise ValueError("no shared float tensors to compare.")
    max_abs = max(float((a[k].double() - b[k].double()).abs().max()) for k in keys)
    num = sum(float(((a[k].double() - b[k].double()) ** 2).sum()) for k in keys)
    den = sum(float((b[k].double() ** 2).sum()) for k in keys)
    return max_abs, math.sqrt(num / den)


def part(state: dict[str, torch.Tensor], prefix: str) -> dict[str, torch.Tensor]:
    """The ``prefix``-ed entries of a method state, prefix removed."""
    return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}


def main(checkpoint: str) -> None:
    """Print the certificate for ``checkpoint``."""
    end = torch.load(checkpoint, map_location="cpu")
    start = instantiate(OmegaConf.load(ENCODER)).state_dict()
    teacher, student = part(end, "encoder."), part(end, "student.")
    t_abs, t_rel = difference(teacher, start)
    s_abs, s_rel = difference(student, teacher)
    print(f"{checkpoint}")
    print(f"  teacher (read) vs B5-DINO: max abs {t_abs:.3e}, rel L2 {t_rel:.3e}")
    print(f"  student vs teacher:        max abs {s_abs:.3e}, rel L2 {s_rel:.3e}")
    print(f"  certificate: {'PASS (bit for bit)' if t_abs == 0.0 else 'FAIL (the read encoder moved)'}")


if __name__ == "__main__":
    main(sys.argv[1])
