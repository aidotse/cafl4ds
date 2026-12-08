"""Tests for the DINO student-backbone extraction (P1.2 audit, A2)."""

from __future__ import annotations

from typing import Any

import pytest
import torch

from scripts.dino_student_backbone import student_backbone


def _full(teacher: dict[str, torch.Tensor], student: dict[str, torch.Tensor]) -> dict[str, Any]:
    return {
        "teacher": {**{f"backbone.{k}": v for k, v in teacher.items()}, "head.w": torch.ones(1)},
        "student": {**{f"module.backbone.{k}": v for k, v in student.items()}, "module.head.w": torch.ones(1)},
    }


def test_student_backbone_strips_prefixes_and_measures_its_distance() -> None:
    """The student comes back in the released keys, with its relative L2 distance from the teacher."""
    released = {"a": torch.tensor([3.0, 4.0]), "b": torch.zeros(1)}
    student = {"a": torch.tensor([3.0, 4.5]), "b": torch.zeros(1)}
    out, distance = student_backbone(_full(released, student), released)
    assert set(out) == {"a", "b"}
    assert torch.equal(out["a"], student["a"])
    assert distance == pytest.approx(0.5 / 5.0)


def test_student_backbone_refuses_a_teacher_that_is_not_the_released_one() -> None:
    """A teacher that differs from the released backbone is an error, not a silent mismatch."""
    released = {"a": torch.ones(2)}
    with pytest.raises(ValueError, match="teacher"):
        student_backbone(_full({"a": torch.zeros(2)}, {"a": torch.ones(2)}), released)
