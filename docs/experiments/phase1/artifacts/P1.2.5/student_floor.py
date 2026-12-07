"""DINO-init DINO against DINO's released student, a second frozen floor beside the released teacher (P1.2 audit, A2).

Reads P1.2.5's val ladder for DINO-init DINO (its floor is the released teacher, B5-DINO) and the student's frozen read
from run_p12audit.sh card0 (the same pool, checked). Writes student_floor.json beside this file: per task and rung, the
student minus the teacher, and the walk ends minus each, with the gate's seed x image bootstrap. Run from the repo root:

    uv run python docs/experiments/phase1/artifacts/P1.2.5/student_floor.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

LADDER = Path("outputs/p125/ladder/dino_dino")
STUDENT = Path("outputs/p12audit/a2/student")
NB = 4000


def correct(path: Path, key: str) -> np.ndarray:
    """Per-image correctness, draws averaged."""
    a = np.load(path)[key].astype(float)
    return a.mean(0) if a.ndim == 2 else a


def delta(arm: np.ndarray, floor: np.ndarray, lab: np.ndarray) -> dict[str, float]:
    b = adaptation.bootstrap_delta(arm, floor, lab, n_boot=NB)
    return {k: round(float(b[k]), 4) for k in ("delta", "lo", "hi")}


def main() -> None:
    pool, spool = np.load(LADDER / "pool.npz"), np.load(STUDENT / "pool.npz")
    if set(pool.files) != set(spool.files) or not all(np.array_equal(pool[k], spool[k]) for k in pool.files):
        raise ValueError("the student was read on a different pool")
    keys = np.load(STUDENT / "student.npz").files
    ends = [LADDER / f"walk_s{s}_end.npz" for s in range(5)]
    out: dict = {}
    for key in keys:
        task = key.split("|")[0]
        lab = pool[f"labels|{task}"][pool[f"pos|{task}"]]
        teacher, student = correct(LADDER / "floor.npz", key), correct(STUDENT / "student.npz", key)
        walk = np.stack([correct(e, key) for e in ends])
        out[key] = {
            "student_minus_teacher": delta(student[None], teacher, lab),
            "walk_minus_teacher": delta(walk, teacher, lab),
            "walk_minus_student": delta(walk, student, lab),
        }
    path = Path(__file__).with_name("student_floor.json")
    path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
