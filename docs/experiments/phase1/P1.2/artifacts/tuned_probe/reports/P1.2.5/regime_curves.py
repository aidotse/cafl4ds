"""P1.2.5, Part F2 — the linear gain by time of day at every checkpoint, slimmed from the tuned Part F report.

The full report (``partF_p125_gate.json`` of the tuned mirror, 1 MB) stays on the project share: it holds every slice,
window and panel task. This keeps what the Phase 1 deck plots: the two gate tasks, the pooled read and the three times
of day, on Part A's three drives, linear rung only. The kNN rung does not depend on the probe's regularization, so its
curves are in the promoted ``artifacts/P1.2.5/partF_p125_gate.json``.

The mirror also holds reports read at C = 1. So the pooled read at the end of each drive is checked against
``tuned_probe.json`` before anything is written.

Run from the repo root, where ``outputs/p12tuned/`` is; writes regime_curves.json beside this file:

    python docs/experiments/phase1/P1.2/artifacts/tuned_probe/reports/P1.2.5/regime_curves.py
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = Path("outputs/p12tuned/mirror/tuned/docs/experiments/phase1/P1.2/artifacts/P1.2.5/partF_p125_gate.json")
ARMS = {  # arm: its name in tuned_probe.json
    "dino_dino": "DINO-init DINO",
    "dino_simsiam": "DINO-init SimSiam 3e-5",
    "mae_je": "MAE-init JE protected (P1.2.5)",
}
TASKS = {"scene": "scene", "presence_cell:traffic light": "traffic light"}
SLICES = ("all", "tod:daytime", "tod:dawn/dusk", "tod:night")


def main() -> None:
    """Slim the report, after checking that it is the tuned one."""
    report = json.loads(SOURCE.read_text(encoding="utf-8"))["arms"]
    gates = json.loads((HERE.parents[1] / "tuned_probe.json").read_text(encoding="utf-8"))["gates"]
    arms: dict = {}
    for arm, name in ARMS.items():
        for task, short in TASKS.items():
            curves = report[arm][task]["linear"]["curve"]
            end, tuned = 100 * curves["all"]["end"]["delta"], gates[name]["linear"][short]["tuned"]["delta"]
            if abs(end - tuned) > 0.01:
                raise SystemExit(f"{arm}, {task}: {end:.2f} at the end, but {tuned} in tuned_probe.json")
            arms.setdefault(arm, {})[task] = {
                where: {
                    point: {"delta": round(d["delta"], 5), "lo": round(d["lo"], 5), "hi": round(d["hi"], 5)}
                    for point, d in curves[where].items()
                }
                for where in SLICES
            }
    note = "Linear rung, each encoder at a C of its own: adapted minus frozen start, seed x image bootstrap, 95%."
    path = HERE / "regime_curves.json"
    path.write_text(json.dumps({"note": note, "slices": list(SLICES), "arms": arms}, indent=1) + "\n", encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
