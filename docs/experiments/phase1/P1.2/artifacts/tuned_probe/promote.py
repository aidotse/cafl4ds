"""P1.2, tuned probe — inside a mirror: put the re-run reports where fdr_check.py reads the promoted ones.

Run from the mirror's root (run_analyses.sh does), after the Part F and Part G analyses.
"""

import json
import shutil
from pathlib import Path

HERE = Path("docs/experiments/phase1/P1.2/artifacts/P1.2.5")
SAME = {
    "partF_p125_gate.json": "outputs/p125/partF_ladder.json",
    "partF_p125_sizes.json": "outputs/p125/partF_ladderF.json",
    "partG_sizes.json": "outputs/p125/partG_ladderF.json",
    "partF_p121_gate.json": "outputs/p121/partF_ladder.json",
    "partF_p121_sizes.json": "outputs/p121/partF_ladderF.json",
}
WINDOWS = ("tracking", "forgetting", "pooled_late", "refresh", "after_refresh", "early_freeze")
DRIVES = {  # drive: (report, arm)
    "mae_je": ("outputs/p125/partF3_ladder_ft.json", "mae_je"),
    "dino_simsiam": ("outputs/p125/partF3_ladder_ft.json", "dino_simsiam"),
    "dino_simsiam_p9e-5": ("outputs/p125/partF3_partG.json", "dino_simsiam_p9e-5"),
    "mae_je_np": ("outputs/p125/partF3_partG.json", "mae_je_np"),
    "dino_simsiam_np": ("outputs/p125/partF3_partG.json", "dino_simsiam_np"),
    "p121_mae_je": ("outputs/p121/partF3_ladder.json", "je"),
    "p121_mae": ("outputs/p121/partF3_ladder.json", "mae"),
}


def main() -> None:
    """Copy the full reports, and gather Part F3's windows as the promoted file has them."""
    for name, source in SAME.items():
        shutil.copy(source, HERE / name)
    promoted = json.loads((HERE / "partF3_windows.json").read_text())
    drives: dict = {}
    for drive, (source, arm) in DRIVES.items():
        for task, cell in json.loads(Path(source).read_text())["arms"][arm].items():
            for rung in [r for r in ("knn", "linear", "ft10", "ft100") if r in cell]:
                reads = {w: v for w, v in cell[rung]["windows"].items() if w in WINDOWS and v}
                slim = {w: {k: v[k] for k in ("delta", "lo", "hi", "p_one_sided")} for w, v in reads.items()}
                drives.setdefault(drive, {}).setdefault(task, {})[rung] = slim
    (HERE / "partF3_windows.json").write_text(json.dumps(promoted | {"drives": drives}, indent=1))


if __name__ == "__main__":
    main()
