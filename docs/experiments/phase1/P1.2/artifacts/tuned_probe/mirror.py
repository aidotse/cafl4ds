"""P1.2, tuned probe — step 3: P1.2's reading directories with only their linear rungs replaced.

``mirror.py <kind> <root>`` writes ``<root>/outputs/<reading>/`` for every reading P1.2's analyses use, and a copy of
P1.2's artifact scripts under ``<root>/docs``. Run from ``<root>``, each substudy's own analysis then applies its own
bars and statistics to the new linear reads. kNN and fine-tune arrays are copied bit for bit.

* ``tuned`` — each linear rung is the mean, per frame, of the 25 probe fits at the C the rule chose;
* ``fixed0`` — the C = 1 read of fit seed 0, from the same features: the check that the chain reproduces P1.2;
* ``fixed25`` — C = 1, the 25 fits averaged (gate tasks at the output only; every other linear rung is dropped).

A linear rung without a new read is dropped and listed in ``<root>/dropped.json``, never carried over.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import json
import shutil
import sys
from pathlib import Path

import numpy as np
from names import feature_of, fit_arrays, spec_id
from omegaconf import OmegaConf

from cafl4ds import adaptation

MAIN = Path(os.environ.get("MAIN", "/home/mauricio/projects/cafl4ds"))
OUT = MAIN / "outputs/p12tuned"
REPO = Path(__file__).resolve().parents[6]
EXTRA = [  # readings whose encoders were extracted under another reading
    *(f"outputs/p125/ladder_ft/{a}" for a in ("dino_dino", "dino_dino_headonly", "dino_simsiam", "mae_je")),
    *(f"outputs/p12audit/a3c/{a}" for a in ("p121_je_iid", "p121_je_walk", "p121_mae", "p125_iid", "p125_walk")),
    *(f"outputs/p12audit/{a}" for a in ("a3/p122_mae", "a3b/part0", "a3b/part1", "a3d/iid", "a3d/walk_a", "a3d/walk_b")),
    *(f"outputs/p124/review/draws40/{a}" for a in ("a", "b")),
]


def new_rows(kind: str, cell: dict[str, np.ndarray] | None) -> np.ndarray | None:
    """The rung's new per-frame correctness ``[1, N]``, or ``None`` if it was not re-read."""
    if cell is None:
        return None
    rows = np.unpackbits(cell["tuned" if kind == "tuned" else "fixed"], axis=1, count=int(cell["n"]))
    if kind == "fixed25" and rows.shape[0] < 2:
        return None
    return (rows[:1] if kind == "fixed0" else rows).mean(axis=0, keepdims=True).astype(np.float32)


def summarize(correct: np.ndarray, labels: np.ndarray, strata: np.ndarray, names: dict[str, str]) -> dict[str, float]:
    """Balanced accuracy, pooled and per time of day, as the reader's summary holds it."""
    out = {"pooled": adaptation.balanced_accuracy(correct[0], labels)}
    for sid in np.unique(strata):
        keep = strata == sid
        if np.unique(labels[keep]).size == np.unique(labels).size:
            name = names.get(str(int(sid)), str(int(sid)))
            out[name] = adaptation.balanced_accuracy(correct[0][keep], labels[keep])
    return out


def main() -> None:
    """Write the mirror."""
    kind, root = sys.argv[1], Path(sys.argv[2]).resolve()
    if kind not in ("tuned", "fixed0", "fixed25") or OUT not in root.parents:
        raise SystemExit("usage: mirror.py tuned|fixed0|fixed25 <root under outputs/p12tuned>")
    readings = [ln.split() for f in ("readings.txt", "readings2.txt") for ln in (OUT / f).read_text().splitlines()]
    pools = {r[0]: r[1] for r in readings if r} | dict.fromkeys(EXTRA, "val")
    dropped: dict[str, list[str]] = {}
    for where, pool_name in pools.items():
        source, target = MAIN / where, root / where
        if (source / "screen.json").is_file():
            continue
        target.mkdir(parents=True, exist_ok=True)
        config = OmegaConf.load(source / ".hydra" / "config.yaml")
        summary = json.loads((source / "summary.json").read_text())
        pool = np.load(source / "pool.npz")
        shutil.copy(source / "pool.npz", target / "pool.npz")
        (target / ".hydra").mkdir(exist_ok=True)
        shutil.copy(source / ".hydra" / "config.yaml", target / ".hydra" / "config.yaml")
        for name, entry in summary["encoders"].items():
            key = spec_id(entry["spec"], config)
            file = f"{name.replace('/', '__')}.npz"
            with np.load(source / file) as z:
                arrays = {k: z[k] for k in z.files}
            for rung in [k for k in arrays if k.split("|")[1].startswith("linear")]:
                task, _, probe = rung.partition("|")
                feature = feature_of(probe, entry["spec"], key, summary.get("readout"))
                rows = new_rows(kind, fit_arrays(OUT, pool_name, key, feature, task))
                if rows is None or rows.shape[1] != arrays[rung].shape[1]:
                    del arrays[rung], entry["bacc"][rung]
                    dropped.setdefault(where, []).append(f"{name}:{rung}")
                    continue
                arrays[rung] = rows
                pos = pool[f"pos|{task}"] if f"pos|{task}" in pool.files else np.arange(pool["query_index"].size)
                labels, strata = pool[f"labels|{task}"][pos], pool["stratum"][pos]
                entry["bacc"][rung] = summarize(rows, labels, strata, summary["stratum_names"])
            np.savez_compressed(target / file, **arrays)
        (target / "summary.json").write_text(json.dumps(summary, indent=1))
        for link in (p for p in source.glob("*.npz") if p.is_symlink()):  # the DINO-init controls, read in a sibling
            (target / link.name).unlink(missing_ok=True)
            (target / link.name).symlink_to(os.readlink(link))
    drives = [f"outputs/p121/drive/{b}_walk/corpus/segments.json" for b in ("je", "mae")]  # read by mode=p121
    for path in drives:
        (root / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(MAIN / path, root / path)
    artifacts = Path("docs/experiments/phase1/P1.2/artifacts")
    shutil.copytree(REPO / artifacts, root / artifacts, dirs_exist_ok=True)
    (root / "dropped.json").write_text(json.dumps(dropped, indent=1))
    print("mirror", kind, len(pools), "readings; linear rungs without a new read:", {k: len(v) for k, v in dropped.items()})


if __name__ == "__main__":
    main()
