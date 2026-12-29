"""P1.1.4, tuned referee — step 3 (CPU): P1.1.4's inputs with only their linear rungs replaced, in three versions.

``tuned_referee_mirror.py <kind>`` writes ``outputs/p114_tuned/referee/mirror/<kind>/``, a root that P1.1.4's own
analysis (``scripts/analyze_p114.py root=<it>``) reads unchanged. Every ladder is copied, with each linear rung replaced
per frame. The drives, branches and block features are links to the originals.

* ``fixed0`` — C = 1, fit seed 0: the read as published, from the re-extracted features. ``check.json`` counts the
  frames where it differs from the saved ladder's, state by state;
* ``fixed25`` — C = 1, the 25 fits averaged per frame;
* ``tuned`` — the 25 fits averaged, at the C that P1.3.1's rule picked for that state and task.

A linear rung without a new read is dropped (``dropped.json``), never carried over. With ``--ladders`` only those are
written, for a look before every state is fitted. Run from the repo root.
"""

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

REPO = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(REPO), str(REPO / "docs/experiments/phase1/P1.2/artifacts/tuned_probe")]

from names import feature_of, fit_arrays, spec_id  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

OUT = Path("outputs/p114_tuned/referee")
P12 = Path("outputs/p12tuned")
P114 = [
    "branch_dino_simsiam", "branch_mae_je", "branch_dino_dino", "branch_mae", "dino_simsiam_iid", "mae_je_iid",
    "dino_dino_iid", "mae", "mae_fail", "mae_panel", "dino_simsiam_iid_p125",
]  # fmt: skip
P125 = [
    "ladder/dino_simsiam_p9e-5", "ladder/mae_je", "ladder/dino_dino", "ladder/dino_simsiam",
    "ladder/dino_simsiam_controls", "ladder/dino_simsiam_np", "ladder/mae_je_np",
    *(f"ladder_ft/{a}" for a in ("mae_je", "dino_dino", "dino_simsiam")),
]  # fmt: skip
LADDERS = [*(f"p114/ladder/{a}" for a in P114), *(f"p125/{a}" for a in P125)]


def cell(key: str, feature: str, task: str) -> dict[str, np.ndarray] | None:
    """One state's fits on one task: P1.1.4's own file, or else P1.2's."""
    path = OUT / "fits" / key / f"{feature}.npz"
    if path.is_file():
        with np.load(path) as z:
            if f"tuned|{task}" in z.files:
                return {n: z[f"{n}|{task}"] for n in ("tuned", "fixed", "C", "cv", "n")}
    return fit_arrays(P12, "val", key, feature, task)


def new_rows(kind: str, got: dict[str, np.ndarray] | None) -> np.ndarray | None:
    """The rung's new per-frame correctness ``[1, N]``, or ``None`` if it was not re-read that way."""
    if got is None:
        return None
    rows = np.unpackbits(got["tuned" if kind == "tuned" else "fixed"], axis=1, count=int(got["n"]))
    if kind == "fixed0":
        rows = rows[:1]
    elif rows.shape[0] < 25:
        return None
    return rows.mean(axis=0, keepdims=True).astype(np.float32)


def summarize(correct: np.ndarray, labels: np.ndarray, strata: np.ndarray, names: dict[str, str]) -> dict[str, float]:
    """Balanced accuracy, pooled and per time of day, as the reader's summary holds it."""
    out = {"pooled": adaptation.balanced_accuracy(correct[0], labels)}
    for sid in np.unique(strata):
        keep = strata == sid
        if np.unique(labels[keep]).size == np.unique(labels).size:
            out[names[str(int(sid))]] = adaptation.balanced_accuracy(correct[0][keep], labels[keep])
    return out


def write_ladder(kind: str, source: Path, target: Path) -> tuple[dict[str, list[int]], list[str]]:
    """One ladder with its linear rungs replaced: the frames that changed per state and rung, and the rungs dropped."""
    target.mkdir(parents=True, exist_ok=True)
    config = OmegaConf.load(source / ".hydra" / "config.yaml")
    summary = json.loads((source / "summary.json").read_text())
    shutil.copy(source / "pool.npz", target / "pool.npz")
    pool = np.load(source / "pool.npz")
    changed: dict[str, list[int]] = {}
    dropped: list[str] = []
    for name, entry in summary["encoders"].items():
        key, file = spec_id(entry["spec"], config), f"{name.replace('/', '__')}.npz"
        with np.load(source / file) as z:
            arrays = {k: z[k] for k in z.files}
        for rung in [k for k in arrays if k.split("|")[1].startswith("linear")]:
            task, _, probe = rung.partition("|")
            rows = new_rows(kind, cell(key, feature_of(probe, entry["spec"], key, summary.get("readout")), task))
            if rows is None:
                del arrays[rung]
                entry["bacc"].pop(rung, None)
                dropped.append(f"{name}:{rung}")
                continue
            changed[f"{name}:{rung}"] = [int((rows != arrays[rung][:1]).sum()), rows.shape[1]]
            arrays[rung] = rows
            pos = pool[f"pos|{task}"] if f"pos|{task}" in pool.files else np.arange(pool["query_index"].size)
            entry["bacc"][rung] = summarize(
                rows, pool[f"labels|{task}"][pos], pool["stratum"][pos], summary["stratum_names"]
            )
        np.savez(target / file, **arrays)
    (target / "summary.json").write_text(json.dumps(summary))
    for link in (p for p in source.glob("*.npz") if p.is_symlink()):  # DINO-init controls read in a sibling folder
        sibling = source / os.readlink(link)
        if link.name.removesuffix(".npz") not in summary["encoders"]:
            (target / link.name).unlink(missing_ok=True)
            (target / link.name).symlink_to((target / os.path.relpath(sibling, source)).resolve())
    return changed, dropped


def main() -> None:
    """Write one version of the mirror."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=("fixed0", "fixed25", "tuned"))
    parser.add_argument("--ladders", nargs="*", default=LADDERS)
    args = parser.parse_args()
    root = OUT / "mirror" / args.kind
    check: dict[str, dict[str, list[int]]] = {}
    dropped: dict[str, list[str]] = {}
    for ladder in args.ladders:
        check[ladder], dropped[ladder] = write_ladder(args.kind, Path("outputs") / ladder, root / ladder)
    for study, own in (("p114", {"ladder"}), ("p125", {"ladder", "ladder_ft"})):
        (root / study).mkdir(parents=True, exist_ok=True)
        for child in (Path("outputs") / study).iterdir():
            if child.is_dir() and child.name not in own and not (root / study / child.name).exists():
                (root / study / child.name).symlink_to(child.resolve())
    (root / "dropped.json").write_text(json.dumps({k: v for k, v in dropped.items() if v}, indent=1))
    if args.kind == "fixed0":
        (root / "check.json").write_text(json.dumps(check, indent=1))
        total = [v for by in check.values() for v in by.values()]
        print(
            "frames that differ from the saved linear reads:", sum(v[0] for v in total), "of", sum(v[1] for v in total)
        )
        print("reads with a difference:", sum(v[0] > 0 for v in total), "of", len(total))
    print(args.kind, "dropped", {k: len(v) for k, v in dropped.items() if v})


if __name__ == "__main__":
    main()
