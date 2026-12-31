"""How far the linear probe's regularization moves a loss on P0.6's probe, read on stand-ins (P0.6.0).

P0.6 saved no trained encoder, so its craters cannot be read at another C. Phase 1 saved 47 ViT-B/16 encoders trained
on driving images, from the three starts Phase 0 and Phase 1 use. Each is read here on P0.6's task A (the ten Imagenette
classes at 160 px) with P0.6's probe, and its *loss* is its accuracy minus that of its pretrained start.

* ``split``: P0.6's own read, one fit on 60 images per class scored on 60 others, for the splits of seeds 0-4.
* ``averaged``: 25 fits of 60 images per class from one half of the images, scored on the other half.

Each read is made at C = 1 and at a C of the encoder's own, chosen inside the fit images by P1.3.1's rule. These drives
are not P0.6's: another second domain, more steps, no protected twin. They say what C does to this probe, not what
P0.6's encoders lost.

    PYTHONPATH=. .venv/bin/python docs/experiments/phase0/P0.6/artifacts/P0.6.0/own_c_standins.py --workers 10

Runs on CPU, on the Gaudi node. Features are kept in ``outputs/p0_own_c/features`` (their extraction takes a few hours).
"""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # before numpy loads

import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra.utils import get_class, instantiate  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from cafl4ds import warmup  # noqa: E402
from cafl4ds.adaptation import StrengthRule, choose_strength, linear_correctness  # noqa: E402
from cafl4ds.data.sources import ImagenetteSource  # noqa: E402

DATA = "/mnt/pr_2018_scaleout_workdir/cafl4ds/data"
FEATURES = Path("outputs/p0_own_c/features")
MAE_CODE = "cafl4ds.models.vit_mae_pretrained.MAEPretrainedViTEncoder"
STARTS = {
    "start_mae": (MAE_CODE, f"{DATA}/cifar100/mae_pretrain_vit_base.pth"),
    "start_dino": (MAE_CODE, f"{DATA}/weights/dino_vitbase16_pretrain.pth"),
    "start_sup": ("cafl4ds.models.vit_torchvision.TorchvisionViTEncoder", f"{DATA}/cifar100/vit_b_16-c867db91.pth"),
}
MOUNTS = [  # where the recorded configs' container paths are on this machine
    {"from": "/home/mauricio/data/weights", "to": f"{DATA}/weights"},
    {"from": "/home/mauricio/.cache/torch/hub/checkpoints", "to": f"{DATA}/cifar100"},
    {"from": "/mnt/torch/hub/checkpoints", "to": f"{DATA}/cifar100"},
    {"from": "/home/mauricio/data", "to": DATA},
]
FAMILIES = {
    "simsiam_sup": "SimSiam on the supervised ViT-B/16 (P0.6's start and objective)",
    "simsiam_mae": "SimSiam on the MAE start",
    "simsiam_dino": "SimSiam on the DINO start",
    "mae_mae": "MAE on the MAE start",
}
CHUNK, PER_CLASS, FITS = 260, 60, 25
RULE = StrengthRule()


def stand_ins() -> dict[str, dict[str, str]]:
    """Every saved encoder: its family, its start, its recorded config and its checkpoint."""
    out: dict[str, dict[str, str]] = {}

    def add(name: str, family: str, start: str, run: str, checkpoint: str) -> None:
        out[name] = {"family": family, "start": start, "config": f"{run}/.hydra/config.yaml", "checkpoint": checkpoint}

    scout = "outputs/p110_vitb_scout"
    for family, stem, start in (
        ("simsiam_sup", "je_vit_b16_pretrained", "start_sup"),
        ("simsiam_mae", "je_vit_b16_mae", "start_mae"),
        ("mae_mae", "mae_vit_b16_mae", "start_mae"),
    ):
        for lr in ("1e-4", "3e-5", "1e-5"):
            run = f"{stem}_lr{lr}"
            add(f"scout_{run}", family, start, f"{scout}/{run}", f"{scout}/wells/{run}.pt")
    for family, arm in (("simsiam_mae", "je"), ("mae_mae", "mae")):
        for order in ("walk", "iid"):
            run = f"outputs/p110_deep/warm/{arm}_o0.0_{order}"
            for s in range(5):
                add(f"deep_{arm}_{order}_s{s}", family, "start_mae", run, f"{run}/checkpoints/s{s}/final.pt")
    for family, arm, start in (
        ("simsiam_dino", "dino_simsiam_walk", "start_dino"),
        ("simsiam_mae", "mae_je_walk", "start_mae"),
    ):
        run = f"outputs/p125/drive/{arm}"
        for s in range(1, 6):
            add(f"p125_{arm}_s{s}", family, start, run, f"{run}/checkpoints/s{s}/final.pt")
    for domain in ("coco", "places365"):
        run = f"outputs/p125/offdomain/dino_simsiam/{domain}"
        for path in sorted(Path(run).glob("checkpoints/s*/final.pt")):
            add(f"off_dino_simsiam_{domain}_{path.parent.name}", "simsiam_dino", "start_dino", run, str(path))
    return out


def images() -> tuple[torch.Tensor, torch.Tensor]:
    """Task A's images: 260 per Imagenette class."""
    loaded: tuple[torch.Tensor, torch.Tensor] = ImagenetteSource(
        f"{DATA}/imagenette/imagenette2-320", "train", 160, 260
    ).load()
    return loaded


def extract(name: str) -> str:
    """Pooled output features of one encoder, in chunks kept on disk."""
    todo = [lo for lo in range(0, 2600, CHUNK) if not (FEATURES / f"{name}__nette160_{lo:05d}.pt").is_file()]
    if not todo:
        return name
    torch.set_num_threads(1)
    pixels, _ = images()
    if name in STARTS:
        code, weights = STARTS[name]
        encode = get_class(code)(state_dict_path=weights).eval().embed
    else:
        from scripts.read_forgetting_lenses import remap_mounts  # noqa: PLC0415

        spec = stand_ins()[name]
        config = remap_mounts(OmegaConf.load(spec["config"]), MOUNTS)
        method = instantiate(config.ssl, encoder=instantiate(config.encoder))
        warmup.load_well(method, spec["checkpoint"])
        encode = method.eval().encode
    with torch.no_grad():
        for lo in todo:
            parts = [encode(pixels[i : min(i + 20, lo + CHUNK)]).float() for i in range(lo, lo + CHUNK, 20)]
            torch.save(torch.cat(parts), FEATURES / f"{name}__nette160_{lo:05d}.pt")
    return name


def fits_of(labels: torch.Tensor) -> dict[str, tuple[list[np.ndarray], np.ndarray]]:
    """Per read, the fits' rows and the query rows: P0.6's split for each seed, and the averaged read's 25 fits."""
    out: dict[str, tuple[list[np.ndarray], np.ndarray]] = {}
    for seed in range(5):
        draw, support, query = torch.Generator().manual_seed(seed), [], []
        for c in range(10):  # as scripts/positive_control_forgetting.py splits task A
            rows = (labels == c).nonzero(as_tuple=True)[0]
            rows = rows[torch.randperm(rows.numel(), generator=draw)]
            support.append(rows[:PER_CLASS])
            query.append(rows[PER_CLASS : 2 * PER_CLASS])
        out[f"split{seed}"] = ([torch.cat(support).numpy()], torch.cat(query).numpy())
    rng, pools, held = np.random.default_rng(123), [], []
    for c in range(10):
        shuffled = rng.permutation(np.flatnonzero(labels.numpy() == c))
        pools.append(shuffled[: len(shuffled) // 2])
        held.append(shuffled[len(shuffled) // 2 :])
    fits = [
        np.concatenate([np.random.default_rng(1000 + f).choice(pool, PER_CLASS, replace=False) for pool in pools])
        for f in range(FITS)
    ]
    out["averaged"] = (fits, np.concatenate(held))
    return out


def read(name: str) -> tuple[str, dict[str, dict[str, float]]]:
    """One encoder's accuracy per read, at C = 1 and at its own C."""
    torch.set_num_threads(1)
    labels = torch.load(FEATURES / "labels_nette160.pt")
    x = torch.cat([torch.load(f) for f in sorted(FEATURES.glob(f"{name}__nette160_*.pt"))]).float().numpy()
    y, out = labels.numpy(), {}
    for kind, (fits, query) in fits_of(labels).items():
        chosen_on = (fits * RULE.n_fits)[: RULE.n_fits] if len(fits) == 1 else fits
        c = float(choose_strength(x, y, chosen_on, range(len(chosen_on)), RULE)["C"])
        at = {key: float(np.mean([linear_correctness(x, y, f, query, v).mean() for f in fits])) for key, v in (("c1", 1.0), ("own", c))}
        out[kind] = {"C": c, **at}
    return name, out


def summarise(got: dict[str, dict[str, dict[str, float]]]) -> dict[str, Any]:
    """Per family, the losses at C = 1 and how far an own C moves them, in points."""
    specs, families = stand_ins(), {}
    for family, what in FAMILIES.items():
        rows = {n: s["start"] for n, s in specs.items() if s["family"] == family}
        loss = {
            kind: {c: np.array([got[n][kind][c] - got[start][kind][c] for n, start in rows.items()]) * 100 for c in ("c1", "own")}
            for kind in next(iter(got.values()))
        }
        one = np.concatenate([loss[f"split{s}"]["own"] - loss[f"split{s}"]["c1"] for s in range(5)])
        averaged = loss["averaged"]["own"] - loss["averaged"]["c1"]
        families[family] = {
            "what": what,
            "encoders": len(rows),
            "loss_at_c1_averaged": [round(float(v), 1) for v in (loss["averaged"]["c1"].max(), loss["averaged"]["c1"].min())],
            "own_c_minus_c1": {
                "averaged_largest": round(float(np.abs(averaged).max()), 2),
                "one_fit": {"mean": round(float(one.mean()), 2), "sd": round(float(one.std(ddof=1)), 2), "largest": round(float(np.abs(one).max()), 2)},
            },
            "own_c_of_one_fit_at_least_0.1": round(float(np.mean([got[n][f"split{s}"]["C"] >= 0.1 for n in rows for s in range(5)])), 2),
        }
    return families


def main() -> None:
    """Extract what is missing, read every encoder and write the table beside this script."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workers", type=int, default=8)
    workers = parser.parse_args().workers
    FEATURES.mkdir(parents=True, exist_ok=True)
    if not (FEATURES / "labels_nette160.pt").is_file():
        torch.save(images()[1], FEATURES / "labels_nette160.pt")
    names = [*STARTS, *stand_ins()]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(extract, names))
        got = dict(pool.map(read, names))
    families = summarise(got)
    out = {
        "about": "losses in points of accuracy, trained encoder minus its pretrained start; ten Imagenette classes, 160 px",
        "encoders": sum(f["encoders"] for f in families.values()),
        "families": families,
        "reads": got,
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(families, indent=2))


if __name__ == "__main__":
    main()
