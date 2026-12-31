"""How DINO-init SimSiam's encoder loses its spread on the long drive (P1.3.0, the smoke drives): would VICReg's terms have seen it start?

At each saved checkpoint, on 192 of BDD's val keyframes (224 px, no augmentation, the read's own mean readout): the spread (standard deviation) of
every feature against its spread at the start, which is what VICReg's variance term watches; VICReg's covariance term, the summed squares of the
off-diagonal covariances over the number of features; the share of the variance the top direction holds; that direction's correlation with a frame's
mean brightness; and RankMe. The walk and its shuffled twin, on the same frames. Reads outputs/p130 and the share; run from the repo root, on CPU, a
few minutes. Writes smoke_spread.json beside itself."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

SHARE = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data")
DRIVES = {"walk": "outputs/p130/smoke_long/simsiam/checkpoints/s1", "shuffled": "outputs/p130/smoke_long_iid/simsiam/checkpoints/s1"}
STEPS = ("step00000", "step00800", "step01600", "step02400", "step07200", "final")


def pixels() -> np.ndarray:
    from PIL import Image

    files = sorted((SHARE / "bdd100k/images/100k/val").glob("*.jpg"))
    chosen = np.random.default_rng(3).choice(len(files), 192, replace=False)
    images = [Image.open(files[i]).convert("RGB").resize((224, 224), Image.BICUBIC) for i in chosen]
    return np.stack([np.asarray(im) for im in images])


def features(checkpoint: str) -> np.ndarray:
    import torch
    from loguru import logger

    from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder

    logger.remove()
    torch.set_num_threads(3)
    x = torch.from_numpy(pixels()).permute(0, 3, 1, 2).float() / 255
    encoder = MAEPretrainedViTEncoder(
        state_dict_path=str(SHARE / "weights/dino_vitbase16_pretrain.pth"),
        img_size=224,
        patch_size=16,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
    )
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    encoder.eval()
    with torch.no_grad():
        return torch.cat([encoder.embed(chunk) for chunk in x.split(32)]).double().numpy()


def read(z: np.ndarray, at_start: np.ndarray, brightness: np.ndarray) -> dict:
    spread = z.std(0, ddof=1) / at_start.std(0, ddof=1)
    covariance = np.cov(z.T)
    off_diagonal = ((covariance**2).sum() - (np.diag(covariance) ** 2).sum()) / z.shape[1]
    left, values, _ = np.linalg.svd(z - z.mean(0), full_matrices=False)
    p = np.linalg.svd(z, compute_uv=False)
    p = p / p.sum()
    return {
        "rankme": round(float(np.exp(-(p * np.log(p + 1e-12)).sum())), 1),
        "median_spread_against_start": round(float(np.median(spread)), 2),
        "features_below_half_their_start_percent": round(float(100 * np.mean(spread < 0.5)), 1),
        "covariance_term": float(f"{off_diagonal:.2g}"),
        "top_direction_share_percent": round(float(100 * values[0] ** 2 / (values**2).sum()), 1),
        "top_direction_correlation_with_brightness": round(float(abs(np.corrcoef(left[:, 0], brightness)[0, 1])), 2),
    }


if __name__ == "__main__":
    brightness = pixels().mean((1, 2, 3))
    jobs = [(order, step) for order in DRIVES for step in STEPS]
    with ProcessPoolExecutor(3) as pool:
        z = dict(zip(jobs, pool.map(features, [f"{DRIVES[o]}/{s}.pt" for o, s in jobs]), strict=True))
    rows = {o: {s: read(z[o, s], z[o, "step00000"], brightness) for s in STEPS} for o in DRIVES}
    out = {"about": "192 val keyframes, mean readout, one drive per order", "features": 768, "drives": rows}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    for order, by_step in rows.items():
        for step, row in by_step.items():
            print(order, step, row)
