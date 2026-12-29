"""What VICReg's variance term sees in SimSiam's projector while the encoder's spread shrinks (P1.3.0, VICReg built both ways).

The settled DINO-init SimSiam start, on 64 val keyframes at 224 px. The encoder's features are pulled towards their mean by a factor, and the mean
spread (standard deviation per feature) is read just before the projector's last batch normalisation, where the term acts. The table in the docs is
`mean`, over five random sets of 64. Reads the share and wells/p125; run from the repo root with PYTHONPATH=$PWD, on CPU, in under a minute. Writes
bn_spread.json beside itself.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
from loguru import logger
from PIL import Image

from cafl4ds import warmup
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.ssl.factory import build_simsiam

DATA = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data")
FACTORS = (1.0, 0.01, 0.001, 0.00001, 0.0)

logger.remove()
torch.set_num_threads(4)
model = build_simsiam(MAEPretrainedViTEncoder(str(DATA / "weights/dino_vitbase16_pretrain.pth")))
warmup.load_well(model, Path("wells/p125/dino_simsiam_heads.pt"))
model.train()  # as in a drive: the batch's own statistics
keyframes = sorted((DATA / "bdd100k/images/100k/val").glob("*.jpg"))
sets = {f"seed {s}": random.Random(s).sample(keyframes, 64) for s in range(5)}  # noqa: S311
out: dict[str, dict] = {"about": "mean spread before the projector's last batch normalisation", "val_keyframes": len(keyframes), "sets": {}}
for name, files in sets.items():
    images = np.stack([np.asarray(Image.open(f).convert("RGB").resize((224, 224), Image.BILINEAR)) for f in files])
    with torch.no_grad():
        features = model.encoder.embed(torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255)
        mean = features.mean(0)
        seen = [model.projector.with_unnormalised(mean + a * (features - mean))[1].std(0).mean().item() for a in FACTORS]
    out["sets"][name] = {f"x {a:g}": round(v, 4) for a, v in zip(FACTORS, seen, strict=True)}
out["mean"] = {k: round(float(np.mean([s[k] for s in out["sets"].values()])), 4) for k in out["sets"]["seed 0"]}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
