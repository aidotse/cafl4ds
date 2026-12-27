"""How many directions an encoder uses, on 1,500 BDD val frames: a check of the monitor's RankMe with separate code.

Usage, inside the Gaudi image:
    python smoke_spectrum.py <checkpoint folder> <cached val frames (.pt)> <released DINO weights> <checkpoint names...>
"""

import sys
from pathlib import Path

import numpy as np
import torch

from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder

folder, frames_file, weights = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
frames = torch.load(frames_file, map_location="cpu", weights_only=False).images
frames = frames[torch.randperm(len(frames), generator=torch.Generator().manual_seed(7))[:1500]]

for name in sys.argv[4:]:
    state = torch.load(folder / f"{name}.pt", map_location="cpu", weights_only=False)
    encoder = MAEPretrainedViTEncoder(
        state_dict_path=weights, img_size=224, patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0
    )
    # For DINO's objective, `encoder` is the teacher: the model every read uses.
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")})
    encoder = encoder.to("hpu").eval()
    with torch.no_grad():
        chunks = [encoder.embed((c.float() / 255).to("hpu")).cpu().double() for c in frames.split(100)]
    z = torch.cat(chunks).numpy()
    s = np.linalg.svd(z, compute_uv=False)
    p = s / s.sum()
    variance = np.linalg.svd(z - z.mean(0), compute_uv=False) ** 2
    unit = z / np.linalg.norm(z, axis=1, keepdims=True)
    n = len(unit)
    cosine = (np.linalg.norm(unit.sum(0)) ** 2 - n) / (n * (n - 1))
    print(
        f"SPECTRUM {name} rankme={np.exp(-(p * np.log(p + 1e-12)).sum()):.1f} "
        f"top_direction={variance[0] / variance.sum():.3f} mean_cosine={cosine:.3f}",
        flush=True,
    )
