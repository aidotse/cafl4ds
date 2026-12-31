"""P1.2, tuned probe — one name per encoder state, and where its fits are, shared by the steps."""

import os
from pathlib import Path

import numpy as np

SHARE = "/mnt/pr_2018_scaleout_workdir/cafl4ds/"
FROZEN = {
    "mae_pretrain_vit_base.pth": "mae",
    "dino_vitbase16_pretrain.pth": "dino",
    "dino_vitbase16_student_backbone.pth": "student",
    "vit_b_16-c867db91.pth": "sup",
}


def spec_id(spec: dict, config) -> str:
    """The encoder's name, whichever reading lists it (``config``: that reading's own)."""
    kind = spec["kind"]
    if kind == "pretrained":
        return FROZEN[os.path.basename(str(config.encoder.state_dict_path))]
    if kind == "random":
        return "random"
    if kind == "interp":
        return f"interp{spec['alpha']}__{spec_id(spec['b'], config)}"
    path = str(spec["path"]).replace("/workspace/", "").replace(SHARE, "").removesuffix(".pt")
    return path.replace("outputs/", "").replace("checkpoints/", "").replace("/", "__")


def feature_of(rung: str, spec: dict, key: str, readout: str | None) -> str:
    """The feature a linear rung reads: ``mean``, ``cls``, ``blockNN``, or the encoder's own ``embed``.

    Every cafl4ds ViT's own readout is its patch mean. Only the supervised ViT-B's differs (its class token).
    """
    at = rung.partition("@")[2]
    own = spec["kind"] == "pretrained" and key == "sup" and readout != "mean"
    return at or ("embed" if own else "mean")


def fit_files(out: Path, pool: str, key: str, feature: str) -> list[Path]:
    """Where one encoder's fits on one readout are. A file is written once: tasks added later sit in ``fits_more``."""
    return [p for p in (out / d / pool / key / f"{feature}.npz" for d in ("fits", "fits_more")) if p.is_file()]


def fit_arrays(out: Path, pool: str, key: str, feature: str, task: str) -> dict[str, np.ndarray] | None:
    """One cell's arrays (``tuned``, ``fixed``, ``C``, ``cv``, ``n``), or ``None`` if it was not fitted."""
    for path in fit_files(out, pool, key, feature):
        with np.load(path) as z:
            if f"tuned|{task}" in z.files:
                return {name: z[f"{name}|{task}"] for name in ("tuned", "fixed", "C", "cv", "n")}
    return None
