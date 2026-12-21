"""P1.3.0 — the testbed: the zero-lr certificate on every arm, end to end through the drive harness."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "cafl4ds" / "configs"

# A network-free synthetic diet: a tiny image, small reservations, a stratified canary.
_DIET = [
    "data=attr_synthetic",
    "img_size=16",
    "data.long_tail=false",
    "stream.support_per_canary=3",
    "stream.query_per_canary=3",
    "stream.stratify_canary=true",
    "stream.well_fraction=0.3",
    "monitor.knn_k=3",
    "eval_every=4",
]
_DINO = [
    "backbone=dino",
    "ssl.checkpoint=null",
    "ssl.out_dim=32",
    "ssl.hidden_dim=16",
    "ssl.bottleneck_dim=8",
    "ssl.global_size=16",
    "ssl.local_size=8",
    "ssl.n_local=2",
]
# The protections (layer-wise lr decay, no weight decay on norms, biases, positions and tokens), with weight decay on
# every other parameter: at lr 0 neither the step nor the decay may move a weight.
_PROTECT = [
    "param_groups.layer_decay=0.75",
    "param_groups.no_decay=true",
    "param_groups.decoder_pos_embed_no_decay=true",
]


def _load_script(name: str) -> ModuleType:
    """Import a ``scripts/<name>.py`` entry point as a module."""
    path = _REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(config_name: str, overrides: list[str]) -> DictConfig:
    """Compose a script config (isolated from other hydra-using tests)."""
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        return compose(config_name=config_name, overrides=overrides)


@pytest.mark.parametrize(
    "arm",
    [
        pytest.param(["backbone=je"], id="simsiam"),
        pytest.param(["backbone=mae", "ssl.decoder_dim=16", "ssl.decoder_depth=2"], id="mae"),
        pytest.param(_DINO, id="dino"),
    ],
)
def test_a_zero_lr_drive_returns_its_start_encoder_bit_for_bit(arm: list[str], tmp_path: Path) -> None:
    """P1.3.0's certificate on every arm: at lr 0 the read encoder ends exactly where it started.

    The drive saves its own start (``checkpoint_start``) before its first step, so the check needs no well, and
    DINO's start, built from its checkpoint rather than loaded from a well, is covered too.
    """
    drive = [*_DIET, *arm, *_PROTECT, "optim.lr=0.0", "checkpoint_legs=final", "checkpoint_start=true", "max_steps=6"]
    _load_script("run_deploy_harness").run_deploy(_compose("deploy", drive), tmp_path / "drive")
    ckpts = tmp_path / "drive" / "checkpoints" / "s0"
    index = json.loads((ckpts / "index.json").read_text())
    assert [(e["file"], e["batches_seen"]) for e in index] == [("step00000.pt", 0), ("final.pt", 6)]

    check = _load_script("check_zero_lr")
    out = tmp_path / "cert.json"
    assert (
        check.main(["--start", str(ckpts / "step00000.pt"), "--end", str(ckpts / "final.pt"), "--out", str(out)]) == 0
    )
    assert json.loads(out.read_text())["passed"] is True


def test_the_certificate_catches_a_drive_that_moved(tmp_path: Path) -> None:
    """The check is not vacuous: at a real learning rate the same drive fails it, and names what moved."""
    drive = [*_DIET, "backbone=je", "optim.lr=1e-2", "checkpoint_legs=final", "checkpoint_start=true", "max_steps=3"]
    _load_script("run_deploy_harness").run_deploy(_compose("deploy", drive), tmp_path / "drive")
    ckpts = tmp_path / "drive" / "checkpoints" / "s0"
    check = _load_script("check_zero_lr")
    out = tmp_path / "cert.json"
    assert (
        check.main(["--start", str(ckpts / "step00000.pt"), "--end", str(ckpts / "final.pt"), "--out", str(out)]) == 1
    )
    result = json.loads(out.read_text())["checkpoints"][str(ckpts / "final.pt")]
    assert result["differing"] and result["max_abs_diff"] > 0.0


def test_the_certificate_compares_only_the_read_encoder(tmp_path: Path) -> None:
    """Heads may move at lr 0 (SimSiam's batch-norm running statistics); only ``encoder.*`` is certified."""
    check = _load_script("check_zero_lr")
    start = {"encoder.w": torch.ones(3), "projector.bn.running_mean": torch.zeros(3)}
    end = {"encoder.w": torch.ones(3), "projector.bn.running_mean": torch.full((3,), 0.5)}
    torch.save(start, tmp_path / "a.pt")
    torch.save(end, tmp_path / "b.pt")
    assert check.main(["--start", str(tmp_path / "a.pt"), "--end", str(tmp_path / "b.pt")]) == 0
    torch.save({"head.w": torch.ones(3)}, tmp_path / "c.pt")
    with pytest.raises(ValueError, match="no 'encoder"):
        check.load_encoder(tmp_path / "c.pt")
