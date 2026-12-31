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


# ---- the reader upgrades ----

import numpy as np  # noqa: E402

from cafl4ds import adaptation  # noqa: E402


def _blobs(seed: int = 0, n: int = 120, d: int = 8, classes: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % classes
    features = rng.normal(size=(n, d)).astype(np.float32) + labels[:, None].astype(np.float32)
    return features, labels


def test_frozen_reads_match_the_correctness_and_give_proper_probabilities() -> None:
    """The probabilities come from the very fits the correctness comes from; rows sum to one."""
    features, labels = _blobs()
    fit, query = np.arange(0, 60), np.arange(60, 120)
    old = adaptation.frozen_correctness(features, labels, fit, query, knn_k=5)
    new = adaptation.frozen_reads(features, labels, fit, query, knn_k=5, num_classes=3)
    for rung in ("knn", "linear"):
        correct, proba = new[rung]
        assert np.array_equal(correct, old[rung]) and proba.shape == (60, 3)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    linear_correct, linear_proba = new["linear"]
    assert np.array_equal(linear_proba.argmax(axis=1) == labels[query], linear_correct.astype(bool))


def test_proper_scores_are_zero_when_certain_and_known_when_uniform() -> None:
    """Log-loss and Brier: 0 for a confident right answer; log C and 1 - 1/C for the uniform guess."""
    labels = np.array([0, 1, 2, 1])
    certain = np.eye(3)[labels]
    uniform = np.full((4, 3), 1 / 3)
    assert np.allclose(adaptation.proper_scores(certain, labels)["brier"], 0.0)
    assert np.allclose(adaptation.proper_scores(certain, labels)["nll"], 0.0, atol=1e-5)
    assert np.allclose(adaptation.proper_scores(uniform, labels)["nll"], np.log(3))
    assert np.allclose(adaptation.proper_scores(uniform, labels)["brier"], 2 / 3)
    stacked = adaptation.proper_scores(np.stack([certain, uniform]), labels)  # [rows, N, C] keeps the rows
    assert stacked["nll"].shape == (2, 4)
    assert adaptation.balanced_mean(np.array([0.0, 1.0, 1.0, 1.0]), labels) == 2 / 3  # class 0: 0; 1: 1; 2: 1


def test_crossfit_layer_scores_each_fold_at_a_layer_chosen_on_the_others() -> None:
    """A layer that is better everywhere is chosen for every fold; each image comes from its fold's choice."""
    rng = np.random.default_rng(0)
    labels = np.arange(200) % 2
    weak = (rng.random(200) < 0.6).astype(np.float32)
    strong = np.maximum(weak, (rng.random(200) < 0.6).astype(np.float32))
    out, chosen = adaptation.crossfit_layer({"@block06": weak, "": strong}, labels, n_folds=2, seed=1)
    assert chosen == ["", ""] and np.array_equal(out, strong)
    draws = np.stack([weak, strong])  # [D, N]: chosen on the draws' mean, every draw taken from the chosen layer
    out, chosen = adaptation.crossfit_layer({"a": draws, "b": draws[::-1].copy()}, labels)
    assert out.shape == (2, 200) and len(chosen) == 2
    with pytest.raises(ValueError, match="no layers"):
        adaptation.crossfit_layer({}, labels)


def test_crossfit_layer_never_chooses_on_the_images_it_scores() -> None:
    """A layer right only on one fold's images wins in sample there, but cross-fit scores that fold elsewhere."""
    labels = np.arange(400) % 2
    rng = np.random.default_rng(3)
    fold = np.empty(400, dtype=int)
    for cls in (0, 1):  # crossfit_layer's own fold split (seed 3)
        members = np.flatnonzero(labels == cls)
        fold[rng.permutation(members)] = np.arange(members.size) % 2
    lucky = (fold == 0).astype(np.float32)  # right on fold 0 only
    steady = np.full(400, 0.0, dtype=np.float32)
    steady[::5] = 1.0  # 20% everywhere: worse than lucky's 50% in sample
    out, chosen = adaptation.crossfit_layer({"lucky": lucky, "steady": steady}, labels, seed=3)
    assert chosen == ["steady", "lucky"]  # fold 0 is chosen on fold 1 (where lucky is 0%), and vice versa
    assert out[fold == 0].mean() == steady[fold == 0].mean() and out[fold == 1].sum() == 0.0


def test_the_walk_iid_contrast_paired_by_seed_cancels_the_shared_seed_effect() -> None:
    """Rows i of both arms share a large seed effect; paired, the interval keeps only the difference."""
    rng = np.random.default_rng(0)
    labels = np.arange(300) % 2
    seed_effect = np.array([0.0, 0.3, -0.3, 0.2, -0.2])[:, None]
    base = (rng.random((5, 300)) < 0.6 + seed_effect).astype(np.float64)
    walk, iid = base, np.clip(base - (rng.random((5, 300)) < 0.05), 0, 1)
    unpaired = adaptation.bootstrap_contrast(walk, iid, labels, n_boot=2000)
    paired = adaptation.bootstrap_contrast(walk, iid, labels, n_boot=2000, paired=True)
    assert paired["delta"] == unpaired["delta"] and paired["paired"] == 1.0 and "paired" not in unpaired
    assert paired["hi"] - paired["lo"] < 0.5 * (unpaired["hi"] - unpaired["lo"])
    assert unpaired == adaptation.bootstrap_contrast(walk, iid, labels, n_boot=2000, paired=False)
    per_draw = adaptation.bootstrap_contrast(walk[:, None], iid[:, None], labels, n_boot=500, paired=True)
    assert per_draw["paired"] == 1.0 and per_draw["n_draws"] == 1.0
    with pytest.raises(ValueError, match="same seeds"):
        adaptation.bootstrap_contrast(walk, iid[:4], labels, paired=True)


def test_the_fine_tune_probabilities_and_the_two_stage_option(monkeypatch: pytest.MonkeyPatch) -> None:
    """The probabilities come with the same predictions; the head-only stage leaves the encoder where it was."""
    from cafl4ds.models.vit import TinyViTEncoder  # noqa: PLC0415

    torch.manual_seed(0)
    encoder = TinyViTEncoder(img_size=16, patch_size=8, embed_dim=12, depth=2, num_heads=2)
    images, labels = torch.rand(12, 3, 16, 16), torch.arange(12) % 3
    recipe = adaptation.FineTuneRecipe(lr=1e-3, steps=3, batch_size=6)
    pred = adaptation.fine_tune_predict(encoder, images, labels, images, recipe, seed=1, device="cpu")
    pred2, proba = adaptation.fine_tune_predict_proba(encoder, images, labels, images, recipe, seed=1, device="cpu")
    assert np.array_equal(pred, pred2) and proba.shape == (12, 3) and np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)

    moved: list[dict[str, torch.Tensor]] = []
    original = adaptation._Classifier.forward  # pylint: disable=protected-access

    def spy(self: torch.nn.Module, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            moved.append({k: v.clone() for k, v in self.encoder.state_dict().items()})
        return original(self, x)

    monkeypatch.setattr(adaptation._Classifier, "forward", spy)  # pylint: disable=protected-access
    probe_only = adaptation.FineTuneRecipe(lr=1e-3, steps=0, batch_size=6, probe_steps=4)
    adaptation.fine_tune_predict(encoder, images, labels, images, probe_only, seed=1, device="cpu")
    start = encoder.state_dict()
    assert moved and all(torch.equal(v, start[k]) for k, v in moved[0].items())  # stage one: the encoder frozen


def test_the_reader_saves_probabilities_resampled_fits_and_both_block_readouts(tmp_path: Path) -> None:
    """End to end on the synthetic source: every new output lands, and the defaults read as before."""
    read = [
        "data=attr_synthetic",
        "img_size=16",
        "data.long_tail=false",
        "probe_per_class=6",
        "threads=1",
        "knn_k=3",
        "blocks=[1,2]",
    ]
    script = _load_script("read_adaptation")
    base = script.run(_compose("read_adaptation", read), tmp_path / "base")
    upgraded = [
        *read,
        "save_proba=true",
        "pool.fit_seeds=[0,1,2]",
        "block_readouts=[mean,cls]",
        "fewshot.enabled=true",
        "fewshot.ks=[2]",
        "fewshot.draws=2",
        "fewshot.steps=2",
        "fewshot.probe_steps=2",
        "isolate_rng=true",
    ]
    summary = script.run(_compose("read_adaptation", upgraded), tmp_path / "new")
    old = np.load(tmp_path / "base" / "b5.npz")
    new = np.load(tmp_path / "new" / "b5.npz")
    proba = np.load(tmp_path / "new" / "b5.proba.npz")
    assert set(old.files) == {
        "scene|knn",
        "scene|linear",
        "scene|knn@block01",
        "scene|linear@block01",
        "scene|knn@block02",
        "scene|linear@block02",
    }
    assert {"scene|knn@cls@block02", "scene|ft2"} <= set(new.files) and set(proba.files) == set(new.files)
    assert new["scene|linear"].shape[0] == 3 and new["scene|ft2"].shape[0] == 2  # fit seeds; label draws
    assert np.array_equal(new["scene|linear"][0], old["scene|linear"][0])  # fit seed 0 is the P1.2 subsample
    fits = proba["scene|linear"]  # each seed fits its own subsample, so no two fits give the same probabilities
    assert not any(np.array_equal(fits[a], fits[b]) for a, b in ((0, 1), (0, 2), (1, 2)))
    script.run(_compose("read_adaptation", [*read, "save_proba=true", "pool.fit_seeds=[1]"]), tmp_path / "seed1")
    alone = np.load(tmp_path / "seed1" / "b5.proba.npz")["scene|linear"]
    assert alone.shape[0] == 1 and np.array_equal(fits[1], alone[0])  # row 1 is the fit that seed 1 gives by itself
    assert np.array_equal(new["scene|knn@block01"][0], old["scene|knn@block01"][0])  # the mean path is unchanged
    n_query = new["scene|linear"].shape[1]
    assert proba["scene|linear"].shape[:2] == (3, n_query) and proba["scene|linear"].dtype == np.float16
    score = summary["encoders"]["b5"]["score"]["scene|linear"]
    assert score["nll"] > 0.0 and 0.0 <= score["brier"] <= 2.0
    assert "score" not in base["encoders"]["b5"] and not (tmp_path / "base" / "b5.proba.npz").exists()


@pytest.mark.parametrize("save_proba", [False, True])
def test_every_label_draw_trains_on_its_own_images_and_every_encoder_on_the_same(
    save_proba: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Draw ``d`` of a fine-tune rung is the label set its number gives: new for each draw, one for all encoders."""
    script = _load_script("read_adaptation")
    draws = 4
    config = _compose("read_adaptation", ["data=attr_synthetic", "fewshot.ks=[2]", f"fewshot.draws={draws}"])
    labels = np.repeat([0, 1], 20)
    images = torch.arange(40, dtype=torch.float32).reshape(40, 1, 1, 1)  # an image is its own row number
    sub, query = np.r_[0:15, 20:35], np.r_[15:20, 35:40]
    seen: list[tuple[int, list[int], list[int]]] = []

    def record(
        _encoder: object, train: torch.Tensor, truth: torch.Tensor, scored: torch.Tensor, _recipe: object, **how: object
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        seen.append((int(str(how["seed"])), train.flatten().int().tolist(), truth.tolist()))
        pred = np.zeros(len(scored), dtype=int)
        return (pred, np.full((len(scored), 2), 0.5)) if save_proba else pred

    monkeypatch.setattr(script.adaptation, "fine_tune_predict_proba" if save_proba else "fine_tune_predict", record)
    for _ in ("one encoder", "another"):
        ((rung, (rows, _probas)),) = script._fine_tune_rows(
            config, torch.nn.Identity(), images, labels, sub, query, save_proba
        )
        assert rung == "ft2" and rows.shape == (draws, len(query))
    first, second = seen[:draws], seen[draws:]
    assert first == second and [seed for seed, _, _ in first] == list(range(draws))
    assert len({tuple(sorted(train)) for _, train, _ in first}) == draws  # no two draws share a label set
    for seed, train, truth in first:
        assert truth == labels[train].tolist() and sorted(truth) == [0, 0, 1, 1] and set(train) <= set(sub.tolist())
        assert train == adaptation.balanced_indices(labels, sub, 2, seed=seed).tolist()


def test_the_reader_reads_the_class_token_where_it_says_so() -> None:
    """``@cls`` and ``readout=cls`` are the encoder's first token, and ``mean`` is the mean of the others."""
    from cafl4ds.models.vit import TinyViTEncoder  # noqa: PLC0415

    torch.manual_seed(0)
    encoder = TinyViTEncoder(img_size=16, patch_size=8, embed_dim=12, depth=1, num_heads=2).eval()
    images = torch.rand(5, 3, 16, 16)
    with torch.no_grad():
        tokens = encoder.tokens(images)
    cls, mean = tokens[:, 0].numpy(), tokens[:, 1:].mean(dim=1).numpy()
    assert np.abs(cls - mean).max() > 0.1  # the two can be told apart
    script = _load_script("read_adaptation")
    config = _compose("read_adaptation", ["data=attr_synthetic", "device=cpu", "readout=mean", "cls_rungs=true"])
    both = script._frozen_features(config, encoder, images)
    assert set(both) == {"", "@cls"}
    assert np.allclose(both[""], mean, atol=1e-6) and np.allclose(both["@cls"], cls, atol=1e-6)
    config = _compose("read_adaptation", ["data=attr_synthetic", "device=cpu", "readout=cls", "cls_rungs=false"])
    assert np.allclose(script._frozen_features(config, encoder, images)[""], cls, atol=1e-6)
    with torch.no_grad():
        assert np.allclose(script._readout_encoder(config, encoder).embed(images).numpy(), cls, atol=1e-6)


def test_the_canary_logs_continuous_scores_and_reads_at_candidate_blocks(tmp_path: Path) -> None:
    """Live, in the drive: the same accuracies as before, plus log-loss, Brier and per-block reads."""
    drive = [*_DIET, "backbone=je", "max_steps=8", "seeds=[0]"]
    script = _load_script("run_deploy_harness")
    script.run_deploy(_compose("deploy", drive), tmp_path / "base")
    script.run_deploy(_compose("deploy", [*drive, "monitor.continuous=true", "monitor.blocks=[1,2]"]), tmp_path / "new")

    def health(run: str) -> list[dict[str, float]]:
        (log,) = (tmp_path / run).glob("*_live.jsonl")
        return [r for r in map(json.loads, log.read_text().splitlines()) if r["series"] == "health"]

    base, new = health("base"), health("new")
    assert [r["step"] for r in base] == [r["step"] for r in new]
    for old, upgraded in zip(base, new, strict=True):
        for key in ("knn_acc", "linear_acc", *[k for k in old if k.startswith(("knn_acc_", "linear_acc_"))]):
            assert upgraded[key] == pytest.approx(old[key]), key  # the same probes, the same accuracies
    last = new[-1]
    for key in (
        "knn_nll",
        "knn_brier",
        "linear_nll",
        "linear_brier",
        "blk01_knn_acc",
        "blk02_linear_acc",
        "blk02_linear_nll",
        "blk01_knn_brier",
    ):
        assert key in last and np.isfinite(last[key]), key
    assert any(k.startswith("linear_nll_") for k in last)  # per stratum too
    assert "knn_nll" not in base[-1]

    from cafl4ds import reading_protocol  # noqa: PLC0415

    assert reading_protocol.direction("blk06_linear_acc") == -1 and reading_protocol.direction("linear_nll_night") == 1
