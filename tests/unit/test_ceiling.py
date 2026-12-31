"""The tuned ceiling (P1.3): early stopping on reserved frames, and the room above the best frozen read."""

from __future__ import annotations

import importlib.util
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from cafl4ds import adaptation
from cafl4ds.adaptation import FineTuneRecipe, KeepBest, StrengthRule
from cafl4ds.models.vit import TinyViTEncoder

_REPO_ROOT = Path(__file__).resolve().parents[2]


def _reader() -> ModuleType:
    spec = importlib.util.spec_from_file_location("_script_ceiling", _REPO_ROOT / "scripts" / "read_adaptation.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(overrides: list[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_REPO_ROOT / "cafl4ds" / "configs")):
        return compose(config_name="read_adaptation", overrides=overrides)


def _task(n: int, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Images whose class is their brightness, under noise."""
    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(n) % 2
    return (0.35 + 0.3 * labels[:, None, None, None] + 0.1 * torch.randn(n, 3, 16, 16, generator=generator)), labels


def _vit() -> TinyViTEncoder:
    torch.manual_seed(0)
    return TinyViTEncoder(img_size=16, patch_size=8, embed_dim=12, depth=2, num_heads=2)


def test_the_kept_step_is_the_reserved_frames_best_and_makes_the_prediction() -> None:
    """The run predicts with the kept step's weights: the same as a run whose schedule is cut at that step."""
    (x, y), (xv, yv), (xq, _) = _task(24, 1), _task(20, 2), _task(40, 3)
    recipe = FineTuneRecipe(lr=3e-3, steps=9, batch_size=8)
    keep = KeepBest(xv, yv.numpy(), every=2)
    pred = adaptation.fine_tune_keep_best(_vit(), x, y, xq, recipe, keep, seed=0, device="cpu")
    assert list(keep.curve) == [2, 4, 6, 8, 9]  # the last step is scored too
    assert keep.curve[keep.best_step] == max(keep.curve.values())
    assert keep.best_step == min(s for s, v in keep.curve.items() if v == max(keep.curve.values()))

    class _Snap(KeepBest):
        def look(self, model: torch.nn.Module, step: int, device: str) -> None:
            """Keep the step under test, whatever it scores."""
            if step == keep.best_step:
                super().look(model, step, device)

    snap = _Snap(xv, yv.numpy(), every=1)
    again = adaptation.fine_tune_keep_best(_vit(), x, y, xq, recipe, snap, seed=0, device="cpu")
    np.testing.assert_array_equal(pred, again)


def test_a_worse_later_step_is_not_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """With reserved scores that peak early, the early weights predict, not the last ones."""
    (x, y), (xq, _) = _task(24, 1), _task(200, 3)
    recipe = FineTuneRecipe(lr=1e-2, steps=6, batch_size=8)
    scores = iter([0.9, 0.5, 0.5])
    monkeypatch.setattr(adaptation, "balanced_accuracy", lambda *_: next(scores))
    seen: list[dict[str, torch.Tensor]] = []
    restore = KeepBest.restore

    def spy(self: KeepBest, model: torch.nn.Module) -> None:
        last = {k: v.clone() for k, v in model.state_dict().items()}
        restore(self, model)
        seen.extend([last, {k: v.clone() for k, v in model.state_dict().items()}])

    monkeypatch.setattr(KeepBest, "restore", spy)
    keep = KeepBest(x, y.numpy(), every=2)
    adaptation.fine_tune_keep_best(_vit(), x, y, xq, recipe, keep, seed=0, device="cpu")
    assert keep.best_step == 2
    assert not torch.equal(seen[0]["head.weight"], seen[1]["head.weight"])  # not the last step's weights


def test_keeping_the_last_step_equals_the_plain_fine_tune() -> None:
    """Scoring reserved frames along the way changes no draw and no weight."""
    (x, y), (xq, _) = _task(24, 1), _task(40, 3)
    recipe = FineTuneRecipe(lr=3e-3, steps=5, batch_size=8)

    class _Last(KeepBest):
        def look(self, model: torch.nn.Module, step: int, device: str) -> None:
            """Score as usual, then keep the newest step."""
            super().look(model, step, device)
            self._state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    kept = adaptation.fine_tune_keep_best(_vit(), x, y, xq, recipe, _Last(x, y.numpy(), every=1), seed=0, device="cpu")
    plain = adaptation.fine_tune_predict(_vit(), x, y, xq, recipe, seed=0, device="cpu", isolate_rng=True)
    np.testing.assert_array_equal(kept, plain)


def test_the_frozen_readout_is_chosen_without_the_query() -> None:
    """The readout that separates the fit frames wins, though the other one would score higher on the query."""
    rng = np.random.default_rng(0)
    labels = np.arange(120) % 2
    fit, query = np.arange(80), np.arange(80, 120)
    good_fit, good_query = rng.normal(size=(120, 4)), rng.normal(size=(120, 4))
    good_fit[fit, 0] += 4.0 * labels[fit]
    good_query[query, 0] += 4.0 * labels[query]
    at, rows, correct = _reader()._best_frozen(
        {"": good_fit, "@cls": good_query}, labels, [fit], query, StrengthRule((0.01, 1.0), 3, 1)
    )
    assert at == "output" and rows["output"]["cv"] > rows["@cls"]["cv"]
    assert correct.shape == (40,) and adaptation.balanced_accuracy(correct, labels[query]) == rows["output"]["query"]


def test_the_ceiling_mode_reports_room_and_uses_no_query_frame_to_choose(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """End to end on the synthetic source: reserved, training and query frames are disjoint, and room adds up."""
    reader = _reader()
    calls: list[tuple[int, int, int]] = []
    real = adaptation.fine_tune_keep_best

    def watched(
        encoder: torch.nn.Module,
        train: torch.Tensor,
        y: torch.Tensor,
        query: torch.Tensor,
        recipe: FineTuneRecipe,
        keep: KeepBest,
        **kw: object,
    ) -> np.ndarray:
        rows = [{t.numpy().tobytes() for t in part} for part in (train, keep.images, query)]
        assert not rows[0] & rows[1] and not rows[1] & rows[2] and not rows[0] & rows[2]
        calls.append((len(train), len(keep.images), len(query)))
        return real(encoder, train, y, query, recipe, keep, seed=int(str(kw["seed"])), device=str(kw["device"]))

    monkeypatch.setattr(adaptation, "fine_tune_keep_best", watched)
    config = _compose(
        [
            "mode=ceiling",
            "tasks=[scene]",
            "threads=1",
            "readout=mean",
            "cls_rungs=true",
            "blocks=[1,2]",
            "block_readouts=[mean,cls]",
            "probe_per_class=12",
            "probe_strength.candidates=[0.01,1.0]",
            "probe_strength.n_folds=2",
            "ceiling.lr_grid=[1e-4,1e-3]",
            "ceiling.per_class=16",
            "ceiling.val_per_class=4",
            "ceiling.steps=4",
            "ceiling.eval_every=2",
        ]
    )
    report = reader.run(config, tmp_path)
    row = report["tasks"]["scene"]
    assert len(calls) == 2 and set(row["fine_tunes"]) == {"0.0001", "0.001"}
    tuned = {float(k): max(v["reserved"].values()) for k, v in row["fine_tunes"].items()}
    assert tuned[row["best_lr"]] == max(tuned.values())
    assert row["room"] == pytest.approx(row["scores"]["ceiling"] - row["scores"]["frozen"])
    assert {"output", "@cls", "@block01", "@cls@block02"} <= set(row["frozen_reads"]["frozen"])
    saved = np.load(tmp_path / "scene.npz")
    hits = saved[f"ceiling|{row['best_lr']}"]
    assert adaptation.balanced_accuracy(hits, saved["labels"]) == pytest.approx(row["scores"]["ceiling"])
    assert json.loads((tmp_path / "ceiling.json").read_text())["tasks"]["scene"]["n_query"] == calls[0][2]
    assert any(k.startswith("time of day") for k in row["groups"])


def test_the_ceiling_mode_runs_without_blocks_and_balances_the_frozen_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No inner layer asked for, none read; the frozen probe at the ceiling's labels sees each class alike."""
    reader = _reader()
    seen: list[np.ndarray] = []
    real = reader._best_frozen

    def watched(
        features: dict[str, np.ndarray],
        labels: np.ndarray,
        fits: list[np.ndarray],
        query: np.ndarray,
        rule: StrengthRule,
    ) -> tuple[str, dict[str, Any], np.ndarray]:
        seen.append(np.unique(labels[fits[0]], return_counts=True)[1])
        out: tuple[str, dict[str, Any], np.ndarray] = real(features, labels, fits, query, rule)
        return out

    monkeypatch.setattr(reader, "_best_frozen", watched)
    skewed = adaptation.balanced_indices

    def uneven(labels: np.ndarray, candidates: np.ndarray, per_class: int, seed: int) -> np.ndarray:
        """The ceiling's training set loses half of class 0."""
        rows = skewed(labels, candidates, per_class, seed)
        zero = rows[labels[rows] == 0]
        return np.setdiff1d(rows, zero[: zero.size // 2]) if per_class == 16 else rows

    monkeypatch.setattr(adaptation, "balanced_indices", uneven)
    options = [
        "mode=ceiling",
        "tasks=[scene]",
        "threads=1",
        "readout=mean",
        "probe_per_class=12",
        "ceiling.lr_grid=[1e-3]",
    ]
    options += ["probe_strength.candidates=[0.01,1.0]", "probe_strength.n_folds=2", "ceiling.per_class=16"]
    options += ["ceiling.val_per_class=4", "ceiling.steps=2", "ceiling.eval_every=2"]
    row = reader.run(_compose(options), tmp_path)["tasks"]["scene"]
    assert set(row["frozen_reads"]["frozen"]) == {"output"}
    assert len(set(row["train_per_class"].values())) > 1  # the training set is skewed ...
    assert len(seen) == 2 and np.unique(seen[1]).size == 1  # ... and the frozen fit is not


def test_the_ceiling_mode_checks_its_probe_fits_before_any_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Too few probe fits for the rule are refused before a fine-tune runs; the rule's own count is the one used."""
    reader = _reader()
    trained: list[int] = []
    used: list[int] = []
    real_tune, real_choose = adaptation.fine_tune_keep_best, adaptation.choose_strength

    def tune(*args: object, **kw: object) -> np.ndarray:
        trained.append(1)
        return cast(Callable[..., np.ndarray], real_tune)(*args, **kw)

    def choose(
        features: np.ndarray, labels: np.ndarray, fits: list[np.ndarray], seeds: list[int], rule: StrengthRule
    ) -> dict[str, Any]:
        used.append(rule.n_fits)
        return real_choose(features, labels, fits, seeds, rule)

    monkeypatch.setattr(adaptation, "fine_tune_keep_best", tune)
    monkeypatch.setattr(adaptation, "choose_strength", choose)
    options = ["mode=ceiling", "tasks=[scene]", "threads=1", "readout=mean", "probe_per_class=12"]
    options += ["probe_strength.candidates=[0.01,1.0]", "probe_strength.n_folds=2", "ceiling.lr_grid=[1e-3]"]
    options += ["ceiling.per_class=16", "ceiling.val_per_class=4", "ceiling.steps=2", "ceiling.eval_every=2"]
    with pytest.raises(ValueError, match="ceiling.n_fits"):
        reader.run(_compose([*options, "ceiling.n_fits=2"]), tmp_path)
    assert not trained
    reader.run(_compose([*options, "ceiling.n_fits=2", "probe_strength.n_fits=2"]), tmp_path)
    assert trained and used == [2, 1]  # the referee's label budget, then the single fit at the ceiling's labels
