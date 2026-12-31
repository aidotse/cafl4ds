"""P1.3.1's rule for the linear probe's strength: chosen inside the fit frames, and off by default."""

from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cafl4ds import adaptation
from cafl4ds.adaptation import StrengthRule

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "cafl4ds" / "configs"
_CANDIDATES = (1e-3, 1e-2, 1e-1, 1.0)


def _reader() -> ModuleType:
    path = _REPO_ROOT / "scripts" / "read_adaptation.py"
    spec = importlib.util.spec_from_file_location("_script_read_adaptation", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(overrides: list[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        return compose(config_name="read_adaptation", overrides=overrides)


def _noisy(n: int = 150, d: int = 60, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Three weakly separated classes in many noise features of unequal scale: a probe that is free overfits."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 3
    x = rng.normal(size=(n, d))
    x[:, :3] += 1.2 * np.eye(3)[labels]
    return (x * rng.uniform(0.1, 10.0, size=d)).astype(np.float32), labels


def _scripted(scores: dict[float, float], monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the probe by one whose accuracy depends on C alone."""

    def linear(
        _x: np.ndarray, labels: np.ndarray, _fit: np.ndarray, query: np.ndarray, strength: float = 1.0
    ) -> np.ndarray:
        out = np.zeros(query.size, dtype=np.float32)
        for c in np.unique(labels[query]):
            members = np.flatnonzero(labels[query] == c)
            out[members[: round(scores[strength] * members.size)]] = 1.0
        return out

    monkeypatch.setattr(adaptation, "linear_correctness", linear)


def test_the_default_reads_every_linear_rung_at_c_one(tmp_path: Path) -> None:
    """With nothing asked, the reader's linear rung equals a plain C = 1 logistic regression written out here."""
    diet = [
        "data=attr_synthetic",
        "img_size=16",
        "data.long_tail=false",
        "data.noise=3.0",
    ]  # noisy: not every frame is right
    config = _compose([*diet, "probe_per_class=6", "threads=1"])
    reader = _reader()
    summary = reader.run(config, tmp_path / "read")
    saved = np.load(tmp_path / "read" / "b5.npz")["scene|linear"]
    torch.manual_seed(int(config.seed))  # the run's own order of draws, so the same random encoder
    pool, fit, query = reader.build_pool(config)
    labels = pool.scene.numpy()
    x = adaptation.encode(reader.load_encoder(config, {"kind": "pretrained"}), pool.images, "cpu")
    sub = adaptation.balanced_indices(labels, fit, 6, 0)
    mean, std = x[sub].mean(axis=0, keepdims=True), x[sub].std(axis=0, keepdims=True)
    std[std == 0] = 1.0
    probe = LogisticRegression(max_iter=1000, C=1.0).fit((x[sub] - mean) / std, labels[sub])
    expected = (probe.predict((x[query] - mean) / std) == labels[query]).astype(np.float32)
    assert np.array_equal(saved, expected[None]) and 0 < expected.mean() < 1
    assert "probe_strength" not in summary["encoders"]["b5"]


def test_no_query_frame_can_move_the_chosen_strength() -> None:
    """Replacing every frame outside the probe fits, features and labels alike, changes nothing in the choice."""
    x, y = _noisy()
    fits = [adaptation.balanced_indices(y, np.arange(100), 25, seed) for seed in range(3)]
    rule = StrengthRule(_CANDIDATES)
    before = adaptation.choose_strength(x, y, fits, range(3), rule)
    used = np.unique(np.concatenate(fits))
    other = np.setdiff1d(np.arange(150), used)
    x2, y2 = x.copy(), y.copy()
    x2[other] = 1e3 * np.random.default_rng(9).normal(size=(other.size, x.shape[1]))
    y2[other] = (y2[other] + 1) % 3
    assert adaptation.choose_strength(x2, y2, fits, range(3), rule) == before
    x3 = x.copy()
    x3[used] = x3[used][::-1]  # the check can fail: the fit frames themselves do matter
    assert adaptation.choose_strength(x3, y, fits, range(3), rule)["cv"] != before["cv"]


def test_the_choice_matches_a_pipeline_that_standardizes_each_fold_on_its_own_training_part() -> None:
    """The scores equal an independent cross-validation whose scaler is refitted per fold, and not a leaking one."""
    x, y = _noisy(n=60, d=40)
    x[7] *= 40.0  # one extreme frame: whether it enters a fold's scaler is visible in the scores
    fits = [np.sort(np.random.default_rng(s).permutation(60)[:45]) for s in range(3)]
    rule = StrengthRule(_CANDIDATES, n_folds=4)
    got = adaptation.choose_strength(x, y, fits, range(3), rule)

    def cross_validate(inside: bool) -> np.ndarray:
        out = np.zeros((3, 4, len(_CANDIDATES)))
        for i, rows in enumerate(fits):
            xs, ys = x[rows], y[rows]
            xs = xs if inside else StandardScaler().fit_transform(xs)
            for j, (train, held) in enumerate(StratifiedKFold(4, shuffle=True, random_state=i).split(xs, ys)):
                for k, c in enumerate(_CANDIDATES):
                    head = LogisticRegression(max_iter=1000, C=c)
                    model = make_pipeline(StandardScaler(), head) if inside else head
                    pred = model.fit(xs[train], ys[train]).predict(xs[held])
                    out[i, j, k] = np.mean([(pred[ys[held] == c_] == c_).mean() for c_ in np.unique(ys[held])])
        return out.mean(axis=(0, 1))

    expected = cross_validate(inside=True)
    assert np.allclose(got["cv"], expected) and got["C"] == _CANDIDATES[int(np.argmax(expected))]
    assert not np.allclose(expected, cross_validate(inside=False))


def test_a_tie_goes_to_the_smaller_strength(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two candidates share the best score: the smaller wins, whatever order they are listed in."""
    x, y = _noisy()
    _scripted({1e-3: 0.4, 1e-2: 0.8, 1e-1: 0.8, 1.0: 0.6}, monkeypatch)
    fits = [np.arange(150)] * 3
    for listed in (_CANDIDATES, _CANDIDATES[::-1]):
        choice = adaptation.choose_strength(x, y, fits, range(3), StrengthRule(listed))
        assert choice["C"] == 1e-2 and choice["edge"] is None


@pytest.mark.parametrize(
    ("best", "edge"), [(1e-3, "lowest"), (1e-2, None), (1e-1, None), (1.0, "highest")], ids=["low", "a", "b", "high"]
)
def test_an_end_candidate_is_flagged(best: float, edge: str | None, monkeypatch: pytest.MonkeyPatch) -> None:
    """The read says so when the lowest or the highest candidate wins, and only then."""
    x, y = _noisy()
    _scripted({c: 0.8 if c == best else 0.4 for c in _CANDIDATES}, monkeypatch)
    choice = adaptation.choose_strength(x, y, [np.arange(150)] * 3, range(3), StrengthRule(_CANDIDATES))
    assert (choice["C"], choice["edge"]) == (best, edge)


def test_the_choice_averages_the_first_fits_only_and_refuses_too_few() -> None:
    """The fourth fit is not read, and two fits are not enough for a rule that averages three."""
    x, y = _noisy()
    fits = [adaptation.balanced_indices(y, np.arange(150), 25, seed) for seed in range(4)]
    rule = StrengthRule(_CANDIDATES)
    three = adaptation.choose_strength(x, y, fits[:3], range(3), rule)
    assert adaptation.choose_strength(x, y, [*fits[:3], fits[3][:9]], range(4), rule) == three
    with pytest.raises(ValueError, match="averages 3 probe fits"):
        adaptation.choose_strength(x, y, fits[:2], range(2), rule)
    with pytest.raises(ValueError, match="positive candidates"):
        StrengthRule(())


def test_a_frames_patches_never_sit_on_both_sides_of_a_fold(monkeypatch: pytest.MonkeyPatch) -> None:
    """Per patch, the held-out fold's frames are all unseen: a frame's patches are alike."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 2, size=(20, 9))
    tokens = np.repeat(np.arange(20, dtype=np.float32)[:, None, None], 9, axis=1) + 0.0 * labels[..., None]
    seen = []

    def spy(x: np.ndarray, y: np.ndarray, fit: np.ndarray, query: np.ndarray, _c: float = 1.0) -> np.ndarray:
        seen.append((set(x[fit, 0].tolist()), set(x[query, 0].tolist())))  # the feature is the frame's own number
        return np.ones(query.size, dtype=np.float32) * (y[query] >= 0)

    monkeypatch.setattr(adaptation, "linear_correctness", spy)
    adaptation.choose_patch_strength(tokens, labels, np.arange(15), 40, range(3), StrengthRule((0.1, 1.0)))
    assert len(seen) == 3 * 5 * 2 and all(not train & held for train, held in seen)
    assert all(max(train | held) < 15 for train, held in seen)  # and no query frame is touched


def test_the_reader_tunes_every_linear_rung_and_saves_the_choice(tmp_path: Path) -> None:
    """End to end: one C per task, readout and layer, used for every fit; the other rungs read as before."""
    base = [
        "data=attr_synthetic",
        "img_size=16",
        "data.long_tail=false",
        "data.geometry=true",
        "data.drivable_grid=2",
        'tasks=[scene,"large_cell:car,bus:0.02",drivable]',
        "probe_per_class=12",
        "threads=1",
        "knn_k=3",
        "readout=mean",
        "cls_rungs=true",
        "blocks=[1]",
        "patch.fit_frames=12",
        "patch.per_class=30",
        "patch.query_frames=10",
        "pool.fit_seeds=[0,1,2,3]",
    ]
    reader = _reader()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # few frames per class and fold on the synthetic source
        fixed = reader.run(_compose(base), tmp_path / "fixed")
        tuned = reader.run(_compose([*base, "probe_strength.rule=cv"]), tmp_path / "tuned")
    choices: dict[str, Any] = tuned["encoders"]["b5"]["probe_strength"]
    linear = {k for k in tuned["encoders"]["b5"]["bacc"] if k.split("|")[1].startswith("linear")}
    assert linear == set(choices) and {"scene|linear@cls", "scene|linear@block01", "drivable|linear"} <= linear
    assert all(c["C"] in StrengthRule().candidates and len(c["cv"]) == 9 for c in choices.values())
    old, new = np.load(tmp_path / "fixed" / "b5.npz"), np.load(tmp_path / "tuned" / "b5.npz")
    assert set(old.files) == set(new.files) and all(np.array_equal(old[k], new[k]) for k in set(old.files) - linear)
    assert all(new[k].shape == old[k].shape and new[k].shape[0] == 4 for k in linear)  # one row per fit
    assert any(not np.array_equal(old[k], new[k]) for k in linear)
    assert "probe_strength" not in fixed["encoders"]["b5"]
    with pytest.raises(ValueError, match="averages 3 probe fits"):
        reader.run(_compose([*base[:-1], "probe_strength.rule=cv"]), tmp_path / "one_fit")
    with pytest.raises(ValueError, match="fixed C"):
        reader.run(_compose([*base, "mode=screen", "probe_strength.rule=cv"]), tmp_path / "screen")
    with pytest.raises(ValueError, match=r"probe_strength\.rule"):
        reader.run(_compose([*base, "probe_strength.rule=best"]), tmp_path / "unknown")
