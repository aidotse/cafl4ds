"""Tests for the P1.2 readout ladder and adapted-vs-frozen contrast (:mod:`cafl4ds.adaptation`)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from cafl4ds import adaptation
from cafl4ds.adaptation import FineTuneRecipe, HeldOutPool


def _pool(n: int = 12) -> HeldOutPool:
    cats = [{"car": 2, "pedestrian": 1} if i % 3 == 0 else {"car": 1} for i in range(n)]
    return HeldOutPool(
        images=torch.zeros(n, 3, 4, 4),
        scene=torch.arange(n) % 2,
        stratum=torch.arange(n) % 3,
        regime=torch.arange(n) % 4,
        categories=cats,
    )


def test_presence_labels_mark_frames_with_any_box_of_the_category() -> None:
    """Presence labels mark frames with any box of the category."""
    labels = adaptation.task_labels(_pool(), "presence:pedestrian")
    assert labels.tolist() == [1, 0, 0] * 4
    assert adaptation.task_labels(_pool(), "scene").tolist() == [0, 1] * 6


def test_presence_needs_categories_and_unknown_tasks_raise() -> None:
    """Presence needs categories and unknown tasks raise."""
    pool = _pool()
    pool.categories = None
    with pytest.raises(ValueError, match="categories"):
        adaptation.task_labels(pool, "presence:car")
    with pytest.raises(ValueError, match="unknown task"):
        adaptation.task_labels(_pool(), "lane count")


def test_split_pool_is_disjoint_exhaustive_and_seed_fixed() -> None:
    """Split pool is disjoint exhaustive and seed fixed."""
    fit, query = adaptation.split_pool(100, 0.4, seed=3)
    assert fit.size == 40 and query.size == 60
    assert np.intersect1d(fit, query).size == 0
    assert np.array_equal(np.sort(np.concatenate([fit, query])), np.arange(100))
    again, _ = adaptation.split_pool(100, 0.4, seed=3)
    assert np.array_equal(fit, again)
    with pytest.raises(ValueError):
        adaptation.split_pool(10, 1.0, seed=0)


def test_balanced_indices_caps_each_class_within_the_candidates() -> None:
    """Balanced indices caps each class within the candidates."""
    labels = np.array([0] * 10 + [1] * 3)
    candidates = np.arange(1, 13)  # frame 0 is excluded
    keep = adaptation.balanced_indices(labels, candidates, per_class=4, seed=0)
    assert np.isin(keep, candidates).all()
    assert (labels[keep] == 0).sum() == 4 and (labels[keep] == 1).sum() == 3


def test_balanced_accuracy_is_not_inflated_by_the_majority_class() -> None:
    """Balanced accuracy is not inflated by the majority class."""
    labels = np.array([0] * 9 + [1])
    always_zero = (labels == 0).astype(float)  # correct on every 0, wrong on the 1
    assert adaptation.balanced_accuracy(always_zero, labels) == pytest.approx(0.5)


def test_bootstrap_delta_is_zero_and_covers_zero_for_identical_encoders() -> None:
    """Bootstrap delta is zero and covers zero for identical encoders."""
    rng = np.random.default_rng(0)
    labels = rng.integers(0, 3, 600)
    ref = (rng.random(600) < 0.6).astype(float)
    out = adaptation.bootstrap_delta(np.stack([ref] * 5), ref, labels, n_boot=500)
    assert out["delta"] == pytest.approx(0.0)
    assert out["lo"] <= 0.0 <= out["hi"]


def test_bootstrap_delta_recovers_a_clear_gain_with_a_small_p() -> None:
    """Bootstrap delta recovers a clear gain with a small p."""
    rng = np.random.default_rng(1)
    labels = rng.integers(0, 3, 2000)
    ref = (rng.random(2000) < 0.55).astype(float)
    adapted = np.stack([(rng.random(2000) < 0.65).astype(float) for _ in range(5)])
    out = adaptation.bootstrap_delta(adapted, ref, labels, n_boot=1000)
    assert out["delta"] == pytest.approx(0.10, abs=0.03)
    assert out["lo"] > 0.0 and out["p_one_sided"] < 0.01


def test_bootstrap_delta_widens_with_seed_spread() -> None:
    """Seeds that disagree widen the interval: the seed level is resampled, not only the images."""
    rng = np.random.default_rng(2)
    labels = rng.integers(0, 2, 3000)
    ref = (rng.random(3000) < 0.6).astype(float)
    tight = np.stack([(rng.random(3000) < 0.62).astype(float) for _ in range(5)])
    spread = np.stack([(rng.random(3000) < p).astype(float) for p in (0.52, 0.57, 0.62, 0.67, 0.72)])
    w_tight = np.subtract(*[adaptation.bootstrap_delta(tight, ref, labels, n_boot=800)[k] for k in ("hi", "lo")])
    w_spread = np.subtract(*[adaptation.bootstrap_delta(spread, ref, labels, n_boot=800)[k] for k in ("hi", "lo")])
    assert w_spread > 1.5 * w_tight


def test_bootstrap_delta_holds_its_level_under_the_null() -> None:
    """With adapted and reference drawn from one accuracy, a one-sided 5% test rejects about 5% of the time."""
    rng = np.random.default_rng(3)
    rejections = 0
    trials = 200
    for t in range(trials):
        labels = rng.integers(0, 3, 400)
        ref = (rng.random(400) < 0.6).astype(float)
        adapted = np.stack([(rng.random(400) < 0.6).astype(float) for _ in range(5)])
        rejections += adaptation.bootstrap_delta(adapted, ref, labels, n_boot=300, seed=t)["p_one_sided"] <= 0.05
    assert rejections / trials < 0.10


def test_bootstrap_delta_rejects_misaligned_inputs() -> None:
    """Bootstrap delta rejects misaligned inputs."""
    with pytest.raises(ValueError):
        adaptation.bootstrap_delta(np.ones((2, 5)), np.ones(4), np.zeros(5, dtype=int))


def test_holm_steps_down_and_stops_at_the_first_failure() -> None:
    """Holm steps down and stops at the first failure."""
    assert adaptation.holm({"a": 0.01, "b": 0.04}, alpha=0.05) == {"a": True, "b": True}
    assert adaptation.holm({"a": 0.03, "b": 0.04}, alpha=0.05) == {"a": False, "b": False}
    assert adaptation.holm({"a": 0.02, "b": 0.30}, alpha=0.05) == {"a": True, "b": False}


def test_scene_overlap_reads_a_task_the_context_fully_determines() -> None:
    """Scene overlap reads a task the context fully determines."""
    rng = np.random.default_rng(4)
    context = np.stack([rng.integers(0, 3, 300), rng.integers(0, 2, 300)], axis=1)
    labels = (context[:, 0] == 1).astype(int)
    fit, query = adaptation.split_pool(300, 0.5, seed=0)
    assert adaptation.scene_overlap(context, labels, fit, query) == pytest.approx(1.0)
    noise = rng.integers(0, 2, 300)
    assert adaptation.scene_overlap(context, noise, fit, query) < 0.65


class _Embed(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    embed_dim = 4

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 4)

    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        return self.proj(imgs.mean(dim=(2, 3)))


def test_fine_tune_learns_a_separable_task_and_leaves_the_encoder_untouched() -> None:
    """Fine tune learns a separable task and leaves the encoder untouched."""
    torch.manual_seed(0)
    labels = torch.arange(64) % 2
    images = torch.rand(64, 3, 4, 4) * 0.2 + labels[:, None, None, None].float() * 0.8
    encoder = _Embed()
    before = {k: v.clone() for k, v in encoder.state_dict().items()}
    pred = adaptation.fine_tune_predict(
        encoder,
        images[:32],
        labels[:32],
        images[32:],
        FineTuneRecipe(lr=1e-2, steps=60, batch_size=8),
        seed=0,
        device="cpu",
    )
    assert (pred == labels[32:].numpy()).mean() == 1.0
    assert all(torch.equal(v, encoder.state_dict()[k]) for k, v in before.items())


def test_frozen_correctness_returns_per_query_rows_for_both_probes() -> None:
    """Frozen correctness returns per query rows for both probes."""
    rng = np.random.default_rng(5)
    labels = np.repeat([0, 1], 50)
    features = rng.normal(size=(100, 8)).astype(np.float32) + labels[:, None] * 3.0
    fit, query = adaptation.split_pool(100, 0.5, seed=1)
    out = adaptation.frozen_correctness(features, labels, fit, query, knn_k=5)
    assert set(out) == {"knn", "linear"}
    assert out["linear"].shape == (query.size,) and out["linear"].mean() > 0.95


def _c(delta: float, lo: float, hi: float, p: float) -> dict[str, float]:
    return {"delta": delta, "lo": lo, "hi": hi, "p_one_sided": p}


def test_gate_passes_when_the_primary_rung_clears_holm_on_either_task() -> None:
    """One task's primary rung at p 0.01 (≤ 0.025) passes, whatever the other task reads."""
    contrasts = {
        "scene": {"linear": _c(0.04, 0.01, 0.07, 0.01), "knn": _c(-0.05, -0.08, -0.02, 0.99)},
        "presence:truck": {"linear": _c(0.0, -0.02, 0.02, 0.5), "knn": _c(0.0, -0.02, 0.02, 0.5)},
    }
    assert adaptation.gate_verdict(contrasts, "linear")["verdict"] == adaptation.PASS


def test_gate_does_not_pass_a_primary_p_between_the_holm_steps() -> None:
    """P 0.04 on the better task is not enough with two tasks (Holm's first step is 0.025)."""
    contrasts = {"scene": {"linear": _c(0.03, 0.0, 0.06, 0.04)}, "presence:truck": {"linear": _c(0, -0.01, 0.01, 0.5)}}
    assert adaptation.gate_verdict(contrasts, "linear")["verdict"] == adaptation.INCONCLUSIVE


def test_gate_fails_only_when_every_rung_rules_out_a_two_point_gain() -> None:
    """FAIL needs every upper bound below the floor; one rung reaching it leaves the read inconclusive."""
    low = {"ft100": _c(-0.03, -0.05, 0.01, 0.9), "linear": _c(-0.08, -0.1, -0.06, 1.0)}
    assert adaptation.gate_verdict({"scene": low, "presence:truck": low}, "ft100")["verdict"] == adaptation.FAIL
    reaching = {**low, "knn": _c(0.0, -0.02, 0.025, 0.5)}
    assert adaptation.gate_verdict({"scene": low, "presence:truck": reaching}, "ft100")["verdict"] == "INCONCLUSIVE"
    with pytest.raises(ValueError, match="primary rung"):
        adaptation.gate_verdict({"scene": {"knn": _c(0, 0, 0, 0.5)}}, "ft100")


def test_weather_labels_read_the_regime_name_and_mark_other_weathers_unused() -> None:
    """Weather comes off the regime name; overcast etc. are -1 (unused)."""
    pool = _pool(4)
    pool.regime = torch.tensor([0, 1, 2, 3])
    pool.regime_names = {0: "daytime·clear", 1: "night·rainy", 2: "night·snowy", 3: "daytime·overcast"}
    assert adaptation.task_labels(pool, "weather").tolist() == [0, 1, 2, -1]
    assert adaptation.task_indices(pool, "weather", np.arange(4), seed=0).tolist() == [0, 1, 2]


def test_cell_balanced_presence_removes_the_scene_signal() -> None:
    """Within every (scene x stratum) cell the kept frames are half positive, half negative."""
    rng = np.random.default_rng(6)
    n = 600
    scene = torch.from_numpy(rng.integers(0, 3, n))
    stratum = torch.from_numpy(rng.integers(0, 2, n))
    present = rng.random(n) < np.where(scene.numpy() == 0, 0.8, 0.2)  # strongly scene-dependent
    pool = HeldOutPool(
        images=torch.zeros(n, 3, 2, 2),
        scene=scene,
        stratum=stratum,
        regime=torch.zeros(n, dtype=torch.long),
        categories=[{"car": 1} if p else {} for p in present],
    )
    keep = adaptation.task_indices(pool, "presence_cell:car", np.arange(n), seed=0)
    labels = adaptation.task_labels(pool, "presence_cell:car").numpy()
    for cell in {(int(a), int(b)) for a, b in zip(scene[keep], stratum[keep], strict=True)}:
        members = keep[(scene.numpy()[keep] == cell[0]) & (stratum.numpy()[keep] == cell[1])]
        assert labels[members].mean() == 0.5
    context = np.stack([scene.numpy(), stratum.numpy()], axis=1)
    fit, query = keep[::2], keep[1::2]
    assert adaptation.scene_overlap(context, labels, fit, query) < 0.62
    assert adaptation.task_indices(pool, "presence:car", np.arange(n), seed=0).size == n


def test_bootstrap_contrast_resamples_both_arms_seeds() -> None:
    """Two adapted arms: the gain is recovered, and seed spread in either arm widens the interval."""
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 3, 2000)
    base = rng.random(2000)
    first = np.stack([(base < 0.65).astype(float)] * 3)
    second = np.stack([(base < 0.55).astype(float)] * 3)
    out = adaptation.bootstrap_contrast(first, second, labels, n_boot=500)
    assert out["delta"] == pytest.approx(0.10, abs=0.02) and out["p_one_sided"] < 0.01
    assert out["n_seeds_second"] == 3.0
    spread = np.stack([(base < q).astype(float) for q in (0.45, 0.55, 0.65)])
    wide = adaptation.bootstrap_contrast(first, spread, labels, n_boot=500)
    assert wide["delta"] == pytest.approx(out["delta"], abs=0.01)
    assert wide["hi"] - wide["lo"] > 2 * (out["hi"] - out["lo"])
    same = adaptation.bootstrap_contrast(first, first, labels, n_boot=200)
    assert same["delta"] == 0.0 and same["lo"] == 0.0 == same["hi"]
    with pytest.raises(ValueError):
        adaptation.bootstrap_contrast(first, second[:, :10], labels)


class _Blocks(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """Two token-mixing blocks over a 1 + 4 token sequence; ``embed`` pools the last."""

    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([nn.Linear(3, 3), nn.Linear(3, 3)])

    def embed(self, imgs: torch.Tensor) -> torch.Tensor:
        x = imgs.flatten(2).transpose(1, 2)[:, :5, :]  # [B, 5 tokens, 3 channels]
        for block in self.blocks:
            x = block(x)
        return x[:, 1:, :].mean(dim=1)


def test_encode_blocks_pools_each_block_like_the_encoder_and_unhooks() -> None:
    """Block features are the patch-token mean after each block; the last equals ``embed``; hooks are removed."""
    torch.manual_seed(0)
    encoder, images = _Blocks(), torch.rand(10, 3, 4, 4)
    out = adaptation.encode_blocks(encoder, images, "cpu", [1, 2])
    tokens = images.flatten(2).transpose(1, 2)[:, :5, :]
    with torch.no_grad():
        first = encoder.blocks[0](tokens)
    np.testing.assert_allclose(out[1], first[:, 1:, :].mean(dim=1).numpy(), rtol=1e-5)
    np.testing.assert_allclose(out[2], adaptation.encode(encoder, images, "cpu"), rtol=1e-5)
    assert not encoder.blocks[0]._forward_hooks


def _d(delta: float, lo: float, hi: float, p: float) -> dict[str, float]:
    return {"delta": delta, "lo": lo, "hi": hi, "p_one_sided": p}


def test_attribution_verdict_and_the_weakest_claim_over_controls() -> None:
    """Stream-specific on a Holm-cleared task, generic when every bound is below the ceiling, mixed otherwise."""
    specific = adaptation.attribution_verdict({"a": _d(0.03, 0.01, 0.05, 0.004), "b": _d(0.0, -0.02, 0.02, 0.5)})
    generic = adaptation.attribution_verdict({"a": _d(-0.01, -0.03, 0.009, 0.8), "b": _d(0.0, -0.02, 0.005, 0.5)})
    mixed = adaptation.attribution_verdict({"a": _d(0.01, -0.01, 0.03, 0.04), "b": _d(0.0, -0.02, 0.005, 0.5)})
    assert [specific["verdict"], generic["verdict"], mixed["verdict"]] == ["STREAM-SPECIFIC", "GENERIC", "MIXED"]
    assert adaptation.weakest_attribution(["STREAM-SPECIFIC", "MIXED"]) == "MIXED"
    assert adaptation.weakest_attribution(["STREAM-SPECIFIC", "GENERIC"]) == "GENERIC"
    assert adaptation.weakest_attribution(["STREAM-SPECIFIC", "STREAM-SPECIFIC"]) == "STREAM-SPECIFIC"


# ---- P1.2 audit remediations (docs/experiments/audits/P1.2.md: A3, A5) ----


def _draw_arms(
    shared: bool, spread: float = 0.15, n: int = 600, seeds: int = 4, draws: int = 5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-draw correctness ``[S, D, N]`` and a reference ``[D, N]``, each draw shifting accuracy by an offset.

    Each image's difficulty is fixed across draws, so a draw differs only by its offset. With ``shared`` both arms
    take the same offset per draw (paired, it cancels in Δ); otherwise the reference's offsets run the other way.
    """
    rng = np.random.default_rng(11)
    labels = rng.integers(0, 2, n)
    arm_offset = np.linspace(-spread, spread, draws)
    ref_offset = arm_offset if shared else arm_offset[::-1]
    adapted = (rng.random((seeds, 1, n)) < 0.65 + arm_offset[None, :, None]).astype(float)
    reference = (rng.random((1, n)) < 0.6 + ref_offset[:, None]).astype(float)
    return adapted, reference, labels


def test_bootstrap_delta_without_a_draws_axis_is_unchanged() -> None:
    """The draw-free path keeps its RNG consumption: P1.2's reports reproduce bit for bit (values pinned)."""
    rng = np.random.default_rng(7)
    labels = rng.integers(0, 3, 200)
    adapted = (rng.random((4, 200)) < 0.7).astype(float)
    reference = (rng.random(200) < 0.6).astype(float)
    result = adaptation.bootstrap_delta(adapted, reference, labels, n_boot=500, seed=3)
    assert result == {
        "delta": 0.0784741759875569,
        "lo": -0.003644346565566399,
        "hi": 0.16557076871611878,
        "p_one_sided": 0.031936127744510975,
        "n_seeds": 4.0,
        "n_images": 200.0,
    }
    second = (rng.random((3, 200)) < 0.65).astype(float)
    contrast = adaptation.bootstrap_contrast(adapted, second, labels, n_boot=500, seed=3)
    assert (contrast["lo"], contrast["hi"]) == (-0.00749071246673833, 0.13615748444612177)


def test_bootstrap_delta_draw_level_widens_the_interval_when_draws_disagree() -> None:
    """Per draw, the interval counts the label-draw noise the draw-averaged one conditions away."""
    adapted, reference, labels = _draw_arms(shared=False)
    averaged = adaptation.bootstrap_delta(adapted.mean(axis=1), reference.mean(axis=0), labels, n_boot=2000)
    per_draw = adaptation.bootstrap_delta(adapted, reference, labels, n_boot=2000)
    assert per_draw["delta"] == pytest.approx(averaged["delta"])  # the point estimate is the same
    assert per_draw["n_draws"] == 5.0 and per_draw["n_seeds"] == 4.0
    assert per_draw["hi"] - per_draw["lo"] > 1.5 * (averaged["hi"] - averaged["lo"])
    same = adaptation.bootstrap_delta(adapted, reference[None], labels, n_boot=2000)  # [1, D, N] reads as [D, N]
    assert same == per_draw


def test_bootstrap_delta_pairs_the_draws_across_the_two_arms() -> None:
    """A draw effect shared by both arms cancels in Δ: resampled paired, it barely widens the interval."""
    adapted, reference, labels = _draw_arms(shared=True)
    averaged = adaptation.bootstrap_delta(adapted.mean(axis=1), reference.mean(axis=0), labels, n_boot=2000)
    per_draw = adaptation.bootstrap_delta(adapted, reference, labels, n_boot=2000)
    assert per_draw["hi"] - per_draw["lo"] < 1.25 * (averaged["hi"] - averaged["lo"])
    with pytest.raises(ValueError, match="pair"):
        adaptation.bootstrap_delta(adapted, reference[:3], labels)


def _reference_draw_aware(arm: np.ndarray, ref: np.ndarray, lab: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """The audit's reference scheme (docs/experiments/phase1/artifacts/P1.2.1/draws.py, ``draw_aware``), verbatim."""
    rng = np.random.default_rng(seed)
    d = arm.shape[1]
    classes = np.unique(lab)
    w = np.zeros((n_boot, lab.size))
    for c in classes:
        mem = np.flatnonzero(lab == c)
        w[:, mem] = rng.multinomial(mem.size, np.full(mem.size, 1 / mem.size), size=n_boot) / mem.size / classes.size
    draws = rng.integers(0, d, (n_boot, d))

    def resampled(x: np.ndarray) -> np.ndarray:
        s = x.shape[0]
        rec = np.einsum("bn,sdn->bsd", w, x)
        seeds = rng.integers(0, s, (n_boot, s))
        r = np.take_along_axis(rec, seeds[:, :, None].repeat(d, 2), 1)
        return np.take_along_axis(r, draws[:, None, :].repeat(s, 1), 2).mean((1, 2))

    return resampled(arm) - resampled(ref)


def test_the_draw_level_matches_the_audits_reference_scheme() -> None:
    """Images within class (shared), seeds per arm, draws paired: the same resamples as the audit's re-scoring."""
    adapted, reference, labels = _draw_arms(shared=False, n=300)
    expected = _reference_draw_aware(adapted, reference[None], labels, 1000, seed=5)
    got = adaptation.bootstrap_delta(adapted, reference, labels, n_boot=1000, seed=5)
    assert (got["lo"], got["hi"]) == pytest.approx(tuple(np.quantile(expected, [0.025, 0.975])), abs=1e-12)
    second = adapted[:3, :, ::-1].copy()
    expected = _reference_draw_aware(adapted, second, labels, 1000, seed=5)
    got = adaptation.bootstrap_contrast(adapted, second, labels, n_boot=1000, seed=5)
    assert (got["lo"], got["hi"]) == pytest.approx(tuple(np.quantile(expected, [0.025, 0.975])), abs=1e-12)
    assert got["n_seeds"] == 4.0 and got["n_seeds_second"] == 3.0 and got["n_draws"] == 5.0


class _Tokens(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """A per-patch encoder: 2 x 2 patches of a 4 x 4 image, each patch's mean colour projected; a zero ``cls``."""

    embed_dim = 4

    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Linear(3, 4)

    def tokens(self, imgs: torch.Tensor) -> torch.Tensor:
        patches = imgs.unfold(2, 2, 2).unfold(3, 2, 2).mean(dim=(-1, -2)).flatten(2).transpose(1, 2)  # [B, 4, 3]
        out = self.proj(patches)
        return torch.cat([torch.zeros_like(out[:, :1]), out], dim=1)


def test_patch_fine_tune_trains_an_encoder_that_arrives_frozen() -> None:
    """A frozen encoder (DINO's teacher) is still fine-tuned in the per-patch path; the original stays frozen."""
    torch.manual_seed(0)
    images = torch.rand(32, 3, 4, 4)
    labels = (images.unfold(2, 2, 2).unfold(3, 2, 2).mean(dim=(1, -1, -2)).flatten(1) > 0.5).long()  # [32, 4]
    encoder = _Tokens().requires_grad_(False)
    before = {k: v.clone() for k, v in encoder.state_dict().items()}

    def predict(lr: float) -> np.ndarray:  # the head frozen at its seeded init: only the encoder can move
        recipe = FineTuneRecipe(lr=lr, head_lr_mult=0.0, weight_decay=0.0, steps=20, batch_size=8)
        return adaptation.fine_tune_patch_predict(
            encoder, images[:16], labels[:16], images[16:], recipe, seed=0, device="cpu"
        )

    assert not np.array_equal(predict(0.5), predict(0.0))
    assert all(torch.equal(v, encoder.state_dict()[k]) for k, v in before.items())
    assert not any(p.requires_grad for p in encoder.parameters())


def test_fine_tune_can_leave_the_global_rng_as_it_found_it() -> None:
    """``isolate_rng`` gives the same predictions without reseeding the caller's RNG (as run, it reseeds it)."""
    torch.manual_seed(0)
    labels = torch.arange(32) % 2
    images = torch.rand(32, 3, 4, 4) * 0.2 + labels[:, None, None, None].float() * 0.8
    patch_labels = torch.zeros(16, 4, dtype=torch.long)
    patch_labels[::2] = 1
    recipe = FineTuneRecipe(lr=1e-2, steps=5, batch_size=8)
    encoder, tokens = _Embed(), _Tokens()
    torch.manual_seed(123)
    state = torch.get_rng_state()
    isolated = adaptation.fine_tune_predict(
        encoder, images[:16], labels[:16], images[16:], recipe, seed=0, device="cpu", isolate_rng=True
    )
    adaptation.fine_tune_patch_predict(
        tokens, images[:16], patch_labels, images[16:], recipe, seed=0, device="cpu", isolate_rng=True
    )
    assert torch.equal(torch.get_rng_state(), state)
    as_run = adaptation.fine_tune_predict(encoder, images[:16], labels[:16], images[16:], recipe, seed=0, device="cpu")
    assert not torch.equal(torch.get_rng_state(), state)
    np.testing.assert_array_equal(isolated, as_run)


def test_the_claim_tables_reproduce_the_recorded_claims() -> None:
    """P1.2.4's table (attribution x floor test) and P1.2.5's (gate x breadth), on the reads their docs record."""
    claim = adaptation.floor_claim
    assert claim("STREAM-SPECIFIC", True) == "Strong"  # P1.2.4; and P1.2.1's recipe floor-tested post hoc
    assert claim("MIXED", True) == "Qualified"  # P1.2.4: a seed-only Places365 read would drop it to Qualified
    assert claim("GENERIC", True) == "Qualified"
    assert claim("STREAM-SPECIFIC", False) == "Qualified"
    assert claim("GENERIC", False) == "Weak"
    assert claim("MIXED", False) is None  # the table has no row for it (recorded in P1.2.4's design)
    with pytest.raises(ValueError):
        claim("PASS", True)
    # P1.2.5, Part A: DINO-init DINO INCONCLUSIVE, DINO-init SimSiam PASS with 1 of 4 panel gains
    part_a = {"dino_dino": ("INCONCLUSIVE", 0, 4), "dino_simsiam": ("PASS", 1, 4)}
    assert adaptation.breadth_claim(part_a) == {"level": "Qualified", "backbone": "dino_simsiam"}
    # Part G at 9e-5: PASS, 0 of 4 by the bootstrap -> Qualified; the seed-level 3 of 4 alone would read Strong
    assert adaptation.breadth_claim({"dino_simsiam": ("PASS", 0, 4)})["level"] == "Qualified"
    assert adaptation.breadth_claim({"dino_simsiam": ("PASS", 3, 4)})["level"] == "Strong"
    assert adaptation.breadth_claim({"a": ("PASS", 2, 4)})["level"] == "Qualified"  # half is not most
    assert adaptation.breadth_claim({"a": ("FAIL", 4, 4), "b": ("INCONCLUSIVE", 4, 4)}) == {
        "level": "Weak",
        "backbone": None,
    }
