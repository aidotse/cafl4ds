"""P1.3.0 — VICReg, as terms on every arm's objective and as the whole objective."""

from __future__ import annotations

import copy
import importlib.util
import json
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from cafl4ds import optim_groups, warmup
from cafl4ds.data.clips import SyntheticClipSource
from cafl4ds.data.streams import StreamBatch
from cafl4ds.data.video_stream import VideoBatch, VideoStream, fit
from cafl4ds.leg_checkpoints import AveragingStream
from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import DINO, build_dino
from cafl4ds.ssl.factory import build_mae, build_simsiam, build_vicreg
from cafl4ds.ssl.vicreg import NeighbourFeed, VICReg, begin_drive
from cafl4ds.ssl.vicreg_terms import VICRegTerms, covariance_term, isolated_rng, spread, variance_term

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "cafl4ds" / "configs"
_SHAPE = (3, 16, 16)


@pytest.fixture(autouse=True)
def _seeded() -> None:
    """Every test builds its models from the same seed, whatever ran before it."""
    torch.manual_seed(0)


def _encoder() -> TinyViTEncoder:
    return TinyViTEncoder(img_size=16, patch_size=8, embed_dim=32, depth=2, num_heads=2)


def _images(n: int = 256, seed: int = 0) -> torch.Tensor:
    """Smooth random images on the uint8 grid, as decoded frames are."""
    coarse = torch.rand(n, 3, 4, 4, generator=torch.Generator().manual_seed(seed))
    return (F.interpolate(coarse, size=16, mode="bilinear") * 255).round() / 255


def _dino(**options: Any) -> DINO:  # noqa: ANN401 - build_dino's options
    shape: dict[str, Any] = {
        "out_dim": 32,
        "hidden_dim": 16,
        "bottleneck_dim": 8,
        "global_size": 16,
        "local_size": 8,
        "n_local": 2,
    }
    return build_dino(_encoder(), **{**shape, **options})


def _vicreg(terms: VICRegTerms | None = None, **options: Any) -> VICReg:  # noqa: ANN401 - build_vicreg's options
    shape: dict[str, Any] = {"proj_hidden": 48, "proj_dim": 24, "pred_hidden": 48}
    return build_vicreg(_encoder(), terms or VICRegTerms(25.0, 1.0), **{**shape, **options})


ARMS: dict[str, Callable[..., SSLMethod]] = {
    "simsiam": lambda **k: build_simsiam(_encoder(), **k),
    "mae": lambda **k: build_mae(_encoder(), decoder_dim=16, **k),
    "dino": _dino,
}
ANCHORED = [
    pytest.param({"views": views, "anchor_map": how}, id=f"{views}-{how}")
    for views in ("frozen", "average")
    for how in ("none", "fixed", "predictor")
]
SETS = [("recent", "batch"), ("recent", "set"), ("keyframes", "batch"), ("keyframes", "set")]


def _begin(method: SSLMethod, images: torch.Tensor | None = None) -> SSLMethod:
    pool = _images(64, seed=9) if images is None else images
    method.begin(pool.split(16), lambda: pool, _SHAPE)
    return method


def _train(method: SSLMethod, steps: int, lr: float = 1e-3, seed: int = 0) -> SSLMethod:
    """Adapt on random batches of 192 images; the seed fixes batches and augmentations."""
    images = _images()[:192]
    torch.manual_seed(seed)
    method.train()
    optimizer = torch.optim.AdamW([p for p in method.parameters() if p.requires_grad], lr=lr)
    for _ in range(steps):
        optimizer.zero_grad()
        method.training_step(images[torch.randint(0, len(images), (16,))]).backward()
        optimizer.step()
        method.after_step()
    return method


def _project(method: VICReg, view: torch.Tensor) -> torch.Tensor:
    assert method.projector is not None
    return torch.as_tensor(method.projector(method.encoder.embed(view)))


def _state(module: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def _same(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(v, b[k]) for k, v in a.items())


# ---- the loss ----


def _released_loss(
    x: torch.Tensor, y: torch.Tensor, sim: float = 25.0, std: float = 25.0, cov: float = 1.0
) -> torch.Tensor:
    """The released implementation's loss (facebookresearch/vicreg, main_vicreg.py), written out apart from ours."""

    def off_diagonal(m: torch.Tensor) -> torch.Tensor:
        n = m.shape[0]
        return m.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()

    batch_size, num_features = x.shape
    repr_loss = F.mse_loss(x, y)
    x = x - x.mean(dim=0)
    y = y - y.mean(dim=0)
    std_x = torch.sqrt(x.var(dim=0) + 0.0001)
    std_y = torch.sqrt(y.var(dim=0) + 0.0001)
    std_loss = torch.mean(F.relu(1 - std_x)) / 2 + torch.mean(F.relu(1 - std_y)) / 2
    cov_x = (x.T @ x) / (batch_size - 1)
    cov_y = (y.T @ y) / (batch_size - 1)
    cov_loss = off_diagonal(cov_x).pow(2).sum().div(num_features) + off_diagonal(cov_y).pow(2).sum().div(num_features)
    return sim * repr_loss + std * std_loss + cov * cov_loss


@pytest.mark.parametrize("scale", [0.1, 0.8, 3.0])
@pytest.mark.parametrize(("n", "d"), [(32, 16), (8, 64)])
def test_the_loss_and_its_gradient_are_the_released_implementations(n: int, d: int, scale: float) -> None:
    """On random embeddings, spread below and above the threshold, with more samples than dimensions and fewer."""
    g = torch.Generator().manual_seed(n)
    mix = torch.randn(d, d, generator=g, dtype=torch.float64) / d**0.5  # correlated dimensions
    pairs = [(scale * torch.randn(n, d, generator=g, dtype=torch.float64) @ mix).requires_grad_() for _ in range(2)]
    terms, method = VICRegTerms(variance=25.0, covariance=1.0), _vicreg()
    ours = terms(25.0 * F.mse_loss(*pairs), pairs, _images(n), method)
    theirs = _released_loss(pairs[0], pairs[1])
    assert ours.item() == pytest.approx(theirs.item(), rel=1e-12)
    for a, b in zip(torch.autograd.grad(ours, pairs), torch.autograd.grad(theirs, pairs), strict=True):
        assert torch.allclose(a, b, rtol=1e-10, atol=1e-12)


def test_the_method_computes_the_released_loss_on_its_own_views() -> None:
    """End to end: the whole objective's training step equals the released loss on the same two views."""
    method, images = _vicreg(), _images(16)
    torch.manual_seed(3)
    loss = method.training_step(images)
    torch.manual_seed(3)
    z1, z2 = (_project(method, v) for v in method.two_view(images))
    assert loss.item() == pytest.approx(_released_loss(z1, z2).item(), rel=1e-6)


def test_the_terms_on_batches_checked_by_hand() -> None:
    """A collapsed batch, an orthogonal one, a constant dimension, and two copies of one dimension."""
    collapsed = torch.full((8, 4), 3.0)
    assert variance_term(spread(collapsed)).item() == pytest.approx(1 - 0.01)  # sqrt(eps) is all that is left
    assert covariance_term(collapsed).item() == 0.0

    signs = torch.tensor([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=torch.float32)  # orthogonal columns
    assert torch.allclose(spread(signs), torch.full((3,), (4 / 3 + 1e-4) ** 0.5))
    assert variance_term(spread(signs)).item() == 0.0 and covariance_term(signs).item() == pytest.approx(0.0, abs=1e-12)

    constant = signs * torch.tensor([1.0, 1.0, 0.0])  # one dead dimension of three
    assert variance_term(spread(constant)).item() == pytest.approx(0.99 / 3)

    twins = torch.cat([signs[:, :1], signs[:, :1]], dim=1)  # C = [[4/3, 4/3], [4/3, 4/3]]
    assert covariance_term(twins).item() == pytest.approx(2 * (4 / 3) ** 2 / 2)


def test_the_covariance_term_cannot_vanish_with_fewer_samples_than_dimensions() -> None:
    """Rank n - 1: at unit spread on every dimension, d > n - 1 leaves the term at (d / (n - 1)) - 1 or more."""
    n, d = 8, 64
    q, _ = torch.linalg.qr(torch.cat([torch.ones(n, 1), torch.randn(n, n - 1)], dim=1))
    basis = q[:, 1:]  # centred and orthonormal: the best case, a flat spectrum
    mix, _ = torch.linalg.qr(torch.randn(d, n - 1))
    z = basis @ mix.T
    z = z / z.std(dim=0)
    assert covariance_term(z).item() >= d / (n - 1) - 1 - 1e-3


def test_a_view_counts_the_same_however_many_there_are() -> None:
    """One view counts as both of the paper's two, and more are averaged, so a weight means the same on every arm."""
    z, images, method = torch.randn(16, 8), _images(16), _vicreg()
    losses = [VICRegTerms(1.0, 0.5)(torch.zeros(()), [z] * k, images, method).item() for k in (1, 2, 4)]
    assert losses == pytest.approx([losses[0]] * 3)


def test_each_term_runs_alone_and_an_unweighted_one_is_only_logged() -> None:
    """A weight of 0 leaves the term out of the loss and of the gradient."""
    images, method = _images(16), _vicreg()
    z = (0.3 * torch.randn(16, 8)).requires_grad_()
    for var, cov in ((2.0, 0.0), (0.0, 0.5)):
        terms = VICRegTerms(var, cov)
        loss = terms(torch.zeros(()), [z], images, method)
        logged = terms.last()
        assert loss.item() == pytest.approx(var * logged["variance"] + cov * logged["covariance"])
        assert logged["variance"] > 0 and logged["covariance"] > 0 and logged["active"] == 1.0
    with pytest.raises(ValueError, match="one of them positive"):
        VICRegTerms(0.0, 0.0)


# ---- the gradient ----


def test_the_gradient_is_finite_at_zero_variance() -> None:
    """``eps`` sits inside the square root, so a collapsed batch, or one dead dimension, gives no NaN."""
    images, method = _images(16), _vicreg()
    for z in (torch.ones(16, 8), torch.randn(16, 8) * (torch.arange(8) > 0)):
        leaf = z.clone().requires_grad_()
        VICRegTerms(25.0, 1.0)(torch.zeros(()), [leaf], images, method).backward()
        assert leaf.grad is not None and torch.isfinite(leaf.grad).all()


def _head_spread(method: SSLMethod) -> float:
    with torch.no_grad():
        return float(method.embedding_surfaces(_images())["proj"].std(dim=0).mean())


class _NoTerms(VICRegTerms):
    def forward(self, objective: torch.Tensor, *_: object) -> torch.Tensor:
        return objective


@pytest.mark.parametrize(("source", "grad"), [("batch", "batch"), *SETS])
def test_a_model_that_collapses_on_invariance_alone_keeps_its_spread_with_the_terms(source: str, grad: str) -> None:
    """The point of the terms, from every source: invariance alone shrinks the embeddings to a point."""
    alone = _train(_begin(_vicreg(_NoTerms())), 150, lr=3e-3)
    terms = VICRegTerms(25.0, 1.0, source=source, grad=grad, size=48, refresh_every=2)
    held = _train(_begin(_vicreg(terms)), 150, lr=3e-3)
    assert _head_spread(alone) < 0.02 and _head_spread(held) > 10 * _head_spread(alone)


def _encoder_spread(method: SSLMethod) -> float:
    return float(method.encode(_images()).std(dim=0).mean())


def test_on_simsiam_the_encoder_is_protected_at_the_encoder_and_not_before_the_last_batch_norm() -> None:
    """With SimSiam's collapse forced, the term saves the encoder's spread only where it can see it.

    Before the projector's last batch norm the hidden ones have already rescaled whatever spread the encoder has left,
    so a shrinking encoder does not show there until it is a point.
    """

    def run(terms: VICRegTerms | None) -> float:
        torch.manual_seed(0)
        return _encoder_spread(_train(build_simsiam(_encoder(), anti_collapse=False, regulariser=terms), 200))

    plain, head, encoder = run(None), run(VICRegTerms(1.0)), run(VICRegTerms(1.0, surface="encoder"))
    assert encoder > 3 * plain and head < 1.5 * plain

    method = build_simsiam(_encoder())
    features = method.encoder.embed(_images()).detach()
    centre = features.mean(dim=0)
    spreads = [
        spread(method.projector.with_unnormalised(centre + shrink * (features - centre))[1]).mean().item()
        for shrink in (1.0, 0.01, 0.0)
    ]
    assert spreads[1] == pytest.approx(spreads[0], rel=0.02) and spreads[2] == pytest.approx(0.01, rel=1e-3)


# ---- the arms ----


@pytest.mark.parametrize("arm", ARMS)
def test_an_arm_without_the_terms_logs_none_and_has_no_state_for_them(arm: str) -> None:
    """Off is the default: no buffers in the checkpoint, nothing to begin, and only DINO's own two entropies logged."""
    method = ARMS[arm]()
    method.training_step(_images(8))
    assert method.regulariser is None and not method.has_start_state
    assert set(method.step_log()) == ({"target_entropy", "student_entropy"} if arm == "dino" else set())
    assert not [k for k in method.state_dict() if "regulariser" in k]


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("source", ["batch", "recent", "keyframes"])
def test_the_terms_add_to_the_arms_own_loss_and_draw_nothing_from_its_rng(arm: str, source: str) -> None:
    """The arm's own loss is unchanged to the bit, the global RNG ends where it would have, and the loss adds up."""
    torch.manual_seed(0)
    plain = ARMS[arm]()
    torch.manual_seed(0)
    terms = VICRegTerms(1.0, 0.01, source=source, size=32)
    method = ARMS[arm](regulariser=terms)
    torch.manual_seed(7)
    before = torch.get_rng_state()
    _begin(method)
    assert torch.equal(torch.get_rng_state(), before)
    for batch in _images(48, seed=5).split(16):
        torch.manual_seed(1)
        own = plain.training_step(batch)
        ends = torch.get_rng_state()
        torch.manual_seed(1)
        loss = method.training_step(batch)
        assert torch.equal(torch.get_rng_state(), ends)
        log = method.step_log()
        assert log["objective"] == own.item()
        assert loss.item() == pytest.approx(own.item() + log["variance"] + 0.01 * log["covariance"], rel=1e-5)
    assert torch.isfinite(torch.tensor(list(log.values()))).all()


def test_the_sets_passes_leave_the_batch_norm_statistics_alone() -> None:
    """At lr 0, SimSiam's projector ends with the running statistics it has without a statistics set."""
    states = []
    for terms in (None, VICRegTerms(1.0, source="recent", size=32), VICRegTerms(1.0, source="recent", grad="set")):
        torch.manual_seed(0)
        method = build_simsiam(_encoder(), regulariser=terms)
        states.append(_state(_train(_begin(method), 5, lr=0.0).projector))
    assert _same(states[0], states[1]) and _same(states[0], states[2])


def test_the_terms_act_where_each_arm_says() -> None:
    """SimSiam before its last batch norm, DINO at the student's bottleneck on both global crops, MAE on its latent."""
    seen: list[list[torch.Tensor]] = []

    class Spy(VICRegTerms):
        def forward(self, objective: torch.Tensor, surfaces: Sequence[torch.Tensor], *_: object) -> torch.Tensor:
            seen.append(list(surfaces))
            return objective

    images = _images(8)
    simsiam = build_simsiam(_encoder(), regulariser=Spy())
    torch.manual_seed(1)
    simsiam.training_step(images)
    torch.manual_seed(1)
    views = simsiam.two_view(images)
    want = [simsiam.projector.net[:-1](simsiam.encoder.embed(v)) for v in views]
    assert all(torch.equal(a, b) for a, b in zip(seen[0], want, strict=True))
    assert not torch.allclose(seen[0][0].std(dim=0), torch.ones(128), atol=0.1)  # not yet normalised

    dino = _dino(regulariser=Spy())
    dino.training_step(images)
    assert [s.shape for s in seen[1]] == [(8, 8)] * 2 and seen[1][0].requires_grad
    _dino(regulariser=Spy(surface="encoder")).training_step(images)
    assert [s.shape for s in seen[2]] == [(8, 32)] * 2
    build_mae(_encoder(), regulariser=Spy()).training_step(images)
    assert [s.shape for s in seen[3]] == [(8, 32)]
    with pytest.raises(ValueError, match="decoder"):
        build_mae(_encoder(), regulariser=VICRegTerms(surface="head"))


# ---- where the statistics come from ----


def test_a_statistics_set_is_what_the_current_model_makes_of_it() -> None:
    """No stale embedding: after the model changes, the held embeddings are the new model's at the next refresh."""
    terms = VICRegTerms(1.0, gamma=0.1, source="keyframes", size=32, refresh_every=2)
    method = _begin(build_simsiam(_encoder(), regulariser=terms))
    batch = _images(16)
    method.training_step(batch)
    first = terms.held.clone()
    with torch.no_grad():  # a collapse of the live model: the encoder's output no longer depends on its input
        method.encoder.norm.weight.zero_()
    method.training_step(batch)
    assert torch.equal(terms.held, first) and method.step_log()["set_active"] < 0.1  # one step old
    method.training_step(batch)
    log = method.step_log()
    assert log["set_active"] == 1.0 and log["set_std"] == pytest.approx(0.01, rel=0.05)  # the collapse shows


def test_the_recent_frames_are_the_last_ones_trained_on() -> None:
    """In order, at uint8 exactly; the current batch enters the set after its own step with grad=batch."""
    terms = VICRegTerms(1.0, source="recent", size=40)
    method = _begin(build_simsiam(_encoder(), regulariser=terms))
    images = _images(64)
    for i, batch in enumerate(images.split(16)):
        method.training_step(batch)
        kept = min(40, 16 * (i + 1))
        assert torch.equal(terms._set_images(), images[16 * (i + 1) - kept : 16 * (i + 1)])
        assert int(terms.held_filled) == min(40, 16 * i)


@pytest.mark.parametrize("source", ["recent", "keyframes"])
def test_gradient_goes_through_the_batch_or_through_the_set(source: str) -> None:
    """grad=batch: the set only shifts the statistics. grad=set: the terms never see the batch's embeddings."""
    images = _images(16)
    for grad in ("batch", "set"):
        terms = VICRegTerms(1.0, source=source, size=32, grad=grad)
        method = _begin(build_simsiam(_encoder(), regulariser=terms))
        method.training_step(images)
        z = (0.1 * torch.randn(16, 128)).requires_grad_()
        loss = terms(torch.zeros(()), [z], images, method)
        weights = [method.encoder.patch_embed.weight, z]
        encoder, batch = torch.autograd.grad(loss, weights, allow_unused=True)
        assert (encoder is None, batch is None) == ((True, False) if grad == "batch" else (False, True))


def test_with_gradient_through_the_set_the_terms_run_at_refreshes_at_their_average_strength() -> None:
    """Every third step, times three; between refreshes the loss is the arm's own."""
    terms = VICRegTerms(2.0, source="keyframes", size=32, grad="set", refresh_every=3)
    method = _begin(build_mae(_encoder(), regulariser=terms))
    for step in range(6):
        loss = method.training_step(_images(16)).item()
        log = method.step_log()
        extra = 3 * 2.0 * log["variance"] if step % 3 == 0 else 0.0
        assert loss == pytest.approx(log["objective"] + extra) and ("variance" in log) == (step % 3 == 0)


@pytest.mark.parametrize("source", ["batch", "recent", "keyframes"])
def test_a_threshold_taken_from_the_start_is_quiet_until_a_dimension_loses_its_spread(source: str) -> None:
    """The dormant guard rail: nothing is active at the start; shrink a quarter of the dimensions and a quarter is.

    At a fifth of the start's spread, and not at half: one augmentation draw covers a whole batch here, so a single
    batch's spread can fall to half the start's average on a healthy model. Only the keyframe set, under eight draws a
    pass, stays quiet at half.
    """
    torch.manual_seed(0)
    fraction = 0.5 if source == "keyframes" else 0.2
    terms = VICRegTerms(1.0, gamma_from_start=fraction, surface="encoder", source=source, size=64)
    method = _begin(build_simsiam(_encoder(), regulariser=terms))
    assert terms.gamma.shape == (32,)
    images = _images(64, seed=9)
    method.training_step(images)
    assert method.step_log()["active"] == 0.0 and method.step_log()["variance"] == 0.0
    with torch.no_grad():
        method.encoder.norm.weight[:8] *= 0.05
    for _ in range(2):  # the second refresh of `recent` holds only the shrunk model's embeddings
        method.training_step(images)
    log = method.step_log()
    assert log["active"] == pytest.approx(8 / 32) and log["variance"] > 0.0


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(("source", "grad"), SETS)
def test_a_quiet_guard_leaves_the_drive_alone(arm: str, source: str, grad: str) -> None:
    """At a real learning rate: while no dimension is active, the arm trains to the plain arm's weights, bit for bit."""
    steps, active = 12, []

    class Watched(VICRegTerms):
        def forward(self, *args: Any) -> torch.Tensor:  # noqa: ANN401 - the terms' own arguments
            loss = super().forward(*args)
            active.append(self.last().get("active", 0.0))
            return loss

    states = []
    guard = Watched(1.0, gamma_from_start=0.02, source=source, grad=grad, size=32, refresh_every=2)
    for terms in (None, guard):
        torch.manual_seed(0)
        method = _train(_begin(ARMS[arm](regulariser=terms)), steps)
        states.append({k: v for k, v in _state(method).items() if not k.startswith("regulariser.")})
    assert active == [0.0] * steps and _same(*states)


def test_terms_that_need_a_start_refuse_to_run_without_one() -> None:
    """A threshold from the start, or a keyframe set, cannot be guessed; and the set must be full."""
    for terms in (VICRegTerms(gamma_from_start=0.5), VICRegTerms(source="keyframes")):
        with pytest.raises(RuntimeError, match="begin_drive"):
            build_simsiam(_encoder(), regulariser=terms).training_step(_images(8))
    with pytest.raises(ValueError, match="reserved keyframes"):
        _begin(build_simsiam(_encoder(), regulariser=VICRegTerms(source="keyframes", size=100)))


def test_an_isolated_draw_restores_the_generator_even_after_an_error() -> None:
    """The block's draws follow its seed; the caller's go on as if it had not run."""
    torch.manual_seed(4)
    want = torch.rand(3)
    torch.manual_seed(4)
    with isolated_rng(1, torch.device("cpu")):
        first = torch.rand(3)
    with pytest.raises(KeyError), isolated_rng(1, torch.device("cpu")):
        assert torch.equal(torch.rand(3), first)
        raise KeyError
    assert torch.equal(torch.rand(3), want)


# ---- views from two sets of weights ----


@pytest.mark.parametrize("options", ANCHORED)
def test_no_gradient_reaches_the_anchor_or_a_fixed_map(options: dict[str, Any]) -> None:
    """The live encoder learns, and a predictor with it; the copy and a fixed projector never do."""
    method = _begin(_vicreg(**options))
    start = _state(method)
    method.training_step(_images(16)).backward()
    assert method.encoder.patch_embed.weight.grad is not None
    assert all(p.grad is None and not p.requires_grad for p in method.anchor.parameters())
    if options["anchor_map"] == "fixed":
        assert all(p.grad is None and not p.requires_grad for p in method.projector.parameters())
    if options["anchor_map"] == "predictor":
        assert all(p.grad is not None for p in method.predictor.parameters())
    trained = _state(_train(method, 5))
    moved = {k.split(".")[0] for k, v in trained.items() if not torch.equal(v, start[k])}
    expected = {"encoder", "regulariser"}  # the terms' step counter
    expected |= {"anchor"} if options["views"] == "average" else set()
    expected |= {"predictor"} if options["anchor_map"] == "predictor" else set()
    assert moved == expected


def test_the_averaged_copy_follows_the_encoder_and_the_frozen_one_keeps_the_start() -> None:
    """After one step the average has moved by 1 - momentum of the way."""
    for views, share in (("frozen", 0.0), ("average", 0.1)):
        method = _begin(_vicreg(views=views, anchor_momentum=0.9))
        start = _state(method.encoder)
        _train(method, 1)
        for name, param in method.encoder.named_parameters():
            want = start[name] + share * (param - start[name])
            assert torch.allclose(dict(method.anchor.named_parameters())[name], want, atol=1e-7)


def test_the_same_view_anchors_exactly_and_the_other_view_teaches_invariance() -> None:
    """At the start the copy equals the encoder, so on one view the error is 0, and on two it is the augmentation's."""
    same = _begin(_vicreg(views="frozen", anchor_view="same"))
    other = _begin(_vicreg(views="frozen", anchor_view="other"))
    for method in (same, other):
        method.training_step(_images(16))
    assert same.step_log()["anchor"] == 0.0 and other.step_log()["anchor"] > 0.0


def test_the_log_shows_a_map_that_absorbs_the_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    """Turn the encoder's features by a rotation: a predictor learns the way back, and the log tells the two apart."""
    method = _begin(_vicreg(_NoTerms(), views="frozen", anchor_map="predictor", anchor_view="same"))
    rotation, _ = torch.linalg.qr(torch.randn(32, 32, generator=torch.Generator().manual_seed(0)))
    turned = copy.deepcopy(method.encoder)
    monkeypatch.setattr(method.encoder, "embed", lambda x: turned.embed(x) @ rotation)  # a drift that loses nothing
    optimizer = torch.optim.AdamW(method.predictor.parameters(), lr=3e-3)
    torch.manual_seed(0)
    logs = []
    for _ in range(300):
        optimizer.zero_grad()
        method.training_step(_images()[torch.randint(0, 256, (64,))]).backward()
        optimizer.step()
        logs.append(method.step_log())
    assert logs[-1]["anchor"] < 0.1 * logs[-1]["anchor_direct"]
    assert logs[-1]["anchor_direct"] > 0.5 * logs[0]["anchor_direct"]


def test_views_and_maps_that_do_not_fit_are_refused() -> None:
    """A map needs an anchor, and the terms act where the invariance term does."""
    refused: list[tuple[dict[str, Any], str]] = [
        ({"anchor_map": "fixed"}, "needs an anchor"),
        ({"views": "past"}, "unknown option"),
        ({"views": "frozen", "anchor_view": "both"}, "unknown option"),
    ]
    for options, message in refused:
        with pytest.raises(ValueError, match=message):
            _vicreg(**options)
    with pytest.raises(ValueError, match="leave surface null"):
        _vicreg(VICRegTerms(surface="encoder"))


# ---- state ----

VARIANTS: list[Any] = [
    *[pytest.param(lambda s=s, g=g: ARMS["simsiam"](regulariser=VICRegTerms(1.0, 0.01, 1.0, 0.5, None, s, 24, 2, g)),
                   id=f"simsiam-{s}-{g}") for s, g in SETS],
    pytest.param(lambda: ARMS["mae"](regulariser=VICRegTerms(source="recent", size=24, refresh_every=3)), id="mae"),
    pytest.param(lambda: ARMS["dino"](regulariser=VICRegTerms(source="keyframes", size=24)), id="dino"),
    pytest.param(_vicreg, id="vicreg"),
    *[pytest.param(lambda p=p: _vicreg(**p.values[0]), id=f"vicreg-{p.id}") for p in ANCHORED],
]  # fmt: skip


@pytest.mark.parametrize("build", VARIANTS)
def test_a_checkpoint_holds_all_the_state_a_resumed_method_needs(
    build: Callable[[], SSLMethod], tmp_path: Path
) -> None:
    """Saved in mid-drive and loaded into a fresh method, the next steps' losses and logs are the same to the bit."""
    torch.manual_seed(0)
    method = _train(_begin(build()), 5)
    warmup.save_well(method, tmp_path / "mid.pt")
    resumed = build()
    warmup.load_well(resumed, tmp_path / "mid.pt")
    if resumed.name == "dino":  # its momentum schedule is resumed by set_horizon, as before
        resumed.set_horizon(10, start=5)
        method.set_horizon(10, start=5)
    outcomes = []
    for m in (method, resumed):
        torch.manual_seed(1)
        m.train()
        losses = [(m.training_step(batch).item(), m.step_log()) for batch in _images(64, seed=2).split(16)]
        m.after_step()
        outcomes.append((losses, _state(m)))
    assert outcomes[0][0] == outcomes[1][0] and _same(outcomes[0][1], outcomes[1][1])


def _stored(method: SSLMethod, with_settings: bool) -> dict[str, torch.Tensor]:
    """The method's state, as saved now or as saved before the terms kept the settings they were made under."""
    return {k: v for k, v in _state(method).items() if with_settings or not k.endswith(".settings")}


@pytest.mark.parametrize("with_settings", [True, False], ids=["settings-kept", "saved-before-they-were"])
def test_a_state_made_at_another_constant_threshold_trains_nothing(with_settings: bool) -> None:
    """The stored threshold would silently win over the config's: a start and a resume refuse it, naming both."""
    saved = _stored(_train(_begin(_vicreg(VICRegTerms(25.0, 1.0, gamma=1.0))), 2), with_settings)
    both = r"the state has gamma=1, the config gamma=0\.2"

    settled = _vicreg(VICRegTerms(25.0, 1.0, gamma=0.2))
    settled.load_state_dict(saved)  # loading is no training: a reader takes the encoder whatever its own config says
    assert _same(_state(settled.encoder), {k[8:]: v for k, v in saved.items() if k.startswith("encoder.")})
    with pytest.raises(ValueError, match=both):
        _begin(settled)

    resumed = _vicreg(VICRegTerms(25.0, 1.0, gamma=0.2))
    resumed.load_state_dict(saved)
    with pytest.raises(ValueError, match=both):
        resumed.training_step(_images(8))

    same = _vicreg(VICRegTerms(25.0, 1.0, gamma=1.0))
    same.load_state_dict(saved)
    _train(_begin(same), 1)


@pytest.mark.parametrize("with_settings", [True, False], ids=["settings-kept", "saved-before-they-were"])
def test_a_threshold_measured_on_the_start_goes_on_and_a_new_start_measures_its_own(with_settings: bool) -> None:
    """Stored on purpose: a resume keeps it to the bit. Only a config it does not come from refuses it."""

    def guard(gamma: float = 1.0, fraction: float | None = None) -> SSLMethod:
        return build_simsiam(_encoder(), regulariser=VICRegTerms(gamma=gamma, gamma_from_start=fraction))

    def threshold(method: SSLMethod) -> torch.Tensor:
        return method.state_dict()["regulariser.gamma"]

    measured = _stored(_train(_begin(guard(fraction=0.5)), 2), with_settings)
    resumed = guard(fraction=0.5)
    resumed.load_state_dict(measured)
    _train(resumed, 1)
    assert torch.equal(threshold(resumed), measured["regulariser.gamma"]) and threshold(resumed).numel() > 1

    constant = _stored(_train(_begin(guard()), 2), with_settings)
    for settled in (constant, measured):  # whatever the heads settled under, a drive measures its own start
        drive = guard(fraction=0.25)
        drive.load_state_dict(settled)
        _train(_begin(drive), 1)
        assert threshold(drive).shape == measured["regulariser.gamma"].shape
        assert not torch.equal(threshold(drive), measured["regulariser.gamma"])

    wrong = [
        (measured, {"gamma": 0.2}, "gamma_from_start=.*gamma=0.2"),
        (constant, {"fraction": 0.5}, "gamma=1, .*=0.5"),
    ]
    if with_settings:  # a state from before holds no fraction to compare
        wrong.append((measured, {"fraction": 0.25}, r"gamma_from_start=0\.5, the config gamma_from_start=0\.25"))
    for state, options, both in wrong:
        other = guard(**options)
        other.load_state_dict(state)
        with pytest.raises(ValueError, match=both):
            other.training_step(_images(8))


def test_a_resume_with_another_statistics_set_is_refused_and_a_start_builds_its_own() -> None:
    """The set in the state would stand in for the one configured, or be read at the wrong size."""

    def terms(source: str, size: int) -> SSLMethod:
        return build_simsiam(_encoder(), regulariser=VICRegTerms(source=source, size=size))

    saved = _state(_train(_begin(terms("recent", 24)), 2))
    for source, size in (("recent", 32), ("keyframes", 24)):
        resumed, started = terms(source, size), terms(source, size)
        resumed.load_state_dict(saved)
        with pytest.raises(ValueError, match=f"source=recent, size=24, the config source={source}, size={size}"):
            resumed.training_step(_images(8))
        started.load_state_dict(saved)
        _train(_begin(started), 1)
    plain = terms("batch", 24)  # reads no set, so the one in the state does no harm
    plain.load_state_dict(saved)
    _train(plain, 1)


def test_a_weight_average_can_follow_every_variant() -> None:
    """The drive's weight average copies the method in mid-drive and folds in its state by shape, buffers included."""
    images = _images(48)
    for fresh in (
        ARMS["simsiam"](regulariser=VICRegTerms(source="recent", size=24, refresh_every=2)),
        _vicreg(views="average", anchor_map="predictor"),
    ):
        method = _train(_begin(fresh), 1)
        stream = AveragingStream([StreamBatch(b, 0, i) for i, b in enumerate(images.split(16))], method, 0.9, "unused")
        shadow = stream.shadow = copy.deepcopy(method)
        for batch in stream.stream:
            method.training_step(batch.images).backward()
            stream._fold(shadow)
        assert shadow.state_dict().keys() == method.state_dict().keys()


def test_starts_settled_without_the_terms_or_the_anchor_still_load() -> None:
    """P1.2.5's settled heads serve an arm with the terms; shared-view heads serve a fixed map and its anchor."""
    plain = _train(build_simsiam(_encoder()), 2)
    arm = build_simsiam(_encoder(), regulariser=VICRegTerms(source="recent", size=24))
    arm.load_state_dict(plain.state_dict())
    assert _same(_state(arm.projector), _state(plain.projector))
    back = build_simsiam(_encoder())
    back.load_state_dict(_train(_begin(arm), 2).state_dict())  # and a reader without the terms loads the arm
    assert _same(_state(back), {k: v for k, v in _state(arm).items() if not k.startswith("regulariser.")})

    shared = _train(_vicreg(), 2)
    anchored = _vicreg(views="frozen", anchor_map="fixed")
    anchored.load_state_dict(shared.state_dict())
    assert _same(_state(anchored.anchor), _state(shared.encoder)) and _same(
        _state(anchored.projector), _state(shared.projector)
    )
    with pytest.raises(RuntimeError, match="Missing key"):  # a real gap is still an error
        _vicreg(views="frozen", anchor_map="predictor").load_state_dict(
            {k: v for k, v in shared.state_dict().items() if not k.startswith("projector.")}
        )


def test_only_what_trains_is_in_the_optimizers_groups() -> None:
    """The anchor and a fixed projector get no group, a predictor trains at the heads' rate."""
    method = _vicreg(views="average", anchor_map="predictor")
    groups = optim_groups.param_groups(method, lr=1.0, weight_decay=0.1, layer_decay=0.5, no_decay=True)
    assert method.predictor is not None
    held = {id(p) for g in groups for p in g["params"]}
    assert held == {id(p) for m in (method.encoder, method.predictor) for p in m.parameters()}
    rates = {id(p): g["lr"] for g in groups for p in g["params"]}
    assert all(rates[id(p)] == 1.0 for p in method.predictor.parameters())


# ---- what the video stream provides ----

_SOURCE = SyntheticClipSource(n_rides=200, size=(9, 16))
_SCENES = ["city street", "highway", "residential"]
_RESERVED: dict[str, Any] = {
    "canary_support": {"axes": {"scene": _SCENES}, "per_cell": 3},
    "canary_query": {"axes": {"scene": _SCENES}, "per_cell": 3},
    "head_settle": {"total": 9},
}
_PATH = {
    "name": "test",
    "regimes": {
        "day": {"where": {"timeofday": "daytime"}, "order": {"by": "solar_day"}},
        "night": {"where": {"timeofday": "night"}, "order": {"by": "solar_day"}},
    },
    "cycle": [{"regime": "day", "frames": 96}, {"regime": "night", "frames": 64}],
}


def _stream(**options: Any) -> VideoStream:  # noqa: ANN401 - VideoStream's options
    defaults: dict[str, Any] = {
        "source": _SOURCE,
        "path": _PATH,
        "reservations": _RESERVED,
        "seed_draws": "clips",
        "batch_size": 16,
        "input_size": 8,
        "workers": 0,
        "n_cycles": 2,
    }
    return VideoStream(**{**defaults, **options})


def _beside(batch: VideoBatch) -> torch.Tensor:
    assert batch.neighbours is not None
    return batch.neighbours


def _pairs(stream: VideoStream) -> Counter[tuple[bytes, bytes]]:
    """Every (frame, neighbour) pair delivered, by pixels."""
    return Counter(
        (x.numpy().tobytes(), y.numpy().tobytes())
        for batch in stream
        for x, y in zip(batch.images, _beside(batch), strict=True)
    )


@pytest.mark.parametrize(("fps", "gap"), [(5.0, 1), (5.0, 8), (2.5, 3)])
def test_every_frame_comes_with_its_neighbour_and_the_batches_do_not_change(fps: float, gap: int) -> None:
    """The neighbour is ``gap`` stream frames later in the same clip, or earlier where the clip ends."""
    plain, stream = _stream(fps=fps), _stream(fps=fps, neighbour=gap)
    lengths = {c.name: int(c.n_frames or 0) for c in _SOURCE.clips}
    step, earlier = gap * round(5.0 / fps), 0
    for a, b in zip(plain, stream, strict=True):
        assert a.neighbours is None and torch.equal(a.images, b.images) and a.keys == b.keys
        for key, neighbour in zip(b.keys, _beside(b), strict=True):
            at = key.frame + step if key.frame + step < lengths[key.clip] else key.frame - step
            earlier += at < key.frame
            ((image, _),) = _SOURCE.frames(key.clip, [at])
            want = torch.from_numpy(fit(image, (8, 8)).copy())
            assert torch.equal((neighbour * 255).round().to(torch.uint8), want)
    assert (earlier > 0) == (gap > 1)  # at a long gap, some neighbours lie past the end of a clip


@pytest.mark.parametrize("order", ["iid", "iid_clips"])
def test_a_control_pairs_every_frame_as_the_walk_does(order: str) -> None:
    """The same pairs in another order, also where single frames are shuffled and no neighbour shares the batch."""
    assert _pairs(_stream(neighbour=1, order=order)) == _pairs(_stream(neighbour=1))


def test_the_loader_gives_the_same_neighbours_whatever_its_threads() -> None:
    """As for the frames themselves."""
    for a, b in zip(_stream(neighbour=2), _stream(neighbour=2, workers=3), strict=True):
        assert torch.equal(_beside(a), _beside(b))
    with pytest.raises(ValueError, match="no neighbour"):
        _stream(neighbour=40)


def test_the_feed_hands_each_batch_its_own_neighbours() -> None:
    """Through the wrapper the method pairs a batch with that batch's neighbours, and refuses to guess."""
    method = _vicreg(views="neighbour")
    stream = _stream(neighbour=1, input_size=16)
    for fed, batch in zip(NeighbourFeed(stream, method), stream, strict=True):
        assert torch.equal(fed.images, batch.images)
        torch.manual_seed(0)
        loss = method.training_step(fed.images)
        torch.manual_seed(0)
        views = method.two_view.augment(batch.images), method.two_view.augment(_beside(batch))
        z1, z2 = (_project(method, v) for v in views)
        assert loss.item() == pytest.approx(_released_loss(z1, z2).item(), rel=1e-5)
    with pytest.raises(RuntimeError, match="one neighbour per frame"):
        method.training_step(batch.images)  # the last batch's were used up
    with pytest.raises(ValueError, match="stream.neighbour"):
        next(iter(NeighbourFeed(_stream(input_size=16), method)))


def test_the_keyframe_set_shares_no_session_with_any_other_reservation_or_the_stream() -> None:
    """Reserved last, it leaves the other sets as they were; the terms then hold exactly its keyframes."""
    plain = _stream(input_size=16)
    stream = _stream(input_size=16, reservations={**_RESERVED, "statistics": {"total": 24}})
    held = stream.reservations.sessions
    others = frozenset().union(*(s for name, s in held.items() if name != "statistics"))
    assert held["statistics"] and not held["statistics"] & others
    session = {c.name: c.session for c in _SOURCE.clips}
    streamed = {session[key.clip] for batch in stream for key in batch.keys}
    assert not streamed & (held["statistics"] | others)
    assert {k: v for k, v in stream.reservations.sets.items() if k != "statistics"} == plain.reservations.sets

    terms = VICRegTerms(source="keyframes", size=24)
    begin_drive(build_simsiam(_encoder(), regulariser=terms), stream, "cpu")
    want = stream._keyframes(stream.reservations.sets["statistics"])
    assert torch.equal(terms._set_images(), want)
    with pytest.raises(ValueError, match="the stream has 0"):
        begin_drive(build_simsiam(_encoder(), regulariser=VICRegTerms(source="keyframes")), plain, "cpu")


# ---- through the harness ----

_VIDEO = [
    "data=clip_synthetic",
    "stream=video",
    "stream/path=synthetic",
    "stream/reservations=synthetic",
    "+stream.reservations.statistics.total=24",
    "stream.n_cycles=1",
    "img_size=16",
    "batch_size=16",
    "monitor.knn_k=3",
]
_TERMS = ["+vicreg=terms", "ssl.regulariser.covariance=0.01", "ssl.regulariser.size=24"]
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
_WHOLE = ["backbone=vicreg", "ssl.proj_hidden=32", "ssl.proj_dim=16", "ssl.pred_hidden=32"]
_PROTECT = ["param_groups.layer_decay=0.75", "param_groups.no_decay=true"]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", _REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(config_name: str, overrides: list[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        return compose(config_name=config_name, overrides=overrides)


def _drive(overrides: list[str], out: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Run the drive harness; its checkpoints' folder and its per-step ``terms`` records."""
    _load_script("run_deploy_harness").run_deploy(_compose("deploy", [*_VIDEO, *overrides]), out)
    (log,) = out.glob("*_live.jsonl")
    records = [json.loads(line) for line in log.read_text().splitlines()]
    return out / "checkpoints" / "s0", [r for r in records if r["series"] == "terms"]


@pytest.mark.parametrize(
    "arm",
    [
        pytest.param(["backbone=je", *_TERMS], id="simsiam"),
        pytest.param(["backbone=je", *_TERMS, "ssl.regulariser.source=recent"], id="simsiam-recent"),
        pytest.param(
            ["backbone=je", *_TERMS, "ssl.regulariser.source=keyframes", "ssl.regulariser.gamma_from_start=0.5"],
            id="simsiam-keyframes-guard",
        ),
        pytest.param(
            ["backbone=mae", *_TERMS, "ssl.regulariser.source=keyframes", "ssl.regulariser.grad=set"],
            id="mae-keyframes-set",
        ),
        pytest.param([*_DINO, *_TERMS, "ssl.regulariser.source=recent"], id="dino-recent"),
        pytest.param([*_WHOLE], id="vicreg"),
        pytest.param([*_WHOLE, "ssl.views=neighbour", "stream.neighbour=1"], id="vicreg-neighbour"),
        pytest.param([*_WHOLE, "ssl.views=frozen"], id="vicreg-frozen"),
        pytest.param([*_WHOLE, "ssl.views=average", "ssl.anchor_map=fixed"], id="vicreg-average-fixed"),
        pytest.param([*_WHOLE, "ssl.views=average", "ssl.anchor_map=predictor"], id="vicreg-average-predictor"),
    ],
)
def test_a_zero_lr_drive_returns_its_start_encoder_bit_for_bit(arm: list[str], tmp_path: Path) -> None:
    """P1.3.0's certificate, with every variant switched on; the copy of the encoder must stand still too."""
    drive = [*arm, *_PROTECT, "optim.lr=0.0", "checkpoint_legs=final", "checkpoint_start=true", "max_steps=5"]
    ckpts, terms = _drive([*drive, "eval_every=4"], tmp_path)
    start, end = str(ckpts / "step00000.pt"), str(ckpts / "final.pt")
    assert _load_script("check_zero_lr").main(["--start", start, "--end", end]) == 0
    first, last = torch.load(start), torch.load(end)
    copied = [k for k in first if k.startswith("anchor.")]
    assert bool(copied) == any("frozen" in a or "average" in a for a in arm)
    assert all(
        torch.equal(first[k], last[k]) and torch.equal(first[k], last[k.replace("anchor.", "encoder.", 1)])
        for k in copied
    )
    assert [r["step"] for r in terms] == list(range(5)) and all("variance" in r and "active" in r for r in terms)


def test_the_drive_sees_the_same_frames_and_draws_with_the_terms_on(tmp_path: Path) -> None:
    """At lr 0 the arm's own loss is the plain arm's, step by step, whichever set the statistics come from."""
    base = ["backbone=mae", "optim.lr=0.0", "max_steps=6", "eval_every=3"]
    _load_script("run_deploy_harness").run_deploy(_compose("deploy", [*_VIDEO, *base]), tmp_path / "plain")
    (log,) = (tmp_path / "plain").glob("*_live.jsonl")
    own = [r["loss"] for r in map(json.loads, log.read_text().splitlines()) if r["series"] == "loss"]
    for source in ("recent", "keyframes"):
        _, terms = _drive([*base, *_TERMS, f"ssl.regulariser.source={source}"], tmp_path / source)
        assert [r["objective"] for r in terms] == own


@pytest.mark.parametrize(
    ("settled", "driven"),
    [
        pytest.param(_WHOLE, _WHOLE, id="projector"),
        pytest.param(_WHOLE, [*_WHOLE, "ssl.views=neighbour", "stream.neighbour=1"], id="projector-for-neighbours"),
        pytest.param(_WHOLE, [*_WHOLE, "ssl.views=frozen", "ssl.anchor_map=fixed"], id="projector-then-fixed"),
        pytest.param(*[[*_WHOLE, "ssl.views=frozen", "ssl.anchor_map=predictor"]] * 2, id="predictor"),
        pytest.param(["backbone=mae"], ["backbone=mae", *_TERMS, "ssl.regulariser.source=keyframes"], id="mae-terms"),
        pytest.param(*[["backbone=je", *_TERMS, "ssl.regulariser.source=keyframes"]] * 2, id="simsiam-with-terms"),
    ],
)
def test_the_new_heads_settle_on_a_frozen_encoder_and_a_drive_starts_from_them(
    settled: list[str], driven: list[str], tmp_path: Path
) -> None:
    """scripts/warm_well.py trains only the heads; the drive resumes them and takes its own start state."""
    well = tmp_path / "well.pt"
    settle = ["warmup.freeze_encoder=true", "warmup.max_steps=6", "warmup.min_steps=2", "warmup.window=2"]
    _load_script("warm_well").warm(_compose("warm_well", [*_VIDEO, *settled, *settle, f"well_out={well}"]))
    trace = json.loads(well.with_suffix(".trace.json").read_text())
    assert trace["encoder_unchanged"] is True and trace["steps"] > 0

    drive = [*driven, f"well={well}", "optim.lr=1e-3", "checkpoint_legs=final", "checkpoint_start=true", "max_steps=3"]
    ckpts, terms = _drive([*drive, "eval_every=2"], tmp_path / "drive")
    start, end, saved = torch.load(ckpts / "step00000.pt"), torch.load(ckpts / "final.pt"), torch.load(well)
    for key in (k for k in saved if k.split(".")[0] in ("encoder", "projector", "predictor", "decoder")):
        assert torch.equal(start[key], saved[key]), key
    assert not torch.equal(start["encoder.patch_embed.weight"], end["encoder.patch_embed.weight"])
    assert int(start["regulariser.step"]) == 0 and int(end["regulariser.step"]) == 3 and len(terms) == 3


def test_a_drive_refuses_a_well_or_a_state_at_another_threshold(tmp_path: Path) -> None:
    """Through the scripts, both ways a stored threshold reaches a drive; at the state's own threshold both run."""
    well, drive = tmp_path / "well.pt", [*_WHOLE, "max_steps=4", "eval_every=4", "checkpoint_legs=final"]
    settle = ["warmup.freeze_encoder=true", "warmup.max_steps=3", "warmup.min_steps=2", "warmup.window=1"]
    _load_script("warm_well").warm(_compose("warm_well", [*_VIDEO, *_WHOLE, *settle, f"well_out={well}"]))
    _drive([*drive, f"well={well}", "full_state.steps=[2]"], tmp_path / "drive")
    state = tmp_path / "drive" / "checkpoints" / "s0" / "state00002.pt"
    for name, start in (("settled", f"well={well}"), ("resumed", f"resume.state={state}")):
        with pytest.raises(ValueError, match=r"gamma=1, the config gamma=0\.2"):
            _drive([*drive, start, "ssl.regulariser.gamma=0.2"], tmp_path / name)
    _drive([*drive, f"resume.state={state}"], tmp_path / "branch")
