"""VICReg's variance and covariance terms, for any SSL method (Bardes, Ponce and LeCun 2022, arXiv 2105.04906; P1.3.0).

*Variance* keeps every embedding dimension's spread above a threshold: ``mean_j max(0, gamma - S_j)``, with
``S_j = sqrt(Var(z_j) + eps)`` and the variance over ``n - 1``. *Covariance* pushes dimensions apart:
``sum_{i != j} C_ij^2 / d``, with ``C`` the covariance over ``n - 1``. Both are taken per view.

**The reduction over views** is the released implementation's (github.com/facebookresearch/vicreg): variance is averaged
over the two views, covariance is summed over them. The paper's equation 6 and its pseudocode sum both, so a variance
weight here equals half that weight there. A single view (MAE) counts as both, and more than two are averaged first, so
one weight means the same on every arm.

**Where the statistics come from** (``source``):

* ``batch``: the received batch, as published. In a batch of consecutive frames this pushes near-duplicates apart.
* ``recent``: the last ``size`` frames the arm was trained on.
* ``keyframes``: ``size`` keyframes reserved for this, by driving session (``stream.reservations.statistics``).

The last two keep *images*, never a queue of embeddings: the current model re-encodes them every ``refresh_every``
steps. So no statistic is older than that, and a collapse of the live model cannot hide behind old embeddings.

**What carries gradient** (``grad``):

* ``batch``: the set is re-encoded without gradient, and the statistics are over each view of the batch and the set
  together. Gradient reaches the batch only, so the arm still learns from stream frames alone. The hinge moves a frame
  away from the pooled mean, not away from its near-duplicates. The catch: the batch can raise the pooled spread by
  moving as a block, away from the set. ``set_std`` and ``set_active``, read on the set alone, show whether it does.
* ``set``: every ``refresh_every`` steps the set is encoded with gradient, and the terms are computed on it alone,
  multiplied by ``refresh_every`` to keep their average strength. Nothing is stored between steps. The catch: the arm
  then trains on the set's frames, which for keyframes of every regime is a form of rehearsal.

**The RNG.** The set's augmentations and masks are drawn from a generator state of their own, set from ``seed`` and the
step, on the CPU and on the accelerator. So a drive's own draws are the same with any source. The set's passes also
leave every batch norm's running statistics alone.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from torch.nn.modules.batchnorm import _BatchNorm

if TYPE_CHECKING:
    from cafl4ds.ssl.base import SSLMethod

SOURCES = ("batch", "recent", "keyframes")
_SET_DRAWS = 8  # augmentation draws per pass over the set (one draw covers a whole batch in this harness)
_START_PASSES = 8  # passes over which the start's own spread is averaged


def spread(z: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    """Each dimension's regularised standard deviation ``sqrt(Var(z_j) + eps)`` over the rows of ``z`` (``[d]``)."""
    return torch.sqrt(z.var(dim=0) + eps)


def variance_term(std: torch.Tensor, gamma: torch.Tensor | float = 1.0) -> torch.Tensor:
    """The hinge on the spread, averaged over dimensions: ``mean_j max(0, gamma_j - std_j)``."""
    return torch.relu(gamma - std).mean()


def covariance_term(z: torch.Tensor) -> torch.Tensor:
    """The squared off-diagonal covariances of ``z`` ``[n, d]``, summed and divided by ``d``.

    ``C`` has rank at most ``n - 1``. With fewer samples than dimensions this cannot reach zero while every dimension
    keeps its spread, so it then works against the variance term.
    """
    centred = z - z.mean(dim=0)
    cov = (centred.T @ centred) / (z.shape[0] - 1)
    off_diagonal = cov - torch.diag(cov.diagonal())
    return off_diagonal.pow(2).sum() / z.shape[1]


@contextmanager
def isolated_rng(seed: int, device: torch.device) -> Iterator[None]:
    """Draw from ``seed`` inside the block, on the CPU and on ``device``, and restore both generators after it."""
    accelerator = None if device.type == "cpu" else getattr(torch, device.type).random
    states = torch.get_rng_state(), None if accelerator is None else accelerator.get_rng_state()
    torch.default_generator.manual_seed(seed)  # not torch.manual_seed: it reseeds every device
    if accelerator is not None:
        accelerator.manual_seed(seed)
    try:
        yield
    finally:
        torch.set_rng_state(states[0])
        if accelerator is not None:
            accelerator.set_rng_state(states[1])


@contextmanager
def untracked_batch_norm(module: nn.Module) -> Iterator[None]:
    """Let batch norms normalise as in training inside the block, without updating their running statistics."""
    tracked = [m for m in module.modules() if isinstance(m, _BatchNorm) and m.track_running_stats]
    for m in tracked:
        m.track_running_stats = False
    try:
        yield
    finally:
        for m in tracked:
            m.track_running_stats = True


def draw_views(frames: torch.Tensor, transforms: Sequence[Callable[[torch.Tensor], torch.Tensor]]) -> torch.Tensor:
    """One augmented view per frame: the frames in up to 8 parts, a draw each, taking ``transforms`` in turn."""
    parts = frames.chunk(_SET_DRAWS)
    return torch.cat([transforms[i % len(transforms)](part) for i, part in enumerate(parts)])


def _to_uint8(imgs: torch.Tensor) -> torch.Tensor:
    """Float images in ``[0, 1]`` as uint8 (exact for frames that were uint8)."""
    return (imgs.detach() * 255).round().clamp(0, 255).to(torch.uint8)


class VICRegTerms(nn.Module):  # type: ignore[misc]  # nn.Module is Any without torch stubs (mypy hook env)
    """The two terms with their weights, their statistics source and its state (see the module docstring).

    The state is in buffers, so it travels in the method's ``state_dict``: ``gamma``; ``frames`` and ``filled`` (the
    set, as uint8 images); ``held`` and ``held_filled`` (its embeddings between refreshes); ``step``; and ``settings``
    (the config the threshold and the set were made under). A checkpoint without them, such as a start settled before
    the terms were added, still loads.

    **A loaded state must fit the config**, or it would silently win over it: a drive configured at another ``gamma``
    would run at the stored one. So the terms refuse to *train* on a state made under another threshold or another set.
    Loading it is allowed, since a reader builds the method from its own config and only wants the encoder. A threshold
    measured on the start (``gamma_from_start``) is stored on purpose: a resumed drive keeps it, and a drive that starts
    from a settled method measures its own.
    """

    def __init__(
        self,
        variance: float = 1.0,
        covariance: float = 0.0,
        gamma: float = 1.0,
        gamma_from_start: float | None = None,
        surface: str | None = None,
        source: str = "batch",
        size: int = 128,
        refresh_every: int = 1,
        grad: str = "batch",
        eps: float = 1e-4,
        seed: int = 0,
    ) -> None:
        """Configure the terms.

        Args:
            variance: The variance term's weight (mu; the paper added it to SimSiam and BYOL at 1).
            covariance: The covariance term's weight (nu; 0.01 there). A weight of 0 turns its term off.
            gamma: The hinge's threshold, the same for every dimension (the paper's 1).
            gamma_from_start: Instead, a fraction of the start's own spread per dimension, measured by :meth:`start`:
                the hinge is then quiet until a dimension loses the rest of its spread.
            surface: Where the terms act: ``head`` (before SimSiam's last batch norm; DINO's bottleneck), ``encoder``
                (the features the head reads), or ``None`` for the arm's default (``encoder`` for MAE).
            source: ``batch``, ``recent`` or ``keyframes``.
            size: Frames in the set (``recent`` and ``keyframes``).
            refresh_every: Re-encode the set every this many steps.
            grad: ``batch`` or ``set``: which embeddings carry gradient (``recent`` and ``keyframes``).
            eps: Added to the variance inside the square root, so the gradient is finite at zero variance.
            seed: Seeds the set's own augmentation draws.

        Raises:
            ValueError: If an option is invalid, or no term has a positive weight.
        """
        super().__init__()
        if min(variance, covariance) < 0 or max(variance, covariance) <= 0:
            raise ValueError(f"the weights must be >= 0, one of them positive; got {variance} and {covariance}.")
        if source not in SOURCES or grad not in ("batch", "set") or surface not in (None, "head", "encoder"):
            raise ValueError(f"unknown option: source={source!r}, grad={grad!r}, surface={surface!r}.")
        if size < 2 or refresh_every < 1 or eps <= 0:
            raise ValueError(f"need size >= 2, refresh_every >= 1 and eps > 0; got {size}, {refresh_every}, {eps}.")
        if gamma <= 0 or (gamma_from_start is not None and gamma_from_start <= 0):
            raise ValueError(f"the threshold must be positive; got gamma={gamma}, gamma_from_start={gamma_from_start}.")
        self.variance = variance
        self.covariance = covariance
        self.gamma_from_start = gamma_from_start
        self.surface = surface
        self.source = source
        self.size = size
        self.refresh_every = refresh_every
        self.grad = grad
        self.eps = eps
        self.seed = seed
        self.register_buffer("gamma", torch.full((1,), float(gamma)))
        self.register_buffer("frames", torch.empty(0, dtype=torch.uint8))
        self.register_buffer("filled", torch.zeros((), dtype=torch.long))
        self.register_buffer("held", torch.empty(0))
        self.register_buffer("held_filled", torch.zeros((), dtype=torch.long))
        self.register_buffer("step", torch.zeros((), dtype=torch.long))
        self._gamma = float(gamma)
        self.register_buffer("settings", self._settings())
        self._foreign: dict[str, str] = {}  # what a loaded state was made under, where that is not this config
        self._started = gamma_from_start is None and source != "keyframes"
        self._log: dict[str, torch.Tensor] = {}

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *_: object) -> None:
        """Take the buffers a checkpoint holds, at their own shapes; it may hold none (a start settled without them)."""
        for name, own in list(self._buffers.items()):
            saved = state_dict.get(prefix + name)
            if saved is not None:
                setattr(self, name, saved.detach().clone().to(own.device))
                self._started = True
        gamma, settings = (state_dict.get(prefix + name) for name in ("gamma", "settings"))
        if gamma is not None:
            self._foreign = self._differences(self._settings_of(gamma) if settings is None else settings)

    # ---- the config a state was made under ----

    def _settings(self) -> torch.Tensor:
        """What of this config shapes the state: ``gamma`` or ``gamma_from_start`` (the other is 0), source and size."""
        fraction = self.gamma_from_start
        threshold = (self._gamma, 0.0) if fraction is None else (0.0, fraction)
        frames = (0.0, 0.0) if self.source == "batch" else (float(SOURCES.index(self.source)), float(self.size))
        return torch.tensor([*threshold, *frames])

    def _settings_of(self, gamma: torch.Tensor) -> torch.Tensor:
        """The settings of a state that does not hold them, as far as its threshold shows; this config's otherwise.

        A constant has one value. A measured threshold has one per dimension, and the fraction it was taken at is lost.
        """
        settings = self._settings()
        if gamma.numel() == 1:
            settings[:2] = torch.tensor([gamma.item(), 0.0])
        elif self.gamma_from_start is None:
            settings[:2] = torch.tensor([0.0, torch.nan])
        return settings

    def _differences(self, settings: torch.Tensor) -> dict[str, str]:
        """Where ``settings`` are not this config's, for the ``threshold`` and for the ``set``: both values, as text."""

        def threshold(constant: float, fraction: float) -> str:
            return f"gamma={constant:g}" if constant else f"gamma_from_start={fraction:g}"

        def frames(source: float, size: float) -> str:
            return f"source={SOURCES[int(source)]}" + (f", size={size:g}" if size else "")

        was, now = settings.tolist(), self._settings().tolist()
        parts = {"threshold": (threshold, slice(0, 2)), "set": (frames, slice(2, 4))}
        if self.source == "batch":  # no set is read, so whatever the state holds does no harm
            del parts["set"]
        return {
            part: f"the state has {show(*was[at])}, the config {show(*now[at])}"
            for part, (show, at) in parts.items()
            if was[at] != now[at]
        }

    def _refuse(self, *parts: str) -> None:
        """Raise if the loaded state was made under another config in one of ``parts``."""
        if differing := [self._foreign[part] for part in parts if part in self._foreign]:
            raise ValueError(
                f"the loaded state's VICReg terms are not this config's: {'; '.join(differing)}. "
                "Set ssl.regulariser to the state's values, or settle the start under this config."
            )

    # ---- the start ----

    @torch.no_grad()  # type: ignore[misc]  # untyped decorator without torch stubs (mypy hook env)
    def start(
        self,
        method: SSLMethod,
        reference: Iterable[torch.Tensor],
        keyframes: Callable[[], torch.Tensor] | None,
        frame_shape: Sequence[int],
    ) -> None:
        """Set the state a drive starts from: the set, and the threshold if it is a fraction of the start's spread.

        The start's spread is ``S_j`` averaged over up to 8 passes, each encoded as the drive will encode it: the
        keyframe set itself under fresh draws, or batches of ``reference`` (joined up to ``size`` for ``recent``).
        Reference batches are independent keyframes. A stream batch of near-duplicates spreads less, so with
        ``source=batch`` the hinge can be active on a healthy model; ``active`` at the first steps shows it.

        Args:
            method: The method the terms belong to, at its start.
            reference: Batches of unlabelled frames (read only if needed).
            keyframes: Returns the reserved keyframes, for ``source=keyframes``.
            frame_shape: The stream's frame shape ``[C, H, W]``.

        Raises:
            ValueError: If ``source=keyframes`` and fewer than ``size`` keyframes are reserved, there are no frames to
                measure the start's spread on, or the start was settled at another constant threshold.
        """
        if self.gamma_from_start is None:  # a fraction is measured anew below, a constant is kept as loaded
            self._refuse("threshold")
        device = self.step.device
        for counter in (self.step, self.filled, self.held_filled):
            counter.zero_()
        self._started = True
        if self.source == "recent":  # at its full shape from the start: a weight average copies buffers by shape
            self.frames = torch.zeros((self.size, *frame_shape), dtype=torch.uint8, device=device)
        elif self.source == "keyframes":
            images = keyframes() if keyframes is not None else torch.empty(0)
            if len(images) < self.size:
                raise ValueError(
                    f"source=keyframes needs {self.size} reserved keyframes and the stream has {len(images)}: reserve "
                    "them with stream/reservations=p125_sizes_statistics, or +stream.reservations.statistics.total=N."
                )
            self.frames = _to_uint8(images[: self.size]).to(device)
            self.filled.fill_(self.size)
        if self.source != "batch" and self.grad == "batch":
            probe = torch.zeros((2, *frame_shape), device=device)
            self.held = torch.zeros((self.size, self._encode(method, probe, 0).shape[1]), device=device)
        if self.gamma_from_start is not None:
            passes = [
                spread(self._encode(method, frames, -1 - i), self.eps)
                for i, frames in enumerate(self._start_passes(reference))
            ]
            if not passes:
                raise ValueError("no frames to measure the start's spread on.")
            self.gamma = self.gamma_from_start * torch.stack(passes).mean(dim=0)
        self.settings = self._settings().to(device)
        self._foreign = {}

    def _start_passes(self, reference: Iterable[torch.Tensor]) -> Iterator[torch.Tensor]:
        """The frames of each pass the start's spread is measured on."""
        batches = (b for b in reference if len(b) > 1)
        for _ in range(_START_PASSES):
            if self.source == "keyframes":
                yield self._set_images()
                continue
            parts: list[torch.Tensor] = []
            while sum(map(len, parts)) < (1 if self.source == "batch" else self.size):
                part = next(batches, None)
                if part is None:
                    break
                parts.append(part)
            if not parts:
                return
            images = torch.cat(parts)
            yield (images if self.source == "batch" else images[: self.size]).to(self.gamma.device)

    # ---- a training step ----

    def forward(
        self, objective: torch.Tensor, surfaces: Sequence[torch.Tensor], imgs: torch.Tensor, method: SSLMethod
    ) -> torch.Tensor:
        """The objective plus the weighted terms.

        Args:
            objective: The arm's own loss.
            surfaces: The batch's embeddings where the terms act, one ``[B, d]`` per live view.
            imgs: The batch's raw images (kept by ``source=recent``).
            method: The method, whose ``statistics_surface`` encodes the set.

        Raises:
            RuntimeError: If the terms need :meth:`start` and it was not called.
            ValueError: If the loaded state was made under another config.
        """
        if not self._started:
            raise RuntimeError("the VICReg terms need their start state: call begin_drive(method, stream, device).")
        self._refuse("threshold", "set")
        step = int(self.step)
        self.step += 1
        self._log = {"objective": objective.detach()}
        views = self._statistics(surfaces, imgs, method, step)
        if views is None:  # grad=set, between refreshes
            return objective
        stds = [spread(z, self.eps) for z in views]
        var = torch.stack([variance_term(s, self.gamma) for s in stds]).mean()
        with torch.set_grad_enabled(self.covariance > 0 and torch.is_grad_enabled()):
            cov = 2 * torch.stack([covariance_term(z) for z in views]).mean()
        self._log |= {
            "variance": var.detach(),
            "covariance": cov.detach(),
            "std": torch.stack(stds).detach().mean(),
            "active": torch.stack([(s < self.gamma).float().mean() for s in stds]).mean(),
        }
        scale = self.refresh_every if self.source != "batch" and self.grad == "set" else 1
        total = objective
        if self.variance > 0:
            total = total + scale * self.variance * var
        if self.covariance > 0:
            total = total + scale * self.covariance * cov
        return total

    def _statistics(
        self, surfaces: Sequence[torch.Tensor], imgs: torch.Tensor, method: SSLMethod, step: int
    ) -> list[torch.Tensor] | None:
        """The embeddings the terms are computed on, per view (``None``: no terms at this step)."""
        if self.source == "batch":
            return list(surfaces)
        refresh = step % self.refresh_every == 0
        if self.grad == "set":
            self._remember(imgs)
            return [self._encode(method, self._set_images(), step)] if refresh else None
        if refresh and int(self.filled) > 1:
            with torch.no_grad():
                encoded = self._encode(method, self._set_images(), step)
            if self.held.shape != (self.size, encoded.shape[1]):
                self.held = torch.zeros((self.size, encoded.shape[1]), device=encoded.device)
            self.held[: len(encoded)] = encoded
            self.held_filled.fill_(len(encoded))
        self._remember(imgs)  # after the refresh: the batch is already in the statistics, with its gradient
        if int(self.held_filled) == 0:
            return list(surfaces)
        held = self.held[: int(self.held_filled)]
        std = spread(held, self.eps)
        self._log |= {"set_std": std.mean(), "set_active": (std < self.gamma).float().mean()}
        return [torch.cat([z, held]) for z in surfaces]

    def _remember(self, imgs: torch.Tensor) -> None:
        """Add the batch to the recent frames (oldest first; the last ``filled`` are valid)."""
        if self.source != "recent":
            return
        new = _to_uint8(imgs)[-self.size :]
        if self.frames.shape != (self.size, *new.shape[1:]):
            self.frames = torch.zeros((self.size, *new.shape[1:]), dtype=torch.uint8, device=new.device)
        self.frames = torch.cat([self.frames[len(new) :], new])
        self.filled.fill_(min(self.size, int(self.filled) + len(new)))

    def _set_images(self) -> torch.Tensor:
        """The set's valid frames, as float images."""
        return self.frames[self.size - int(self.filled) :].float().div_(255)

    def _encode(self, method: SSLMethod, frames: torch.Tensor, step: int) -> torch.Tensor:
        """A fresh view of ``frames`` at the terms' surface, on draws of its own."""
        with isolated_rng((self.seed * 1_000_003 + step) % 2**63, frames.device), untracked_batch_norm(method):
            return method.statistics_surface(frames)

    def last(self) -> dict[str, float]:
        """The last step's objective, unweighted terms, mean spread and the share of dimensions with an active hinge."""
        return to_floats(self._log)


def to_floats(values: dict[str, torch.Tensor]) -> dict[str, float]:
    """Scalars as Python floats, in one transfer from the device."""
    if not values:
        return {}
    moved = torch.stack([v.detach().float().reshape(()) for v in values.values()]).cpu().tolist()
    return dict(zip(values, moved, strict=True))
