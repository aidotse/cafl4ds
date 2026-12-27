"""VICReg as the whole objective (Bardes, Ponce and LeCun 2022, arXiv 2105.04906), for P1.3.2's ablation (P1.3.0).

Invariance pulls two views' embeddings together (their mean squared error over samples and dimensions). The variance and
covariance terms (:mod:`cafl4ds.ssl.vicreg_terms`) keep them from collapsing. With both views live and the statistics
from the batch, the loss is the released implementation's, weight for weight.

**The views** (``views``):

* ``augment``: two augmentations of each image, through one encoder and one trained projector, as published;
* ``neighbour``: each frame and a neighbour from its clip, each augmented on its own. The video stream delivers the
  neighbours (``stream.neighbour``), and :class:`NeighbourFeed` hands them to the method;
* ``frozen``: one view from the live encoder, the other from a frozen copy of the drive's start;
* ``average``: the same, with a slow moving average of the live encoder in the copy's place.

**The anchor** (``frozen`` and ``average``). Invariance then ties the encoder to what it knew. No gradient reaches the
copy, and the variance and covariance terms act on the live view alone. A trained projector could absorb the encoder's
drift and leave the anchor satisfied, so there is none. ``anchor_map`` says what stands between the two:

* ``none``: invariance on the encoder's own features;
* ``fixed``: both sides through the projector as the start has it, frozen (settle it first, with ``views=augment``);
* ``predictor``: a small trained head maps the live features to the copy's, as in CaSSLe (Fini et al. 2022, arXiv
  2112.04215; its released predictor: linear, batch norm, ReLU, linear). It asks only that the old features can be
  *predicted* from the new ones, and it can absorb drift as a trained projector would.

Every step logs ``anchor``, the anchor's error as the loss sees it, and ``anchor_direct``, the error between the
features themselves. A map that absorbs drift keeps the first low while the second grows.

``anchor_view`` says which image the copy sees: ``other``, the second augmentation, so the invariance term still
teaches augmentation invariance; or ``same``, the live view's own, as CaSSLe feeds its frozen model, so the term only
anchors. CaSSLe adds its anchor to a full two-view loss; here the anchored pair *is* the invariance term.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any, cast

import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from torch import nn
from torchvision.transforms import v2

from cafl4ds.data.streams import StreamBatch
from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.ssl.augment import TwoView
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.vicreg_terms import VICRegTerms, draw_views, to_floats

if TYPE_CHECKING:
    from cafl4ds.data.regime import RegimeStream
    from cafl4ds.data.video_stream import VideoStream

ANCHORED = ("frozen", "average")
VIEWS = ("augment", "neighbour", *ANCHORED)
ANCHOR_MAPS = ("none", "fixed", "predictor")


def make_projector(in_dim: int, hidden_dim: int, out_dim: int, num_layers: int = 3) -> nn.Sequential:
    """The released projector: linear, batch norm and ReLU per hidden layer, then a bias-free linear layer."""
    layers: list[nn.Module] = []
    dims = [in_dim, *[hidden_dim] * (num_layers - 1)]
    for a, b in zip(dims[:-1], dims[1:], strict=True):
        layers += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(dims[-1], out_dim, bias=False))


def make_predictor(dim: int, hidden_dim: int) -> nn.Sequential:
    """CaSSLe's released predictor (``predictive_mse``): linear, batch norm, ReLU, linear, back to ``dim``."""
    return nn.Sequential(nn.Linear(dim, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, dim))


class VICReg(SSLMethod):
    """VICReg over the shared encoder, with views from one or from two sets of weights (see the module docstring)."""

    def __init__(
        self,
        encoder: TinyViTEncoder,
        head: nn.Module | None,
        regulariser: VICRegTerms,
        augment: v2.Transform,
        *,
        invariance: float = 25.0,
        views: str = "augment",
        anchor_map: str = "none",
        anchor_view: str = "other",
        anchor_momentum: float = 0.999,
    ) -> None:
        """Assemble the method (:func:`cafl4ds.ssl.factory.build_vicreg` sizes the head).

        Args:
            encoder: The live encoder: trained, and read.
            head: The projector (shared views, or ``anchor_map=fixed``), the predictor (``anchor_map=predictor``), or
                ``None`` (``anchor_map=none``).
            regulariser: The variance and covariance terms with their weights (25 and 1 in the paper).
            augment: The augmentation, drawn once per view.
            invariance: The invariance term's weight (lambda; the paper's 25).
            views: ``augment``, ``neighbour``, ``frozen`` or ``average``.
            anchor_map: ``none``, ``fixed`` or ``predictor``; for ``frozen`` and ``average`` only.
            anchor_view: ``other`` or ``same``; for ``frozen`` and ``average`` only.
            anchor_momentum: The averaged copy's momentum, constant, so it depends on no horizon.

        Raises:
            ValueError: If an option is unknown, or the head does not fit the options.
        """
        if views not in VIEWS or anchor_map not in ANCHOR_MAPS or anchor_view not in ("other", "same"):
            raise ValueError(
                f"unknown option: views={views!r}, anchor_map={anchor_map!r}, anchor_view={anchor_view!r}."
            )
        anchored = views in ANCHORED
        if not anchored and anchor_map != "none":
            raise ValueError(f"anchor_map={anchor_map} needs an anchor (views=frozen or average); got views={views}.")
        if (head is None) != (anchored and anchor_map == "none"):
            raise ValueError(
                "a head goes with shared views and with anchor_map=fixed or predictor, and only with them."
            )
        if regulariser.surface is not None:
            raise ValueError(
                "VICReg's own terms act on the embeddings its invariance term compares: leave surface null."
            )
        if not 0.0 <= anchor_momentum <= 1.0:
            raise ValueError(f"anchor_momentum must be in [0, 1]; got {anchor_momentum}.")
        super().__init__(encoder, regulariser)
        predicts = anchored and anchor_map == "predictor"
        self.projector = None if predicts else head
        self.predictor = head if predicts else None
        self.anchor: TinyViTEncoder | None = copy.deepcopy(encoder).requires_grad_(False) if anchored else None
        self.two_view = TwoView(augment)
        self.invariance = invariance
        self.views = views
        self.anchor_view = anchor_view
        self.anchor_momentum = anchor_momentum
        self._neighbours: torch.Tensor | None = None
        self._anchor_log: dict[str, torch.Tensor] = {}
        if anchored and self.projector is not None:
            self.projector.requires_grad_(False)
        self.train()

    @property
    def name(self) -> str:
        """``vicreg``."""
        return "vicreg"

    @property
    def wants_neighbours(self) -> bool:
        """Whether each batch must come with its frames' neighbours (:class:`NeighbourFeed`)."""
        return self.views == "neighbour"

    def train(self, mode: bool = True) -> VICReg:
        """Set the mode, but keep the copy and a fixed projector in eval: a fixed map uses fixed statistics."""
        super().train(mode)
        if self.anchor is not None:
            self.anchor.eval()
            if self.projector is not None:
                self.projector.eval()
        return self

    # ---- state ----

    def begin(
        self,
        reference: Iterable[torch.Tensor],
        keyframes: Callable[[], torch.Tensor] | None,
        frame_shape: Sequence[int],
    ) -> None:
        """Take the copy from the drive's start, then set the terms' state (:meth:`SSLMethod.begin`)."""
        if self.anchor is not None:
            self.anchor.load_state_dict(self.encoder.state_dict())
        super().begin(reference, keyframes, frame_shape)

    def _load_from_state_dict(self, state_dict: dict[str, Any], prefix: str, *args: object) -> None:
        """Load as usual; a checkpoint without a copy (a start settled with shared views) gives its encoder as one."""
        if self.anchor is not None and not any(k.startswith(f"{prefix}anchor.") for k in state_dict):
            of_encoder = {k: v for k, v in state_dict.items() if k.startswith(f"{prefix}encoder.")}
            state_dict.update(
                {f"{prefix}anchor.{k[len(prefix) + len('encoder.') :]}": v for k, v in of_encoder.items()}
            )
        super()._load_from_state_dict(state_dict, prefix, *args)

    @torch.no_grad()  # type: ignore[misc]  # untyped decorator without torch stubs (mypy hook env)
    def after_step(self) -> None:
        """Move the averaged copy toward the live encoder: exact where they agree, so it stands still at lr 0."""
        if self.views == "average" and self.anchor is not None:
            for slow, live in zip(self.anchor.parameters(), self.encoder.parameters(), strict=True):
                slow.lerp_(live.detach(), 1.0 - self.anchor_momentum)

    # ---- the loss ----

    def receive_neighbours(self, neighbours: torch.Tensor) -> None:
        """Take the next batch's second views (``views=neighbour``)."""
        self._neighbours = neighbours

    def _embed(self, features: torch.Tensor) -> torch.Tensor:
        """The embedding the terms act on: the projector's output, or the features themselves."""
        return features if self.projector is None else cast(torch.Tensor, self.projector(features))

    def _view_pair(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The two views' images."""
        if not self.wants_neighbours:
            first, second = self.two_view(imgs)
            return first, first if self.anchor is not None and self.anchor_view == "same" else second
        neighbours, self._neighbours = self._neighbours, None
        if neighbours is None or neighbours.shape != imgs.shape:
            raise RuntimeError(
                "views=neighbour needs one neighbour per frame of the batch: a video stream with stream.neighbour >= 1 "
                "and a filter that keeps every frame. A start is settled with views=augment (the same projector)."
            )
        return self.two_view.augment(imgs), self.two_view.augment(neighbours.to(imgs.device))

    def training_step(self, imgs: torch.Tensor) -> torch.Tensor:
        """Invariance between the two views, plus the variance and covariance terms on the live ones."""
        first, second = self._view_pair(imgs)
        features = self.encoder.embed(first)
        z = self._embed(features)
        if self.anchor is None:
            other = self._embed(self.encoder.embed(second))
            return self._regularised(self.invariance * F.mse_loss(z, other), [z, other], imgs)
        with torch.no_grad():
            kept = self.anchor.embed(second)
            target = self._embed(kept)
        anchor = F.mse_loss(z if self.predictor is None else self.predictor(features), target)
        self._anchor_log = {"anchor": anchor.detach(), "anchor_direct": F.mse_loss(features.detach(), kept)}
        return self._regularised(self.invariance * anchor, [z], imgs)

    def statistics_surface(self, frames: torch.Tensor) -> torch.Tensor:
        """The live embedding of a fresh augmentation of ``frames``."""
        return self._embed(self.encoder.embed(draw_views(frames, [self.two_view.augment])))

    def step_log(self) -> dict[str, float]:
        """The terms (:meth:`SSLMethod.step_log`), and the anchor's error with and without its map."""
        return {**super().step_log(), **to_floats(self._anchor_log)}

    @torch.no_grad()  # type: ignore[misc]  # untyped decorator without torch stubs (mypy hook env)
    def per_sample_loss(self, imgs: torch.Tensor) -> torch.Tensor:
        """Each image's invariance error between two augmentations, through the live encoder ``[B]``."""
        z1, z2 = (self._embed(self.encoder.embed(v)) for v in self.two_view(imgs))
        return (z1 - z2).pow(2).mean(dim=1)

    # ---- what the health monitor reads ----

    def embedding_surfaces(self, imgs: torch.Tensor) -> dict[str, torch.Tensor]:
        """The encoder's embedding, and ``proj``, where the terms act (without a projector, the same features)."""
        backbone = self.encode(imgs)
        with torch.no_grad():
            return {"backbone": backbone, "proj": self._embed(backbone)}

    def make_views(self, imgs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Two augmentations of each image, for the alignment reader."""
        first, second = self.two_view(imgs)
        return first, second


class NeighbourFeed:
    """A stream wrapper that hands each batch's neighbours to the method, just before the loop trains on the batch.

    It wraps the stream, as :class:`~cafl4ds.leg_checkpoints.CheckpointingStream` does, so the loop runs untouched.
    """

    def __init__(self, stream: Iterable[StreamBatch], method: VICReg) -> None:
        """Wrap ``stream``, whose batches must carry ``neighbours`` (``stream.neighbour >= 1``)."""
        self.stream = stream
        self.method = method

    def __len__(self) -> int:
        """The wrapped stream's batch count."""
        return len(self.stream)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[StreamBatch]:
        """The wrapped stream's batches.

        Raises:
            ValueError: If a batch comes without neighbours.
        """
        for batch in self.stream:
            neighbours = getattr(batch, "neighbours", None)
            if neighbours is None:
                raise ValueError("views=neighbour needs a video stream with stream.neighbour >= 1.")
            self.method.receive_neighbours(neighbours)
            yield batch


def begin_drive(method: SSLMethod, stream: RegimeStream | VideoStream, device: str | torch.device) -> None:
    """Set the state a method takes from its start (:meth:`SSLMethod.begin`); nothing for a method without any.

    Call it on a cold or settled start, not on a resumed checkpoint. It leaves the global RNG as it was.

    Args:
        method: The method at its start (moved to ``device`` if it has such state).
        stream: The drive's stream: its settling pool, its reserved ``statistics`` keyframes and its frame shape.
        device: Where the drive runs.
    """
    if not method.has_start_state:
        return
    method.to(torch.device(device))

    def reference() -> Iterator[torch.Tensor]:  # the pool is decoded only if it is read
        yield from stream.labelled_pool("well").images.split(stream.batch_size)

    method.begin(
        reference(), getattr(stream, "statistics_frames", None), tuple(stream.eval_sets.probe_query.images.shape[1:])
    )
