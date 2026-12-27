"""The health monitor — the *dependent variable* (the thermometer).

The monitor periodically reads the SSL backbone with the Phase-0 instruments
(:mod:`cafl4ds.measurements`) on a **fixed** held-out probe set, and returns a flat
metric dictionary the loop logs as the ``health`` series. In Phase 0 it is a pure readout;
in Phase 3 the same signal drives the monitor→filter controller (the slow edge), so the
measurement surface is deliberately kept separate from any action.

Metrics reported (P0.2.2 reads the geometry suite at **every** surface the method exposes via
:meth:`~cafl4ds.ssl.base.SSLMethod.embedding_surfaces` — ``"backbone"`` always, plus ``"proj"``
for joint-embedding methods; the projector-surface metrics carry a ``_proj`` suffix):

* ``rankme`` — effective rank of the probe embeddings (the core collapse readout).
* ``mean_feature_var`` — mean per-dimension variance (VICReg variance term); read on
  **L2-normalized** embeddings so it measures directional spread, not raw scale (P0.2.2).
* ``offdiag_cov`` — mean squared off-diagonal covariance (VICReg redundancy term); likewise on
  L2-normalized embeddings.
* ``uniformity`` — spread on the hypersphere (Wang & Isola); L2-normalizes internally.
* ``alignment`` — positive-pair closeness (Wang & Isola); needs a positive pair, so it is
  reported only for methods that expose one via ``make_views`` (joint-embedding methods, and —
  since P0.5 puts it on trial as a candidate MAE quality reader — MAE, via two augmentation
  draws). The pair is a **fixed** pair of augmented views of the probe set, drawn once and
  reused across checkpoints.
* ``cka_drift`` / ``cosine_drift`` — representation drift of the fixed probe set vs. its
  first-checkpoint (backbone) embeddings (content drift and coordinate-frame churn).
* ``knn_acc`` / ``linear_acc`` — downstream probe accuracy on frozen features (labels used
  HERE ONLY). When the probe-query set is grouped (``EvalSet.groups`` — e.g. the P1.1 time-of-day
  strata), the accuracy is *also* reported per group as ``knn_acc_<group>`` / ``linear_acc_<group>``
  (one probe fit on the pooled support, scored per query group).
* ``knn_nll`` / ``knn_brier`` / ``linear_nll`` / ``linear_brier`` (P1.3.0, ``continuous``) — the same probes' continuous
  scores per query image, averaged: the log-loss of the true class and the Brier score (lower is better), pooled and
  per group (``<key>_<group>``). The probes are the same fits, so the accuracies are unchanged.
* ``blkNN_<probe>_<score>`` (P1.3.0, ``blocks``) — the canary read at candidate layers: the same probes on the
  patch-token mean after encoder block ``NN`` (1-based, before the final norm), e.g. ``blk06_linear_acc``, with the
  continuous scores too when ``continuous``. One forward pass feeds the output and every block.

Drift is undefined at the first checkpoint (no reference yet), so it is reported as ``0.0``
there and against the stored ``t0`` embeddings thereafter — unless :meth:`HealthMonitor.anchor_drift`
pinned the reference to a fixed model first (P1.1: the frozen warm well), in which case every
checkpoint, the first included, reads drift against that anchor.
"""

from __future__ import annotations

import re
from typing import Any

import torch
from loguru import logger

from cafl4ds import measurements
from cafl4ds.data.streams import EvalSets
from cafl4ds.ssl.base import SSLMethod


def group_key(name: str) -> str:
    """The metric-key suffix for a probe group name (``"dawn/dusk"`` → ``"dawn_dusk"``)."""
    return re.sub(r"[^0-9a-zA-Z]+", "_", name).strip("_").lower()


def _surface_suffix(name: str) -> str:
    """Metric-key suffix for a surface: none for ``backbone``, ``_<name>`` otherwise."""
    return "" if name == "backbone" else f"_{name}"


class HealthMonitor:
    """Runs the representation-health instruments on a fixed held-out probe set."""

    def __init__(
        self,
        eval_sets: EvalSets,
        knn_k: int = 20,
        run_knn: bool = True,
        run_linear: bool = True,
        run_alignment: bool = True,
        align_seed: int = 0,
        run_clusterability: bool = False,
        run_attn_distance: bool = False,
        run_alignment_strong: bool = False,
        drift_surfaces: bool = False,
        continuous: bool = False,
        blocks: list[int] | None = None,
        keep_device_rng: bool = False,
    ) -> None:
        """Configure the monitor.

        Args:
            eval_sets: The stream's held-out eval sets (probe support/query, per-era).
            knn_k: Number of neighbours for the kNN probe.
            run_knn: Whether to compute the kNN probe (labels used HERE ONLY).
            run_linear: Whether to compute the linear probe (labels used HERE ONLY).
            run_alignment: Whether to compute alignment (needs a positive pair; auto-skipped
                for methods that expose none).
            align_seed: Seed used to draw the fixed alignment view-pair (deterministic and
                isolated from the training RNG), so alignment is comparable across checkpoints.
            run_clusterability: Whether to compute the P0.5.2 unsupervised-clusterability reader
                (silhouette of a k-means partition of the backbone rep; the cluster count is the
                probe set's class count — metadata, not labels).
            run_attn_distance: Whether to compute the P0.5.2 mean-attention-distance reader
                (auto-skipped for encoders that expose no ``attention_maps``).
            run_alignment_strong: Whether to compute the P0.5.2 alignment-under-stronger-aug reader
                (needs a strong-augment positive pair via ``make_views_strong``; auto-skipped
                otherwise).
            drift_surfaces: Whether to track drift at **every** embedding surface (backbone +
                ``_proj`` for a joint-embedding method), not just the backbone (P0.6.1). Default
                ``False`` keeps the backbone-only ``cka_drift`` / ``cosine_drift`` behaviour.
            continuous: Whether to log the probes' continuous scores (log-loss, Brier) beside their accuracy
                (P1.3.0).
            blocks: Encoder blocks (1-based) at which to read the probes too (P1.3.0's candidate layers); ``None``
                reads the output alone.
            keep_device_rng: Whether drawing the fixed view pairs leaves the accelerator's random generator alone
                (P1.3.0). ``False`` is every drive before P1.3 as run: the first reading reseeds that generator with
                ``align_seed`` and does not put it back. MAE draws its masks there, so on a card every seed of an MAE
                drive then has the same masks from its second step on.
        """
        self.eval_sets = eval_sets
        self.keep_device_rng = keep_device_rng
        self.knn_k = knn_k
        self.run_knn = run_knn
        self.run_linear = run_linear
        self.run_alignment = run_alignment
        self.align_seed = align_seed
        self.run_clusterability = run_clusterability
        self.run_attn_distance = run_attn_distance
        self.run_alignment_strong = run_alignment_strong
        self.drift_surfaces = drift_surfaces
        self.continuous = continuous
        self.blocks = [int(b) for b in blocks] if blocks else []
        self._z_ref0: dict[str, torch.Tensor] = {}
        self._anchored = False
        self._views: tuple[torch.Tensor, torch.Tensor] | None = None
        self._views_cached = False
        self._views_strong: tuple[torch.Tensor, torch.Tensor] | None = None
        self._views_strong_cached = False

    def measure(self, method: SSLMethod, step: int) -> dict[str, float]:
        """Compute the health metrics for the current model state.

        Args:
            method: The live SSL method (its encoder supplies the frozen embedding).
            step: The current global step (recorded in the returned dict).

        Returns:
            A flat ``metric -> value`` dictionary (all Python floats).
        """
        was_training = method.training
        method.eval()
        try:
            query = self.eval_sets.probe_query
            surfaces = method.embedding_surfaces(query.images)  # {"backbone": [M, d], ...}
            metrics: dict[str, float] = {"step": float(step)}
            for name, z in surfaces.items():
                metrics.update(self._geometry(name, z))
            # Drift is tracked on the backbone surface (the representation under study, matching the
            # P0.2.1 RankMe calibration reference); with ``drift_surfaces`` it is *also* tracked at
            # every other surface (the projector, ``_proj``) for the P0.6.1 current-stream reader.
            drift_on = surfaces if self.drift_surfaces else {"backbone": surfaces["backbone"]}
            for name, z in drift_on.items():
                metrics.update(self._drift(name, z))
            if self.run_alignment:
                metrics.update(self._alignment(method))
            if self.run_clusterability:
                metrics["clusterability"] = self._clusterability(surfaces["backbone"])
            if self.run_attn_distance:
                metrics.update(self._attn_distance(method))
            if self.run_alignment_strong:
                metrics.update(self._alignment_strong(method))
            if self.continuous or self.blocks:
                metrics.update(self._probes(method))
                return metrics
            support = (self.eval_sets.probe_support.images, self.eval_sets.probe_support.labels)
            if self.run_knn:
                pred, truth = measurements.knn_predict(
                    method.encode, support, (query.images, query.labels), k=self.knn_k
                )
                metrics.update(self._accuracies("knn_acc", pred, truth))
            if self.run_linear:
                pred, truth = measurements.linear_predict(method.encode, support, (query.images, query.labels))
                metrics.update(self._accuracies("linear_acc", pred, truth))
            return metrics
        finally:
            method.train(was_training)

    def anchor_drift(self, reference: SSLMethod) -> None:
        """Pin the drift reference to a fixed model's embeddings of the probe set.

        By default drift is read against the first checkpoint of the monitored run. Anchoring
        replaces that with an independent, fixed reference — P1.1 anchors to the frozen warm well,
        Phase 0's "fixed, independently-certified reference, not a co-trained arm" principle. For a
        warm drive the well *is* the drive's starting state, so this measures drift from step 0
        rather than from after the first update. ``cka_drift`` stays meaningful across different
        models (it is rotation-invariant); ``cosine_drift`` is only meaningful when the reference
        shares the monitored model's coordinate frame (i.e. the model started from it).

        Args:
            reference: The frozen reference model (read in eval mode; its training mode restored).
        """
        was_training = reference.training
        reference.eval()
        try:
            surfaces = reference.embedding_surfaces(self.eval_sets.probe_query.images)
        finally:
            reference.train(was_training)
        names = surfaces if self.drift_surfaces else {"backbone": surfaces["backbone"]}
        self._z_ref0 = {name: z.detach().cpu().clone() for name, z in names.items()}
        self._anchored = True

    def state_dict(self) -> dict[str, Any]:
        """What the monitor keeps between readings: the drift reference, and which of its fixed view pairs are drawn.

        The pairs themselves are drawn again alike, from ``align_seed`` and the probe set (:meth:`redraw_views`).
        """
        return {
            "reference": dict(self._z_ref0),
            "anchored": self._anchored,
            "views": self._views_cached,
            "views_strong": self._views_strong_cached,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore :meth:`state_dict`, in place of any reference and view pairs held."""
        self._z_ref0 = dict(state["reference"])
        self._anchored = bool(state["anchored"])
        self._views_cached = self._views_strong_cached = False

    def redraw_views(self, method: SSLMethod, state: dict[str, Any]) -> None:
        """Draw the view pairs that ``state``'s monitor had already drawn. Restore the random generators after this.

        A draw seeds every generator and puts back only the CPU's, so on an accelerator the drive's own generator (MAE's
        masks) restarts at the reading that first draws a pair. A resumed drive must not restart it a second time.
        """
        if state["views"]:
            self._view_pair(method)
        if state["views_strong"]:
            self._view_pair_strong(method)

    def _probes(self, method: SSLMethod) -> dict[str, float]:
        """The canary probes at the output and at ``blocks``, with continuous scores if asked (P1.3.0).

        One forward pass per probe set captures the output embedding and each block's patch-token mean. The probes
        fit on the support and score the query, as :meth:`measure`'s default path does, so the output accuracies
        are the same numbers.
        """
        support, query = self.eval_sets.probe_support, self.eval_sets.probe_query
        sup, qry = self._features(method, support.images), self._features(method, query.images)
        num_classes = int(max(int(support.labels.max()), int(query.labels.max()))) + 1
        identity = lambda x: x  # noqa: E731 — features are pre-encoded
        out: dict[str, float] = {}
        for at in sup:
            prefix = "" if at == "" else f"{at}_"
            data = ((sup[at], support.labels), (qry[at], query.labels))
            probes = []
            if self.run_knn:
                probes.append(("knn", measurements.knn_predict_proba(identity, *data, num_classes, k=self.knn_k)))
            if self.run_linear:
                probes.append(("linear", measurements.linear_predict_proba(identity, *data, num_classes)))
            for name, (pred, truth, proba) in probes:
                out.update(self._accuracies(f"{prefix}{name}_acc", pred, truth))
                if self.continuous:
                    rows = torch.arange(len(truth))
                    picked = torch.as_tensor(proba)[rows, torch.as_tensor(truth).long()]
                    onehot = torch.nn.functional.one_hot(torch.as_tensor(truth).long(), num_classes).double()
                    nll = -torch.log(picked.clamp_min(1e-6))
                    brier = ((torch.as_tensor(proba) - onehot) ** 2).sum(dim=1)
                    out.update(self._means(f"{prefix}{name}_nll", nll))
                    out.update(self._means(f"{prefix}{name}_brier", brier))
        return out

    def _features(self, method: SSLMethod, images: torch.Tensor) -> dict[str, torch.Tensor]:
        """The output embedding (key ``""``) and each block's patch-token mean (``blkNN``), in one forward pass."""
        captured: dict[int, torch.Tensor] = {}
        blocks = method.encoder.blocks if self.blocks else []
        handles = [
            blocks[b - 1].register_forward_hook(
                lambda _m, _i, o, b=b: captured.__setitem__(b, o[:, 1:, :].mean(dim=1).float().cpu())
            )
            for b in self.blocks
        ]
        try:
            output = method.encode(images).float().cpu()
        finally:
            for handle in handles:
                handle.remove()
        return {"": output, **{f"blk{b:02d}": captured[b] for b in self.blocks}}

    def _means(self, key: str, values: torch.Tensor) -> dict[str, float]:
        """The pooled mean of a per-image score under ``key``, plus one ``<key>_<group>`` per probe-query group."""
        out = {key: float(values.mean().item())}
        groups = self.eval_sets.probe_query.groups
        if groups is not None:
            for gid in sorted(set(groups.tolist())):
                name = group_key(self.eval_sets.group_names.get(gid, str(gid)))
                out[f"{key}_{name}"] = float(values[groups == gid].mean().item())
        return out

    def _accuracies(self, key: str, pred: object, truth: object) -> dict[str, float]:
        """Pooled probe accuracy under ``key``, plus one ``<key>_<group>`` per probe-query group."""
        correct = torch.as_tensor(pred) == torch.as_tensor(truth)
        out = {key: float(correct.float().mean().item())}
        groups = self.eval_sets.probe_query.groups
        if groups is not None:
            for gid in sorted(set(groups.tolist())):
                name = group_key(self.eval_sets.group_names.get(gid, str(gid)))
                out[f"{key}_{name}"] = float(correct[groups == gid].float().mean().item())
        return out

    def _geometry(self, name: str, z: torch.Tensor) -> dict[str, float]:
        """Collapse-geometry instruments for one embedding surface.

        RankMe is read on the raw embedding (scale-invariant; exactly the P0.2.1 quantity). The
        VICReg variance/covariance terms are read on the **L2-normalized** embedding, so they
        measure directional collapse rather than a raw change of scale (a representation can
        shrink in norm without collapsing) — the normalization the P0.2.2 calibration uses.
        Uniformity L2-normalizes internally.

        Args:
            name: Surface name (``"backbone"``, ``"proj"``, …).
            z: The surface embedding ``[M, d]``.

        Returns:
            ``{metric+suffix: value}`` for this surface.
        """
        s = _surface_suffix(name)
        z_unit = torch.nn.functional.normalize(z, dim=1)
        return {
            f"rankme{s}": measurements.rankme(z),
            f"mean_feature_var{s}": float(measurements.feature_variance(z_unit).mean().item()),
            f"offdiag_cov{s}": measurements.offdiag_covariance(z_unit),
            f"uniformity{s}": measurements.uniformity(z),
        }

    def _alignment(self, method: SSLMethod) -> dict[str, float]:
        """Positive-pair alignment per surface, on a fixed view-pair of the probe set.

        The pair is drawn once (under an isolated, fixed RNG so it neither varies across
        checkpoints nor perturbs the training RNG) and reused, so the alignment series reflects
        the model moving, not the augmentation resampling. Returns ``{}`` for methods that
        expose no positive pair.

        Args:
            method: The live SSL method.

        Returns:
            ``{"alignment"+suffix: value}`` per surface, or ``{}`` if unsupported.
        """
        views = self._view_pair(method)
        if views is None:
            return {}
        surf_a = method.embedding_surfaces(views[0])
        surf_b = method.embedding_surfaces(views[1])
        return {
            f"alignment{_surface_suffix(name)}": measurements.alignment(surf_a[name], surf_b[name]) for name in surf_a
        }

    def _seed_views(self, seed: int) -> None:
        """Seed the draw of a view pair: the CPU's generator alone, or every device's (``keep_device_rng``)."""
        if self.keep_device_rng:
            torch.default_generator.manual_seed(seed)  # the pair is drawn from CPU images, so from this one
        else:
            torch.manual_seed(seed)

    def _view_pair(self, method: SSLMethod) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Draw (once) and cache a deterministic positive pair of the probe-query set.

        Uses a fixed seed and restores the global RNG state afterwards, so the pair is stable
        across checkpoints and the draw does not disturb training-order/augmentation RNG.

        Args:
            method: The live SSL method (supplies the augmentation via ``make_views``).

        Returns:
            The cached ``(view_a, view_b)`` pair, or ``None`` if the method exposes none.
        """
        if not self._views_cached:
            rng_state = torch.random.get_rng_state()
            try:
                self._seed_views(self.align_seed)
                self._views = method.make_views(self.eval_sets.probe_query.images)
            finally:
                torch.random.set_rng_state(rng_state)
            self._views_cached = True
        return self._views

    def _clusterability(self, z_backbone: torch.Tensor) -> float:
        """P0.5.2 unsupervised-clusterability reader on the backbone rep.

        The k-means cluster count is the probe set's class *count* (dataset metadata, not the
        per-sample labels) — a label-free proxy for the separability the frozen probe measures
        with labels.

        Args:
            z_backbone: The backbone-surface embeddings of the probe-query set ``[M, d]``.

        Returns:
            The silhouette clusterability in ``[-1, 1]`` (higher = more separable).
        """
        labels = self.eval_sets.probe_query.labels
        lab = labels if isinstance(labels, torch.Tensor) else torch.as_tensor(labels)
        n_clusters = int(torch.unique(lab).numel())
        return measurements.clusterability(z_backbone, n_clusters, seed=self.align_seed)

    def _attn_distance(self, method: SSLMethod) -> dict[str, float]:
        """P0.5.2 mean-attention-distance reader, averaged over blocks and heads.

        Reads the encoder's self-attention on the fixed probe-query set (a read-only forward that
        never touches training). Returns ``{}`` for encoders that expose no ``attention_maps``.

        Args:
            method: The live SSL method.

        Returns:
            ``{"attn_distance": value}`` in patch units, or ``{}`` if unsupported.
        """
        encoder = method.encoder
        if not hasattr(encoder, "attention_maps"):
            return {}
        attns = encoder.attention_maps(self.eval_sets.probe_query.images)  # list of [B, heads, T, T]
        stacked = torch.stack(attns, dim=0)  # [depth, B, heads, T, T]; leading axes averaged inside
        return {"attn_distance": measurements.mean_attention_distance(stacked, encoder.grid_size)}

    def _alignment_strong(self, method: SSLMethod) -> dict[str, float]:
        """P0.5.2 alignment-under-stronger-aug reader, at the backbone surface.

        Uses a fixed strong-augment positive pair (drawn once under an isolated RNG, reused across
        checkpoints). Returns ``{}`` for methods exposing no strong-augment pair.

        Args:
            method: The live SSL method.

        Returns:
            ``{"alignment_strong": value}`` at the backbone, or ``{}`` if unsupported.
        """
        views = self._view_pair_strong(method)
        if views is None:
            return {}
        return {"alignment_strong": measurements.alignment(method.encode(views[0]), method.encode(views[1]))}

    def _view_pair_strong(self, method: SSLMethod) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Draw (once) and cache a deterministic *strong*-augment positive pair of the probe set.

        Mirrors :meth:`_view_pair` but calls ``make_views_strong`` and uses a distinct seed
        (``align_seed + 1``) so the strong pair is independent of the light pair; restores the
        global RNG afterwards so training order/augmentation is undisturbed.

        Args:
            method: The live SSL method (supplies the strong augmentation).

        Returns:
            The cached strong ``(view_a, view_b)`` pair, or ``None`` if the method exposes none.
        """
        if not self._views_strong_cached:
            rng_state = torch.random.get_rng_state()
            try:
                self._seed_views(self.align_seed + 1)
                self._views_strong = method.make_views_strong(self.eval_sets.probe_query.images)
            finally:
                torch.random.set_rng_state(rng_state)
            self._views_strong_cached = True
        return self._views_strong

    def _drift(self, name: str, z_query: torch.Tensor) -> dict[str, float]:
        """Compute drift of the fixed probe set at surface ``name`` vs. its first-checkpoint embeddings.

        The first call for a surface stores its reference embeddings and reports zero drift; later
        calls compare against that stored reference. The backbone keys are unsuffixed
        (``cka_drift`` / ``cosine_drift``); other surfaces carry a ``_<name>`` suffix (``_proj``).

        Args:
            name: Surface name (``"backbone"``, ``"proj"``, …).
            z_query: Current embeddings of the fixed probe-query set at that surface.

        Returns:
            ``{"cka_drift"+suffix: ..., "cosine_drift"+suffix: ...}``.
        """
        s = _surface_suffix(name)
        ref = self._z_ref0.get(name)
        if ref is None:
            if self._anchored:  # the anchor has no such surface: this one falls back to the run's own t0
                logger.warning(f"drift anchor has no '{name}' surface — its drift reads from the first checkpoint")
            self._z_ref0[name] = z_query.clone()
            return {f"cka_drift{s}": 0.0, f"cosine_drift{s}": 0.0}
        return {
            f"cka_drift{s}": measurements.cka_drift(ref, z_query),
            f"cosine_drift{s}": measurements.cosine_drift(ref, z_query),
        }
