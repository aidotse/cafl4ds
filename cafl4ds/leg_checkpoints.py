"""Leg-boundary checkpoints — save the full method at the end of every leg of a drive (P1.1.0).

The deploy corpus logs label-free and frozen-probe readings every step, but some reads are too costly
to run inline — P1.3's fine-tune probe chief among them (Phase 0 read MAE forgetting only through
frozen probes, which can understate it). :class:`CheckpointingStream` wraps a stream so the method is
saved (encoder *and* head, via :func:`cafl4ds.warmup.save_well`) at a fixed set of steps, for any such
read to run post hoc.

It wraps the stream rather than the loop, so the Phase-0 :class:`~cafl4ds.loop.StreamingLoop` runs
untouched: the loop trains on a batch only after the stream yields it, so saving *just before*
yielding the batch at step ``s`` captures the state after every batch ``< s`` — the end of the previous
leg when ``s`` opens a new one. A final checkpoint is saved once the stream is exhausted.

Each index entry records ``batches_seen`` — batches *delivered* before the save, not optimizer steps:
the loop skips a batch the filter leaves too small to update on, so the two can differ. The index is
written even when the loop stops early (divergence breaks it before the stream is exhausted); an
early stop leaves no ``final.pt``. The wrapper is single-pass: ``batch.step`` restarts on a second
pass, which would overwrite the first pass's checkpoints, so re-iterating raises.

:class:`AveragingStream` uses the same wrapping to keep a weight average beside the drive (P1.2.4).
"""

from __future__ import annotations

import copy
import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch

from cafl4ds.data.streams import StreamBatch
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.warmup import save_well


class CheckpointingStream:
    """A stream wrapper that saves the full method before the batches at ``steps``, and at the end."""

    def __init__(
        self,
        stream: Iterable[StreamBatch],
        method: SSLMethod,
        steps: Iterable[int],
        out_dir: str | Path,
        saved: Iterable[dict[str, int | str]] = (),
        seen: int = 0,
    ) -> None:
        """Wrap ``stream``.

        Args:
            stream: The stream the loop iterates (its length, if any, is passed through).
            method: The method the loop trains (the object saved — not a copy).
            steps: The steps to checkpoint *before* (e.g. the walk's leg-boundary steps).
            out_dir: Directory the ``step<NNNNN>.pt`` / ``final.pt`` checkpoints and their
                ``index.json`` land in.
            saved: The index entries the drive wrote before it was stopped (a full-state resume; P1.3.0).
            seen: The batches it had delivered by then.
        """
        self.stream = stream
        self.method = method
        self.steps = sorted({int(s) for s in steps})
        self.out_dir = Path(out_dir)
        self.saved: list[dict[str, int | str]] = [dict(entry) for entry in saved]
        self.seen = seen
        self._iterated = False

    def __len__(self) -> int:
        """The wrapped stream's batch count."""
        return len(self.stream)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[StreamBatch]:
        """Yield the wrapped stream's batches, checkpointing before each configured step and at the end.

        Raises:
            RuntimeError: On a second pass (multi-epoch use would overwrite the first pass's files).
        """
        if self._iterated:
            raise RuntimeError("CheckpointingStream is single-pass; a second pass would overwrite its checkpoints.")
        self._iterated = True
        return self._checkpointed()

    def _checkpointed(self) -> Iterator[StreamBatch]:
        """The checkpointing generator behind :meth:`__iter__` (writes the index however it stops)."""
        pending = set(self.steps)
        seen = self.seen
        try:
            for batch in self.stream:
                if batch.step in pending:
                    self._save(f"step{batch.step:05d}.pt", batches_seen=seen)
                seen += 1
                yield batch
            self._save("final.pt", batches_seen=seen)
        finally:
            self.out_dir.mkdir(parents=True, exist_ok=True)
            (self.out_dir / "index.json").write_text(json.dumps(self.saved, indent=2), encoding="utf-8")

    def _save(self, filename: str, *, batches_seen: int) -> None:
        """Save the method and record how many delivered batches the checkpoint covers."""
        save_well(self.method, self.out_dir / filename)
        self.saved.append({"file": filename, "batches_seen": batches_seen})


class AveragingStream:
    """A stream wrapper that keeps an exponential moving average of the method's weights (P1.2.4).

    The shadow starts as a copy of the method when iteration begins (on the loop's device) and folds in
    the live weights after every delivered batch — the wrapper resumes only once the loop has trained on
    the batch it yielded. Float parameters and buffers are averaged; integer buffers are copied. Once the
    wrapped stream is exhausted, the shadow is saved as a full method at ``out_path`` (the drive's
    ``ema_final.pt``), readable like any checkpoint.

    **The start's share.** Started at the well with no correction, after ``t`` batches the shadow still holds
    ``decay ** t`` of the start (0.999 ** 1,748 ≈ 17% for P1.2.4's EMA arm), so the "average" is partly an
    interpolation back toward the start. ``bias_correction`` removes it: the average is that of a shadow started
    at zero and divided by ``1 - decay ** t`` (Adam's correction), folded in recursively as a lerp toward the live
    weights by ``(1 - decay) / (1 - decay ** t)`` — the start's weight is zero from the first batch (P1.2 audit,
    A5; off = P1.2.4 as run).
    """

    def __init__(
        self,
        stream: Iterable[StreamBatch],
        method: SSLMethod,
        decay: float,
        out_path: str | Path,
        bias_correction: bool = False,
    ) -> None:
        """Wrap ``stream``.

        Args:
            stream: The stream the loop iterates (its length, if any, is passed through).
            method: The method the loop trains (read after every batch, never modified).
            decay: The EMA decay per batch, in ``[0, 1)``.
            out_path: Where the averaged method is saved at the end.
            bias_correction: Drop the start's share from the average (see the class docstring).

        Raises:
            ValueError: If ``decay`` is outside ``[0, 1)``.
        """
        if not 0.0 <= decay < 1.0:
            raise ValueError(f"decay must be in [0, 1); got {decay}.")
        self.stream = stream
        self.method = method
        self.decay = decay
        self.out_path = Path(out_path)
        self.bias_correction = bias_correction
        self.shadow: SSLMethod | None = None
        self._folds = 0
        self._resumed: dict[str, Any] | None = None

    def state_dict(self) -> dict[str, Any]:
        """The average so far and the batches folded into it (once iteration has begun)."""
        if self.shadow is None:
            raise RuntimeError("the average starts with the drive: there is no state to save before it.")
        return {"shadow": self.shadow.state_dict(), "folds": self._folds}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Continue a saved average, rather than start one from the method, when iteration begins."""
        self._resumed = state

    def __len__(self) -> int:
        """The wrapped stream's batch count."""
        return len(self.stream)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[StreamBatch]:
        """Yield the wrapped stream's batches, averaging after each and saving the average at the end."""
        self.shadow = shadow = copy.deepcopy(self.method)
        self._folds = 0
        if self._resumed is not None:
            shadow.load_state_dict(self._resumed["shadow"])
            self._folds = int(self._resumed["folds"])
            self._resumed = None
        for batch in self.stream:
            yield batch
            self._fold(shadow)
        save_well(shadow, self.out_path)

    def _fold(self, shadow: SSLMethod) -> None:
        """Fold the live weights into ``shadow``: ``shadow = decay * shadow + (1 - decay) * live``.

        With ``bias_correction`` the weight on ``live`` is ``(1 - decay) / (1 - decay ** t)`` at fold ``t``.
        """
        self._folds += 1
        weight = 1.0 - self.decay
        if self.bias_correction:
            weight /= 1.0 - self.decay**self._folds
        live = self.method.state_dict()
        with torch.no_grad():
            for name, value in shadow.state_dict().items():
                if value.is_floating_point():
                    value.lerp_(live[name], weight)
                else:
                    value.copy_(live[name])
