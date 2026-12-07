"""Unit tests for the leg-boundary checkpointer (``cafl4ds.leg_checkpoints``)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from cafl4ds.data.attributes import SyntheticAttributeSource
from cafl4ds.data.regime import RegimeStream
from cafl4ds.leg_checkpoints import AveragingStream, CheckpointingStream


def _stream() -> RegimeStream:
    """A small three-regime walk."""
    source = SyntheticAttributeSource(num_regimes=3, num_canary_classes=2, per_cell=12, img_size=8, long_tail=False)
    return RegimeStream(source, batch_size=8, support_per_canary=3, query_per_canary=3)


def _drive(wrapped: CheckpointingStream | AveragingStream, module: torch.nn.Linear) -> None:
    """Consume the stream like the loop does: train on each batch only after it is yielded.

    The "training" stamps the module's bias with the number of completed steps, so a checkpoint's
    bias says exactly which state it captured.
    """
    for batch in wrapped:
        with torch.no_grad():
            module.bias.fill_(float(batch.step + 1))


def test_checkpoints_land_at_leg_boundaries_and_the_end(tmp_path: Path) -> None:
    """One checkpoint per leg boundary plus ``final.pt``, indexed in ``index.json``."""
    stream = _stream()
    module = torch.nn.Linear(1, 1)
    wrapped = CheckpointingStream(stream, module, stream.leg_boundary_steps, tmp_path)
    assert len(wrapped) == len(stream)
    _drive(wrapped, module)
    expected = [f"step{s:05d}.pt" for s in stream.leg_boundary_steps] + ["final.pt"]
    assert sorted(p.name for p in tmp_path.glob("*.pt")) == sorted(expected)
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["file"] for e in index] == expected


def test_a_boundary_checkpoint_captures_the_end_of_the_previous_leg(tmp_path: Path) -> None:
    """The checkpoint before step ``s`` holds the state after exactly ``s`` completed steps."""
    stream = _stream()
    module = torch.nn.Linear(1, 1)
    _drive(CheckpointingStream(stream, module, stream.leg_boundary_steps, tmp_path), module)
    for step in stream.leg_boundary_steps:
        state = torch.load(tmp_path / f"step{step:05d}.pt")
        assert float(state["bias"]) == float(step)
    final = torch.load(tmp_path / "final.pt")
    assert float(final["bias"]) == float(len(stream))
    index = json.loads((tmp_path / "index.json").read_text())
    assert index[-1]["batches_seen"] == len(stream)


def test_wrapping_does_not_change_the_delivered_batches(tmp_path: Path) -> None:
    """The wrapper is transparent: same batches, same order."""
    stream = _stream()
    plain = list(stream)
    wrapped = list(CheckpointingStream(stream, torch.nn.Linear(1, 1), [], tmp_path))
    assert len(plain) == len(wrapped)
    assert all(torch.equal(a.images, b.images) and a.era == b.era for a, b in zip(plain, wrapped, strict=True))


def test_an_early_stop_still_writes_the_index_without_a_final(tmp_path: Path) -> None:
    """A loop that breaks mid-stream (divergence) still leaves an index of the checkpoints it saved."""
    stream = _stream()
    module = torch.nn.Linear(1, 1)
    first = stream.leg_boundary_steps[0]
    for batch in CheckpointingStream(stream, module, stream.leg_boundary_steps, tmp_path):
        if batch.step == first:
            break
    index = json.loads((tmp_path / "index.json").read_text())
    assert [e["file"] for e in index] == [f"step{first:05d}.pt"]
    assert not (tmp_path / "final.pt").exists()


def test_a_second_pass_is_rejected(tmp_path: Path) -> None:
    """Re-iterating (multi-epoch use) raises rather than overwrite the first pass's checkpoints."""
    wrapped = CheckpointingStream(_stream(), torch.nn.Linear(1, 1), [], tmp_path)
    list(wrapped)
    with pytest.raises(RuntimeError, match="single-pass"):
        iter(wrapped)


def test_averaging_stream_folds_each_trained_state_and_saves_the_average(tmp_path: Path) -> None:
    """The shadow folds in the state after every batch (the loop trains before resuming the wrapper)."""
    stream = _stream()
    module = torch.nn.Linear(1, 1)
    with torch.no_grad():
        module.bias.fill_(0.0)
    wrapped = AveragingStream(stream, module, decay=0.5, out_path=tmp_path / "ema_final.pt")
    assert len(wrapped) == len(stream)
    _drive(wrapped, module)  # the bias after batch t is t + 1
    expected = 0.0
    for t in range(len(stream)):
        expected = 0.5 * expected + 0.5 * (t + 1)
    saved = torch.load(tmp_path / "ema_final.pt")
    assert saved["bias"].item() == pytest.approx(expected)
    assert module.bias.item() == len(stream)  # the live module is never touched
    with pytest.raises(ValueError):
        AveragingStream(stream, module, decay=1.0, out_path=tmp_path / "x.pt")


def test_bias_corrected_average_gives_the_start_no_weight(tmp_path: Path) -> None:
    """P1.2 audit A5: corrected, the average is the live weights' alone; uncorrected, decay^t of the start stays."""
    stream = _stream()
    decay = 0.9
    for start in (0.0, 100.0):  # the corrected average does not depend on where the shadow started
        module = torch.nn.Linear(1, 1)
        with torch.no_grad():
            module.bias.fill_(start)
        out = tmp_path / f"ema_{start}.pt"
        _drive(AveragingStream(stream, module, decay=decay, out_path=out, bias_correction=True), module)
        steps = len(stream)
        weights = [(1 - decay) * decay ** (steps - t) for t in range(1, steps + 1)]  # the live bias after t is t
        expected = sum(w * t for w, t in zip(weights, range(1, steps + 1), strict=True)) / sum(weights)
        assert torch.load(out)["bias"].item() == pytest.approx(expected, rel=1e-5)
    module = torch.nn.Linear(1, 1)
    with torch.no_grad():
        module.bias.fill_(100.0)
    _drive(AveragingStream(stream, module, decay=decay, out_path=tmp_path / "as_run.pt"), module)
    share = decay ** len(stream)  # as run: the start keeps this share of the average
    as_run = torch.load(tmp_path / "as_run.pt")["bias"].item()
    assert as_run == pytest.approx((1 - share) * expected + share * 100.0, rel=1e-5)
