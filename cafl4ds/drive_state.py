"""A drive's full state, saved and restored, so a stopped drive continues as the drive that was never stopped (P1.3.0).

A long drive is split across jobs, and P1.4 branches from the middle of one. A model checkpoint is not enough for
either: it restarts the optimizer, the schedules and the random draws, and that alone moves a drive (P1.1.3, P1.1.4).

**What a drive carries from one step to the next**, each a key of the saved state:

=============  =========================================================================================================
``method``     every weight and buffer: heads, batch-norm statistics, DINO's teacher and centre
``schedules``  what the method counts outside its weights: DINO's step, which sets the teacher's momentum
``optimizer``  AdamW's moments and step counts, and each group's current learning rate
``scheduler``  the learning-rate schedule's step
``rng``        the random generators a step may draw from: torch's on the CPU (crops, jitter), the accelerator's own
               (MAE's masks are drawn there), Python's and NumPy's (no current arm uses either)
``averaging``  the optional weight average, and the batches folded into it
``filter``     the selection filter's memory (a reservoir's frames, count and generator)
``monitor``    the drift reference (the anchor, or the drive's own first reading), and whether the fixed view pairs are
               drawn yet: the reading that draws them restarts the accelerator's generator
``run_log``    every line logged so far, so the finished drive's corpus and report cover the whole drive
``progress``   the last step trained and its era, for the closing health reading
``index``      the model checkpoints saved so far
``branch``     the branch record, when the drive is itself a branch
=============  =========================================================================================================

Not saved, because a relaunch rebuilds it alike: the stream (from its seed; its digest is saved and checked), the canary
and the monitor's fixed view pairs themselves. The stream's own generator is not saved either: a drive draws nothing
from it once the stream is built.

**When.** :class:`StateSaver` wraps the stream, as the checkpointing wrapper does. It saves before the batch at a chosen
step is requested, when the previous step is complete, its health reading included. A save goes to a temporary file that
then takes the target's name, so a kill never leaves a broken state.

**What a resume refuses.** :func:`check_resume` compares the drive with the saved one: its config, the frames it has
streamed and those it is about to stream, and its length when a schedule depends on it.
"""

from __future__ import annotations

import os
import random
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np
import torch
from loguru import logger

from cafl4ds.data.streams import StreamBatch
from cafl4ds.leg_checkpoints import AveragingStream, CheckpointingStream
from cafl4ds.monitor import HealthMonitor
from cafl4ds.ssl.base import SSLMethod

if TYPE_CHECKING:
    from cafl4ds.loop import StreamingLoop

VERSION = 1
LATEST = "state_latest.pt"
FINAL = "state_final.pt"

# Config a relaunch may change and still be the same drive: how long it runs, how it is read, what it saves.
_FREE = (
    "max_steps",
    "full_state",
    "checkpoint_legs",
    "checkpoint_steps",
    "checkpoint_every",
    "checkpoint_start",
    "stream.n_frames",
    "stream.n_cycles",
    "stream.workers",
    "stream.prefetch",
)
# Config a branch may not change, because the saved state would silently win over it.
_CARRIED = ("optim", "param_groups", "schedule", "device", "ema", "ema_bias_correction", "filter")


class DriveStream(Protocol):
    """What the checks need of a drive's stream (:class:`~cafl4ds.data.regime.RegimeStream` or the video stream)."""

    def __len__(self) -> int:
        """The batches the stream delivers."""

    def frames_digest(self, steps: int) -> str:
        """A digest of the first ``steps`` batches' frames."""


# ---- random generators ----


def _device_random(device: torch.device) -> ModuleType | None:
    """The accelerator's module with ``get_rng_state`` / ``set_rng_state`` (``None`` on the CPU)."""
    return None if device.type == "cpu" else torch.get_device_module(device)


def rng_state(device: torch.device) -> dict[str, Any]:
    """The state of every global random generator a step may draw from."""
    kind, keys, position, has_gauss, gauss = np.random.get_state()  # noqa: NPY002  (the global one is what may be used)
    module = _device_random(device)
    return {
        "torch": torch.get_rng_state(),
        "device": module.get_rng_state().cpu() if module is not None else None,
        "python": random.getstate(),
        "numpy": [kind, torch.from_numpy(keys.astype(np.int64)), position, has_gauss, gauss],
    }


def set_rng_state(state: Mapping[str, Any], device: torch.device) -> None:
    """Restore :func:`rng_state`.

    Raises:
        ValueError: If the state was saved on another kind of device, whose generator it cannot restore.
    """
    module = _device_random(device)
    if (module is None) != (state["device"] is None):
        raise ValueError(f"the saved state's random generators are not those of a drive on {device.type}.")
    torch.set_rng_state(state["torch"])
    if module is not None:
        module.set_rng_state(state["device"])
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    kind, keys, *rest = state["numpy"]
    np.random.set_state((kind, keys.numpy().astype(np.uint32), *rest))  # noqa: NPY002


# ---- the file ----


def _on_cpu(value: Any) -> Any:  # noqa: ANN401  (any nesting of a state's values)
    """``value`` with every tensor in it on the CPU (saving an ``hpu`` tensor trips a Habana storage-copy bug)."""
    if isinstance(value, torch.Tensor):
        return value.detach().contiguous().cpu()
    if isinstance(value, dict):
        return {k: _on_cpu(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_on_cpu(v) for v in value)
    return value


def save_state(state: Mapping[str, Any], path: str | Path) -> Path:
    """Write a state so that ``path`` only ever holds a complete one, whenever the process is killed."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".tmp")
    with partial.open("wb") as handle:
        torch.save(_on_cpu(dict(state)), handle)
        handle.flush()
        os.fsync(handle.fileno())  # on disk before the rename, should the host go down too
    os.replace(partial, destination)
    logger.info(f"saved the drive's full state at step {state['step']} to {destination}")
    return destination


def load_state(path: str | Path) -> dict[str, Any]:
    """Read a saved state, its tensors on the CPU.

    Raises:
        FileNotFoundError: If there is no such file.
        ValueError: If the file is no full drive state, or one of another version.
    """
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"full drive state not found: {source}")
    state = torch.load(source, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or "version" not in state:
        raise ValueError(f"{source} is no full drive state (a model checkpoint resumes through resume.checkpoint).")
    if state["version"] != VERSION:
        raise ValueError(f"{source} is a full drive state of version {state['version']}; this code reads {VERSION}.")
    return state


# ---- what a resume refuses ----


def _flat(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        out |= _flat(value, f"{name}.") if isinstance(value, Mapping) and value else {name: value}
    return out


def config_changes(saved: Mapping[str, Any], now: Mapping[str, Any]) -> dict[str, list[Any]]:
    """The settings that differ, as ``{key: [saved, now]}``, leaving out those a drive may change and stay itself."""
    old, new = _flat(saved), _flat(now)
    return {
        key: [old.get(key), new.get(key)]
        for key in sorted(old.keys() | new.keys())
        if old.get(key) != new.get(key) and not _under(key, _FREE)
    }


def _under(key: str, sections: Iterable[str]) -> bool:
    return any(key == s or key.startswith(f"{s}.") for s in sections)


def stream_record(stream: DriveStream, step: int) -> dict[str, Any]:
    """What identifies the frames a drive streams: up to ``step``, and to the stream's end."""
    return {"length": len(stream), "seen": stream.frames_digest(step), "all": stream.frames_digest(len(stream))}


def check_resume(
    state: Mapping[str, Any], config: Mapping[str, Any], stream: DriveStream, *, length_free: bool, branch: bool
) -> dict[str, list[Any]]:
    """Refuse a resume that could not be the drive that was saved, or a sound branch of it.

    A relaunched drive must have the saved config, apart from its length, how it is read and what it saves. A branch
    may change the rest too (a collapse switch, say), except what the saved state carries itself: a changed learning
    rate would silently be the saved one.

    Args:
        state: The saved state.
        config: The drive's resolved config.
        stream: The drive's stream, rebuilt.
        length_free: Whether no schedule depends on the drive's length.
        branch: Whether this is a branch from the state, rather than the same drive relaunched.

    Returns:
        A branch's changed settings (:func:`config_changes`; empty for a relaunched drive).

    Raises:
        ValueError: If the config, the stream or the length does not allow the resume; the message says which.
    """
    changes = config_changes(state["config"], config)
    refused = {k: v for k, v in changes.items() if not branch or _under(k, _CARRIED)}
    if branch:  # where the branch comes from is no change of its settings
        changes = {k: v for k, v in changes.items() if not _under(k, ("resume", "damage"))}
        refused = {k: v for k, v in refused.items() if k in changes}
    if refused:
        shown = ", ".join(f"{k}: saved {old!r}, now {new!r}" for k, (old, new) in refused.items())
        raise ValueError(f"the saved drive cannot continue under this config ({shown}).")
    saved, step = state["stream"], int(state["step"])
    if len(stream) != saved["length"] and not length_free:
        raise ValueError(
            f"the saved drive's stream is {saved['length']} batches long and this one {len(stream)}, and a schedule "
            "spans the drive. Only open-ended schedules let a drive be lengthened or cut."
        )
    if any(_under(k, ("stream", "data")) for k in changes):
        return changes  # a branch onto another stream, on purpose
    if len(stream) < step or stream.frames_digest(step) != saved["seen"]:
        raise ValueError(f"the rebuilt stream's first {step} batches are not the ones the saved drive streamed.")
    if len(stream) >= saved["length"] and stream.frames_digest(saved["length"]) != saved["all"]:
        raise ValueError("the rebuilt stream does not go on as the saved drive's would have.")
    return changes


# ---- saving and restoring ----


def capture(
    loop: StreamingLoop, step: int, averaging: AveragingStream | None, checkpoints: CheckpointingStream | None
) -> dict[str, Any]:
    """Everything the drive carries into ``step`` (see the module's table), once the step before it is complete."""
    return {
        "version": VERSION,
        "step": step,
        "method": loop.method.state_dict(),
        "schedules": loop.method.drive_state(),
        "optimizer": loop.optimizer.state_dict(),
        "scheduler": loop.scheduler.state_dict() if loop.scheduler is not None else None,
        "rng": rng_state(loop.device),
        "averaging": averaging.state_dict() if averaging is not None else None,
        "filter": loop.selection_filter.state_dict(),
        "monitor": loop.monitor.state_dict(),
        "run_log": loop.run_logger.history(),
        "progress": {"last_step": loop.last_step, "last_era": loop.last_era, "prev_era": loop.prev_era},
        "index": checkpoints.saved if checkpoints is not None else [],
    }


def restore_model(method: SSLMethod, monitor: HealthMonitor, state: Mapping[str, Any]) -> None:
    """Put back the model and the monitor's reference: what a branch reads and damages before it drives."""
    method.load_state_dict(state["method"])
    method.load_drive_state(state["schedules"])
    monitor.load_state_dict(state["monitor"])


def restore_rest(loop: StreamingLoop, state: Mapping[str, Any], averaging: AveragingStream | None) -> None:
    """Put back everything else, the random generators last (the run log is restored where the logger is built)."""
    loop.method.to(loop.device)  # before the optimizer, whose moments go to its parameters' device
    loop.optimizer.load_state_dict(state["optimizer"])
    if loop.scheduler is not None:
        loop.scheduler.load_state_dict(state["scheduler"])
    if averaging is not None:
        averaging.load_state_dict(state["averaging"])
    loop.selection_filter.load_state_dict(state["filter"])
    loop.last_step = int(state["progress"]["last_step"])
    loop.last_era = int(state["progress"]["last_era"])
    loop.prev_era = state["progress"]["prev_era"]
    loop.monitor.redraw_views(loop.method, state["monitor"])  # it moves the generators, so they come last
    set_rng_state(state["rng"], loop.device)


class StateSaver:
    """A stream wrapper that saves the drive's full state before chosen steps.

    It sits outside the checkpointing wrapper and inside the averaging one. So when it saves, the last batch is
    trained, read and folded into the average, and nothing of the next one has begun.
    """

    def __init__(
        self,
        stream: Iterable[StreamBatch],
        out_dir: str | Path,
        record: Mapping[str, Any],
        identify: DriveStream,
        *,
        start: int = 0,
        steps: Iterable[int] = (),
        every: int | None = None,
        final: bool = False,
        checkpoints: CheckpointingStream | None = None,
    ) -> None:
        """Wrap ``stream``.

        Args:
            stream: The stream the loop iterates (sized), its first batch at step ``start``.
            out_dir: Where the states land: ``state<NNNNN>.pt``, ``state_latest.pt`` and ``state_final.pt``.
            record: What goes into every state as it is: the drive's resolved ``config``, its ``branch`` record and
                its ``git_sha``.
            identify: The drive's own stream, whose digest identifies the frames.
            start: The step the drive starts or resumes at.
            steps: Steps to keep a state of (branch points).
            every: Replace the latest state before every step that is a multiple of this. The step the drive
                starts at is left out.
            final: Also keep the state at the drive's end, from which a longer drive can go on.
            checkpoints: The checkpointing wrapper, whose index is part of the state.

        Raises:
            ValueError: If ``every`` is not positive.
        """
        if every is not None and every <= 0:
            raise ValueError(f"full_state.every must be > 0; got {every}.")
        self.stream = stream
        self.out_dir = Path(out_dir)
        self.record = dict(record)
        self.identify = identify
        self.start = start
        self.steps = {int(s) for s in steps}
        self.every = every
        self.final = final
        self.checkpoints = checkpoints
        self.averaging: AveragingStream | None = None
        self.loop: StreamingLoop | None = None  # set once the loop that drives this stream is built

    def __len__(self) -> int:
        """The wrapped stream's batch count."""
        return len(self.stream)  # type: ignore[arg-type]

    def __iter__(self) -> Iterator[StreamBatch]:
        """Yield the wrapped stream's batches, saving the state before the chosen steps and at the end."""
        batches, step, end = iter(self.stream), self.start, self.start + len(self)
        while step < end:
            self._save_at(step)
            batch = next(batches)
            if batch.step != step:
                raise RuntimeError(f"the stream delivered step {batch.step} where step {step} was due.")
            yield batch
            step += 1
        self._save_at(end)
        yield from batches  # nothing is left, but the wrappers inside do their closing work now

    def _save_at(self, step: int) -> None:
        """Save the state under every name due at ``step``."""
        end = self.start + len(self)
        names = [f"state{step:05d}.pt"] if step in self.steps else []
        if self.every is not None and step > self.start and step % self.every == 0 and step < end:
            names.append(LATEST)
        if self.final and step == end:
            names.append(FINAL)
        if not names:
            return
        if self.loop is None:
            raise RuntimeError("a StateSaver saves the loop that iterates it: set its `loop` first.")
        state = capture(self.loop, step, self.averaging, self.checkpoints)
        state |= {"stream": stream_record(self.identify, step), **self.record}
        for name in names:
            save_state(state, self.out_dir / name)
