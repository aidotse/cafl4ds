"""What drives, reads and checkpoints cost: the timing instruments of P1.3.0's cost model.

``scripts/measure_cost.py`` runs the measurements with these and ``scripts/summarize_cost.py`` turns them into the cost
of a drive and of a read. The instruments sit *around* the code a drive runs, so what is timed is the drive itself:

* :class:`TimedStream` wraps the stream the training loop iterates. The loop asks for a batch, trains on it and asks for
  the next, so the wrapper sees both halves of a step from outside: the wait for the batch, and everything else. Before
  it reads the clock it waits for the device, because an accelerator's operations are only queued by the host.
* :class:`TimedMonitor` times the health reads that run between steps, so they are not counted as training.
* :class:`PhaseClock` splits a step into augmentation, forward, backward and update. Waiting for the device between the
  phases removes their overlap, so the phases are timed on steps of their own.
* :class:`HostLoad` records how busy the *rest* of the machine was meanwhile. On Gaudi, PyTorch's eager mode launches
  every operation from the host, so other work on the CPUs slows a step that never waits for data.

The memory savers are applied from outside too (:func:`checkpoint_blocks`, :func:`autocast_step`): they are measured
here, not adopted.
"""

from __future__ import annotations

import contextlib
import importlib
import json
import os
import re
import statistics
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from pathlib import Path
from types import TracebackType
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from cafl4ds.data.streams import StreamBatch
from cafl4ds.jsonio import dumps_valid
from cafl4ds.monitor import HealthMonitor
from cafl4ds.ssl.augment import make_dino_crop
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import DINO

# ---- the device ----


class Device:
    """The device a measurement runs on: its queue, its memory, and the operations it could not run.

    Gaudi's counter of graph compilations stays at zero in PyTorch's eager mode, which the drives use, so compilation is
    not reported. Its cost shows in the first steps against the later ones.
    """

    def __init__(self, name: str) -> None:
        """Use the torch device ``name`` (``cpu`` or ``hpu``). On the CPU nothing is queued and no memory is counted."""
        self.name = name
        self._hpu = torch.device(name).type == "hpu"
        self._metrics = importlib.import_module("habana_frameworks.torch.hpu.metrics") if self._hpu else None

    def sync(self) -> None:
        """Wait until everything queued on the device has run."""
        if self._hpu:
            torch.hpu.synchronize()

    def reset_peak(self) -> None:
        """Start a new memory peak."""
        if self._hpu:
            torch.hpu.reset_peak_memory_stats()

    def memory(self) -> dict[str, int] | None:
        """Bytes in use, the peak since :meth:`reset_peak`, and the most the device can hold.

        The peak is what the allocator held, memory that queued work had yet to free included. So it is an upper bound
        on what the work needs, and a device can run a batch whose peak would not fit (:class:`BatchSearch`).
        """
        if not self._hpu:
            return None
        stats = torch.hpu.memory_stats()
        return {"in_use": int(stats["InUse"]), "peak": int(stats["MaxInUse"]), "capacity": int(stats["Limit"])}

    def cpu_fallbacks(self) -> dict[str, int]:
        """Operations the device could not run, so the host did: name to count."""
        if self._metrics is None:
            return {}
        return dict(dict(self._metrics.metric_global("cpu_fallback").stats())["FallbackOps"])


# The messages of Gaudi's PyTorch backend (its libraries' own strings) and PyTorch's. Running out of *host* memory is no
# answer to how much fits on a card, so its messages are not listed.
_OUT_OF_MEMORY = re.compile(
    r"PT_DEVMEM|(?<!host )out of memory|OutOfDeviceMemory|FailedToAllocateDeviceMemory|synDeviceMalloc failed|"
    r"pooling allocator failed|(?<!host memory )allocation fail(?:ed|ure)|allocation of size|"
    r"not enough (?:free |movable )?memory",
    re.IGNORECASE,
)


def is_out_of_memory(text: str) -> bool:
    """Whether an error message or a crashed process's last output says that the device ran out of memory."""
    return _OUT_OF_MEMORY.search(text) is not None


# ---- the host ----


def _busy_seconds() -> float:
    """CPU seconds the whole machine has spent working since boot (idle and waiting for I/O left out)."""
    fields = [int(v) for v in Path("/proc/stat").read_text(encoding="ascii").split("\n", 1)[0].split()[1:9]]
    return (sum(fields) - fields[3] - fields[4]) / os.sysconf("SC_CLK_TCK")


def _own_seconds() -> float:
    """CPU seconds this process and its finished children have used."""
    times = os.times()
    return times.user + times.system + times.children_user + times.children_system


class HostLoad(AbstractContextManager["HostLoad"]):
    """How busy the host was during a measurement: by this process, and by everything else.

    The load average mixes the two and lags by a minute, so the cores in use are counted from the kernel's own clocks:
    ``other_cores`` is the average number of cores the rest of the machine kept busy.
    """

    def __enter__(self) -> HostLoad:
        """Start counting."""
        self._load = os.getloadavg()[0]
        self._start = (time.perf_counter(), _busy_seconds(), _own_seconds())
        return self

    def __exit__(self, *exc: object) -> None:
        """Nothing to undo; :meth:`read` may be called inside or after the block."""

    def read(self) -> dict[str, float]:
        """The load average before, and the cores this process and the rest used since the start."""
        wall, busy, own = (
            b - a for a, b in zip(self._start, (time.perf_counter(), _busy_seconds(), _own_seconds()), strict=True)
        )
        return {
            "load_1m_before": round(self._load, 2),
            "own_cores": round(own / wall, 2),
            "other_cores": round(max(0.0, busy - own) / wall, 2),
            "seconds": round(wall, 3),
        }


# ---- steps ----


@dataclass
class StepRecord:
    """One training step: the wait for its batch, the step itself, and the health read after it (seconds)."""

    wait: float
    step: float
    read: float


class TimedStream:
    """The stream a training loop iterates, timing each step from outside.

    A step runs from the moment its batch is handed over until the loop asks for the next one. It covers the copy to the
    device, the filter, the update and the log line, as in a drive.
    """

    def __init__(
        self,
        batches: Iterable[StreamBatch],
        device: Device,
        *,
        max_steps: int,
        min_steps: int = 0,
        budget_s: float | None = None,
        warmup: int = 0,
        sync: bool = True,
        monitor: TimedMonitor | None = None,
    ) -> None:
        """Wrap ``batches``.

        Args:
            batches: The batches to deliver.
            device: The device waited for before every clock read.
            max_steps: The most steps to run, warm-up included.
            min_steps: Never stop on the budget before this many steps after the warm-up.
            budget_s: Stop once the steps after the warm-up have taken this long (``None`` = no budget).
            warmup: Leading steps counted as warm-up (they are recorded too).
            sync: Wait for the device at every step. Without it the steps overlap on the device as they do in a drive,
                and only the warm-up's end and the last of ``max_steps`` are exact: read ``seconds``.
            monitor: The loop's monitor, whose reads are taken out of the step they follow.
        """
        self._batches = batches
        self._device = device
        self._max_steps = max_steps
        self._min_steps = min_steps
        self._budget_s = budget_s
        self._warmup = warmup
        self._sync = sync
        self._monitor = monitor
        self.records: list[StepRecord] = []
        self.seconds = 0.0  # from the end of the warm-up to the end of the last step, the device waited for

    def __len__(self) -> int:
        """The most steps the stream delivers."""
        return self._max_steps

    def _now(self, sync: bool) -> float:
        if sync:
            self._device.sync()
        return time.perf_counter()

    def __iter__(self) -> Iterator[StreamBatch]:
        """Deliver the batches, recording each step once the loop comes back for the next batch."""
        source = iter(self._batches)
        began = asked = self._now(sync=True)
        for index in range(self._max_steps):
            batch = next(source, None)
            if batch is None:
                break
            got = time.perf_counter()
            reads = self._monitor.total if self._monitor is not None else 0.0
            yield batch
            last = index + 1 == self._max_steps
            done = self._now(sync=self._sync or index + 1 == self._warmup or last)
            read = (self._monitor.total if self._monitor is not None else 0.0) - reads
            self.records.append(StepRecord(got - asked, done - got - read, read))
            asked = time.perf_counter()
            if index + 1 == self._warmup:
                began = asked
            self.seconds = done - began
            steady = index + 1 - self._warmup
            if self._budget_s is not None and steady >= max(1, self._min_steps) and self.seconds > self._budget_s:
                break

    @property
    def steady(self) -> list[StepRecord]:
        """The records after the warm-up."""
        return self.records[self._warmup :]


class TimedMonitor:
    """A health monitor whose reads are timed. ``inner=None`` reads nothing (a drive's compute alone)."""

    def __init__(self, inner: HealthMonitor | None, device: Device) -> None:
        """Wrap ``inner``."""
        self._inner = inner
        self._device = device
        self.total = 0.0
        self.seconds: list[float] = []

    def measure(self, method: SSLMethod, step: int) -> dict[str, float]:
        """The inner monitor's metrics."""
        if self._inner is None:
            return {}
        self._device.sync()
        start = time.perf_counter()
        metrics = self._inner.measure(method, step)
        self._device.sync()
        self.seconds.append(time.perf_counter() - start)
        self.total += self.seconds[-1]
        return metrics


class PhaseClock(AbstractContextManager["PhaseClock"]):
    """Splits training steps into phases, waiting for the device between them.

    ``load`` is the copy to the device; ``augment`` the views; ``forward`` the rest of the training step; ``backward``
    the backward pass with the gradient norm and the clip; ``update`` the optimizer and the moving-average teacher.
    """

    PHASES = ("load", "augment", "forward", "backward", "update")

    def __init__(self, method: SSLMethod, optimizer: torch.optim.Optimizer, device: Device) -> None:
        """Time ``method``'s steps under ``optimizer``, on the batches :meth:`feed` hands over."""
        self._method = method
        self._optimizer = optimizer
        self._device = device
        self._views = _augmentation(method)
        self._undo: list[Callable[[], None]] = []
        self._mark = 0.0
        self.seconds: dict[str, float] = dict.fromkeys(self.PHASES, 0.0)
        self.steps = 0

    def _lap(self, phase: str | None) -> None:
        self._device.sync()
        now = time.perf_counter()
        if phase is not None:
            self.seconds[phase] += now - self._mark
        self._mark = now

    def feed(self, batches: Iterable[StreamBatch]) -> Iterator[StreamBatch]:
        """The batches, each step's clock started as its batch is handed over."""
        for batch in batches:
            self._lap(None)
            self.steps += 1
            yield batch

    def __enter__(self) -> PhaseClock:
        """Hook the phases' boundaries."""
        method, step, after = self._method, self._method.training_step, self._method.after_step
        before = {name: vars(method).get(name) for name in ("training_step", "after_step")}  # a memory saver's, if any

        def training_step(imgs: torch.Tensor) -> torch.Tensor:
            self._lap("load")
            loss = step(imgs)
            self._lap("forward")
            return loss

        def after_step() -> None:
            after()
            self._lap("update")

        views_in = self._views.register_forward_pre_hook(lambda *_: self._lap("forward"))
        views_out = self._views.register_forward_hook(lambda *_: self._lap("augment"))
        update = self._optimizer.register_step_pre_hook(lambda *_: self._lap("backward"))
        method.training_step = training_step  # type: ignore[method-assign]  # an instance attribute, removed on exit
        method.after_step = after_step  # type: ignore[method-assign]

        def restore() -> None:
            for name, own in before.items():
                delattr(method, name)
                if own is not None:
                    setattr(method, name, own)

        self._undo = [views_in.remove, views_out.remove, update.remove, restore]
        return self

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        """Remove the hooks."""
        for undo in self._undo:
            undo()

    def mean(self) -> dict[str, float]:
        """Seconds per step in each phase."""
        return {phase: total / max(1, self.steps) for phase, total in self.seconds.items()}


def _augmentation(method: SSLMethod) -> nn.Module:
    """The module that makes a method's views."""
    for path in (("two_view", "augment"), ("crops",), ("augment",)):
        module: Any = method
        for name in path:
            module = getattr(module, name, None)
        if isinstance(module, nn.Module):
            return module
    raise ValueError(f"{type(method).__name__} has no augmentation this clock knows.")


def host_batches(batch_size: int, size: tuple[int, int], n: int, seed: int = 0) -> Iterator[StreamBatch]:
    """``n`` batches of made-up images, already decoded in host memory: a drive's compute with no data cost."""
    generator = torch.Generator().manual_seed(seed)
    images = torch.rand(batch_size, 3, *size, generator=generator)
    for step in range(n):
        yield StreamBatch(images=images, era=0, step=step)


def spread(values: Sequence[float]) -> dict[str, float]:
    """How a list of timings is spread: its mean, standard deviation, median, tenth and ninetieth percentile, ends."""
    ordered = sorted(values)
    if not ordered:
        return {"n": 0}
    ranks = statistics.quantiles(ordered, n=10, method="inclusive") if len(ordered) > 1 else [ordered[0]] * 9
    return {
        "n": len(ordered),
        "mean": statistics.fmean(ordered),
        "sd": statistics.stdev(ordered) if len(ordered) > 1 else 0.0,
        "median": statistics.median(ordered),
        "p10": ranks[0],
        "p90": ranks[-1],
        "min": ordered[0],
        "max": ordered[-1],
    }


# ---- memory savers, and DINO's crops at another resolution ----


def checkpoint_blocks(method: SSLMethod) -> int:
    """Recompute every trained transformer block's activations in the backward pass instead of keeping them.

    The blocks hold no randomness (no dropout), so the generator's state need not be saved around them. DINO's teacher
    is skipped: it keeps no activations.

    Returns:
        How many blocks were wrapped.
    """
    frozen = {id(m) for m in method.encoder.modules()} if isinstance(method, DINO) else set()
    wrapped = 0
    for name, module in method.named_modules():
        if not re.search(r"(^|\.)blocks\.\d+$", name) or id(module) in frozen:
            continue
        module.forward = _recomputed(module.forward)
        wrapped += 1
    return wrapped


def _recomputed(forward: Callable[[torch.Tensor], torch.Tensor]) -> Callable[[torch.Tensor], torch.Tensor]:
    def run(x: torch.Tensor) -> torch.Tensor:
        return checkpoint(forward, x, use_reentrant=False, preserve_rng_state=False)

    return run


def autocast_step(method: SSLMethod, device: str, dtype: torch.dtype = torch.bfloat16) -> None:
    """Run the training step's forward pass and loss in mixed precision, with the device's own list of operations.

    The whole training step is covered, the augmentation included. The backward pass follows the forward's precision and
    the optimizer stays in fp32.
    """
    step = method.training_step

    def training_step(imgs: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=torch.device(device).type, dtype=dtype):
            return step(imgs)

    method.training_step = training_step  # type: ignore[method-assign]


def scaled_local_size(size: tuple[int, int], patch: int = 16, base: int = 224, local: int = 96) -> tuple[int, int]:
    """DINO's local crop at an input size: the share of the side it has at 224 px (96 px), in whole patches."""
    height, width = (max(1, round(side * local / base / patch)) * patch for side in size)
    return height, width


def resize_crops(method: DINO, size: tuple[int, int], local: tuple[int, int], config: dict[str, Any]) -> None:
    """Replace DINO's crops by crops for another input size, a non-square one included.

    Args:
        method: The method to change.
        size: The global crops' height and width.
        local: The local crops'.
        config: The backbone's config (its crop scales are kept).
    """
    wide, near = tuple(config["global_scale"]), tuple(config["local_scale"])
    method.crops.globals = [
        make_dino_crop(size, wide, blur=1.0, solarize=0.0),
        make_dino_crop(size, wide, blur=0.1, solarize=0.2),
    ]
    method.crops.local = make_dino_crop(local, near, blur=0.5, solarize=0.0)


# ---- the largest batch that fits ----


@dataclass
class BatchSearch:
    """Finds the largest batch that fits, from the peaks of those that did and the sizes of those that did not.

    Far from the limit, peak memory grows linearly with the batch, so two batches there predict where the device is
    full. That is only where to start. The peak also holds memory that queued work has yet to free, and near the limit
    the allocator waits for it: the first trial ran batches of 1.5 to over 4 times the prediction. So the search goes on
    upwards in steps until a batch fails, or ``largest`` runs, and then halves the gap.
    """

    capacity: int
    grain: int = 8  # batches are multiples of this
    tolerance: float = 0.1  # stop once the gap is within this share of the largest batch that fits
    growth: float = 1.5  # above the prediction, each try is this much larger
    largest: int = 512  # no larger batch is tried: twice the largest that P1.3.1 considers
    linear_below: float = 0.8  # the share of the capacity up to which peaks are taken to grow linearly
    fits: dict[int, int] = field(default_factory=dict)  # batch to peak bytes
    fails: set[int] = field(default_factory=set)

    def predicted(self) -> float | None:
        """The batch at which the peak would reach the capacity, by the line through the peaks far from it."""
        far = sorted((b, m) for b, m in self.fits.items() if m <= self.linear_below * self.capacity)
        if len(far) < 2:
            return None
        (b0, m0), (b1, m1) = far[0], far[-1]
        slope = (m1 - m0) / (b1 - b0)
        return b1 + (self.capacity - m1) / slope if slope > 0 else None

    def next(self) -> int | None:
        """The next batch to try, or ``None`` once the largest is known well enough."""
        low = max(self.fits, default=0)
        high = min((b for b in self.fails if b > low), default=None)
        step = max(self.grain, self._floor(self.tolerance * low))
        guess = self._floor(self.predicted() or 0)
        if high is None:
            target = guess if guess >= low + step else max(low + step, self._floor(self.growth * low))
            return min(target, self.largest) if low < self.largest else None
        if high - low <= step:
            return None
        middle = self._floor((low + high) / 2)
        target = guess if low + step <= guess <= high - step else middle
        return target if low < target < high else None

    def _floor(self, value: float) -> int:
        return int(value // self.grain) * self.grain


# ---- data ----


def evict(paths: Iterable[Path]) -> int:
    """Drop files from this host's page cache, so that they are read from the share again.

    The extraction writes the clips from this host, and an earlier measurement may have read them; either would make the
    share look faster than a drive finds it. The file server's own cache is out of reach.

    Returns:
        How many files were dropped.
    """
    n = 0
    for path in paths:
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
        n += 1
    return n


def deliver(batches: Iterable[StreamBatch]) -> dict[str, float]:
    """Take every batch as fast as it comes, and report the rate and the CPU time it cost.

    The rate includes the start, when the first batches are read with nobody ahead of them.
    """
    start, cpu = time.perf_counter(), _own_seconds()
    first = None
    n_batches = n_frames = 0
    for batch in batches:
        first = first if first is not None else time.perf_counter() - start
        n_batches += 1
        n_frames += int(batch.images.shape[0])
    wall = time.perf_counter() - start
    return {
        "batches": n_batches,
        "frames": n_frames,
        "seconds": wall,
        "first_batch_s": first or 0.0,
        "frames_per_s": n_frames / wall,
        "cpu_ms_per_frame": 1000 * (_own_seconds() - cpu) / max(1, n_frames),
    }


# ---- storage ----


def _on_cpu(value: Any) -> Any:  # noqa: ANN401 — a state is a nest of anything
    """A state with every tensor copied to the CPU (a drive's checkpoints are device-agnostic)."""
    if isinstance(value, torch.Tensor):
        return value.detach().contiguous().cpu()
    if isinstance(value, dict):
        return {k: _on_cpu(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_on_cpu(v) for v in value]
    return value


def checkpoint_sizes(method: SSLMethod, optimizer: torch.optim.Optimizer, folder: Path) -> dict[str, dict[str, float]]:
    """Write a model-only and a full-state checkpoint into ``folder``, and report their bytes and the time they took.

    The full state is the method, the optimizer with its moments (so at least one step must have run) and the
    generator's state. Both files are removed again, and that is timed too: on the share it takes longer than the save.
    """
    contents: dict[str, Callable[[], object]] = {
        "model": lambda: _on_cpu(method.state_dict()),
        "full_state": lambda: {
            "method": _on_cpu(method.state_dict()),
            "optimizer": _on_cpu(optimizer.state_dict()),
            "rng": torch.get_rng_state(),
        },
    }
    out = {}
    for name, state in contents.items():
        path = folder / f"{name}.{os.getpid()}.tmp.pt"  # both cards may be saving at once
        start = time.perf_counter()
        torch.save(state(), path)
        with path.open("rb+") as written:  # until it has reached the disk, or the share
            os.fsync(written.fileno())
        saved = time.perf_counter()
        size = path.stat().st_size
        path.unlink()
        out[name] = {"bytes": size, "seconds": saved - start, "delete_s": time.perf_counter() - saved}
    return out


# ---- the results on disk ----


class Cells:
    """The folder of results: one JSON file per measured cell, so an interrupted run resumes where it stopped.

    A cell in progress has a ``.running`` file. If the process dies (an accelerator that runs out of memory can take it
    down), that file tells the parent which cell it was. A cell that failed for another reason than memory is kept as
    ``.failed.json``: the run goes on without it, and the next run tries it again.
    """

    def __init__(self, folder: str | Path) -> None:
        """Use ``folder`` (created)."""
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)

    def _write(self, path: Path, value: dict[str, Any]) -> None:
        partial = path.with_name(path.name + ".tmp")
        partial.write_text(dumps_valid(value), encoding="utf-8")
        partial.replace(path)

    def done(self, name: str) -> bool:
        """Whether the cell has a result, a failed one included."""
        return any((self.folder / f"{name}{end}").exists() for end in (".json", ".failed.json"))

    def begin(self, name: str, spec: dict[str, Any]) -> None:
        """Mark a cell as in progress."""
        self._write(self.folder / f"{name}.running", spec)

    def finish(self, name: str, result: dict[str, Any]) -> None:
        """Save a cell's result; its ``status`` is ``ok``, ``out_of_memory`` or ``failed``."""
        end = ".failed.json" if result["status"] == "failed" else ".json"
        self._write(self.folder / f"{name}{end}", result)
        (self.folder / f"{name}.running").unlink(missing_ok=True)

    def running(self) -> dict[str, dict[str, Any]]:
        """The cells in progress, with what they were to measure."""
        out = {}
        for path in sorted(self.folder.glob("*.running")):
            with contextlib.suppress(FileNotFoundError):  # another card's cell may finish just now
                out[path.name.removesuffix(".running")] = json.loads(path.read_text(encoding="utf-8"))
        return out

    def results(self) -> dict[str, dict[str, Any]]:
        """Every result by cell name, failed ones left out."""
        found = sorted(p for p in self.folder.glob("*.json") if not p.name.endswith(".failed.json"))
        return {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in found}
