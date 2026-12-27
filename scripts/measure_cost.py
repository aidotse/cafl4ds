r"""P1.3.0's cost model, the measurements: what a training step, the data, a read and a checkpoint cost.

One call measures one *group* of cells and writes each cell to ``<cost.out>/<cell>.json``; a cell that has a result is
skipped. ``scripts/run_p130_cost.sh`` runs every group once the machine is quiet, and ``scripts/summarize_cost.py``
turns the results into the cost of a drive and of a read. The kinds of group (``cost.kind``):

* ``compute`` — one arm at one input size with one memory saver: seconds per training step at each of ``cost.batches``,
  the peak memory, and (``cost.find_max``) the largest batch that fits. The images are ready in host memory. The steps
  are the drive's own (:class:`cafl4ds.loop.StreamingLoop`), with P1.2.5's parameter groups.
* ``data`` — the video stream alone: frames per second for each input size, worker count and batch rule.
* ``feed`` — the video stream feeding a drive, with its health reads: how long a step waits for its batch.
* ``read`` — the referee's ladder on one encoder (``--config-name cost_read``): the reader itself, each call timed.

An accelerator that runs out of memory can take the process down with it. So the call starts itself again as a child and
watches it: a cell the child died in is recorded (out of memory, or failed), and a new child takes up the rest.

Examples:
    A check of the code on the CPU, no data needed::

        uv run python scripts/measure_cost.py cost.kind=compute cost.arm=tiny cost.batches=[4,8] cost.steps=4

    One group on a card::

        python scripts/measure_cost.py device=hpu cost.kind=compute cost.arm=simsiam encoder=vit_b16_dino backbone=je \
            encoder.input_size=[384,384] cost.saver=checkpoint cost.find_max=true
"""

import collections
import copy
import dataclasses
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import torch
from hydra.core.hydra_config import HydraConfig
from hydra.utils import instantiate, to_absolute_path
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from cafl4ds import adaptation, cost, harness
from cafl4ds.data.clips import ClipSource
from cafl4ds.data.streams import StreamBatch
from cafl4ds.data.video import clip_path
from cafl4ds.data.video_stream import VideoStream
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import DINO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # the drive's and the reader's own code, used as it is
from scripts import read_adaptation, run_deploy_harness  # noqa: E402

logger.remove()
logger.add(sys.stdout, level="INFO")

_CHILD = "CAFL4DS_COST_CHILD"  # set in the process that measures
_START_AGAIN = 75  # the child's exit code once it ran out of memory: its device state is not to be trusted
_NEVER = 10**9


# ---- one group: a parent that watches, a child that measures ----


def supervise(command: Sequence[str], cells: cost.Cells, group: str, *, timeout_s: float, max_starts: int) -> int:
    """Run ``command`` until it finishes its group, recording the cell it dies in, if it dies.

    Returns:
        0 once a child finished the group, else 1.
    """
    for start in range(max_starts):
        tail: collections.deque[str] = collections.deque(maxlen=400)
        with subprocess.Popen(  # noqa: S603 — this script again, with its own arguments
            list(command),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",  # a crash may print anything
            env={**os.environ, _CHILD: group},
        ) as child:
            deadline = time.monotonic() + timeout_s
            timed_out = _follow(child, tail, deadline)
        if child.returncode == 0:
            return 0
        died_in = {name: spec for name, spec in cells.running().items() if spec.get("group") == group}
        output = "".join(tail)
        for name, spec in died_in.items():
            memory = not timed_out and cost.is_out_of_memory(output)
            status = "out_of_memory" if memory else "failed"
            cells.finish(name, {**spec, "status": status, "exit": child.returncode, "output": output[-4000:]})
            logger.warning(f"{name}: {status} (exit {child.returncode}{', timed out' if timed_out else ''})")
        if not died_in and child.returncode != _START_AGAIN:
            logger.error(f"group {group} failed before its first cell (exit {child.returncode})")
            return 1
        logger.info(f"group {group}: start {start + 2}")
    logger.error(f"group {group}: given up after {max_starts} starts")
    return 1


def _follow(child: "subprocess.Popen[str]", tail: "collections.deque[str]", deadline: float) -> bool:
    """Pass the child's output on, keeping its last lines. Kills it at the deadline (``True`` then)."""
    timer = threading.Timer(max(0.0, deadline - time.monotonic()), child.kill)
    timer.start()
    try:
        for line in child.stdout or ():
            tail.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        child.wait()
    finally:
        expired = not timer.is_alive()
        timer.cancel()
    return expired


class Group:
    """What the cells of one group share: the device, the results folder, and the record every result carries."""

    def __init__(self, config: DictConfig, out_dir: Path) -> None:
        """Open the results folder."""
        self.config = config
        self.out_dir = out_dir
        self.device = cost.Device(str(config.device))
        self.cells = cost.Cells(to_absolute_path(str(config.cost.out)))
        self.name = os.environ.get(_CHILD, "alone")
        self.about = {
            "torch": torch.__version__,
            "lazy_mode": os.environ.get("PT_HPU_LAZY_MODE", "0"),
            "threads": torch.get_num_threads(),
            "card": os.environ.get("HABANA_VISIBLE_DEVICES"),
            "note": str(config.cost.get("note") or ""),
            **_code(),
        }

    def measure(self, name: str, spec: dict[str, Any], run: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run one cell and save its result. Exits the process if the device ran out of memory."""
        self.cells.begin(name, {**spec, "group": self.name})
        logger.info(f"measuring {name}")
        started = _now()
        with cost.HostLoad() as load:
            try:
                result = {"status": "ok", **run()}
            except (RuntimeError, MemoryError) as error:
                if not cost.is_out_of_memory(f"{type(error).__name__}: {error}"):
                    raise
                result = {"status": "out_of_memory", "output": str(error)[-2000:]}
        times = {"started": started, "finished": _now()}
        result = {**spec, **result, "host": load.read(), "about": self.about, **times}
        self.cells.finish(name, result)
        logger.info(f"{name}: {result['status']} in {result['host']['seconds']:.0f} s, {result['host']}")
        if result["status"] != "ok":
            sys.stdout.flush()
            os._exit(_START_AGAIN)  # not sys.exit: tearing a full device down can hang
        return result


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _code() -> dict[str, Any]:
    """The commit measured, or ``None`` where git cannot say (a worktree in the container)."""
    try:
        found = run_deploy_harness._provenance()
    except RuntimeError:
        return {"git_sha": None, "git_dirty": None}
    return {k: found[k] for k in ("git_sha", "git_dirty")}


def _size_name(size: Sequence[int]) -> str:
    return f"{size[0]}" if size[0] == size[1] else f"{size[0]}x{size[1]}"


# ---- compute ----


@dataclasses.dataclass
class Arm:
    """One arm, ready to train: the method, its optimizer, and what a result says about them."""

    method: SSLMethod
    optimizer: torch.optim.Optimizer
    about: dict[str, Any]


def build_arm(config: DictConfig) -> Arm:
    """The arm and its optimizer as a drive builds them, at the encoder's input size, with the group's memory saver."""
    torch.manual_seed(int(config.seed))
    method = run_deploy_harness._live_method(config)
    size = method.encoder.input_size
    about: dict[str, Any] = {"arm": str(config.cost.arm), "size": list(size), "saver": str(config.cost.saver)}
    if isinstance(method, DINO):
        local = config.cost.get("local_size")
        local = tuple(int(v) for v in local) if local else cost.scaled_local_size(size)
        cost.resize_crops(method, size, local, OmegaConf.to_container(config.ssl, resolve=True))
        about["local_size"] = list(local)
    savers = set(str(config.cost.saver).split("_")) - {"none"}
    if unknown := savers - {"checkpoint", "bf16"}:
        raise ValueError(f"cost.saver must be none, checkpoint, bf16 or checkpoint_bf16; got {sorted(unknown)}.")
    if "checkpoint" in savers:
        about["blocks_checkpointed"] = cost.checkpoint_blocks(method)
    if "bf16" in savers:
        cost.autocast_step(method, str(config.device))
    method.set_horizon(_NEVER)
    method.to(config.device)
    return Arm(method, run_deploy_harness._optimizer(config, method), about)


def drive(
    group: Group,
    arm: Arm,
    stream: Iterable[StreamBatch],
    *,
    monitor: cost.TimedMonitor | None = None,
) -> None:
    """Train the arm on ``stream`` with the drive's own loop."""
    harness.run_stream_arm(
        name="cost",
        role="live",
        method=arm.method,
        stream=stream,
        optimizer=arm.optimizer,
        selection_filter=instantiate(group.config.filter),
        monitor=monitor or cost.TimedMonitor(None, group.device),  # type: ignore[arg-type]
        out_dir=group.out_dir,
        eval_every=_NEVER,
        device=str(group.config.device),
    )


def _steps(stream: cost.TimedStream, batch: int) -> dict[str, Any]:
    """The timings of a run of steps."""
    steady = stream.steady
    if not steady:
        raise ValueError("the drive stopped within its warm-up (a loss that is not finite?).")
    step = cost.spread([r.step for r in steady])
    return {
        "warmup_steps_s": [round(r.step, 4) for r in stream.records[: len(stream.records) - len(steady)]],
        "steps_s": [round(r.step, 4) for r in steady],
        "step_s": step,
        "frames_per_s": batch / step["mean"],
    }


def _timed_steps(group: Group, arm: Arm, batch: int, *, first: bool) -> dict[str, Any]:
    """Seconds per step at one batch size: every step timed, then without waiting in between, then phase by phase."""
    knobs = group.config.cost
    size = arm.method.encoder.input_size
    warmup, most = int(knobs.warmup), int(knobs.warmup) + int(knobs.steps)
    group.device.reset_peak()
    stream = cost.TimedStream(
        cost.host_batches(batch, size, most),
        group.device,
        max_steps=most,
        min_steps=int(knobs.min_steps),
        budget_s=float(knobs.budget_s),
        warmup=warmup,
    )
    drive(group, arm, stream)
    out = {**_steps(stream, batch), "memory": group.device.memory()}
    if first and int(knobs.free_steps):
        n = int(knobs.free_steps)
        free = cost.TimedStream(
            cost.host_batches(batch, size, n + 1), group.device, max_steps=n + 1, warmup=1, sync=False
        )
        drive(group, arm, free)
        out["free_running_step_s"] = free.seconds / n
    if int(knobs.phase_steps):
        with cost.PhaseClock(arm.method, arm.optimizer, group.device) as phases:
            drive(group, arm, phases.feed(cost.host_batches(batch, size, int(knobs.phase_steps))))
        out["phases_s"] = phases.mean()
    out["cpu_fallbacks"] = group.device.cpu_fallbacks()
    return out


def _fits(group: Group, arm: Arm, batch: int) -> dict[str, Any]:
    """Whether a batch fits: a few steps, their peak memory and a rough time."""
    n = int(group.config.cost.fit_steps)
    group.device.reset_peak()
    stream = cost.TimedStream(
        cost.host_batches(batch, arm.method.encoder.input_size, n), group.device, max_steps=n, warmup=1
    )
    drive(group, arm, stream)
    return {**_steps(stream, batch), "memory": group.device.memory()}


def compute(group: Group) -> None:
    """The training step of one arm at one input size with one memory saver."""
    knobs = group.config.cost
    built: list[Arm] = []

    def arm() -> Arm:
        if not built:
            built.append(build_arm(group.config))
        return built[0]

    size = instantiate(group.config.encoder).input_size
    prefix = f"{knobs.arm}_{_size_name(size)}_{knobs.saver}" + (f"_{knobs.tag}" if knobs.get("tag") else "")

    def known() -> dict[int, dict[str, Any]]:
        cell = re.compile(rf"(compute|fit)_{re.escape(prefix)}_b\d+")
        mine = [r for n, r in group.cells.results().items() if cell.fullmatch(n)]
        return {int(r["batch"]): r for r in mine}

    batches = sorted(int(b) for b in knobs.batches)
    for batch in batches:
        name = f"compute_{prefix}_b{batch}"
        if group.cells.done(name):
            continue
        too_big = [b for b, r in known().items() if r["status"] == "out_of_memory" and b <= batch]
        if too_big:
            logger.info(f"{name}: skipped, batch {min(too_big)} is already too large")
            continue
        this = arm()
        group.measure(
            name,
            {"kind": "compute", **this.about, "batch": batch},
            partial(_timed_steps, group, this, batch, first=batch == batches[0]),
        )
    if bool(knobs.storage) and not group.cells.done(f"storage_{knobs.arm}"):
        this = arm()
        if not this.optimizer.state:  # no step taken in this process yet, so there are no moments
            _fits(group, this, batches[0])
        group.measure(
            f"storage_{knobs.arm}",
            {"kind": "storage", **this.about},
            partial(cost.checkpoint_sizes, this.method, this.optimizer, group.cells.folder),
        )
    if bool(knobs.find_max):
        _find_largest(group, prefix, known, arm)


def _find_largest(
    group: Group, prefix: str, known: Callable[[], dict[int, dict[str, Any]]], arm: Callable[[], Arm]
) -> None:
    """Try batches until the largest that fits is known; every try is a cell of its own."""
    memory = group.device.memory()
    if memory is None:
        logger.warning("no device memory to fill: the largest batch is not looked for")
        return
    for _ in range(int(group.config.cost.max_tries)):
        results = known()
        search = cost.BatchSearch(
            capacity=memory["capacity"],
            fits={b: r["memory"]["peak"] for b, r in results.items() if r["status"] == "ok"},
            fails={b for b, r in results.items() if r["status"] == "out_of_memory"},
            largest=int(group.config.cost.max_batch),
        )
        batch = search.next()
        if batch is None or group.cells.done(f"fit_{prefix}_b{batch}"):
            return
        this = arm()
        group.measure(
            f"fit_{prefix}_b{batch}",
            {"kind": "fit", **this.about, "batch": batch},
            partial(_fits, group, this, batch),
        )


# ---- data ----


def _stream(config: DictConfig, rule: str, source: ClipSource) -> VideoStream:
    """The stream under a batch rule: ``walk1`` or ``walk4`` (one or four clips a batch), or ``iid``."""
    order, clips = {"walk1": ("walk", 1), "walk4": ("walk", 4), "iid": ("iid", 1)}[rule]
    stream: VideoStream = instantiate(config.stream, source=source, order=order, clips_per_batch=clips)
    return stream


def _cold(stream: VideoStream, steps: range) -> int:
    """Drop the clips these steps read from the host's page cache, and say how many there were.

    A frame shuffle touches hundreds of clips in its first batches, and reads each clip's index once. Over a drive that
    is one read in about 200 frames, but here it would be most of the cell. So a shuffle's indices are read beforehand.
    """
    folder = getattr(stream.source, "_frames_dir", None)
    if folder is None:  # a synthetic source
        return 0
    rows = slice(steps.start * stream.batch_size, steps.stop * stream.batch_size)
    names = sorted({stream._clips[i].name for i in np.unique(stream.plan.clip[rows])})
    if stream.order != "walk":
        with ThreadPoolExecutor(16) as pool:
            list(pool.map(lambda name: stream.source.frames(name, [0]), names))
    return cost.evict(clip_path(folder, name) for name in names)


def data(group: Group) -> None:
    """The video stream alone, each cell on steps no other cell reads."""
    knobs = group.config.cost
    source = instantiate(group.config.data)
    n = int(knobs.data_batches)
    for rule in map(str, knobs.rules):
        grid = [((int(size[0]), int(size[1])), int(workers)) for size in knobs.sizes for workers in knobs.workers]
        names = [f"data_{_size_name(size)}_{rule}_w{workers}" for size, workers in grid]
        if all(group.cells.done(name) for name in names):
            continue
        began = time.perf_counter()
        stream = _stream(group.config, rule, source)
        planned = time.perf_counter() - began
        if len(stream) < n * len(grid):
            raise ValueError(f"the stream holds {len(stream)} batches; {n * len(grid)} are needed.")
        for i, ((size, workers), name) in enumerate(zip(grid, names, strict=True)):
            if group.cells.done(name):
                continue
            stream.input_size, stream.workers = size, workers
            steps = range(i * n, (i + 1) * n)
            spec = {"kind": "data", "size": list(size), "rule": rule, "workers": workers, "batch": stream.batch_size}

            group.measure(name, spec, partial(_delivered, stream, steps, planned))


def _delivered(stream: VideoStream, steps: range, planning_s: float) -> dict[str, Any]:
    """The rate over these steps, read from the share."""
    evicted = _cold(stream, steps)
    rate = cost.deliver(stream.batches(steps.start, steps.stop))
    return {**rate, "clips_evicted": evicted, "planning_s": planning_s}


# ---- the stream feeding a drive ----


def feed(group: Group) -> None:
    """A drive on the video stream: the wait for each batch, the step, and the health reads."""
    knobs = group.config.cost
    source = None
    built: Arm | None = None
    size = instantiate(group.config.encoder).input_size
    for rule in map(str, knobs.rules):
        batch = int(group.config.batch_size)
        name = f"feed_{knobs.arm}_{_size_name(size)}_{knobs.saver}_{rule}_b{batch}"
        if group.cells.done(name):
            continue
        source = source if source is not None else instantiate(group.config.data)
        config = copy.deepcopy(group.config)
        config.stream.input_size = list(size)
        stream = _stream(config, rule, source)
        built = built or build_arm(group.config)
        spec = {"kind": "feed", **built.about, "rule": rule, "workers": stream.workers, "batch": batch}
        group.measure(name, spec, partial(_fed_steps, group, built, stream))


def _fed_steps(group: Group, arm: Arm, stream: VideoStream) -> dict[str, Any]:
    """The first steps of a drive on ``stream``, then the drive's own health reads.

    The reads stay out of the timed steps: during a read the loader fills its buffer, which would hide a loader slower
    than the model. For the same reason the wait is judged on the later half of the steps, once a slow loader has used
    up the batches it had ready.
    """
    knobs = group.config.cost
    warmup, most = int(knobs.warmup), int(knobs.warmup) + int(knobs.steps)
    canary = stream.eval_sets
    monitor = cost.TimedMonitor(instantiate(group.config.monitor, eval_sets=canary), group.device)
    _cold(stream, range(most))
    timed = cost.TimedStream(stream.batches(0, most), group.device, max_steps=most, warmup=warmup, monitor=monitor)
    drive(group, arm, timed, monitor=monitor)  # it reads at its first step and after its last
    for _ in range(int(knobs.health_reads)):
        monitor.measure(arm.method, most)
    waits = [r.wait for r in timed.steady]
    return {
        **_steps(timed, stream.batch_size),
        "waits_s": [round(w, 4) for w in waits],
        "wait_s": cost.spread(waits),
        "late_wait_s": cost.spread(waits[len(waits) // 2 :]),
        "health_reads_s": [round(s, 3) for s in monitor.seconds],
        "health_read_s": cost.spread(monitor.seconds[1:]),  # the first also draws the fixed views
        "canary_frames": int(canary.probe_support.labels.shape[0] + canary.probe_query.labels.shape[0]),
    }


# ---- the referee's ladder ----


@contextmanager
def timed_calls(targets: Iterable[tuple[Any, str]], log: list[dict[str, Any]], device: cost.Device) -> Iterator[None]:
    """Time every call of these module functions, in order, by replacing them for the block."""
    originals = [(module, name, getattr(module, name)) for module, name in targets]

    def timed(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
        def call(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            device.sync()
            start = time.perf_counter()
            value = function(*args, **kwargs)
            device.sync()
            entry: dict[str, Any] = {"call": name, "seconds": time.perf_counter() - start}
            if name.startswith("fine_tune"):
                entry |= {"train_images": int(args[1].shape[0]), "query_images": int(args[3].shape[0])}
                entry |= {"draw": int(kwargs["seed"])}
            log.append(entry)
            return value

        return call

    for module, name, function in originals:
        setattr(module, name, timed(name, function))
    try:
        yield
    finally:
        for module, name, function in originals:
            setattr(module, name, function)


def _resized_pool(size: tuple[int, int], build: Callable[..., Any]) -> Callable[..., Any]:
    """The reader's pool with its frames resized to ``size``: right for timing, not for accuracy."""

    def build_pool(config: DictConfig) -> Any:  # noqa: ANN401
        pool, fit, query = build(config)
        if tuple(pool.images.shape[-2:]) == size:
            return pool, fit, query
        frames = torch.empty((pool.images.shape[0], 3, *size), dtype=pool.images.dtype)
        for start in range(0, frames.shape[0], 256):
            part = pool.images[start : start + 256].float()
            part = torch.nn.functional.interpolate(part, size=size, mode="bilinear", align_corners=False)
            frames[start : start + 256] = part.to(frames.dtype)
        return dataclasses.replace(pool, images=frames), fit, query

    return build_pool


def read(group: Group) -> None:
    """The ladder on one encoder, timed call by call inside the reader."""
    config = group.config
    size = instantiate(config.encoder).input_size
    name = f"read_{_size_name(size)}" + (f"_{config.cost.tag}" if config.cost.get("tag") else "")
    if group.cells.done(name):
        return
    draws = {"ks": list(config.fewshot.ks), "draws": int(config.fewshot.draws), "tasks": list(config.tasks)}
    spec = {"kind": "read", "size": list(size), **draws, "ft_batch": int(config.fewshot.batch_size)}

    def run() -> dict[str, Any]:
        log: list[dict[str, Any]] = []
        targets = [
            (read_adaptation, "build_pool"),
            (read_adaptation, "load_encoder"),
            (read_adaptation, "_frozen_features"),
            (adaptation, "frozen_reads"),
            (adaptation, "fine_tune_predict_proba"),
        ]
        build = read_adaptation.build_pool
        read_adaptation.build_pool = _resized_pool(size, build)
        try:
            with timed_calls(targets, log, group.device):
                start = time.perf_counter()
                summary = read_adaptation.run(config, group.out_dir)
                total = time.perf_counter() - start
        finally:
            read_adaptation.build_pool = build
        pool = summary["pool"]
        return {
            "total_s": total,
            "n_fit": pool["n_fit"],
            "n_query": pool["n_query"],
            "calls": [{**c, "seconds": round(c["seconds"], 4)} for c in log],
            "memory": group.device.memory(),
            "cpu_fallbacks": group.device.cpu_fallbacks(),
        }

    group.measure(name, spec, run)


KINDS = {"compute": compute, "data": data, "feed": feed, "read": read}


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="cost")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Measure one group: as the parent, start and watch the child; as the child, run the cells."""
    kind = str(config.cost.kind)
    if kind not in KINDS:
        raise ValueError(f"cost.kind must be one of {sorted(KINDS)}; got {kind!r}.")
    if _CHILD in os.environ or not bool(config.cost.supervise):
        KINDS[kind](Group(config, Path(HydraConfig.get().runtime.output_dir)))
        return
    out_dir = Path(HydraConfig.get().runtime.output_dir)
    name = HydraConfig.get().job.config_name
    overrides = [*HydraConfig.get().overrides.task, *HydraConfig.get().overrides.hydra]
    overrides = [o for o in overrides if not o.startswith("hydra.run.dir=")] + [f"hydra.run.dir={out_dir}/child"]
    command = [sys.executable, str(Path(__file__).resolve()), "--config-name", str(name), *overrides]
    status = supervise(
        command,
        cost.Cells(to_absolute_path(str(config.cost.out))),
        group=json.dumps([str(out_dir), os.getpid()]),
        timeout_s=float(config.cost.timeout_s),
        max_starts=int(config.cost.max_starts),
    )
    sys.exit(status)


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter
