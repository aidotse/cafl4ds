"""P1.3.0: how long each example video stream can run, and a look at a real one.

Config: ``cafl4ds/configs/plan_video_stream.yaml``. Writes, under ``out_dir``:

- ``capacity.json`` (``mode=capacity``): per example path, frame rate, batch rule and reservation, the longest stream of
  whole dwells, the regime that runs out first, and each regime's clips and frames;
- ``sheet_<path>_<order>.jpg`` and ``.json`` (``mode=sheet``): a contact sheet of a stream's frames and their keys;
- ``throughput.json`` (``mode=throughput``): the loader's frames per second.
"""

from __future__ import annotations

import dataclasses
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
from hydra.utils import instantiate
from loguru import logger
from omegaconf import DictConfig, OmegaConf
from PIL import Image, ImageDraw

from cafl4ds.data.catalogue import Clip
from cafl4ds.data.reservations import parse_request, reserve
from cafl4ds.data.video_plan import PathPlanner, Sampling, longest_stream, parse_path, stride_for
from cafl4ds.data.video_stream import FrameKey, VideoStream

_CONFIGS = Path(__file__).resolve().parents[1] / "cafl4ds" / "configs"


def _plain(node: Any) -> Any:  # noqa: ANN401  (whatever the config holds)
    return OmegaConf.to_container(node, resolve=True)


def held_out(clips: Sequence[Clip]) -> dict[str, frozenset[str]]:
    """The reserved sessions of each example of ``build_catalogue.yaml``, after ``none``."""
    config = OmegaConf.load(_CONFIGS / "build_catalogue.yaml")
    out: dict[str, frozenset[str]] = {"none": frozenset()}
    recorded = json.loads(
        Path(str(config.bdd_root), "catalogue", "reservation_examples.json").read_text(encoding="utf-8")
    )
    for name, spec in config.examples.items():
        requests = {str(k): parse_request(_plain(v)) for k, v in spec.items()}
        drawn = reserve(clips, requests, seed=int(config.reservation_seed))
        if drawn.digest() != recorded[name]["digest"]:
            raise ValueError(f"the reservation {name!r} no longer matches reservation_examples.json.")
        out[str(name)] = drawn.held_sessions
    return out


def capacity(config: DictConfig, clips: Sequence[Clip], stored_fps: float) -> list[dict[str, Any]]:
    """The longest stream of every combination, in frames. A clip not extracted yet counts at its estimated length."""
    paths = config.capacity.paths or sorted(
        p.stem for p in (_CONFIGS / "stream" / "path").glob("*.yaml") if p.stem != "synthetic"
    )
    usable = [c for c in clips if c.usable]
    pools = {name: [c for c in usable if c.session not in held] for name, held in held_out(clips).items()}
    rows = []
    for path_name in paths:
        path = parse_path(_plain(OmegaConf.load(_CONFIGS / "stream" / "path" / f"{path_name}.yaml")))
        for fps in config.capacity.fps:
            for k in config.capacity.clips_per_batch:
                rule = Sampling(int(config.batch_size), int(k), stride_for(float(fps), stored_fps))
                for reservation, pool in pools.items():
                    planner = PathPlanner(pool, path, rule, int(config.seed), stored_fps)
                    regimes = {
                        name: {"clips": len(planner.pools[name]), "frames": planner.pool_frames(name)}
                        for name in path.regimes
                    }
                    found = longest_stream(planner)
                    rows.append(
                        {
                            "path": path_name,
                            "fps": fps,
                            "clips_per_batch": k,
                            "reservation": reservation,
                            **found,
                            "holds_target": found["frames"] >= config.capacity.target,
                            "holds_target_for_all_seeds_on_disjoint_clips": found["frames"]
                            >= config.capacity.seeds * config.capacity.target,
                            "regimes": regimes,
                        }
                    )
                    logger.info(
                        f"{path_name} {fps} fps, {k} clips a batch, {reservation}: {found['frames']} frames "
                        f"({found['whole_cycles']} cycles), {found['runs_out']} runs out"
                    )
    return rows


def _caption(key: FrameKey, step: int) -> str:
    sun = "?" if key.sun_elevation is None else f"{key.sun_elevation:.1f}"
    return (
        f"step {step} {key.regime} d{key.dwell} c{key.cycle}\n{key.clip} #{key.frame} {key.time_s:.1f}s\n"
        f"{key.clock} sun {sun}\n{key.place} {key.timeofday} {key.weather}"
    )


def sheet(config: DictConfig, stream: VideoStream, out: Path) -> Path:
    """Draw every ``every``-th clip in stream order, ``rows`` of them, as ``columns`` frames spread over each."""
    options = config.sheet
    order = list(dict.fromkeys(stream.plan.clip.tolist()))[:: int(options.every)][: int(options.rows)]
    where = [np.flatnonzero(stream.plan.clip == i) for i in order]
    picks = [w[np.linspace(0, len(w) - 1, int(options.columns)).round().astype(int)] for w in where]
    by_step: dict[int, list[tuple[int, int, int]]] = {}
    for row, columns in enumerate(picks):
        for column, t in enumerate(columns.tolist()):
            by_step.setdefault(t // stream.batch_size, []).append((row, column, t % stream.batch_size))
    height, width = stream.input_size
    cell, tall = int(options.width), round(int(options.width) * height / width)
    canvas = Image.new("RGB", (cell * int(options.columns), (tall + 48) * len(picks)), "black")
    draw = ImageDraw.Draw(canvas)
    keys: list[dict[str, Any]] = []
    for step, cells in sorted(by_step.items()):
        batch = next(stream.batches(step, step + 1))
        for row, column, i in cells:
            frame = (batch.images[i].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            at = (cell * column, (tall + 48) * row)
            canvas.paste(Image.fromarray(frame).resize((cell, tall)), at)
            draw.multiline_text((at[0] + 2, at[1] + tall), _caption(batch.keys[i], step), fill="white", spacing=1)
            keys.append({"row": row, "column": column, "step": step, **dataclasses.asdict(batch.keys[i])})
    path = out / f"sheet_{stream.path.name}_{stream.order}.jpg"
    canvas.save(path, quality=88)
    path.with_suffix(".json").write_text(json.dumps(sorted(keys, key=lambda k: (k["row"], k["column"])), indent=1))
    return path


def throughput(config: DictConfig) -> list[dict[str, Any]]:
    """Frames per second per order, input size and worker count, each on batches no earlier run has read."""
    options = config.throughput
    source = instantiate(config.data)
    rows: list[dict[str, Any]] = []
    for order in options.orders:
        at = 0
        for size in options.sizes:
            for workers in options.workers:
                stream = instantiate(
                    config.stream,
                    source=source,
                    order=order,
                    input_size=size,
                    workers=workers,
                    prefetch=2 * workers,
                )
                count = int(options.batches)
                if at + count > len(stream):
                    raise ValueError(f"the stream's {len(stream)} batches are too few to read fresh ones each time.")
                started = time.perf_counter()
                frames = sum(len(b.images) for b in stream.batches(at, at + count))
                rate = frames / (time.perf_counter() - started)
                at += count
                rows.append({"order": order, "size": size, "workers": workers, "frames_per_s": round(rate, 1)})
                logger.info(f"{order} at {size} px with {workers} workers: {rate:.0f} frames/s")
    return rows


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="plan_video_stream")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Hydra entry point."""
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if config.mode == "sheet":
        stream = instantiate(config.stream, source=instantiate(config.data))
        logger.info(f"wrote {sheet(config, stream, out)}")
        return
    if config.mode == "capacity":
        source = instantiate(config.data)
        rows = capacity(config, source.clips, source.stored_fps)
    elif config.mode == "throughput":
        rows = throughput(config)
    else:
        raise ValueError(f"mode must be capacity, sheet or throughput; got {config.mode!r}.")
    path = out / f"{config.mode}.json"
    path.write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


if __name__ == "__main__":
    main()
