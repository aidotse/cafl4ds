"""The camera-like stream: BDD100K's clips along a path, or shuffled as its control, behind the harness's interface.

:class:`VideoStream` is the video sibling of :class:`~cafl4ds.data.regime.RegimeStream`, and the drive harness runs
either. It plans the whole stream first (:mod:`cafl4ds.data.video_plan`), from the catalogue and without reading a
pixel, and checks the plan. Iterating then reads, decodes and resizes frames in background threads, a bounded number of
batches ahead. Each batch depends only on its step, so the batches are the same whatever the number of threads.

*What is held out.* The labelled sets are drawn by session from a seed of their own
(:mod:`cafl4ds.data.reservations`), and no frame of a reserved session is streamed. The probes read the reserved clips'
keyframes. Set names carry a meaning here: ``canary_support`` and ``canary_query`` are the monitor's probes,
``selection_support`` and ``selection_query`` the selection set, and ``head_settle`` the pool a start is settled on
(the harness's "well"). ``statistics`` holds the keyframes VICReg's terms can take their statistics from. Any other set
(a breadth pool) is only kept out of the stream.
"""

from __future__ import annotations

import hashlib
from collections import deque
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import numpy as np
import torch
from loguru import logger
from PIL import Image

from cafl4ds.data.attributes import AttributedImages, as_float, rank_regimes
from cafl4ds.data.catalogue import Clip, local_datetime, sun_elevation
from cafl4ds.data.clips import ClipSource
from cafl4ds.data.reservations import parse_request, reserve
from cafl4ds.data.streams import EvalSet, EvalSets, StreamBatch
from cafl4ds.data.video_plan import (
    CONTROLS,
    PathPlanner,
    Sampling,
    StreamPlan,
    check_plan,
    dwell_starts,
    parse_path,
    plan_control,
    plan_walk,
    stride_for,
)

STRATA = ("daytime", "dawn/dusk", "night")
SEED_DRAWS = ("clips", "frames")


@dataclass(frozen=True)
class FrameKey:
    """Where one streamed frame comes from. The clock and the sun are the frame's own, not its clip's start."""

    clip: str
    session: str
    frame: int  # the stored frame's index in the clip
    time_s: float  # its time within the clip
    clock: str | None  # local date and time
    sun_elevation: float | None
    place: str
    timeofday: str | None  # the clip's keyframe labels
    weather: str | None
    scene: str | None
    regime: str
    dwell: int  # the walk's dwell and cycle the frame belongs to (also in a control)
    cycle: int


@dataclass(frozen=True)
class VideoBatch(StreamBatch):
    """A stream batch with a key per frame. The keys are for the record: the update reads only ``images``."""

    keys: tuple[FrameKey, ...] = ()
    neighbours: torch.Tensor | None = (
        None  # each frame's neighbour in its clip, shaped as ``images`` (``neighbour`` > 0)
    )


def fit(image: Image.Image, size: tuple[int, int]) -> np.ndarray:
    """An RGB image as uint8 ``[3, H, W]``, resized to ``(H, W)`` with the bilinear filter the keyframe source uses."""
    resized = image if image.size == (size[1], size[0]) else image.resize((size[1], size[0]), Image.BILINEAR)
    return np.asarray(resized, dtype=np.uint8).transpose(2, 0, 1)


class VideoStream:
    """A single-pass stream of video frames along a path of regimes, or a shuffled control of it."""

    def __init__(
        self,
        source: ClipSource,
        path: Mapping[str, Any],
        reservations: Mapping[str, Mapping[str, Any]],
        seed_draws: str,
        n_frames: int | None = None,
        n_cycles: int | None = None,
        batch_size: int = 32,
        clips_per_batch: int = 1,
        fps: float = 5.0,
        input_size: int | Sequence[int] = 224,
        order: str = "walk",
        shuffle_span: str = "cycle",
        seed: int = 0,
        path_seed: int = 0,
        reservation_seed: int = 0,
        stratify_canary: bool = True,
        extracted_only: bool = False,
        workers: int = 8,
        prefetch: int = 16,
        neighbour: int = 0,
    ) -> None:
        """Draw the reservations, plan the stream and check it. No frame is read yet.

        Args:
            source: The clip source.
            path: The path's config (:func:`cafl4ds.data.video_plan.parse_path`).
            reservations: Set name to its request (:func:`cafl4ds.data.reservations.parse_request`), drawn in order.
            seed_draws: What the drive's seed varies. ``clips``: each seed draws its own clips. ``frames``: every seed
                streams the same clips in the same order (drawn from ``path_seed``), and the seed only picks which of
                the interleaved subsamples of each clip is read. At the stored frame rate there is just one, so every
                seed then streams the same frames.
            n_frames: The stream's length in frames, a multiple of ``batch_size``. Give this or ``n_cycles``.
            n_cycles: The stream's length in whole cycles.
            batch_size: Frames per batch. Every batch is full.
            clips_per_batch: How many clips each batch is drawn from, in equal runs of consecutive frames.
            fps: The stream's frame rate: the stored rate divided by a whole number.
            input_size: The frames' side, or ``[height, width]``. The 16:9 frame is squashed to it.
            order: ``walk``, or a control that delivers the walk's exact frames and batch sizes: ``iid`` (single
                frames shuffled) or ``iid_clips`` (whole clips shuffled, each clip's frames in order).
            shuffle_span: A control shuffles over the whole ``stream``, or within each ``cycle``
                (:func:`cafl4ds.data.video_plan.plan_control`).
            seed: The drive's seed.
            path_seed: Draws the clips under ``seed_draws=frames``.
            reservation_seed: Draws the reservations. It is no drive's seed.
            stratify_canary: Tag the canary's images with their time of day, so the probes also report per stratum.
            extracted_only: Draw only from clips already extracted. For smoke runs: the stream then changes as the
                extraction grows.
            workers: Reading and decoding threads (0 reads in the calling thread).
            prefetch: The most batches held or being read at once.
            neighbour: Deliver beside each frame the one this many stream frames later in its clip, or earlier where
                the clip ends (``VideoBatch.neighbours``; 0: none), for objectives that pair neighbouring frames. The
                batches stay the same. A control pairs every frame as the walk does.

        Raises:
            FileNotFoundError: If a clip the stream needs is not extracted.
            ValueError: If an option is invalid, a set cannot be reserved, the path cannot be filled (the message says
                which regime is short), or the finished plan breaks a rule of :func:`check_plan`.
        """
        if order not in ("walk", *CONTROLS):
            raise ValueError(f"order must be walk, iid or iid_clips; got {order!r}.")
        if seed_draws not in SEED_DRAWS:
            raise ValueError(f"seed_draws must be one of {SEED_DRAWS}; got {seed_draws!r}.")
        if (n_frames is None) == (n_cycles is None):
            raise ValueError("give the stream's length as n_frames or as n_cycles, not both.")
        if workers < 0 or prefetch < 1 or neighbour < 0:
            raise ValueError(
                f"workers and neighbour must be >= 0 and prefetch >= 1; got {workers}, {neighbour} and {prefetch}."
            )
        self.source = source
        self.order = order
        self.batch_size = batch_size
        self.input_size = _size(input_size)
        self.seed = seed
        self.stratify_canary = stratify_canary
        self.workers = workers
        self.prefetch = prefetch
        self.neighbour = neighbour
        self._generator = torch.Generator().manual_seed(seed)

        # The reservations see the whole catalogue, so they do not depend on the path, the seed or the extraction.
        requests = {str(name): parse_request(spec) for name, spec in reservations.items()}
        self.reservations = reserve(source.clips, requests, seed=reservation_seed)
        self._clips: list[Clip] = self.reservations.stream_clips(source.clips)
        if extracted_only:
            self._clips = [c for c in self._clips if c.n_frames is not None]
            logger.warning(f"streaming only from the {len(self._clips)} clips extracted so far: not reproducible.")

        self.path = parse_path(path)
        self.sampling = Sampling(batch_size, clips_per_batch, stride_for(fps, source.stored_fps))
        if seed_draws == "frames" and self.sampling.stride == 1:
            logger.warning(f"at {fps} fps every seed streams the same frames (seed_draws=frames has nothing to vary).")
        draw_seed = seed if seed_draws == "clips" else path_seed
        planner = PathPlanner(self._clips, self.path, self.sampling, draw_seed, source.stored_fps)
        length = n_frames if n_frames is not None else int(n_cycles or 0) * self.path.cycle_frames
        self.walk = plan_walk(planner, [c.name for c in self._clips], length, seed)
        if planner.missing:
            raise FileNotFoundError(
                f"{self.path.name}: {len(planner.missing)} of the {sum(len(d.clips) for d in self.walk.dwells)} clips "
                f"this stream needs are not extracted: {sorted(planner.missing)[:5]}"
            )
        self.plan: StreamPlan = (
            self.walk if order == "walk" else plan_control(self.walk, self.sampling, order, seed, shuffle_span)
        )
        check_plan(self.plan, self.walk, self._clips, self.reservations.held_sessions, self.sampling, order)
        self._beside = self._neighbour_frames() if neighbour else None
        self._settings = {
            "path": self.path.name,
            "order": order,
            "n_frames": len(self.plan),
            "fps": fps,
            "batch_size": batch_size,
            "clips_per_batch": clips_per_batch,
            "input_size": list(self.input_size),
            "seed": seed,
            "seed_draws": seed_draws,
            "path_seed": path_seed,
            "shuffle_span": shuffle_span,
            "extracted_only": extracted_only,
            "neighbour": neighbour,
        }

    def _neighbour_frames(self) -> np.ndarray:
        """Each delivered frame's neighbour in its clip: the next one at the gap, or the previous one at the end."""
        gap = self.neighbour * self.sampling.stride
        length = np.array([c.n_frames or 0 for c in self._clips])[self.plan.clip]
        beside = np.where(self.plan.frame + gap < length, self.plan.frame + gap, self.plan.frame - gap)
        if (beside < 0).any():
            raise ValueError(f"{int((beside < 0).sum())} frames have no neighbour {self.neighbour} frames away.")
        return beside

    # ---- iterating ----

    def __len__(self) -> int:
        """The number of batches."""
        return len(self.plan) // self.batch_size

    def __iter__(self) -> Iterator[VideoBatch]:
        """The batches in order, read ahead in the background."""
        return self.batches()

    def batches(self, start: int = 0, stop: int | None = None) -> Iterator[VideoBatch]:
        """The batches of steps ``[start, stop)``; earlier ones are not read."""
        steps = range(start, len(self) if stop is None else min(stop, len(self)))
        if self.workers == 0:
            for step in steps:
                yield self._batch(step, *self._read(step))
            return
        with ThreadPoolExecutor(self.workers, thread_name_prefix="clips") as pool:
            pending: deque[tuple[int, Future[tuple[np.ndarray, list[float], np.ndarray | None]]]] = deque()
            try:
                for step in steps:
                    pending.append((step, pool.submit(self._read, step)))
                    if len(pending) == self.prefetch:
                        ready, future = pending.popleft()
                        yield self._batch(ready, *future.result())
                while pending:
                    ready, future = pending.popleft()
                    yield self._batch(ready, *future.result())
            finally:  # an abandoned or failed pass leaves no reads behind
                for _, future in pending:
                    future.cancel()

    def _read(self, step: int) -> tuple[np.ndarray, list[float], np.ndarray | None]:
        """One batch's frames (uint8), their times within their clips, and their neighbours; runs in a worker thread."""
        rows = slice(step * self.batch_size, (step + 1) * self.batch_size)
        clip, frame = self.plan.clip[rows], self.plan.frame[rows]
        images = np.empty((len(clip), 3, *self.input_size), dtype=np.uint8)
        times = [0.0] * len(clip)
        beside = None if self._beside is None else self._beside[rows]
        neighbours = None if beside is None else np.empty_like(images)
        for i in np.unique(clip):
            places = np.flatnonzero(clip == i)
            wanted = np.unique(frame[places] if beside is None else np.concatenate([frame[places], beside[places]]))
            read = self.source.frames(self._clips[i].name, wanted.tolist())
            frames = {
                int(k): (fit(image, self.input_size), time) for k, (image, time) in zip(wanted, read, strict=True)
            }
            for place in places:
                images[place], times[place] = frames[int(frame[place])]
                if beside is not None and neighbours is not None:
                    neighbours[place] = frames[int(beside[place])][0]
        return images, times, neighbours

    def _batch(self, step: int, images: np.ndarray, times: list[float], neighbours: np.ndarray | None) -> VideoBatch:
        rows = range(step * self.batch_size, (step + 1) * self.batch_size)
        keys = tuple(self._key(t, time) for t, time in zip(rows, times, strict=True))
        era = self.path.eras[keys[0].regime] if self.order == "walk" else 0
        beside = None if neighbours is None else as_float(torch.from_numpy(neighbours))
        return VideoBatch(images=as_float(torch.from_numpy(images)), era=era, step=step, keys=keys, neighbours=beside)

    def _key(self, t: int, time_s: float) -> FrameKey:
        clip = self._clips[self.plan.clip[t]]
        dwell = self.plan.dwells[self.plan.dwell[t]]
        clock = height = None
        if clip.start_ms is not None:
            now = clip.start_ms + round(1000 * time_s)
            if clip.timezone is not None:
                clock = local_datetime(now, clip.timezone).strftime("%Y-%m-%d %H:%M:%S")
            if clip.lat is not None and clip.lon is not None:
                height = round(float(sun_elevation(clip.lat, clip.lon, now / 1000)), 3)
        return FrameKey(
            clip=clip.name,
            session=str(clip.session),
            frame=int(self.plan.frame[t]),
            time_s=time_s,
            clock=clock,
            sun_elevation=height,
            place=clip.place,
            timeofday=clip.timeofday,
            weather=clip.weather,
            scene=clip.scene,
            regime=dwell.regime,
            dwell=dwell.index,
            cycle=dwell.cycle,
        )

    # ---- what the harness reads beside the batches ----

    @property
    def num_eras(self) -> int:
        """Distinct regimes delivered (1 for a control)."""
        return len(self.era_names)

    @property
    def era_names(self) -> dict[int, str]:
        """Each era tag's regime (``{0: order}`` for a control). A return to a regime carries the same tag."""
        if self.order != "walk":
            return {0: self.order}
        seen = {d.regime for d in self.walk.dwells}
        return {era: name for name, era in self.path.eras.items() if name in seen}

    @property
    def leg_boundary_steps(self) -> list[int]:
        """The steps at which the walk enters a new dwell; the same steps in a control."""
        return list(dwell_starts(self.walk, self.batch_size))

    def era_composition(self) -> dict[int, dict[str, Any]]:
        """Per era, the frames delivered and the scenes of their clips (the clips' keyframe labels)."""
        eras = np.zeros(len(self.plan), dtype=np.int64)
        if self.order == "walk":
            eras = np.array([self.path.eras[d.regime] for d in self.plan.dwells])[self.plan.dwell]
        out: dict[int, dict[str, Any]] = {}
        for era in np.unique(eras).tolist():
            scenes: dict[str, int] = {}
            for i, n in zip(*np.unique(self.plan.clip[eras == era], return_counts=True), strict=True):
                scene = str(self._clips[i].scene)
                scenes[scene] = scenes.get(scene, 0) + int(n)
            out[era] = {
                "n_images": sum(scenes.values()),
                "scene_hist": dict(sorted(scenes.items())),
                "category_hist": {},
            }
        return out

    def describe(self) -> dict[str, Any]:
        """The stream's settings and two digests, for the run's record: what was held out, and what was streamed."""
        return {
            **self._settings,
            "clips": len(np.unique(self.plan.clip)),
            "dwells": len(self.walk.dwells),
            "reservations": self.reservations.digest(),
            "digest": self.frames_digest(len(self)),
        }

    def frames_digest(self, steps: int) -> str:
        """A digest of the first ``steps`` batches' frames, in order. A longer stream has its opening's."""
        digest = hashlib.sha256()
        names = np.array([c.name for c in self._clips])
        rows = slice(0, steps * self.batch_size)
        for part in (names[self.plan.clip[rows]].tobytes(), self.plan.frame[rows].tobytes()):
            digest.update(part)
        return digest.hexdigest()

    def split_fingerprint(self) -> dict[str, Any]:
        """What a start's own split must match (:func:`cafl4ds.warmup.check_split`): the reservations."""
        return {
            "n_clips": len(self.source.clips),
            "reservation_seed": self.reservations.seed,
            "sets": {name: len(clips) for name, clips in sorted(self.reservations.sets.items())},
            "digest": self.reservations.digest(),
        }

    @property
    def familiarity(self) -> dict[str, float] | None:
        """The overlap of the settling pool and the drive: none, by session (``None`` without such a pool)."""
        return {"well_side": 0.0, "drive_side": 0.0} if "head_settle" in self.reservations.sets else None

    # ---- the labelled sets ----

    def keyframe_set(self, name: str, grouped: bool = False) -> EvalSet:
        """A reserved set's keyframes, with their scene labels and, if ``grouped``, their time of day.

        Raises:
            ValueError: If the set was not reserved, or holds a scene or a time of day the canary does not know.
        """
        if name not in self.reservations.sets:
            raise ValueError(f"no set {name!r} is reserved; there are {sorted(self.reservations.sets)}.")
        names = self.reservations.sets[name]
        by_name = {c.name: c for c in self.source.clips}
        clips = [by_name[n] for n in names]
        if bad := {str(c.scene) for c in clips} - set(self.source.scenes):
            raise ValueError(f"{name} holds scenes that are no canary class: {sorted(bad)}.")
        groups = None
        if grouped:
            if bad := {str(c.timeofday) for c in clips} - set(STRATA):
                raise ValueError(f"{name} holds times of day that are no stratum: {sorted(bad)}.")
            groups = torch.tensor([STRATA.index(str(c.timeofday)) for c in clips], dtype=torch.long)
        labels = torch.tensor([self.source.scenes.index(str(c.scene)) for c in clips], dtype=torch.long)
        return EvalSet(self._keyframes(names), labels, groups)

    def _keyframes(self, names: Iterable[str]) -> torch.Tensor:
        """The clips' keyframes at the input size, as float ``[N, 3, H, W]`` in ``[0, 1]``."""
        return as_float(self._keyframe_bytes(names))

    def _keyframe_bytes(self, names: Iterable[str]) -> torch.Tensor:
        """The same as uint8, a quarter of the memory."""

        def load(name: str) -> np.ndarray:
            return fit(self.source.keyframe(name), self.input_size)

        with ThreadPoolExecutor(max(1, self.workers)) as pool:
            frames = list(pool.map(load, names))
        empty = torch.empty(0, 3, *self.input_size, dtype=torch.uint8)
        return torch.from_numpy(np.stack(frames)) if frames else empty

    def _pair(self, name: str, grouped: bool = False) -> EvalSets:
        support, query = (self.keyframe_set(f"{name}_{part}", grouped) for part in ("support", "query"))
        return EvalSets(support, query, group_names=dict(enumerate(STRATA)) if grouped else {})

    @cached_property
    def eval_sets(self) -> EvalSets:
        """The canary: the monitor's probe support and query."""
        return self._pair("canary", grouped=self.stratify_canary)

    @cached_property
    def selection_sets(self) -> EvalSets | None:
        """The selection set (``None`` if none is reserved), pooled over the time of day as the keyframe stream's is.

        Its cells are drawn by scene alone, so a few of its clips have no time-of-day label.
        """
        return self._pair("selection") if "selection_support" in self.reservations.sets else None

    def selection_frames(self) -> tuple[AttributedImages, int]:
        """The selection set as a reader takes it: every label its keyframes have, support first (its size returned).

        The labels are the catalogue's scene, time of day and weather, and the objects of the source's labels file. A
        time of day outside the strata keeps its own name, in a stratum after them.

        Raises:
            ValueError: If no selection set is reserved.
        """
        sets = self.reservations.sets
        if "selection_support" not in sets:
            raise ValueError(f"no selection set is reserved; there are {sorted(sets)}.")
        support = sets["selection_support"]
        names = [*support, *sets["selection_query"]]
        by_name = {c.name: c for c in self.source.clips}
        clips = [by_name[n] for n in names]
        times = [str(c.timeofday) for c in clips]
        strata = [*STRATA, *sorted(set(times) - set(STRATA))]
        kinds = [(t, str(c.weather)) for t, c in zip(times, clips, strict=True)]
        order, regime_id, regime_names = rank_regimes(set(kinds))
        categories, boxes = self.source.keyframe_objects(names)
        frames = AttributedImages(
            images=self._keyframe_bytes(names),
            era_key=torch.tensor([regime_id[k] for k in kinds], dtype=torch.long),
            canary=torch.tensor([self.source.scenes.index(str(c.scene)) for c in clips], dtype=torch.long),
            regime_order=order,
            regime_names=regime_names,
            canary_names=dict(enumerate(self.source.scenes)),
            object_categories=categories,
            stratum=torch.tensor([strata.index(t) for t in times], dtype=torch.long),
            stratum_names=dict(enumerate(strata)),
            object_boxes=boxes,
        )
        return frames, len(support)

    def _settle_names(self) -> tuple[str, ...]:
        if "head_settle" not in self.reservations.sets:
            raise ValueError("no head_settle set is reserved, so there is no pool to settle a start on.")
        return self.reservations.sets["head_settle"]

    def labelled_pool(self, which: str, *, drive_disjoint: bool = False) -> EvalSet:
        """The settling pool's keyframes (``which="well"``); it is disjoint from the drive by construction.

        The labels are ``-1`` for a scene outside the canary's classes. A drive's frames carry no labels of their own,
        so ``which="drive"`` is refused.
        """
        del drive_disjoint  # always true here
        if which != "well":
            raise ValueError(f"a video stream labels only its reserved keyframes; there is no {which!r} pool.")
        names = self._settle_names()
        scene = {c.name: str(c.scene) for c in self.source.clips}
        known = {s: i for i, s in enumerate(self.source.scenes)}
        labels = torch.tensor([known.get(scene[n], -1) for n in names], dtype=torch.long)
        return EvalSet(self._keyframes(names), labels)

    def statistics_frames(self) -> torch.Tensor:
        """The keyframes reserved for VICReg's statistics (the ``statistics`` set; empty if none is reserved)."""
        return self._keyframes(self.reservations.sets.get("statistics", ()))

    def stationary_batches(self) -> Iterator[StreamBatch]:
        """The settling pool's keyframes, shuffled anew on each call: the diet a start is settled on."""
        names = self._settle_names()
        order = torch.randperm(len(names), generator=self._generator).tolist()
        for step, at in enumerate(range(0, len(order), self.batch_size)):
            chosen = [names[i] for i in order[at : at + self.batch_size]]
            yield StreamBatch(images=self._keyframes(chosen), era=0, step=step)


def _size(value: int | Sequence[int]) -> tuple[int, int]:
    """``(height, width)`` from a side or a pair."""
    height, width = (value, value) if isinstance(value, int) else (int(v) for v in value)
    if min(height, width) < 1:
        raise ValueError(f"input_size must be positive; got {value}.")
    return height, width
