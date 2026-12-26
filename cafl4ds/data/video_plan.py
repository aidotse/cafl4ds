"""Which frame a video stream delivers when: paths, dwells, the batch rule and the shuffled controls (P1.3.0).

Everything here works on the clip catalogue alone and reads no pixels (:mod:`cafl4ds.data.video_stream` does). A
*path* visits *regimes*, each a filter on catalogue columns, in a set cycle, and stays in each for a *dwell* counted
in delivered frames. It lengthens by repeating the cycle on fresh clips.

*Drawing.* Every clip gets a priority from a hash of its name and the draw seed. A regime hands out its clips in that
order, and each dwell takes the next ones until it is full. So what a dwell holds depends on the regime and on how
often it was visited before, never on the stream's length, on the order of the regimes, or on which other clips exist.

*Ordering.* The clips of one dwell are then sorted along a pacing key (:class:`Pacing`).

*The batch rule.* A batch holds ``batch_size / clips_per_batch`` consecutive frames of each of ``clips_per_batch``
different clips (:func:`deal`). Batches are always full. The frames a clip has beyond a whole number of such runs are
not delivered.
"""

from __future__ import annotations

import dataclasses
import hashlib
import re
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from cafl4ds.data.catalogue import Clip

EQUAL_KEYS = ("timeofday", "weather", "scene", "place", "local_date", "local_month", "sun_side")
RANGE_KEYS = ("sun_elevation", "local_time", "local_date", "local_month")
PACINGS = ("random", "solar_day", "local_time")
CONTROLS = ("iid", "iid_clips")
_CLOCK = re.compile(r"^([01]\d|2[0-3]):[0-5]\d(:[0-5]\d)?$|^24:00(:00)?$")


def stable_seed(*parts: object) -> int:
    """A 32-bit seed from a hash of ``parts``: the same on every machine and Python version."""
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:4], "big")


# ---- the sun ----


def hour_angle(lon: np.ndarray, unix_seconds: np.ndarray) -> np.ndarray:
    """The sun's hour angle in degrees, in ``[-180, 180)``: negative before local solar noon, positive after.

    From UTC time and longitude alone, by the Astronomical Almanac's low-precision position (as
    :func:`cafl4ds.data.catalogue.sun_elevation`, which does not return it). No clock or time zone enters.
    """
    days = np.asarray(unix_seconds, dtype=np.float64) / 86400.0 + 2440587.5 - 2451545.0  # since J2000
    anomaly = np.radians(357.528 + 0.9856003 * days)
    ecliptic = np.radians(280.460 + 0.9856474 * days + 1.915 * np.sin(anomaly) + 0.020 * np.sin(2 * anomaly))
    obliquity = np.radians(23.439 - 4e-7 * days)
    right_ascension = np.degrees(np.arctan2(np.cos(obliquity) * np.sin(ecliptic), np.cos(ecliptic)))
    sidereal = 280.46061837 + 360.98564736629 * days
    return np.asarray((sidereal + np.asarray(lon, dtype=np.float64) - right_ascension + 180.0) % 360.0 - 180.0)


@dataclass(frozen=True)
class SunnyClip:
    """A catalogue row with what the path needs beyond it: the hour angle, the side of the day and the month."""

    clip: Clip
    hour_angle: float | None

    @property
    def sun_side(self) -> str | None:
        """``rising`` before local solar noon, ``setting`` after."""
        return None if self.hour_angle is None else "rising" if self.hour_angle < 0 else "setting"

    @property
    def local_month(self) -> str | None:
        """The local month, ``YYYY-MM``."""
        return self.clip.local_date[:7] if self.clip.local_date is not None else None

    def column(self, key: str) -> str | float | None:
        """A filter column's value (``None``: the release does not say)."""
        value: str | float | None = getattr(self if key in ("sun_side", "local_month") else self.clip, key)
        return value


def with_sun(clips: Sequence[Clip]) -> list[SunnyClip]:
    """Each clip with its hour angle, at its start time and centroid longitude."""
    known = [i for i, c in enumerate(clips) if c.lon is not None and c.start_ms is not None]
    lon = np.array([clips[i].lon for i in known], dtype=np.float64)
    when = np.array([clips[i].start_ms for i in known], dtype=np.float64) / 1000
    angles = dict(zip(known, hour_angle(lon, when).tolist(), strict=True)) if known else {}
    return [SunnyClip(c, angles.get(i)) for i, c in enumerate(clips)]


# ---- filters ----


def _clock(value: object) -> str:
    """A clock time as ``HH:MM:SS`` (strings of that form sort by time)."""
    if not isinstance(value, str) or not _CLOCK.match(value):
        raise ValueError(f"a clock time is a quoted 'HH:MM' or 'HH:MM:SS'; got {value!r}.")
    return value if len(value) == 8 else f"{value}:00"


def _range_test(key: str, spec: Mapping[str, Any]) -> Callable[[Any], bool]:
    """The test for ``{min, max}`` on a column: ``[min, max)``, open where a bound is left out."""
    if key not in RANGE_KEYS or not spec or set(spec) - {"min", "max"}:
        raise ValueError(f"{key}: {dict(spec)} is not a range; {RANGE_KEYS} take {{min, max}}, at least one of them.")
    casts: dict[str, Callable[[Any], Any]] = {"sun_elevation": float, "local_time": _clock}
    cast = casts.get(key, str)
    low, high = (cast(spec[k]) if spec.get(k) is not None else None for k in ("min", "max"))
    if low is not None and high is not None and low >= high:
        if key != "local_time" or low == high:
            raise ValueError(f"{key}: min must be below max; got {low} and {high}.")
        return lambda v: bool(v >= low or v < high)  # a clock range may run past midnight
    return lambda v: (low is None or bool(v >= low)) and (high is None or bool(v < high))


def compile_filter(where: Mapping[str, Any]) -> Callable[[SunnyClip], bool]:
    """A clip test from a filter: column to a value, a list of allowed values, or a ``{min, max}`` range.

    A clip without a value for a filtered column does not pass. ``sun_side: either`` asks for nothing.

    Raises:
        ValueError: On an unknown column, a malformed range or clock time, or an unknown side of the day.
    """
    tests: list[tuple[str, Callable[[Any], bool]]] = []
    for key, want in where.items():
        if key == "sun_side":
            if want not in ("rising", "setting", "either"):
                raise ValueError(f"sun_side is rising, setting or either; got {want!r}.")
            if want == "either":
                continue
        if isinstance(want, Mapping):
            tests.append((key, _range_test(key, want)))
        elif key in EQUAL_KEYS:
            allowed = frozenset(map(str, want)) if isinstance(want, list | tuple) else frozenset({str(want)})
            tests.append((key, allowed.__contains__))
        else:
            raise ValueError(f"cannot filter on {key!r}: {EQUAL_KEYS} take values, {RANGE_KEYS} take ranges.")

    def holds(clip: SunnyClip) -> bool:
        return all((value := clip.column(key)) is not None and test(value) for key, test in tests)

    return holds


# ---- pacing ----


@dataclass(frozen=True)
class Pacing:
    """How the clips of one dwell are ordered.

    * ``random``: the order they were drawn in.
    * ``local_time``: the local clock, from ``start`` (``HH:MM``) round to ``start`` again.
    * ``solar_day``: the position in the solar day. The rising side of the day (before local solar noon) runs in
      increasing elevation, the setting side in decreasing elevation, so a height the sun passes twice is never
      confused. ``start`` says where the day is cut: at ``midnight`` (rising, then setting) or at ``noon`` (setting,
      then rising, which keeps a night whole).

    *Deep night.* Once the sun is below ``deep_night`` degrees its height says little about the light. Those clips stay
    on their own side of midnight and next to its darkest end, ordered by solar time (``deep_night_by: solar_time``)
    or as drawn (``random``). ``deep_night: null`` orders by elevation all the way down.

    ``descending`` reverses the finished order.
    """

    by: str = "random"
    descending: bool = False
    start: str | None = None  # solar_day: midnight (default) or noon; local_time: HH:MM (default 00:00)
    deep_night: float | None = -18.0  # the end of astronomical twilight
    deep_night_by: str = "solar_time"

    def __post_init__(self) -> None:
        """Validate the options."""
        if self.by not in PACINGS:
            raise ValueError(f"order.by must be one of {PACINGS}; got {self.by!r}.")
        if self.by == "solar_day" and self.start not in (None, "midnight", "noon"):
            raise ValueError(f"solar_day starts at midnight or noon; got {self.start!r}.")
        if self.by == "local_time":
            _clock(self.start or "00:00")
        if self.by == "random" and (self.start is not None or self.descending):
            raise ValueError("a random order has no start and no direction.")
        if self.deep_night_by not in ("solar_time", "random"):
            raise ValueError(f"deep_night_by is solar_time or random; got {self.deep_night_by!r}.")

    def orders(self, clip: SunnyClip) -> bool:
        """Whether the clip has the values the key needs."""
        if self.by == "solar_day":
            return clip.hour_angle is not None and clip.clip.sun_elevation is not None
        return self.by == "random" or clip.clip.local_time is not None

    def _key(self, clip: SunnyClip, drawn: int) -> tuple[Any, ...]:
        if self.by == "local_time":
            clock = str(clip.clip.local_time)
            return (clock < _clock(self.start or "00:00"), clock)
        height, angle = clip.clip.sun_elevation, clip.hour_angle
        if height is None or angle is None:
            raise ValueError(f"{clip.clip.name}: no sun position to order by.")
        rising = angle < 0
        side = int(rising) if self.start == "noon" else int(not rising)
        if self.deep_night is not None and height < self.deep_night:
            within = float(drawn) if self.deep_night_by == "random" else angle
            return (side, 0 if rising else 1, within)  # before the rising side's climb, after the setting side's fall
        return (side, 1 if rising else 0, height if rising else -height)

    def sort(self, clips: Sequence[SunnyClip]) -> list[int]:
        """The positions of ``clips`` (given in drawn order) along the key; ties keep the drawn order."""
        positions = list(range(len(clips)))
        if self.by != "random":
            positions.sort(key=lambda i: self._key(clips[i], i))
        return positions[::-1] if self.descending else positions


# ---- the path ----


@dataclass(frozen=True)
class Regime:
    """A named filter on the catalogue, and the order its clips are streamed in."""

    name: str
    where: Mapping[str, Any]
    pacing: Pacing


@dataclass(frozen=True)
class Visit:
    """One stop of the cycle: a regime, for ``frames`` delivered frames."""

    regime: str
    frames: int


@dataclass(frozen=True)
class PathSpec:
    """A stream's path: its regimes and the cycle of visits it repeats."""

    name: str
    regimes: dict[str, Regime]
    cycle: tuple[Visit, ...]

    @property
    def cycle_frames(self) -> int:
        """The frames of one cycle."""
        return sum(v.frames for v in self.cycle)

    @property
    def eras(self) -> dict[str, int]:
        """Each regime's era tag: its position by first visit. A return to a regime carries the same tag."""
        return {name: i for i, name in enumerate(dict.fromkeys(v.regime for v in self.cycle))}


def parse_path(spec: Mapping[str, Any]) -> PathSpec:
    """A path from its config entry: ``name``, ``regimes`` (name to ``where`` and ``order``) and ``cycle``.

    Raises:
        ValueError: On an unknown key, a regime that is visited but not defined (or the reverse), or a bad option.
    """
    if set(spec) != {"name", "regimes", "cycle"}:
        raise ValueError(f"a path has name, regimes and cycle; got {sorted(spec)}.")
    regimes: dict[str, Regime] = {}
    for name, entry in spec["regimes"].items():
        if set(entry) - {"where", "order"}:
            raise ValueError(f"{name}: a regime has where and order; got {sorted(entry)}.")
        where = dict(entry.get("where") or {})
        compile_filter(where)  # a bad filter fails here
        regimes[str(name)] = Regime(str(name), where, Pacing(**(entry.get("order") or {})))
    cycle = tuple(Visit(str(v["regime"]), int(v["frames"])) for v in spec["cycle"])
    if not cycle or {v.regime for v in cycle} != set(regimes):
        raise ValueError(f"the cycle visits {sorted({v.regime for v in cycle})} but defines {sorted(regimes)}.")
    if any(v.frames <= 0 for v in cycle):
        raise ValueError("a dwell needs a positive number of frames.")
    return PathSpec(str(spec["name"]), regimes, cycle)


@dataclass(frozen=True)
class Sampling:
    """The batch rule and the frame rate: ``run`` consecutive frames of each of ``clips_per_batch`` clips a batch."""

    batch_size: int
    clips_per_batch: int = 1
    stride: int = 1  # keep every stride-th stored frame

    def __post_init__(self) -> None:
        """Validate the options."""
        if min(self.batch_size, self.clips_per_batch, self.stride) < 1:
            raise ValueError(f"batch_size, clips_per_batch and stride must be positive; got {self}.")
        if self.batch_size % self.clips_per_batch:
            raise ValueError(f"batch_size {self.batch_size} is no multiple of clips_per_batch {self.clips_per_batch}.")

    @property
    def run(self) -> int:
        """Consecutive frames of one clip in one batch."""
        return self.batch_size // self.clips_per_batch

    def runs(self, n_frames: int) -> int:
        """The whole runs in a clip of ``n_frames`` stored frames, the same at every sampling phase."""
        return n_frames // self.stride // self.run


def stride_for(fps: float, stored_fps: float) -> int:
    """The subsampling step that turns the stored frame rate into ``fps``.

    Raises:
        ValueError: If ``fps`` is not the stored rate divided by a whole number.
    """
    stride = round(stored_fps / fps) if fps > 0 else 0
    if stride < 1 or abs(stored_fps / stride - fps) > 1e-3:
        rates = ", ".join(f"{stored_fps / s:.4g}" for s in range(1, 6))
        raise ValueError(f"fps {fps} is not the stored {stored_fps} divided by a whole number ({rates}, ...).")
    return stride


# ---- dealing clips into batches ----


def deal(runs: Sequence[int], lanes: int) -> tuple[np.ndarray, np.ndarray]:
    """Deal clips into batches of one run from each of ``lanes`` different clips, keeping to the clips' order.

    Clip ``i`` holds ``runs[i]`` runs. The first ``lanes`` clips open together, and when one ends the next clip in line
    takes its place. Near the end this alone would leave fewer than ``lanes`` clips open. So a clip that must be in
    every remaining batch to be used up is opened early, and another may pause for it. Every batch then holds
    ``lanes`` different clips, every run is dealt, and each clip's runs stay in order.

    Args:
        runs: Runs per clip, in the order the clips should open. The total must be a multiple of ``lanes``.
        lanes: Clips per batch.

    Returns:
        ``(clip, run)``, each ``[batches, lanes]``: the clip's position in ``runs`` and which of its runs.

    Raises:
        ValueError: If the total does not divide into batches, or a clip has more runs than there are batches.
    """
    batches, rest = divmod(sum(runs), lanes)
    longest = max(runs, default=0)
    if rest or longest > batches or min(runs, default=1) < 1:
        raise ValueError(f"{sum(runs)} runs (at most {longest} per clip) cannot be dealt to {lanes} clips per batch.")
    left = list(runs)
    clip = np.empty((batches, lanes), dtype=np.int64)
    run = np.empty((batches, lanes), dtype=np.int64)
    open_clips: list[int] = []
    waiting = list(range(len(runs)))[::-1]  # the next clip in line is last
    for batch in range(batches):
        remaining = batches - batch
        forced: set[int] = set()
        if remaining <= longest:
            forced = {i for i in (*open_clips, *waiting) if left[i] == remaining}
            open_clips += [i for i in reversed(waiting) if i in forced]
            waiting = [i for i in waiting if i not in forced]
        while len(open_clips) < lanes:
            open_clips.append(waiting.pop())
        room = lanes - len(forced)
        chosen = []
        for i in open_clips:
            if i in forced:
                chosen.append(i)
            elif room:
                chosen.append(i)
                room -= 1
        for lane, i in enumerate(chosen):
            clip[batch, lane], run[batch, lane] = i, runs[i] - left[i]
            left[i] -= 1
        open_clips = [i for i in open_clips if left[i]]
    return clip, run


# ---- drawing the dwells ----


class PoolExhausted(ValueError):
    """A regime has too few clips left to fill a dwell."""

    def __init__(self, message: str, regime: str) -> None:
        """Keep the regime's name beside the message."""
        super().__init__(message)
        self.regime = regime


@dataclass(frozen=True)
class Dwell:
    """One stay in a regime: the clips it streams, in order, and how many runs of each."""

    index: int
    cycle: int
    regime: str
    clips: tuple[int, ...]  # positions in the catalogue, in path order
    runs: tuple[int, ...]
    batches: int


def estimated_frames(clip: Clip, stored_fps: float) -> int:
    """A clip's likely frame count before it is extracted, from its GPS fixes (one a second; 40 s without a track).

    For planning only. On the first 3,400 clips extracted it is within 6 frames of the real count for nearly all.
    """
    return round(stored_fps * (clip.n_fixes - 1 if clip.n_fixes > 1 else 40)) + 1


class PathPlanner:
    """Draws a path's dwells one after the other from the clips a stream may use."""

    def __init__(
        self, clips: Sequence[Clip], path: PathSpec, sampling: Sampling, draw_seed: int, stored_fps: float = 5.0
    ) -> None:
        """Assign every clip to its regime and rank it.

        Args:
            clips: The clips the stream may use (usable, on no reserved session).
            path: The path.
            sampling: The batch rule and frame rate.
            draw_seed: Fixes which clips each dwell draws.
            stored_fps: The extraction's frame rate, for the length of clips not extracted yet.

        Raises:
            ValueError: If a clip fits two regimes, or a dwell is not a whole number of batches.
        """
        for visit in path.cycle:
            if visit.frames % sampling.batch_size:
                raise ValueError(
                    f"{path.name}: the {visit.regime} dwell of {visit.frames} frames is no multiple of the batch "
                    f"size {sampling.batch_size}."
                )
        self.path = path
        self.sampling = sampling
        self.missing: list[str] = []  # drawn clips that are not extracted
        self._clips = with_sun(clips)
        self._frames = [c.n_frames if c.n_frames is not None else estimated_frames(c, stored_fps) for c in clips]
        self.pools: dict[str, list[int]] = {}
        owner: dict[int, str] = {}
        for regime in path.regimes.values():
            holds = compile_filter(regime.where)
            pool = [i for i, c in enumerate(self._clips) if holds(c) and regime.pacing.orders(c)]
            if shared := [i for i in pool if i in owner]:
                raise ValueError(
                    f"{path.name}: {len(shared)} clips fit both {owner[shared[0]]!r} and {regime.name!r}; "
                    "regimes must not overlap."
                )
            owner.update(dict.fromkeys(pool, regime.name))
            pool = [i for i in pool if sampling.runs(self._frames[i]) > 0]
            self.pools[regime.name] = sorted(
                pool, key=lambda i: hashlib.sha256(f"{draw_seed}:{clips[i].name}".encode()).digest()
            )
        self._next = dict.fromkeys(self.pools, 0)
        self._index = 0

    def pool_frames(self, regime: str) -> int:
        """The frames the regime's whole pool can deliver under the batch rule."""
        return sum(self.sampling.runs(self._frames[i]) for i in self.pools[regime]) * self.sampling.run

    def next_dwell(self) -> Dwell:
        """Draw the next dwell.

        Raises:
            PoolExhausted: If its regime has too few clips left; nothing is drawn then.
        """
        cycle, position = divmod(self._index, len(self.path.cycle))
        visit = self.path.cycle[position]
        batches = visit.frames // self.sampling.batch_size
        need = batches * self.sampling.clips_per_batch
        pool, start = self.pools[visit.regime], self._next[visit.regime]
        taken: list[int] = []
        runs: list[int] = []
        while need > 0 and start + len(taken) < len(pool):
            i = pool[start + len(taken)]
            taken.append(i)
            runs.append(min(self.sampling.runs(self._frames[i]), batches, need))
            need -= runs[-1]
        if need > 0:
            held = visit.frames - need * self.sampling.run
            raise PoolExhausted(
                f"{self.path.name}: the regime {visit.regime!r} runs out in cycle {cycle + 1} (dwell "
                f"{self._index + 1}): it needs {visit.frames} frames and has {held} left, on {len(taken)} clips. Its "
                f"pool holds {len(pool)} clips, {self.pool_frames(visit.regime)} frames.",
                visit.regime,
            )
        self._next[visit.regime] += len(taken)
        self.missing += [self._clips[i].clip.name for i in taken if self._clips[i].clip.n_frames is None]
        order = self.path.regimes[visit.regime].pacing.sort([self._clips[i] for i in taken])
        self._index += 1
        return Dwell(
            self._index - 1,
            cycle,
            visit.regime,
            tuple(taken[k] for k in order),
            tuple(runs[k] for k in order),
            batches,
        )


def longest_stream(planner: PathPlanner) -> dict[str, Any]:
    """Draw dwells until a regime runs out: the longest stream of whole dwells, and what limits it."""
    frames, whole_cycles = 0, 0
    while True:
        try:
            dwell = planner.next_dwell()
        except PoolExhausted as error:
            return {"frames": frames, "whole_cycles": whole_cycles, "runs_out": error.regime, "why": str(error)}
        frames += dwell.batches * planner.sampling.batch_size
        whole_cycles = (dwell.index + 1) // len(planner.path.cycle)


# ---- the frames ----


@dataclass(frozen=True)
class StreamPlan:
    """The delivered frames in order: entry ``t`` is stored frame ``frame[t]`` of clip ``clip[t]``.

    ``dwell[t]`` is the *walk's* dwell the frame belongs to, also in a control, where frames of all dwells mix.
    """

    clip: np.ndarray
    frame: np.ndarray
    dwell: np.ndarray
    dwells: tuple[Dwell, ...]

    def __len__(self) -> int:
        """The number of frames."""
        return len(self.clip)

    def take(self, index: np.ndarray) -> StreamPlan:
        """The plan with its frames re-ordered (or cut) by ``index``."""
        return dataclasses.replace(self, clip=self.clip[index], frame=self.frame[index], dwell=self.dwell[index])


def plan_walk(planner: PathPlanner, names: Sequence[str], n_frames: int, seed: int) -> StreamPlan:
    """The walk's first ``n_frames`` frames.

    Below the stored rate, ``seed`` picks each clip's phase: which of the ``stride`` interleaved subsamples it streams.
    Every phase gives the same number of frames, so the seed's phase never changes which clips a dwell needs.

    Args:
        planner: A fresh planner over the clips the stream may use.
        names: Those clips' names, in the planner's order.
        n_frames: The stream's length, a multiple of the batch size.
        seed: The drive's seed.

    Raises:
        ValueError: If the length is no multiple of the batch size; :class:`PoolExhausted` if a regime runs out.
    """
    sampling = planner.sampling
    if n_frames <= 0 or n_frames % sampling.batch_size:
        raise ValueError(f"n_frames must be a positive multiple of the batch size {sampling.batch_size}: {n_frames}.")
    dwells: list[Dwell] = []
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    planned = 0
    while planned < n_frames:
        dwell = planner.next_dwell()
        slot, run = deal(dwell.runs, sampling.clips_per_batch)
        phase = np.array([stable_seed(seed, "phase", names[i]) % sampling.stride for i in dwell.clips], dtype=np.int64)
        within = run[..., None] * sampling.run + np.arange(sampling.run)
        frame = phase[slot][..., None] + sampling.stride * within
        clip = np.broadcast_to(np.asarray(dwell.clips, dtype=np.int64)[slot][..., None], frame.shape)
        parts.append((clip.reshape(-1), frame.reshape(-1), np.full(frame.size, dwell.index, dtype=np.int64)))
        dwells.append(dwell)
        planned += frame.size
    clip, frame, index = (np.concatenate([p[k] for p in parts])[:n_frames] for k in range(3))
    return StreamPlan(clip.astype(np.int32), frame.astype(np.int32), index.astype(np.int32), tuple(dwells))


def plan_control(walk: StreamPlan, sampling: Sampling, kind: str, seed: int, span: str = "stream") -> StreamPlan:
    """A shuffled control: exactly the walk's frames, in batches of the walk's size.

    * ``iid`` shuffles single frames, so no order is left.
    * ``iid_clips`` shuffles whole clips and deals them by the walk's own batch rule. Each clip's frames keep their
      order and their neighbours; only the slow path is gone.

    ``span`` says how far a frame may move: over the whole ``stream``, or within its ``cycle``. A shuffle over the
    stream mixes late frames into the start, so the opening of a long control is not a shorter control. Shuffled
    within cycles, it is, at every whole cycle.

    The shuffle starts from the frames sorted by clip and frame, not from the walk's order. So two walks that stream the
    same frames in different orders share one control.

    Raises:
        ValueError: If ``kind`` or ``span`` is unknown.
    """
    if kind not in CONTROLS or span not in ("stream", "cycle"):
        raise ValueError(f"a control is one of {CONTROLS} over the stream or the cycle; got {kind!r} over {span!r}.")
    cycles = np.array([d.cycle for d in walk.dwells])[walk.dwell] if span == "cycle" else np.zeros(len(walk), int)
    order: list[np.ndarray] = []
    for cycle in np.unique(cycles):
        inside = np.flatnonzero(cycles == cycle)
        inside = inside[np.lexsort((walk.frame[inside], walk.clip[inside]))]  # by clip, then by frame
        rng = np.random.RandomState(stable_seed(seed, kind, cycle))  # noqa: NPY002  (its draws are frozen across versions)
        if kind == "iid":
            order.append(inside[rng.permutation(len(inside))])
            continue
        _, first, count = np.unique(walk.clip[inside], return_index=True, return_counts=True)
        mixed = rng.permutation(len(first))
        slot, run = deal((count[mixed] // sampling.run).tolist(), sampling.clips_per_batch)
        within = run[..., None] * sampling.run + np.arange(sampling.run)
        order.append(inside[(first[mixed][slot][..., None] + within).reshape(-1)])
    return walk.take(np.concatenate(order))


def _check_batch_rule(plan: StreamPlan, sampling: Sampling) -> None:
    """Every batch holds one run of consecutive frames from each of ``clips_per_batch`` different clips."""
    clip = plan.clip.reshape(-1, sampling.clips_per_batch, sampling.run)
    frame = plan.frame.reshape(clip.shape)
    lanes = np.sort(clip[..., 0], axis=1)
    if (clip != clip[..., :1]).any() or (np.diff(lanes, axis=1) == 0).any():
        raise ValueError(f"a batch does not hold {sampling.clips_per_batch} different clips.")
    if (np.diff(frame, axis=2) != sampling.stride).any():
        raise ValueError("a run's frames are not consecutive at the stream's frame rate.")


def check_plan(
    plan: StreamPlan,
    walk: StreamPlan,
    clips: Sequence[Clip],
    held_sessions: frozenset[str],
    sampling: Sampling,
    kind: str,
) -> None:
    """Check a finished plan against the rules every stream keeps, from its frames alone.

    Raises:
        ValueError: If a frame comes from an unusable clip or a reserved session, repeats, or does not exist; if a batch
            breaks the batch rule; or if a control's frames are not the walk's.
    """
    used = [clips[i] for i in np.unique(plan.clip)]
    if bad := [c.name for c in used if not c.usable]:
        raise ValueError(f"the stream holds {len(bad)} unusable clips: {bad[:5]}")
    if bad := [c.name for c in used if c.session in held_sessions]:
        raise ValueError(f"the stream holds {len(bad)} clips of reserved sessions: {bad[:5]}")
    lengths = np.array([c.n_frames if c.n_frames is not None else np.iinfo(np.int32).max for c in clips])
    if (plan.frame < 0).any() or (plan.frame >= lengths[plan.clip]).any():
        raise ValueError("the stream holds frames its clips do not have.")
    size = 1 + int(max(plan.frame.max(), walk.frame.max()))
    keys, expected = (np.sort(p.clip.astype(np.int64) * size + p.frame) for p in (plan, walk))
    if (np.diff(keys) == 0).any():
        raise ValueError("the stream repeats a frame.")
    if len(plan) % sampling.batch_size or not np.array_equal(keys, expected):
        raise ValueError("the stream's frames are not the walk's, in whole batches.")
    if kind != "iid":
        _check_batch_rule(plan, sampling)


def dwell_starts(walk: StreamPlan, batch_size: int) -> Iterator[int]:
    """The steps at which the walk enters a new dwell (step 0 left out)."""
    first = walk.dwell[::batch_size]
    return iter((np.flatnonzero(np.diff(first)) + 1).tolist())
