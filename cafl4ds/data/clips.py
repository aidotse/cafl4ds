"""Where a video stream's frames come from: extracted ``.clip`` files, or a synthetic stand-in (P1.3.0).

A :class:`ClipSource` holds the clip catalogue and returns frames by clip and index. :class:`BDDClipSource` reads
BDD100K's extracted clips and released keyframes. :class:`SyntheticClipSource` makes both up from a seed, with no files
and no network, so the stream, its reservations and the drive harness run from a fresh clone.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import random
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from cafl4ds.data.attributes import frame_objects
from cafl4ds.data.catalogue import Clip, load_catalogue, local_datetime, sun_elevation
from cafl4ds.data.video import ClipFile, clip_path

Frame = tuple[Image.Image, float]  # an upright RGB frame and its time within the clip (s)


class ClipSource(ABC):
    """A clip catalogue whose frames can be read by index, from several threads at once."""

    clips: list[Clip]  # sorted by name; ``n_frames`` is ``None`` for a clip that is not extracted
    stored_fps: float
    scenes: tuple[str, ...]  # the canary's classes, in label order

    @property
    def num_canary_classes(self) -> int:
        """Number of canary (scene) classes."""
        return len(self.scenes)

    @abstractmethod
    def frames(self, name: str, indices: Sequence[int]) -> list[Frame]:
        """The clip's stored frames at ``indices`` (ascending).

        Raises:
            FileNotFoundError: If the clip is not extracted.
        """

    @abstractmethod
    def keyframe(self, name: str) -> Image.Image:
        """The clip's labelled keyframe (RGB)."""

    def keyframe_objects(
        self, names: Sequence[str]
    ) -> tuple[list[dict[str, int]] | None, list[list[tuple[str, float]]] | None]:
        """The keyframes' detection labels (:func:`cafl4ds.data.attributes.frame_objects`; ``None``: it has none)."""
        del names
        return None, None


@dataclass(frozen=True)
class _ClipIndex:
    """Where a clip file's frames lie, held compactly (about 3 KB): a long stream keeps one per clip."""

    path: Path
    data_start: int
    offsets: np.ndarray
    times: np.ndarray


class BDDClipSource(ClipSource):
    """BDD100K's train clips as extracted by ``scripts/extract_bdd_video.py``, with the released keyframes."""

    def __init__(
        self,
        catalogue: str,
        frames_dir: str,
        keyframes_dir: str,
        manifest: str | None = None,
        scenes: Sequence[str] = ("city street", "highway", "residential"),
        stored_fps: float = 5.0,
        labels_file: str | None = None,
    ) -> None:
        """Load the catalogue; no frame is read yet.

        Args:
            catalogue: The clip catalogue (``clips_train.jsonl``).
            frames_dir: The extraction's folder of ``.clip`` files.
            keyframes_dir: The folder of released keyframes (``<clip>.jpg``).
            manifest: The extraction's manifest (default ``<frames_dir>/manifest.jsonl``). It says which clips are
                extracted and how many frames each holds.
            scenes: The canary's classes, in label order.
            stored_fps: The frame rate the clips were extracted at, checked against every file read.
            labels_file: BDD's attributes JSON, for the keyframes' objects (read only when they are asked for).
        """
        self.clips = sorted(load_catalogue(catalogue, manifest or Path(frames_dir) / "manifest.jsonl"), key=_name)
        self.stored_fps = float(stored_fps)
        self.scenes = tuple(scenes)
        self._frames_dir = Path(frames_dir)
        self._keyframes_dir = Path(keyframes_dir)
        self._labels_file = Path(labels_file) if labels_file else None
        self._index: dict[str, _ClipIndex] = {}
        self._lock = threading.Lock()

    def _open(self, name: str) -> _ClipIndex:
        with self._lock:
            known = self._index.get(name)
        if known is not None:
            return known
        path = clip_path(self._frames_dir, name)
        if not path.is_file():
            raise FileNotFoundError(f"clip {name} is not extracted: there is no {path}.")
        file = ClipFile(path)
        if file.header["name"] != name or float(file.header["fps"]) != self.stored_fps:
            raise ValueError(
                f"{path} holds clip {file.header['name']} at {file.header['fps']} fps, not {name} at {self.stored_fps}."
            )
        offsets = np.asarray(file.header["offsets"], dtype=np.int64)
        start = path.stat().st_size - int(offsets[-1])  # the frames' bytes run to the end of the file
        index = _ClipIndex(path, start, offsets, np.asarray(file.times, dtype=np.float32))
        with self._lock:
            self._index[name] = index
        return index

    def frames(self, name: str, indices: Sequence[int]) -> list[Frame]:
        """See :meth:`ClipSource.frames`. Frames that lie close together are read in one request."""
        index = self._open(name)
        if not indices or min(indices) < 0 or max(indices) >= len(index.times):
            raise IndexError(f"clip {name} holds {len(index.times)} frames; asked for {list(indices)}.")
        spans = [(int(index.offsets[i]), int(index.offsets[i + 1])) for i in indices]
        low, high = min(a for a, _ in spans), max(b for _, b in spans)
        fd = os.open(index.path, os.O_RDONLY)
        try:
            # On the network share a request costs about as much as 200 KB of data, so skipped frames are cheap to read.
            if high - low <= 3 * sum(b - a for a, b in spans):
                block = _pread(fd, high - low, index.data_start + low)
                jpegs = [block[a - low : b - low] for a, b in spans]
            else:
                jpegs = [_pread(fd, b - a, index.data_start + a) for a, b in spans]
        finally:
            os.close(fd)
        return [
            (Image.open(BytesIO(jpeg)).convert("RGB"), float(index.times[i]))
            for jpeg, i in zip(jpegs, indices, strict=True)
        ]

    def keyframe(self, name: str) -> Image.Image:
        """The released keyframe, at its native size."""
        return Image.open(self._keyframes_dir / f"{name}.jpg").convert("RGB")

    def keyframe_objects(
        self, names: Sequence[str]
    ) -> tuple[list[dict[str, int]] | None, list[list[tuple[str, float]]] | None]:
        """See :meth:`ClipSource.keyframe_objects`."""
        return (None, None) if self._labels_file is None else frame_objects(self._labels_file, names)


def _pread(fd: int, size: int, offset: int) -> bytes:
    """Exactly ``size`` bytes at ``offset`` (a network file may return fewer per call)."""
    parts = []
    while size > 0:
        part = os.pread(fd, size, offset)
        if not part:
            raise OSError(f"the clip file ends {size} bytes early.")
        parts.append(part)
        size -= len(part)
        offset += len(part)
    return b"".join(parts)


def _name(clip: Clip) -> str:
    return clip.name


# ---- synthetic ----

_CITIES = {"nyc": (40.7, -73.9, "America/New_York"), "sf_bay_area": (37.8, -122.3, "America/Los_Angeles")}
_WEATHERS = ("clear", "rainy", "snowy")


class SyntheticClipSource(ClipSource):
    """Made-up clips with a consistent catalogue: rides, clock times, sun, places and labels.

    A clip's time of day follows from its sun, so filters on either agree. Its scene is drawn apart from the regime
    and sets the frame's pattern, so the canary has something to read. Brightness follows the sun, a bright bar moves
    with time (neighbouring frames look alike), and light noise makes every frame unique. The last two rides are not
    usable: one is shared with another split, one travelled with such a ride.
    """

    def __init__(
        self,
        n_rides: int = 120,
        clips_per_ride: tuple[int, int] = (1, 3),
        frames_per_clip: tuple[int, int] = (20, 45),
        size: tuple[int, int] = (36, 64),
        scenes: Sequence[str] = ("city street", "highway", "residential"),
        stored_fps: float = 5.0,
        noise: float = 0.05,
        catalogue_seed: int = 0,
    ) -> None:
        """Draw the catalogue.

        Args:
            n_rides: Number of rides.
            clips_per_ride: The fewest and the most clips a ride holds.
            frames_per_clip: The fewest and the most stored frames a clip holds.
            size: Frame height and width.
            scenes: The canary's classes.
            stored_fps: The frame rate the clips stand for.
            noise: Standard deviation of the per-frame noise (frames are in ``[0, 1]``).
            catalogue_seed: Fixes the catalogue and every frame. It is no drive's seed.
        """
        self.scenes = tuple(scenes)
        self.stored_fps = float(stored_fps)
        self._size = tuple(size)
        self._frames_per_clip = tuple(frames_per_clip)
        self._noise = noise
        self._seed = catalogue_seed
        rng = random.Random(catalogue_seed)  # noqa: S311  (a seeded draw, not crypto)
        rows = []
        for ride in range(n_rides):
            held, linked = ride == n_rides - 2, ride == n_rides - 1
            for k in range(rng.randint(*clips_per_ride)):
                rows.append(self._clip(rng, ride, k, held, linked))
        self.clips = sorted(rows, key=_name)
        self._row = {c.name: i for i, c in enumerate(self.clips)}
        coarse = np.random.default_rng(catalogue_seed).random((len(self.scenes), 4, 4, 3))
        self._patterns = np.stack(
            [
                np.asarray(
                    Image.fromarray((255 * p).astype(np.uint8)).resize(self._size[::-1], Image.BILINEAR), np.float32
                )
                for p in coarse
            ]
        )

    def _clip(self, rng: random.Random, ride: int, k: int, held: bool, linked: bool) -> Clip:
        place = rng.choice(sorted(_CITIES))
        lat, lon, zone = _CITIES[place]
        start = 1488326400 + rng.randrange(60 * 86400)  # March and April 2017
        height = float(sun_elevation(lat, lon, start))
        local = local_datetime(1000 * start, zone)
        ride_id = f"ride{ride:05d}"
        return Clip(
            name=f"{ride:08x}-{k:08x}",
            ride=ride_id,
            session=ride_id,
            ride_cross_split=held,
            session_cross_split=held or linked,
            start_ms=1000 * start,
            start_utc=datetime.fromtimestamp(start, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            place=place,
            timezone=zone,
            local_date=local.strftime("%Y-%m-%d"),
            local_time=local.strftime("%H:%M:%S"),
            lat=lat,
            lon=lon,
            n_fixes=0,
            distance_km=None,
            speed_mps=None,
            sun_elevation=round(height, 3),
            timeofday="night" if height < -6 else "daytime" if height >= 6 else "dawn/dusk",
            weather=rng.choice(_WEATHERS),
            scene=rng.choice(self.scenes),
            n_frames=rng.randint(*self._frames_per_clip),
        )

    def frames(self, name: str, indices: Sequence[int]) -> list[Frame]:
        """See :meth:`ClipSource.frames`; every frame follows from its clip, its index and the catalogue seed."""
        row = self._row[name]
        clip = self.clips[row]
        if clip.n_frames is None:
            raise FileNotFoundError(f"clip {name} is not extracted.")
        if not indices or min(indices) < 0 or max(indices) >= clip.n_frames:
            raise IndexError(f"clip {name} holds {clip.n_frames} frames; asked for {list(indices)}.")
        height, width = self._size
        light = 0.35 + 0.65 * (min(max(float(clip.sun_elevation or 0.0), -20.0), 60.0) + 20.0) / 80.0
        out: list[Frame] = []
        for i in indices:
            noise = np.random.default_rng([self._seed, row, i]).normal(0.0, 255 * self._noise, (height, width, 3))
            image = light * self._patterns[self.scenes.index(str(clip.scene))] + noise
            bar = (3 * row + i) % width
            image[:, bar : bar + max(1, width // 16)] += 60.0
            out.append((Image.fromarray(image.clip(0, 255).astype(np.uint8)), i / self.stored_fps))
        return out

    def keyframe(self, name: str) -> Image.Image:
        """The clip's middle frame."""
        return self.frames(name, [(self.clips[self._row[name]].n_frames or 1) // 2])[0][0]

    def without(self, names: Sequence[str]) -> SyntheticClipSource:
        """A copy in which the named clips are not extracted."""
        gone = set(names)
        other = copy.copy(self)
        other.clips = [dataclasses.replace(c, n_frames=None) if c.name in gone else c for c in self.clips]
        return other
