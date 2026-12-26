"""BDD100K's driving videos as frame files (P1.3.0).

The video release is one zip whose members are stored without compression, and its server accepts HTTP byte-range
requests. So a clip is fetched on its own: the zip's central directory gives each member's offset, and one range
request returns the clip. The archive (1.97 TB) is never stored.

Each clip is decoded once, at a fixed frame rate, into upright frames resized to a fixed short side, and written as one
``.clip`` file: a small JSON header (frame times, byte offsets, the clip's metadata) followed by the frames' JPEG bytes.
A frame is then one ``pread`` away, which the global-shuffle IID control needs (random access to every frame of a
stream). Lower frame rates are subsamples of the stored one.

While decoding, the clip's keyframe is located: the released keyframe image matches one video frame near the tenth
second (within about 0.4 s on the clips checked), at JPEG-noise level. Its time and match score are kept, so a clip, its
keyframe label and its stream frames are known to line up.

PyAV (``av``) is needed only to decode; install the ``video`` extra. It is imported lazily.
"""

from __future__ import annotations

import io
import json
import os
import random
import struct
import time
import urllib.request
import zipfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

# Reads the bytes [start, end] (both inclusive) of a remote or local file.
RangeReader = Callable[[int, int], bytes]

CLIP_MAGIC = b"CAFLCLP1"
_LOCAL_HEADER = struct.Struct("<4s2B4HL2L2H")  # a zip local file header, 30 bytes
_KEY_SIZE = (160, 90)  # the keyframe match compares grayscale thumbnails of this size


# ---- byte ranges ----


def range_reader(source: str | Path, timeout: float = 300.0, retries: int = 5) -> RangeReader:
    """A range reader over an ``http(s)://`` URL (Range requests, retried) or a local file path."""
    text = str(source)
    if text.startswith(("http://", "https://")):

        def read_http(start: int, end: int) -> bytes:
            request = urllib.request.Request(text, headers={"Range": f"bytes={start}-{end}"})  # noqa: S310  (http(s) only)
            for attempt in range(retries):
                try:
                    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                        data: bytes = response.read()
                    if len(data) != end - start + 1:
                        raise OSError(f"short read: {len(data)} of {end - start + 1} bytes")
                    return data
                except OSError:
                    if attempt == retries - 1:
                        raise
                    time.sleep(2.0 * (attempt + 1))
            raise AssertionError("unreachable")

        return read_http

    path = Path(text)

    def read_local(start: int, end: int) -> bytes:
        with path.open("rb") as handle:
            handle.seek(start)
            return handle.read(end - start + 1)

    return read_local


def source_size(source: str | Path, timeout: float = 60.0) -> int:
    """The byte size of a URL (its Content-Length) or a local file."""
    text = str(source)
    if text.startswith(("http://", "https://")):
        request = urllib.request.Request(text, method="HEAD")  # noqa: S310  (http(s) only)
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return int(response.headers["Content-Length"])
    return Path(text).stat().st_size


class _RangeFile(io.RawIOBase):
    """A seekable, read-only file over a range reader (enough for :mod:`zipfile` to read a central directory)."""

    def __init__(self, read: RangeReader, size: int) -> None:
        super().__init__()
        self._read, self._size, self._pos = read, size, 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = 0) -> int:
        base = {0: 0, 1: self._pos, 2: self._size}[whence]
        self._pos = base + offset
        return self._pos

    def readinto(self, buffer: bytearray | memoryview) -> int:  # type: ignore[override]
        """Read into ``buffer`` from the current position (one range request)."""
        n = min(len(buffer), self._size - self._pos)
        if n <= 0:
            return 0
        data = self._read(self._pos, self._pos + n - 1)
        buffer[: len(data)] = data
        self._pos += len(data)
        return len(data)


# ---- the zip ----


@dataclass(frozen=True)
class ZipMember:
    """One member of a remote zip: where its local header starts, its size, and how it is stored."""

    name: str
    header_offset: int
    size: int
    compress_type: int


def read_zip_index(read: RangeReader, size: int) -> list[ZipMember]:
    """The members of a zip, read from its central directory over range requests (a few MB for BDD's 100k clips)."""
    raw = _RangeFile(read, size)
    with zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20)) as archive:
        return [ZipMember(i.filename, i.header_offset, i.file_size, i.compress_type) for i in archive.infolist()]


def save_zip_index(members: Sequence[ZipMember], path: str | Path) -> None:
    """Cache a zip index as JSON (one ``[name, header_offset, size, compress_type]`` row per member)."""
    rows = [[m.name, m.header_offset, m.size, m.compress_type] for m in members]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rows), encoding="utf-8")


def load_zip_index(path: str | Path) -> list[ZipMember]:
    """A zip index cached by :func:`save_zip_index`."""
    return [ZipMember(str(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in json.loads(Path(path).read_text())]


def member_bytes(read: RangeReader, member: ZipMember) -> bytes:
    """A stored member's bytes: its local header gives the data's start, and one range request returns it.

    Raises:
        ValueError: If the member is compressed (only stored members are one contiguous range of their own bytes).
    """
    if member.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{member.name}: compressed members are not supported (type {member.compress_type})")
    header = _LOCAL_HEADER.unpack(read(member.header_offset, member.header_offset + _LOCAL_HEADER.size - 1))
    if header[0] != b"PK\x03\x04":
        raise ValueError(f"{member.name}: no local file header at offset {member.header_offset}")
    name_len, extra_len = header[-2], header[-1]
    start = member.header_offset + _LOCAL_HEADER.size + name_len + extra_len
    return read(start, start + member.size - 1) if member.size else b""


def clip_name(member_name: str) -> str:
    """A video member's clip name, e.g. ``bdd100k/videos/100k/train/0a0a0b1a-7c39d841.mov`` -> ``0a0a0b1a-7c39d841``."""
    return Path(member_name).stem


def clip_split(member_name: str) -> str:
    """A video member's split (its parent directory: ``train``, ``val`` or ``test``)."""
    return Path(member_name).parent.name


# ---- decoding ----


def upright(image: Image.Image, rotation: int) -> Image.Image:
    """Undo a clip's rotation tag.

    BDD's clips store their frames rotated, with a display-matrix rotation the player applies. PyAV reports it as
    ``frame.rotation``, the counter-clockwise angle that makes the frame upright, which is also PIL's convention
    (checked against the released keyframes on clips tagged -90 and +90).
    """
    return image.rotate(rotation, expand=True) if rotation % 360 else image


def resize_short_side(image: Image.Image, short_side: int) -> Image.Image:
    """Resize so the shorter side is ``short_side`` px, keeping the aspect ratio (bicubic)."""
    width, height = image.size
    scale = short_side / min(width, height)
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return image if size == image.size else image.resize(size, Image.BICUBIC)


def _thumb(image: Image.Image) -> np.ndarray:
    """A grayscale thumbnail for the keyframe match."""
    return np.asarray(image.convert("L").resize(_KEY_SIZE, Image.BILINEAR), dtype=np.float32)


@dataclass
class DecodedClip:
    """A clip decoded at a fixed rate: its upright, resized frames, and what the decode found."""

    frames: list[Image.Image]
    times: list[float]
    rotation: int
    source_fps: float
    source_frames: int
    duration: float
    keyframe_time: float | None = None
    keyframe_score: float | None = None  # mean absolute grayscale difference to the released keyframe (0-255)
    keyframe_margin: float | None = None  # the second-best frame's score minus the best's
    extra: dict[str, Any] = field(default_factory=dict)


def decode_clip(
    data: bytes,
    fps: float,
    short_side: int,
    keyframe: Image.Image | None = None,
    key_window: tuple[float, float] = (9.0, 11.0),
    threads: int = 2,
) -> DecodedClip:
    """Decode a video's bytes into upright frames at ``fps``, each resized to ``short_side``, and locate its keyframe.

    A frame is kept when its timestamp reaches the next multiple of ``1 / fps`` (the first frame at or after it), so
    the kept frames sit on the source's own timestamps, not interpolated ones.

    Args:
        data: The video file's bytes.
        fps: The rate to keep frames at.
        short_side: Each kept frame's shorter side, in px.
        keyframe: The released keyframe image, if any; every source frame in ``key_window`` is compared with it.
        key_window: The time window (s) searched for the keyframe.
        threads: Decoder threads.

    Returns:
        The decoded clip.
    """
    import av  # noqa: PLC0415  (the optional ``video`` extra)

    key = _thumb(keyframe) if keyframe is not None else None
    frames: list[Image.Image] = []
    times: list[float] = []
    scores: list[tuple[float, float]] = []
    step = 1.0 / fps
    tolerance = 1e-6
    next_time, rotation, count, last_time = 0.0, 0, 0, 0.0
    with av.open(io.BytesIO(data)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = threads
        source_fps = float(stream.average_rate) if stream.average_rate else float("nan")
        for frame in container.decode(stream):
            count += 1
            if frame.time is None:
                continue
            t = float(frame.time)
            last_time = t
            keep = t + tolerance >= next_time
            in_window = key is not None and key_window[0] <= t <= key_window[1]
            if not (keep or in_window):
                continue
            rotation = int(frame.rotation)
            image = upright(frame.to_image(), rotation)
            if in_window and key is not None:
                scores.append((float(np.abs(_thumb(image) - key).mean()), t))
            if keep:
                frames.append(resize_short_side(image, short_side))
                times.append(t)
                while next_time <= t + tolerance:
                    next_time += step
    clip = DecodedClip(frames, times, rotation, source_fps, count, last_time)
    if scores:
        scores.sort()
        clip.keyframe_score, clip.keyframe_time = scores[0]
        clip.keyframe_margin = scores[1][0] - scores[0][0] if len(scores) > 1 else None
    return clip


def encode_jpeg(image: Image.Image, quality: int = 90) -> bytes:
    """An image as JPEG bytes."""
    buffer = io.BytesIO()
    image.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


# ---- the clip file ----


def write_clip_file(path: str | Path, jpegs: Sequence[bytes], times: Sequence[float], meta: dict[str, Any]) -> Path:
    """Write one clip's frames as a ``.clip`` file, atomically (a temporary file renamed into place).

    Layout: ``CLIP_MAGIC``, a little-endian uint32 header length, the UTF-8 JSON header (``meta`` plus ``times`` and
    ``offsets``, the frames' byte offsets after the header, ``n + 1`` of them), then the frames' JPEG bytes.
    """
    if len(jpegs) != len(times):
        raise ValueError(f"{len(jpegs)} frames but {len(times)} times")
    offsets = np.concatenate([[0], np.cumsum([len(b) for b in jpegs])]).astype(int).tolist()
    header = json.dumps({**meta, "times": [round(float(t), 6) for t in times], "offsets": offsets}).encode()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + f".tmp{os.getpid()}")
    with temporary.open("wb") as handle:
        handle.write(CLIP_MAGIC + struct.pack("<I", len(header)) + header)
        for jpeg in jpegs:
            handle.write(jpeg)
    os.replace(temporary, destination)
    return destination


class ClipFile:
    """Random access to one ``.clip`` file's frames (the header is read once; a frame is one ``pread``)."""

    def __init__(self, path: str | Path) -> None:
        """Open ``path`` and read its header."""
        self.path = Path(path)
        with self.path.open("rb") as handle:
            magic = handle.read(len(CLIP_MAGIC))
            if magic != CLIP_MAGIC:
                raise ValueError(f"{self.path}: not a clip file")
            (length,) = struct.unpack("<I", handle.read(4))
            self.header: dict[str, Any] = json.loads(handle.read(length))
        self._data_start = len(CLIP_MAGIC) + 4 + length
        self.times: list[float] = self.header["times"]
        self._offsets: list[int] = self.header["offsets"]

    def __len__(self) -> int:
        """The number of frames."""
        return len(self.times)

    def frame_bytes(self, index: int) -> bytes:
        """Frame ``index``'s JPEG bytes."""
        start, end = self._offsets[index], self._offsets[index + 1]
        fd = os.open(self.path, os.O_RDONLY)
        try:
            return os.pread(fd, end - start, self._data_start + start)
        finally:
            os.close(fd)

    def frame(self, index: int) -> Image.Image:
        """Frame ``index``, decoded (RGB)."""
        return Image.open(io.BytesIO(self.frame_bytes(index))).convert("RGB")


def clip_path(root: str | Path, name: str) -> Path:
    """Where a clip's file lives under ``root``: in a subdirectory named by its first two characters."""
    return Path(root) / name[:2] / f"{name}.clip"


# ---- one clip, end to end ----


def extract_clip(job: dict[str, Any]) -> dict[str, Any]:
    """Fetch, decode and write one clip; returns its manifest line.

    ``job`` holds plain values only (it crosses into worker processes): ``name``, ``split``, ``member`` (a
    :class:`ZipMember` as a dict), ``source``, ``keyframe`` (the keyframe image's path; skipped if absent), ``path``
    (the clip file), ``fps``, ``short_side``, ``quality``, ``key_window`` and ``decode_threads``.
    """
    start = time.perf_counter()
    member = ZipMember(**job["member"])
    data = member_bytes(range_reader(job["source"]), member)
    keyframe_path = Path(job["keyframe"])
    keyframe = Image.open(keyframe_path).convert("RGB") if keyframe_path.is_file() else None
    clip = decode_clip(
        data,
        fps=job["fps"],
        short_side=job["short_side"],
        keyframe=keyframe,
        key_window=tuple(job["key_window"]),
        threads=job["decode_threads"],
    )
    if not clip.frames:
        raise ValueError(f"{job['name']}: no frame decoded")
    meta = {
        "name": job["name"],
        "split": job["split"],
        "fps": job["fps"],
        "short_side": job["short_side"],
        "quality": job["quality"],
        "size": list(clip.frames[0].size),
        "rotation": clip.rotation,
        "source_fps": clip.source_fps,
        "source_frames": clip.source_frames,
        "duration": clip.duration,
        "keyframe_time": clip.keyframe_time,
        "keyframe_score": clip.keyframe_score,
        "keyframe_margin": clip.keyframe_margin,
    }
    jpegs = [encode_jpeg(frame, quality=job["quality"]) for frame in clip.frames]
    path = write_clip_file(job["path"], jpegs, clip.times, meta)
    return {
        **meta,
        "n_frames": len(jpegs),
        "bytes": path.stat().st_size,
        "video_bytes": len(data),
        "seconds": round(time.perf_counter() - start, 2),
    }


# ---- which clips ----


def pool_clips(
    records: Iterable[tuple[str, str, str]],
    full_timeofday: Sequence[str] = (),
    full_weather: Sequence[str] = (),
    n_others: int = 0,
    seed: int = 0,
) -> list[str]:
    """A pool of clips to extract: every clip of the named rare regimes, plus a seeded random draw of the others.

    Args:
        records: ``(name, timeofday, weather)`` per clip, from the keyframe labels.
        full_timeofday: Times of day whose clips are all kept (e.g. ``dawn/dusk``).
        full_weather: Weathers whose clips are all kept (e.g. ``rainy``, ``snowy``).
        n_others: How many of the remaining clips to draw.
        seed: The draw's seed (independent of every drive seed).

    Returns:
        The pool's clip names, sorted.
    """
    rare: list[str] = []
    others: list[str] = []
    for name, timeofday, weather in records:
        (rare if timeofday in full_timeofday or weather in full_weather else others).append(name)
    others.sort()
    drawn = random.Random(seed).sample(others, min(n_others, len(others)))  # noqa: S311  (a seeded draw, not crypto)
    return sorted({*rare, *drawn})
