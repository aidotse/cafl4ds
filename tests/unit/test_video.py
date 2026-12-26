"""P1.3.0: BDD100K's videos as clip files — the remote zip, the decode, the keyframe match and the clip file."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cafl4ds.data import video

av = pytest.importorskip("av")

_FPS_SOURCE = 30
_SECONDS = 3
_SIZE = (96, 64)  # width, height


def _frame_image(i: int) -> Image.Image:
    """Frame ``i`` of the synthetic clip: a bright bar whose position encodes the frame, on a vertical gradient."""
    width, height = _SIZE
    pixels = np.tile(np.linspace(20, 120, height, dtype=np.uint8)[:, None, None], (1, width, 3))
    x = (i * 3) % (width - 8)
    pixels[:, x : x + 8, :] = 255
    return Image.fromarray(pixels)


def _synthetic_mp4(seconds: int = _SECONDS) -> bytes:
    """A small MPEG-4 clip at 30 fps whose frames differ from each other (network-free, built with PyAV)."""
    buffer = io.BytesIO()
    with av.open(buffer, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=_FPS_SOURCE)
        stream.codec_context.width, stream.codec_context.height = _SIZE
        stream.codec_context.pix_fmt = "yuv420p"
        stream.codec_context.bit_rate = 4_000_000
        for i in range(seconds * _FPS_SOURCE):
            frame = av.VideoFrame.from_image(_frame_image(i))
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    return buffer.getvalue()


def test_decode_keeps_one_frame_per_step_on_the_source_timestamps() -> None:
    """At 5 fps a 3-s, 30-fps clip yields 15 frames, each the first source frame at or after k / 5 s."""
    clip = video.decode_clip(_synthetic_mp4(), fps=5, short_side=32)
    assert len(clip.frames) == 15 and clip.source_frames == 90
    assert clip.times == pytest.approx([k / 5 for k in range(15)], abs=1 / _FPS_SOURCE)
    assert all(
        b - a == pytest.approx(0.2, abs=1 / _FPS_SOURCE) for a, b in zip(clip.times, clip.times[1:], strict=False)
    )
    assert clip.frames[0].size == (48, 32)  # the short side resized, the aspect kept
    assert clip.rotation == 0 and clip.keyframe_time is None


def test_the_keyframe_match_finds_the_frame_it_was_taken_from() -> None:
    """The released keyframe matches one source frame; the decode returns its time, with a clear margin."""
    data = _synthetic_mp4()
    with av.open(io.BytesIO(data)) as container:
        decoded = [f for f in container.decode(video=0) if f.time is not None]
    target = next(f for f in decoded if f.time >= 1.3)
    keyframe = target.to_image()
    clip = video.decode_clip(data, fps=5, short_side=32, keyframe=keyframe, key_window=(0.5, 2.0))
    assert clip.keyframe_time == pytest.approx(float(target.time))
    assert clip.keyframe_score is not None and clip.keyframe_margin is not None
    assert clip.keyframe_margin > clip.keyframe_score
    assert len(clip.frames) == 15  # searching the window adds no kept frames


def test_upright_undoes_a_rotation_tag_counter_clockwise() -> None:
    """PIL's rotate is counter-clockwise, as PyAV's ``frame.rotation``: a -90 tag turns a frame clockwise."""
    image = Image.new("L", (4, 2))
    image.putpixel((0, 0), 255)  # top-left
    turned = video.upright(image, -90)  # clockwise: top-left goes to top-right
    assert turned.size == (2, 4) and turned.getpixel((1, 0)) == 255
    assert video.upright(image, 90).getpixel((0, 3)) == 255  # counter-clockwise: top-left goes to bottom-left
    assert video.upright(image, 0) is image


def test_a_stored_member_is_read_by_range_from_its_local_header(tmp_path: Path) -> None:
    """The index comes from the central directory; each stored member is one range after its local header."""
    archive = tmp_path / "videos.zip"
    payloads = {"bdd100k/videos/100k/train/aaa-1.mov": b"x" * 1000, "bdd100k/videos/100k/val/bbb-2.mov": b"y" * 77}
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        handle.writestr("bdd100k/videos/", b"")
        for name, payload in payloads.items():
            handle.writestr(name, payload)
    read = video.range_reader(archive)
    members = video.read_zip_index(read, video.source_size(archive))
    assert [m.name for m in members][1:] == list(payloads)
    for member in members[1:]:
        assert video.member_bytes(read, member) == payloads[member.name]
    assert video.clip_name(members[1].name) == "aaa-1" and video.clip_split(members[2].name) == "val"

    video.save_zip_index(members, tmp_path / "index.json")
    assert video.load_zip_index(tmp_path / "index.json") == members

    deflated = tmp_path / "deflated.zip"
    with zipfile.ZipFile(deflated, "w", compression=zipfile.ZIP_DEFLATED) as handle:
        handle.writestr("a.mov", b"z" * 100)
    read = video.range_reader(deflated)
    (member,) = video.read_zip_index(read, video.source_size(deflated))
    with pytest.raises(ValueError, match="compressed"):
        video.member_bytes(read, member)


def test_a_clip_file_round_trips_and_reads_any_frame(tmp_path: Path) -> None:
    """Frames come back byte for byte, in any order, with the header's metadata; a stray file is refused."""
    jpegs = [video.encode_jpeg(_frame_image(i), quality=90) for i in range(5)]
    path = video.write_clip_file(video.clip_path(tmp_path, "abcd-1234"), jpegs, [0.0, 0.2, 0.4, 0.6, 0.8], {"fps": 5})
    assert path == tmp_path / "ab" / "abcd-1234.clip"
    clip = video.ClipFile(path)
    assert len(clip) == 5 and clip.header["fps"] == 5 and clip.times[3] == pytest.approx(0.6)
    for i in (4, 0, 2):
        assert clip.frame_bytes(i) == jpegs[i]
    assert clip.frame(1).size == _SIZE
    assert not list(tmp_path.rglob("*.tmp*"))  # written atomically
    (tmp_path / "stray.clip").write_bytes(b"not a clip")
    with pytest.raises(ValueError, match="not a clip file"):
        video.ClipFile(tmp_path / "stray.clip")
    with pytest.raises(ValueError, match="frames but"):
        video.write_clip_file(tmp_path / "bad.clip", jpegs, [0.0], {})


def test_the_pool_keeps_every_rare_clip_and_a_seeded_draw_of_the_rest() -> None:
    """Rare regimes in full; the others drawn by a fixed seed, so the same pool comes back."""
    records = [(f"c{i:03d}", "night" if i % 2 else "daytime", "clear") for i in range(100)]
    records += [("dusk1", "dawn/dusk", "clear"), ("snow1", "daytime", "snowy")]
    pool = video.pool_clips(records, full_timeofday=["dawn/dusk"], full_weather=["snowy"], n_others=10, seed=0)
    assert {"dusk1", "snow1"} <= set(pool) and len(pool) == 12 and pool == sorted(pool)
    assert pool == video.pool_clips(records, ["dawn/dusk"], ["snowy"], n_others=10, seed=0)
    assert pool != video.pool_clips(records, ["dawn/dusk"], ["snowy"], n_others=10, seed=1)
    assert len(video.pool_clips(records, n_others=1000)) == 102


def _load_script(name: str) -> object:
    """Import a ``scripts/<name>.py`` entry point as a module."""
    import importlib.util  # noqa: PLC0415

    path = Path(__file__).resolve().parents[2] / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"_script_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("workers", [1, 2])
def test_the_extraction_script_writes_resumable_clip_files_from_a_zip(tmp_path: Path, workers: int) -> None:
    """End to end on a local stored zip: the pool, the clip files, the keyframe match, the manifest; then a resume."""
    from hydra import compose, initialize_config_dir  # noqa: PLC0415
    from hydra.core.global_hydra import GlobalHydra  # noqa: PLC0415

    data = _synthetic_mp4()
    names = ["aaaa-0001", "bbbb-0002", "cccc-0003"]
    archive = tmp_path / "videos.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_STORED) as handle:
        for name in names:
            handle.writestr(f"bdd100k/videos/100k/train/{name}.mov", data)
        handle.writestr("bdd100k/videos/100k/val/dddd-0004.mov", data)
    attrs = [("dawn/dusk", "clear"), ("daytime", "clear"), ("night", "clear")]
    labels = [
        {"name": f"{n}.jpg", "attributes": {"timeofday": t, "weather": w}}
        for n, (t, w) in zip(names, attrs, strict=False)
    ]
    (tmp_path / "labels.json").write_text(json.dumps(labels))
    with av.open(io.BytesIO(data)) as container:
        key = next(f for f in container.decode(video=0) if f.time is not None and f.time >= 1.0)
    (tmp_path / "keys").mkdir()
    key.to_image().save(tmp_path / "keys" / f"{names[0]}.jpg", quality=95)  # only the first clip has a keyframe

    overrides = [
        f"source={archive}",
        f"bdd_root={tmp_path}",
        f"index={tmp_path / 'index.json'}",
        f"labels_file={tmp_path / 'labels.json'}",
        f"keyframes_dir={tmp_path / 'keys'}",
        f"out_dir={tmp_path / 'frames'}",
        "pool.n_others=1",
        "key_window=[0.5,2.0]",
        f"workers={workers}",
    ]
    GlobalHydra.instance().clear()
    config_dir = Path(__file__).resolve().parents[2] / "cafl4ds" / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(config_name="extract_video", overrides=overrides)
    script = _load_script("extract_bdd_video")
    summary = script.extract(config)  # type: ignore[attr-defined]
    assert summary == {"pool": 2, "extracted": 2, "failed": 0, "skipped": 0}  # dawn/dusk in full, one other drawn
    pool = (tmp_path / "frames" / "pool_train.txt").read_text().split()
    assert names[0] in pool and len(pool) == 2
    lines = [json.loads(line) for line in (tmp_path / "frames" / "manifest.jsonl").read_text().splitlines()]
    by_name = {line["name"]: line for line in lines}
    assert by_name[names[0]]["keyframe_time"] == pytest.approx(float(key.time))
    assert all(line["n_frames"] == 15 and line["size"] == [576, 384] for line in lines)
    clip = video.ClipFile(video.clip_path(tmp_path / "frames", names[0]))
    assert len(clip) == 15 and clip.header["fps"] == 5 and clip.frame(7).size == (576, 384)
    assert (tmp_path / "index.json").is_file()

    again = script.extract(config)  # type: ignore[attr-defined]
    assert again == {"pool": 2, "extracted": 0, "failed": 0, "skipped": 2}
