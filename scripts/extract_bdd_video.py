"""P1.3.0: extract BDD100K's clips into ``.clip`` files, fetched one by one from the release zip by byte range.

Config: ``cafl4ds/configs/extract_video.yaml``. Writes, under ``out_dir``:

- ``<xx>/<clip>.clip``: the clip's frames (see :mod:`cafl4ds.data.video`);
- ``pool_<split>.txt``: the clips asked for, one per line;
- ``manifest.jsonl``: one line per extracted clip (frames, rotation, the keyframe's time, score and margin, bytes);
- ``failures.jsonl``: one line per clip that failed, with the error.

Resumable: a clip whose file exists is skipped, so a stopped run continues where it stopped.
"""

from __future__ import annotations

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from cafl4ds.data import video


def _load_index(config: DictConfig, read: video.RangeReader) -> list[video.ZipMember]:
    """The release zip's member index: cached on disk after the first read of its central directory."""
    path = Path(config.index)
    if path.is_file():
        return video.load_zip_index(path)
    logger.info(f"reading the zip index of {config.source}")
    members = video.read_zip_index(read, video.source_size(config.source))
    video.save_zip_index(members, path)
    return members


def _pool(config: DictConfig) -> list[str]:
    """The clips to extract: ``clips_file`` if given, else the rare-regime pool drawn from the keyframe labels."""
    if config.get("clips_file"):
        names = [line.strip() for line in Path(config.clips_file).read_text().splitlines() if line.strip()]
    else:
        labels = json.loads(Path(config.labels_file).read_text())
        records = [(Path(r["name"]).stem, r["attributes"]["timeofday"], r["attributes"]["weather"]) for r in labels]
        names = video.pool_clips(
            records,
            full_timeofday=list(config.pool.full_timeofday),
            full_weather=list(config.pool.full_weather),
            n_others=int(config.pool.n_others),
            seed=int(config.pool.seed),
        )
    return names[: int(config.limit)] if config.get("limit") else names


def extract(config: DictConfig) -> dict[str, Any]:
    """Extract every clip of the pool that has no file yet; returns a summary."""
    out = Path(config.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    read = video.range_reader(config.source)
    members = {
        video.clip_name(m.name): m
        for m in _load_index(config, read)
        if m.name.endswith(".mov") and video.clip_split(m.name) == config.split
    }
    names = _pool(config)
    (out / f"pool_{config.split}.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    missing = [n for n in names if n not in members]
    if missing:
        raise ValueError(f"{len(missing)} clips of the pool have no video in the {config.split} split: {missing[:5]}")
    todo = [n for n in names if not video.clip_path(out, n).is_file()]
    logger.info(f"{len(names)} clips in the pool, {len(names) - len(todo)} already extracted, {len(todo)} to go")

    def job(name: str) -> dict[str, Any]:
        m = members[name]
        return {
            "name": name,
            "split": config.split,
            "member": {
                "name": m.name,
                "header_offset": m.header_offset,
                "size": m.size,
                "compress_type": m.compress_type,
            },
            "source": str(config.source),
            "keyframe": str(Path(config.keyframes_dir) / f"{name}.jpg"),
            "path": str(video.clip_path(out, name)),
            "fps": float(config.fps),
            "short_side": int(config.short_side),
            "quality": int(config.quality),
            "key_window": list(config.key_window),
            "decode_threads": int(config.decode_threads),
        }

    done, failed, started = 0, 0, time.perf_counter()
    with (
        (out / "manifest.jsonl").open("a", encoding="utf-8") as manifest,
        (out / "failures.jsonl").open("a", encoding="utf-8") as failures,
    ):

        def record(name: str, result: dict[str, Any] | None, error: BaseException | None) -> None:
            nonlocal done, failed
            if error is None and result is not None:
                manifest.write(json.dumps(result) + "\n")
                manifest.flush()
                done += 1
            else:
                failures.write(json.dumps({"name": name, "error": repr(error)}) + "\n")
                failures.flush()
                failed += 1
                logger.warning(f"{name}: {error!r}")
            if (done + failed) % 100 == 0:
                rate = (done + failed) / (time.perf_counter() - started)
                logger.info(f"{done + failed}/{len(todo)} clips ({failed} failed), {rate:.2f} clips/s")

        if int(config.workers) <= 1:
            for name in todo:
                try:
                    record(name, video.extract_clip(job(name)), None)
                except Exception as exc:  # noqa: BLE001  (a bad clip is logged, not fatal)
                    record(name, None, exc)
        else:
            context = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(int(config.workers), mp_context=context) as pool:
                futures = {pool.submit(video.extract_clip, job(name)): name for name in todo}
                for future in as_completed(futures):
                    failure = future.exception()
                    record(futures[future], None if failure else future.result(), failure)
    summary = {"pool": len(names), "extracted": done, "failed": failed, "skipped": len(names) - len(todo)}
    logger.info(f"done: {summary}")
    return summary


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="extract_video")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Hydra entry point."""
    logger.info("config:\n" + OmegaConf.to_yaml(config))
    extract(config)


if __name__ == "__main__":
    main()
