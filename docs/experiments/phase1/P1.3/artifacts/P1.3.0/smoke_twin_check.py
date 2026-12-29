"""What differs between the long DINO-init SimSiam drive and its shuffled twin (P1.3.0, the smoke drives): their order, and what follows from it.

Checks the recorded settings, the start (every tensor) and the frames (both streams rebuilt from the catalogue, their digests set against those the
drives recorded; the same frames in the whole drive and in every cycle). Then what one batch holds, from the drives' own logs, and how long each drive
took: from its first checkpoint to its last, the same span for both. Reads outputs/p130 and the share; run from the repo root, on CPU.
Writes smoke_twin_check.json beside itself."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
import yaml

DRIVES = {"walk": Path("outputs/p130/smoke_long/simsiam"), "shuffled": Path("outputs/p130/smoke_long_iid/simsiam")}
BDD = "/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k"
CONFIGS = Path("cafl4ds/configs/stream")
FRAMES, CYCLE = 512_000, 102_400


def flat(config: dict, prefix: str = "") -> dict:
    out = {}
    for key, value in config.items():
        out |= flat(value, f"{prefix}{key}.") if isinstance(value, dict) and value else {prefix + key: value}
    return out


def frames(order: str) -> tuple[np.ndarray, str]:
    from loguru import logger
    from omegaconf import OmegaConf

    from cafl4ds.data.clips import BDDClipSource
    from cafl4ds.data.video_stream import VideoStream

    logger.remove()
    load = lambda name: OmegaConf.to_container(OmegaConf.load(CONFIGS / name))  # noqa: E731
    stream = VideoStream(
        source=BDDClipSource(f"{BDD}/catalogue/clips_train.jsonl", f"{BDD}/frames/fps5_s384", f"{BDD}/images/100k/train"),
        path=load("path/fleet_day.yaml"),
        reservations=load("reservations/p125_sizes.yaml"),
        seed_draws="clips",
        batch_size=32,
        seed=1,
        n_frames=FRAMES,
        order=order,
    )
    names = np.array([clip.name for clip in stream._clips])[stream.plan.clip]
    key = np.char.add(np.char.add(names, "|"), np.asarray(stream.plan.frame).astype(str))
    return key, stream.frames_digest(len(stream))


if __name__ == "__main__":
    config = {k: flat(yaml.safe_load((d / ".hydra/config.yaml").read_text())) for k, d in DRIVES.items()}
    differ = {
        key: [config["walk"].get(key), config["shuffled"].get(key)]
        for key in sorted(config["walk"].keys() | config["shuffled"].keys())
        if config["walk"].get(key) != config["shuffled"].get(key)
    }
    start = {k: torch.load(d / "checkpoints/s1/step00000.pt", map_location="cpu", weights_only=False) for k, d in DRIVES.items()}
    assert start["walk"].keys() == start["shuffled"].keys()
    unequal = [k for k, v in start["walk"].items() if not torch.equal(v, start["shuffled"][k])]
    with ProcessPoolExecutor(2) as pool:
        (a, digest_a), (b, digest_b) = pool.map(frames, ["walk", "iid"])
    recorded = {k: json.loads((d / "corpus/manifest.json").read_text()) for k, d in DRIVES.items()}
    same = lambda x, y: bool(np.array_equal(np.sort(x), np.sort(y)))  # noqa: E731
    out = {
        "settings_that_differ": differ,
        "commit": {k: m["git_sha"] for k, m in recorded.items()},
        "start_tensors": len(start["walk"]),
        "start_tensors_that_differ": unequal,
        "rebuilt_stream_is_the_drives_own": {"walk": digest_a in json.dumps(recorded["walk"]), "shuffled": digest_b in json.dumps(recorded["shuffled"])},
        "frames": len(a),
        "no_frame_repeats": len(np.unique(a)) == len(a),
        "same_frames": same(a, b),
        "same_frames_in_every_cycle": all(same(a[i : i + CYCLE], b[i : i + CYCLE]) for i in range(0, FRAMES, CYCLE)),
    }
    for name, folder in DRIVES.items():
        log = next(folder.glob("*_live.jsonl")).read_text().splitlines()
        batches = [r for r in map(json.loads, log) if r["series"] == "diversity"]
        saved = {p.name: p.stat().st_mtime for p in (folder / "checkpoints/s1").glob("step*.pt")}
        resumes = folder / "checkpoints/s1/resumes.json"
        out[name] = {
            "batches": len(batches),
            "clips_per_batch": round(float(np.mean([r["n_clips"] for r in batches])), 1),
            "regimes_per_batch": round(float(np.mean([r["n_regimes"] for r in batches])), 1),
            "effective_images_per_batch": round(float(np.mean([r["effective_images"] for r in batches])), 1),
            "resumed_at": [r["step"] for r in json.loads(resumes.read_text())] if resumes.exists() else [],
            "hours_step_0_to_15200": round((saved["step15200.pt"] - saved["step00000.pt"]) / 3600, 2),
        }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
