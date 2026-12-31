"""How many of a batch's 32 images are effectively different, per kind of stream (P1.3.0, batch diversity).

The measure is the drives' own (cafl4ds.batch_diversity.effective_images). Video: 300 batches drawn at random from the fleet day the smoke drive ran
on (512,000 frames, seed 1, 5 fps), as a walk with one and with four clips per batch, with its frames shuffled, and with its clips shuffled at four
per batch. Keyframes, as P1.2 streamed them: 300 batches of 32 train keyframes, drawn from all usable clips (P1.2's shuffled order) or from one
regime, time of day crossed with weather (P1.2's walk). The walk with one clip and the frame shuffle also stand in the long
drives' own logs, over all 16,000 steps, and the walk's per regime. Those are the figures to quote; the drawn batches check them. Reads the share and
outputs/p130; run from the repo root with PYTHONPATH=$PWD, on CPU, in about two minutes. Writes batch_diversity.json beside itself."""

import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

LOGS = {"walk, 1 clip per batch": Path("outputs/p130/smoke_long/simsiam"), "frames shuffled": Path("outputs/p130/smoke_long_iid/simsiam")}
BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
CONFIGS = Path("cafl4ds/configs/stream")
KINDS = {"walk, 1 clip per batch": ("walk", 1), "walk, 4 clips per batch": ("walk", 4), "frames shuffled": ("iid", 1), "clips shuffled, 4 clips per batch": ("iid_clips", 4)}
BATCHES, STEPS = 300, 16_000


def video(job: tuple[str, list[int]]) -> list[tuple[str, float]]:
    from loguru import logger
    from omegaconf import OmegaConf

    from cafl4ds.batch_diversity import effective_images
    from cafl4ds.data.clips import BDDClipSource
    from cafl4ds.data.video_stream import VideoStream

    logger.remove()
    torch.set_num_threads(1)
    kind, steps = job
    order, clips = KINDS[kind]
    load = lambda name: OmegaConf.to_container(OmegaConf.load(CONFIGS / name))  # noqa: E731
    source = BDDClipSource(str(BDD / "catalogue/clips_train.jsonl"), str(BDD / "frames/fps5_s384"), str(BDD / "images/100k/train"))
    stream = VideoStream(source=source, path=load("path/fleet_day.yaml"), reservations=load("reservations/p125_sizes.yaml"), seed_draws="clips",
                         batch_size=32, input_size=224, seed=1, n_frames=32 * STEPS, order=order, clips_per_batch=clips, workers=0)  # fmt: skip
    out = []
    for step in steps:
        batch = next(iter(stream.batches(step, step + 1)))
        regimes = {k.regime for k in batch.keys}
        out.append((str(regimes.pop()) if len(regimes) == 1 else "mixed", effective_images(batch.images.float())))
    return out


def keyframes(batches: list[list[str]]) -> list[float]:
    from PIL import Image

    from cafl4ds.batch_diversity import effective_images

    torch.set_num_threads(1)
    out = []
    for names in batches:
        files = [Image.open(BDD / f"images/100k/train/{n}.jpg").convert("RGB").resize((224, 224), Image.BILINEAR) for n in names]
        out.append(effective_images(torch.from_numpy(np.stack([np.asarray(f) for f in files])).permute(0, 3, 1, 2).float() / 255))
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    parts = lambda x: [list(x[i::6]) for i in range(6)]  # noqa: E731
    jobs = [(kind, part) for kind in KINDS for part in parts([int(s) for s in np.sort(rng.choice(STEPS, BATCHES, replace=False))])]
    rows = [json.loads(line) for line in (BDD / "catalogue/clips_train.jsonl").open()]
    usable = [c for c in rows if c["ride"] is not None and not c["ride_cross_split"] and not c["session_cross_split"]]
    regimes: dict[tuple, list[str]] = {}
    for c in usable:
        regimes.setdefault((c["timeofday"], c["weather"]), []).append(c["name"])
    large = [names for names in regimes.values() if len(names) > 500]
    weight = np.array([len(n) for n in large]) / sum(len(n) for n in large)
    names = [c["name"] for c in usable]
    draws = {
        "all usable clips": [rng.choice(names, 32, replace=False).tolist() for _ in range(BATCHES)],
        "one regime": [rng.choice(large[k], 32, replace=False).tolist() for k in rng.choice(len(large), BATCHES, p=weight)],
    }
    with ProcessPoolExecutor(6) as pool:
        got = list(zip([k for k, _ in jobs], pool.map(video, jobs), strict=True))
        stills = {k: [v for part in pool.map(keyframes, parts(b)) for v in part] for k, b in draws.items()}
    summary = lambda v: {"mean": round(float(np.mean(v)), 2), "standard_error": round(float(np.std(v, ddof=1) / len(v) ** 0.5), 2)}  # noqa: E731
    out: dict = {"about": f"effective images in a batch of 32; {BATCHES} batches each", "video": {}, "keyframes": {k: summary(v) for k, v in stills.items()}}
    for kind in KINDS:
        values = [v for k, part in got if k == kind for v in part]
        out["video"][kind] = summary([v for _, v in values])
        if kind.startswith("walk"):
            out["video"][kind]["by_regime"] = {r: round(float(np.mean([v for q, v in values if q == r])), 2) for r in ("day", "dusk", "night")}
    logged = {}
    for kind, folder in LOGS.items():
        steps = list(csv.DictReader((folder / "corpus/batch_diversity.csv").open()))
        assert len(steps) == STEPS
        value, era = (np.array([float(r[k]) for r in steps]) for k in ("effective_images", "era"))
        logged[kind] = {"mean": round(float(value.mean()), 3)}
        if kind.startswith("walk"):  # the drive numbers its regimes in the path's order
            logged[kind]["by_regime"] = {r: round(float(value[era == i].mean()), 3) for i, r in enumerate(("day", "dusk", "night"))}
    out["the_long_drives_logs_over_16000_steps"] = logged
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
