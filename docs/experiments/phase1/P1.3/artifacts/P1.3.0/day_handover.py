"""What handing the day over to dusk at one height of the sun does to the fleet day (P1.3.0, the video stream).

The three fleet days that run forwards, with and without the limit of 10 degrees, at 5 fps, one clip per batch and
P1.2.5-sized reservations, near the target length. Per path, over five drive seeds: the height of the sun at the last clip
of a block and the first clip of the next, and the share of clips two seeds have in common, in all and in dusk.

    PYTHONPATH=. .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.0/day_handover.py
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")
CONFIGS = Path("cafl4ds/configs/stream")
FRAMES = {"fleet_day": 512_000, "fleet_day_10deg": 512_000, "fleet_day_uneven": 537_600, "fleet_day_10deg_uneven": 537_600}
SEEDS = (1, 2, 3, 4, 5)


def walk(job: tuple[str, int]) -> dict[str, np.ndarray]:
    """One stream's clips in order, with each clip's regime and block."""
    from loguru import logger  # noqa: PLC0415
    from omegaconf import OmegaConf  # noqa: PLC0415

    from cafl4ds.data.clips import BDDClipSource  # noqa: PLC0415
    from cafl4ds.data.video_stream import VideoStream  # noqa: PLC0415

    logger.remove()
    path, seed = job
    folders = ("catalogue/clips_train.jsonl", "frames/fps5_s384", "images/100k/train")
    stream = VideoStream(
        source=BDDClipSource(*(str(BDD / f) for f in folders)),
        path=OmegaConf.to_container(OmegaConf.load(CONFIGS / f"path/{path}.yaml")),
        reservations=OmegaConf.to_container(OmegaConf.load(CONFIGS / "reservations/p125_sizes.yaml")),
        seed_draws="clips",
        batch_size=32,
        seed=seed,
        n_frames=FRAMES[path],
        order="walk",
    )
    clip, dwell = stream.plan.clip, stream.plan.dwell
    first = np.r_[True, clip[1:] != clip[:-1]]
    return {
        "name": np.array([c.name for c in stream._clips])[clip[first]],
        "regime": np.array([d.regime for d in stream.plan.dwells])[dwell[first]],
        "dwell": dwell[first],
    }


def shared(a: np.ndarray, b: np.ndarray) -> float:
    """The clips two streams have in common, as a share of one stream's clips."""
    return 2 * len(np.intersect1d(a, b)) / (len(np.unique(a)) + len(np.unique(b)))


def main() -> None:
    """Build every stream and write the table beside this script."""
    jobs = [(path, seed) for path in FRAMES for seed in SEEDS]
    with ProcessPoolExecutor(8) as pool:
        got = dict(zip(jobs, pool.map(walk, jobs), strict=True))
    sun = {c["name"]: c["sun_elevation"] for c in map(json.loads, (BDD / "catalogue/clips_train.jsonl").open())}
    out: dict[str, Any] = {"about": "5 fps, one clip per batch, P1.2.5-sized reservations; means over five seeds or their ten pairs"}
    for path, frames in FRAMES.items():
        changes: dict[str, list[tuple[float, float]]] = {}
        for seed in SEEDS:
            s = got[path, seed]
            for k in range(s["dwell"].max()):
                here, after = s["dwell"] == k, s["dwell"] == k + 1
                name = f"{s['regime'][here][0]} to {s['regime'][after][0]}"
                changes.setdefault(name, []).append((sun[s["name"][here][-1]], sun[s["name"][after][0]]))
        pairs = [(got[path, a], got[path, b]) for a, b in combinations(SEEDS, 2)]
        dusk = [(a["name"][a["regime"] == "dusk"], b["name"][b["regime"] == "dusk"]) for a, b in pairs]
        out[path] = {
            "frames": frames,
            "sun_before_and_after": {k: [round(float(v), 1) for v in np.mean(x, axis=0)] for k, x in changes.items()},
            "shared_by_two_seeds": {
                "all": round(float(np.mean([shared(a["name"], b["name"]) for a, b in pairs])), 3),
                "dusk": round(float(np.mean([shared(a, b) for a, b in dusk])), 3),
            },
        }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
