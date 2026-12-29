"""The encoder's and the projector's RankMe on the long drives, and on every drive they are set beside (P1.3.0, the smoke drives).

Four parts, all from the drives' own logs and recorded settings: the long drives (the walk, its shuffled twin, DINO-init DINO) step by step; the same
arm over one pass on P1.2.5's keyframes, at the same steps; the 600-step video drives; and MAE-init JE, the other arm with that objective, over
P1.2.5's one pass (each drive's start, highest reading and end). Each drive carries its learning rate and schedule as
recorded, since the comparison rests on them ("none" is a constant rate). The long drives' values are means over the readings within 100 steps, past the
start; the others are the reading nearest to the step. Reads outputs/p125 and outputs/p130; run from the repo root. Writes smoke_rankme.json beside
itself."""

import json
from pathlib import Path

import numpy as np
import yaml

OUT = Path("outputs")
LONG = {"walk": "p130/smoke_long/simsiam", "shuffled twin": "p130/smoke_long_iid/simsiam", "DINO": "p130/smoke_long/dino"}
ONE_PASS = {
    "video walk, 9e-5": ["p130/smoke_long/simsiam"],
    "video shuffled, 9e-5": ["p130/smoke_long_iid/simsiam"],
    "P1.2.5 walk, 9e-5": ["p125/partG/drive/dino_simsiam_p9e-5_walk"],
    "P1.2.5 shuffled, 9e-5": ["p125/partG/drive/dino_simsiam_p9e-5_iid"],
    "P1.2.5 walk, 3e-5": ["p125/drive/dino_simsiam_walk"],
    "P1.2.5 shuffled, 3e-5": ["p125/drive/dino_simsiam_iid", "p125/drive/dino_simsiam_iid45"],
    "P1.2.5 walk, 1e-5": ["p125/drive/dino_simsiam_lr1e-5", "p125/partG/sel/prot_lr1e-5"],
    "P1.2.5 walk, 3e-5, without the protections": ["p125/partG/drive/dino_simsiam_np_walk"],
}
SHORT = {
    "walk, 1 clip per batch": "p130/smoke_video/simsiam_walk",
    "frames shuffled": "p130/smoke_video/simsiam_iid",
    "clips shuffled, 4 clips per batch": "p130/smoke_video/simsiam_iid_clips",
}
MAE_JE = {"P1.2.5 walk": "p125/drive/mae_je_walk", "P1.2.5 shuffled": "p125/drive/mae_je_iid"}


def health(folder: str) -> list[dict[int, dict]]:
    """One {step: reading} per seed."""
    drives = []
    for log in sorted((OUT / folder).glob("*_live.jsonl")):
        records = map(json.loads, log.read_text().splitlines())
        drives.append({int(r["step"]): r for r in records if r["series"] == "health"})
    assert drives, folder
    return drives


def settings(folder: str) -> dict:
    config = yaml.safe_load((OUT / folder / ".hydra/config.yaml").read_text())
    schedule = config.get("schedule")
    name = f"{schedule['_target_'].split('.')[-1]}, {schedule['warmup_steps']} steps" if schedule else "none"
    return {"learning_rate": config["optim"]["lr"], "schedule": name, "layer_decay": config["param_groups"]["layer_decay"]}


def nearest(readings: dict[int, dict], step: int, key: str) -> float:
    return float(readings[min(readings, key=lambda s: abs(s - step))][key])


def around(readings: dict[int, dict], step: int, key: str) -> float:
    return float(np.mean([r[key] for s, r in readings.items() if abs(s - step) <= 100]))


steps = [0, 200, 800, 1000, 2000, 5000, 8000, 12000, 15999]
long_drives, smooth = {}, {}
for name, folder in LONG.items():
    (r,) = health(folder)
    smooth[name] = {s: around(r, s, "rankme") for s in sorted(r)}
    long_drives[name] = settings(folder) | {
        key: {s: round(around(r, s, field) if s else float(r[0][field]), 1) for s in steps}
        for key, field in (("encoder", "rankme"), ("projector", "rankme_proj"))
    }
twin_end = smooth["shuffled twin"][15999]
walk_there = next(s for s, v in smooth["walk"].items() if v <= twin_end)

at = [0, 425, 850, 1275, 1691]
one_pass = {}
for name, folders in ONE_PASS.items():
    recorded = [settings(f) for f in folders]
    assert all(s == recorded[0] for s in recorded), name
    value = np.array([[nearest(r, s, "rankme") for s in at] for f in folders for r in health(f)])
    one_pass[name] = recorded[0] | {
        "seeds": len(value),
        "mean": np.round(value.mean(0)).astype(int).tolist(),
        "min": np.round(value.min(0)).astype(int).tolist(),
        "max": np.round(value.max(0)).astype(int).tolist(),
    }

short = {}
for name, folder in SHORT.items():
    (r,) = health(folder)
    short[name] = settings(folder) | {"encoder": {s: round(nearest(r, s, "rankme"), 1) for s in (0, 200, 400, max(r))}}

mae_je = {}
for name, folder in MAE_JE.items():
    encoder = [[float(r["rankme"]) for _, r in sorted(readings.items())] for readings in health(folder)]
    mae_je[name] = settings(folder) | {
        "seeds": len(encoder),
        **{k: [round(f(r), 2) for r in encoder] for k, f in (("start", lambda r: r[0]), ("highest", max), ("end", lambda r: r[-1]))},
    }

out = {
    "about": "RankMe by the monitor, one seed per long and per short video drive",
    "long_drives": long_drives,
    "walk_is_at_the_twins_end_value_from_step": walk_there,
    "one_pass": {"steps": at, "drives": one_pass},
    "video_600_steps": short,
    "mae_je_one_pass": mae_je,
}
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out))
