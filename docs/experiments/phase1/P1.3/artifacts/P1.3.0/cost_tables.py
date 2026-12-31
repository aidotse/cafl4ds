"""What a campaign needs beyond the hours of a drive (P1.3.0, what everything costs): what a save costs, the hours to read a drive, the storage of a
drive, and the hours at batch 128.

Timed: every second and byte in cost_model.json, and in the long drives' own logs. Computed here: the hours and the totals. A drive is 500,000 frames,
15,625 steps at batch 32, with its weights saved at the start, every 800 steps and at the end, and one full state kept (the smoke drives' cadence).
  save     On its own: the time to write a file and to delete it again, added up. The drives show why they belong together: a save there costs the
           sum, also when it deletes nothing. Most likely the share finishes a write only when the file is next touched, and the cost model booked
           that wait as deletion. In the long drives: how much longer 25 steps and a reading took when a save fell in between (median; only
           SimSiam and DINO ran at full length).
  reading  Twenty encoders, every 800 steps and the end, over two tasks at 10 and 100 labels per class, with one probe fit.
Reads cost_model.json beside itself and outputs/p130/smoke_long; run from the repo root. Writes cost_tables.json beside itself.
"""

import json
import re
from datetime import datetime
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
LOGS = {"simsiam_dino": "simsiam", "dino": "dino"}
STEPS, EVERY, READ, DRAWS, FINE_TUNES = 500_000 // 32, 800, 20, (3, 10, 40), 4  # per draw: two tasks, 10 and 100 labels per class
SAVED = len(range(0, STEPS, EVERY)) + 1
DRIVES = 150  # P1.3.3's rough count


def saves_in(log: Path, second_ends: datetime) -> dict:
    """The extra seconds of a window between two readings that holds one save, against the plain windows beside or without a second drive."""
    events = []
    for line in log.read_text().splitlines():
        if stamp := re.match(r"2026-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}", line):
            step = re.search(r"\] health step=(\d+)", line)
            kind = "reading" if step else "full_state" if "save_state" in line else "weights" if "save_well" in line else ""
            events.append((datetime.strptime(stamp[0], "%Y-%m-%d %H:%M:%S.%f"), kind, int(step[1]) if step else -1))
    at = [i for i, e in enumerate(events) if e[1] == "reading"]
    plain: dict[bool, list[float]] = {True: [], False: []}
    held: dict[str, list[tuple[bool, float]]] = {"full_state": [], "weights": []}
    for i, j in zip(at, at[1:], strict=False):
        between = [e[1] for e in events[i + 1 : j]]
        beside, seconds = events[j][0] < second_ends, (events[j][0] - events[i][0]).total_seconds()
        if events[j][2] - events[i][2] != 25:
            continue
        if not between:
            plain[beside].append(seconds)
        elif between in (["full_state"], ["weights"]):
            held[between[0]].append((beside, seconds))
    return {k: {"seconds": round(median(s - median(plain[b]) for b, s in v), 1), "saves": len(v)} for k, v in held.items()}


cost = json.loads((HERE / "cost_model.json").read_text())
folder = Path("outputs/p130/smoke_long")
ends = datetime.fromtimestamp((folder / "simsiam/checkpoints/s1/final.pt").stat().st_mtime)  # from then on DINO ran alone
in_drives = {arm: saves_in(folder / f"{name}.log", ends) for arm, name in LOGS.items()}
save, storage = {}, {}
for arm in ("simsiam_dino", "mae", "dino"):
    s = cost["storage"][arm]
    save[arm] = {k: {"alone_s": round(s[f]["save_s"] + s[f]["delete_s"], 1), "in_a_long_drive": in_drives.get(arm, {}).get(k)} for k, f in (("weights", "model"), ("full_state", "full_state"))}
    weights = SAVED * s["model"]["gb"]
    kept = [f.stat().st_size for f in (folder / f"{LOGS[arm]}/checkpoints/s1").glob("*.pt")] if arm in LOGS else []
    storage[arm] = {"weights_gb": round(weights, 1), "with_one_full_state_gb": round(weights + s["full_state"]["gb"], 1), f"{DRIVES}_drives_weights_tb": round(DRIVES * weights / 1000, 1),
                    "the_long_drive_on_disk": {"files": len(kept), "gb": round(sum(kept) / 1e9, 1)} if kept else None}  # fmt: skip

reading = {}
for r in cost["reads"]:
    fixed = r["load_s"] + r["features_s"] + r["frozen_fits_s"]
    minutes = {d: (fixed + d * FINE_TUNES * r["fine_tune_s"]) / 60 for d in DRAWS}
    assert all(abs(minutes[int(d)] - m) < 0.06 for d, m in r["per_encoder_min"].items()), (minutes, r)
    reading[r["size"]] = {"minutes_per_encoder": {d: round(m, 1) for d, m in minutes.items()}, "hours_per_drive": {d: round(READ * m / 60, 2) for d, m in minutes.items()}}

rows = {(d["arm"], d["size"], d["saver"], d["batch"]): d for d in cost["drives"]}
batch_128 = []
for arm in ("simsiam_dino", "dino", "mae"):
    for size in ("224", "224x400", "384"):
        saver = "none" if (arm, size, "none", 128) in rows else "checkpoint"
        limit = next(s["largest_batch_that_ran"] for s in cost["steps"] if (s["arm"], s["size"], s["saver"]) == (arm, size, "none"))
        assert (saver == "none") == (limit >= 128)
        batch_128.append({"arm": arm, "size": size, "training_h_at_32": rows[(arm, size, "none", 32)]["training_h"],
                          "training_h_at_128": rows[(arm, size, saver, 128)]["training_h"], "saver_at_128": saver, "largest_batch_without_a_saver": limit})  # fmt: skip

out = {"about": f"drives of 500,000 frames; weights saved {SAVED} times; {READ} encoders read", "a_save_s": save, "reading_a_drive": reading,
       "storage_of_a_drive": storage, "batch_128": batch_128}  # fmt: skip
Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
print(json.dumps(out, indent=2))
