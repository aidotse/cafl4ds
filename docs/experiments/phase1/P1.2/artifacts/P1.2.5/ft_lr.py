"""P1.2's fine-tune gains with a learning rate of each side's own, per task (P1.2.5).

The record picks one rate on the frozen start alone, on scene (1e-5 on DINO, 3e-5 on MAE), and uses it for the adapted encoder and for traffic light
too. Here each frozen start and each arm picks its own on each task: the highest score at 100 labels per class on frames reserved inside the val fit
pool, over ten label draws for a frozen start, and over an arm's five walk ends with four draws each. One more rate is tried if an end of the grid wins.
Then the test frames are read at the picks, with the record's three label draws. The interval of a gain resamples drives, frames and draws.
A pick is `undecided` if it leads the record's rate by less than two standard errors, paired over the draws; the gain is then given at both rates.
Reads outputs/p12tuned/{ft_lr,ft_lr_all} (run_p125_ft_lr.sh, run_p125_ft_lr_all.sh) and the record's reads; run from the repo root. Writes ft_lr.json
beside itself."""

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from cafl4ds import adaptation

FIRST, ALL, P125 = Path("outputs/p12tuned/ft_lr"), Path("outputs/p12tuned/ft_lr_all"), Path("outputs/p125")
RECORD = {"dino": "1e-05", "mae": "3e-05"}
TASKS = {"scene": "scene", "light": "presence_cell:traffic light"}
ARMS = {  # name: its start, the folder of the search, the record's reads
    "DINO-init DINO": ("dino", "dino_dino", P125 / "ladder_ft/dino_dino"),
    "DINO-init SimSiam, 3e-5": ("dino", "dino_simsiam_3e-5", P125 / "ladder_ft/dino_simsiam"),
    "DINO-init SimSiam, 9e-5": ("dino", "dino_simsiam_9e-5", P125 / "ladder/dino_simsiam_p9e-5"),
    "MAE-init JE": ("mae", "mae_je", P125 / "ladder_ft/mae_je"),
    "MAE (P1.2.2)": ("mae", "mae", Path("outputs/p122/confirm/ladder/mae")),
}


def scores(encoder: str, task: str) -> dict[str, np.ndarray]:
    """One encoder's score per rate and label draw on the reserved frames, in points."""
    files = sorted((ALL / "select").glob(f"{encoder}.{task}*/lr_select.json"))
    if task == "scene" and (encoder == "frozen_dino" or encoder.startswith("dino_dino")):  # searched first, for this arm alone
        name = "frozen" if encoder == "frozen_dino" else encoder.replace("dino_dino_s", "walk_s")
        files.append(FIRST / "select" / name / "lr_select.json")
    found = {f"{float(lr):.0e}": 100 * np.array(v) for f in files for lr, v in json.loads(f.read_text())["scores"].items()}
    return dict(sorted(found.items(), key=lambda kv: float(kv[0])))


def search(members: list[str], task: str, record: str) -> dict:
    """A side's rate on a task: its members' mean score per rate, the pick, and how far it leads the record's rate."""
    found = [scores(m, task) for m in members]
    table = {lr: np.stack([f[lr] for f in found]) for lr in found[0]}  # [drives, draws]
    pick = max(table, key=lambda lr: (round(float(table[lr].mean()), 10), lr == record))
    out = {"scores": {lr: round(float(v.mean()), 2) for lr, v in table.items()}, "pick": pick, "record": record}
    if len(members) > 1:
        out["pick_of_each_drive"] = [max(f, key=lambda lr, f=f: float(f[lr].mean())) for f in found]
    if pick != record:
        lead = (table[pick] - table[record]).mean(axis=0)
        se = float(lead.std(ddof=1) / len(lead) ** 0.5)
        out["lead_over_record"] = {"mean": round(float(lead.mean()), 2), "se": round(se, 2), "undecided": bool(lead.mean() < 2 * se)}
    return out


def read(folder: Path, name: str, key: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Right or wrong per draw and test frame, with the frames' places and classes."""
    pool, task = np.load(folder / "pool.npz"), key.split("|")[0]
    at = pool["pos|" + task]
    return np.load(folder / f"{name}.npz")[key].astype(float), at, pool["labels|" + task][at]


def gain(job: tuple[str, str, str, str, str]) -> dict:
    """An arm's gain over its frozen start on one task and rung, each side at a given rate."""
    arm, task, rung, own, floor_lr = job
    start, short, record = ARMS[arm]
    key = f"{TASKS[task]}|{rung}"
    folder = record if own == RECORD[start] else ALL / f"read/{short}.{task}"
    walks = [read(folder, f"walk_s{s}_end", key) for s in range(5)]
    if floor_lr == RECORD[start]:
        floor = read(record, "b5" if short == "mae" else "floor", key)
    else:
        floor = read(FIRST / "read_frozen" if start == "dino" else ALL / f"read/frozen_mae.{task}", "floor", key)
    for _, at, y in walks:
        assert (at == floor[1]).all() and (y == floor[2]).all()
    d = adaptation.bootstrap_delta(np.stack([w[0] for w in walks]), floor[0], floor[2])
    return {k: round(100 * d[k], 2) for k in ("delta", "lo", "hi")} | {"p": round(d["p_one_sided"], 4)}


if __name__ == "__main__":
    frozen = {s: {t: search([f"frozen_{s}"], t, RECORD[s]) for t in TASKS} for s in RECORD}
    adapted = {a: {t: search([f"{short}_s{i}" for i in range(1, 6)], t, RECORD[s]) for t in TASKS} for a, (s, short, _) in ARMS.items()}
    jobs = {}
    for a, (s, _, _) in ARMS.items():
        for t in TASKS:
            for r in ("ft10", "ft100"):
                for own in dict.fromkeys((RECORD[s], adapted[a][t]["pick"])):
                    for fl in dict.fromkeys((RECORD[s], frozen[s][t]["pick"])):
                        jobs[a, t, r, own, fl] = None
    with ProcessPoolExecutor(8) as pool:
        jobs = dict(zip(jobs, pool.map(gain, jobs), strict=True))
    rows = []
    for a, (s, _, _) in ARMS.items():
        for t, name in TASKS.items():
            own, fl = adapted[a][t]["pick"], frozen[s][t]["pick"]
            for r in ("ft10", "ft100"):
                row = {"arm": a, "task": name, "rung": r, "rates": {"adapted": own, "frozen": fl}}
                row["both at the record's rate"] = jobs[a, t, r, RECORD[s], RECORD[s]]
                row["each at its own rate"] = jobs[a, t, r, own, fl]
                row["every pair, adapted / frozen"] = {f"{k[3]} / {k[4]}": v for k, v in jobs.items() if k[:3] == (a, t, r)}
                rows.append(row)
                print(a, t, r, own, fl, row["both at the record's rate"], row["each at its own rate"])
    out = {"units": "points of balanced accuracy", "record_rate": RECORD, "frozen": frozen, "adapted": adapted, "gains": rows}
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
