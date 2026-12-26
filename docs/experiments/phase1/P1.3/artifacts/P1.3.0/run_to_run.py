"""P1.3.0: what differs when a drive is repeated, split into the referee's frames and the drive itself.

Reads the certification ladder (outputs/p130/cert/ladder) and P1.2.5's (outputs/p125/ladder, ladder_ft). P1.2.5 names a
seed's reads walk_s<seed - 1> (its walk_s0 is seed 1); its SimSiam reference at lr 9e-5 is ladder/dino_simsiam_p9e-5.
Writes run_to_run.json. All gaps are in points of balanced accuracy.
"""
import csv, itertools, json
from pathlib import Path

import numpy as np

NEW, OLD = Path("outputs/p130/cert/ladder"), Path("outputs/p125")
REF = {"dino_simsiam": ["ladder/dino_simsiam_p9e-5"], "mae_je": ["ladder/mae_je", "ladder_ft/mae_je"]}
CKPTS = ["t00100", "t00212", "t00423", "t00846", "t01269", "end"]
RUNGS = ["knn", "linear", "ft10", "ft100"]
TASKS = ["scene", "presence_cell:traffic light"]


def load(path):
    return dict(np.load(path)) if path.is_file() else {}


def labels(pool, rung):
    task = rung.split("|")[0]
    return pool[f"labels|{task}"][pool[f"pos|{task}"]]


def bacc(x, y):
    m = x.astype(float).mean(0)
    return 100 * np.mean([m[y == c].mean() for c in np.unique(y)])


def pair(x, y, lab):
    """Gap between two encoders; the gap expected if they were equally good and only the frames decided; % changed."""
    d, cl = x.astype(float).mean(0) - y.astype(float).mean(0), np.unique(lab)
    var = np.mean([d[lab == c].var(ddof=1) / (lab == c).sum() for c in cl]) / len(cl)
    return 100 * np.mean([d[lab == c].mean() for c in cl]), 100 * np.sqrt(var), 100 * np.mean(x != y)


def pooled(rows):
    g, s, f = np.array(rows).T
    return {"rms_gap": np.sqrt(np.mean(g**2)), "frames_alone": np.sqrt(np.mean(s**2)), "frames_changed_pct": f.mean(), "pairs": len(g)}


out = {"zero_lr_exact": {}, "end_vs_floor": {}, "repeat": {}, "pair_by_seed": {}, "canary": {}}
for arm in ["dino_simsiam", "mae_je", "mae", "dino_dino"]:
    ref = "released" if arm == "dino_dino" else "floor"
    out["zero_lr_exact"][arm] = all(
        np.array_equal(v, load(NEW / arm / f"{ref}{x}.npz")[k]) for x in ("", ".proba") for k, v in load(NEW / arm / f"zero_lr_end{x}.npz").items()
    )
for arm, dirs in REF.items():
    pool = load(NEW / arm / "pool.npz")
    read = lambda name: {k: v for d in reversed(dirs) for k, v in load(OLD / d / f"{name}.npz").items()}
    floor, floor_old = load(NEW / arm / "floor.npz"), read("floor")
    ends = {s: (load(NEW / arm / f"walk_s{s}_end.npz"), read(f"walk_s{s - 1}_end")) for s in (1, 2, 3)}
    out["end_vs_floor"][arm] = {
        r: {
            "new": [bacc(ends[s][0][r], labels(pool, r)) - bacc(floor[r], labels(pool, r)) for s in ends],
            "p125": [bacc(ends[s][1][r], labels(pool, r)) - bacc(floor_old[r], labels(pool, r)) for s in ends],
            "floor_shift": bacc(floor[r], labels(pool, r)) - bacc(floor_old[r], labels(pool, r)),
        }
        for r in floor
    }
    out["repeat"][arm] = {}
    for c in CKPTS:
        w = {s: load(NEW / arm / f"walk_s{s}_{c}.npz") for s in (1, 2, 3)}
        o, rep = {s: read(f"walk_s{s - 1}_{c}") for s in range(1, 6)}, load(NEW / arm / f"rep_s1_{c}.npz")
        for g in RUNGS:
            rows = {"same_seed_repeat": [], "same_seed_other_image": [], "different_seeds": []}
            for r in (f"{t}|{g}" for t in TASKS):
                y = labels(pool, r)
                rows["same_seed_repeat"].append(pair(rep[r], w[1][r], y))
                rows["same_seed_other_image"] += [pair(w[s][r], o[s][r], y) for s in w if r in o[s]]
                for group in (w, o):
                    rows["different_seeds"] += [pair(group[i][r], group[j][r], y) for i, j in itertools.combinations(group, 2) if r in group[i]]
            out["repeat"][arm][f"{c}|{g}"] = {k: pooled(v) for k, v in rows.items() if v}
for arm in ["dino_simsiam_p9e-5", "mae_je", "dino_dino"]:  # P1.2.5's walk and IID ends, every frozen read
    d = OLD / "ladder" / arm
    pool, iid = load(d / "pool.npz"), [x for x in (load(d / f"iid_s{i}_end.npz") for i in range(5)) if x]
    walk, k = [load(d / f"walk_s{i}_end.npz") for i in range(len(iid))], len(iid)
    rows = []
    for r in (r for r in iid[0] if r in walk[0]):
        y = labels(pool, r)
        a, b = (np.array([bacc(x[r], y) for x in group]) for group in (walk, iid))
        dis = np.array([[np.mean(walk[i][r] != iid[j][r]) for j in range(k)] for i in range(k)])
        rows.append((np.var(a - b, ddof=1), np.var(a, ddof=1) + np.var(b, ddof=1), np.trace(dis) / k, (dis.sum() - np.trace(dis)) / (k * k - k)))
    v = np.array(rows).mean(0)
    out["pair_by_seed"][arm] = {"seeds": k, "reads": len(rows), "sd_paired": v[0] ** 0.5, "sd_unpaired": v[1] ** 0.5, "changed_same_seed_pct": 100 * v[2], "changed_other_seed_pct": 100 * v[3]}
for arm in REF:
    rows = [{(int(q["seed"]), int(q["step"])): q for q in csv.DictReader(open(f"outputs/p130/cert/drive/{arm}_walk{x}/corpus/health.csv"))} for x in ("", "_rep")]
    steps = sorted(s for seed, s in rows[1] if seed == 1)
    third = len(steps) // 3
    for key in ["knn_acc", "linear_acc", "knn_acc_night", "linear_acc_night"]:
        gap = np.array([100 * (float(rows[1][1, s][key]) - float(rows[0][1, s][key])) for s in steps])
        out["canary"][f"{arm}|{key}"] = {"rms_first_third": np.sqrt(np.mean(gap[:third] ** 2)), "rms_last_third": np.sqrt(np.mean(gap[-third:] ** 2)), "max": abs(gap).max()}
Path("outputs/p130/cert/run_to_run.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
print(out["zero_lr_exact"])
print("floor shift, max:", max(abs(v["floor_shift"]) for a in out["end_vs_floor"].values() for v in a.values()))
flips = [(a, r) for a, d in out["end_vs_floor"].items() for r, v in d.items() if abs(np.mean(v["p125"])) >= 1 and np.mean(v["p125"]) * np.mean(v["new"]) < 0]
print("sign flips among P1.2.5 changes >= 1 pp:", flips, "of", sum(abs(np.mean(v["p125"])) >= 1 for d in out["end_vs_floor"].values() for v in d.values()))
for a, d in out["repeat"].items():
    for k in d:
        if k.startswith(("t00100", "end")):
            print(a, k, {n: tuple(round(float(x), 1) for x in list(v.values())[:3]) for n, v in d[k].items()})
for k in ("pair_by_seed", "canary"):
    for a, v in out[k].items(): print(k, a, {n: round(float(x), 2) for n, x in v.items()})
