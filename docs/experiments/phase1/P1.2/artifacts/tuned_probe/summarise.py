"""P1.2, tuned probe — step 5: every linear claim of P1.2, as recorded and as the rule reads it, in one JSON.

Reads the recorded outputs, the mirrors (mirror.py) with their re-run analyses (run_analyses.sh), and the fits. Each
contrast carries, in points of balanced accuracy:

* ``recorded`` — C = 1, one probe fit, from P1.2's own per-frame files;
* ``fixed25`` — C = 1, the mean of 25 fits (gate tasks at the output only): what averaging the fits does by itself;
* ``tuned`` — the rule's C, the mean of 25 fits. Same bootstrap (seeds and images, 4,000 resamples, seed 0) as P1.2's;
* ``count_once`` — the count-once test (``cafl4ds.resolution``) on the tuned reads, two-sided p, beside the bootstrap;
* ``seed_p`` — P1.2.5's seed-level one-sided test on the tuned reads.

Writes tuned_probe.json beside this file. Run from the repo root after the other steps:

    PYTHONPATH=. python docs/experiments/phase1/P1.2/artifacts/tuned_probe/summarise.py
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy

import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
from names import fit_arrays, spec_id
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits

from cafl4ds import adaptation, resolution

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("MAIN", "/home/mauricio/projects/cafl4ds"))
OUT = MAIN / "outputs/p12tuned"
ROOTS = {"recorded": MAIN} | {k: OUT / "mirror" / k for k in ("fixed0", "fixed25", "tuned")}
SCENE, LIGHT = "scene", "presence_cell:traffic light"
GATE = (SCENE, LIGHT)
PANEL = ("weather", "large_cell:car,bus,truck:0.02", "presence_cell:bus", "presence_cell:pedestrian")
SHORT = {LIGHT: "traffic light", PANEL[1]: "large vehicle", PANEL[2]: "bus", PANEL[3]: "pedestrian"}
WALK = [f"walk_s{s}_end" for s in range(5)]
ARMS = {  # arm: (its ladder, its frozen start's name there)
    "claim arm (DINO-init SimSiam 9e-5)": ("outputs/p125/ladder/dino_simsiam_p9e-5", "floor"),
    "DINO-init SimSiam 3e-5": ("outputs/p125/ladder/dino_simsiam", "floor"),
    "DINO-init SimSiam unprotected": ("outputs/p125/ladder/dino_simsiam_np", "floor"),
    "MAE-init JE protected (P1.2.5)": ("outputs/p125/ladder/mae_je", "floor"),
    "MAE-init JE unprotected (P1.2.5)": ("outputs/p125/ladder/mae_je_np", "floor"),
    "MAE-init JE (P1.2.1)": ("outputs/p121/ladder/je", "b5"),
    "MAE-init JE protected (P1.2.4)": ("outputs/p124/confirm/ladder/je", "b5"),
    "DINO-init DINO": ("outputs/p125/ladder/dino_dino", "floor"),
    "MAE (P1.2.1)": ("outputs/p121/ladder/mae", "b5"),
    "MAE repaired (P1.2.2)": ("outputs/p122/confirm/ladder/mae", "b5"),
}
IID = {"MAE-init JE (P1.2.1)": 3, "MAE (P1.2.1)": 3, "DINO-init DINO": 3}  # the others: five
CONTROLS = {  # arm: (BDD IID ladder, its seeds, control ladder, {control: seeds})
    "MAE-init JE (P1.2.1)": ("outputs/p121/ladder/je", 3, "outputs/p124/offdomain/ladder", {"coco": 3, "places365": 3}),
    "MAE-init JE protected (P1.2.5)": ("outputs/p125/ladder/mae_je", 5, None, {"coco": 3, "places365": 5}),
    "MAE-init JE unprotected (P1.2.5)": ("outputs/p125/ladder/mae_je_np", 5, None, {"coco": 3, "places365": 5}),
    "DINO-init SimSiam 3e-5": ("outputs/p125/ladder/dino_simsiam", 5, None, {"coco": 3, "places365": 5}),
    "claim arm (DINO-init SimSiam 9e-5)": ("outputs/p125/ladder/dino_simsiam_p9e-5", 5, None, {"coco": 3, "places365": 5}),
}
PAIRS = {  # first minus second, both adapted
    "protections, DINO-init SimSiam 3e-5": ("DINO-init SimSiam 3e-5", "DINO-init SimSiam unprotected"),
    "protections, MAE-init JE": ("MAE-init JE protected (P1.2.5)", "MAE-init JE unprotected (P1.2.5)"),
    "claim arm minus 3e-5": ("claim arm (DINO-init SimSiam 9e-5)", "DINO-init SimSiam 3e-5"),
    "claim arm minus unprotected": ("claim arm (DINO-init SimSiam 9e-5)", "DINO-init SimSiam unprotected"),
    "claim arm minus DINO-init DINO": ("claim arm (DINO-init SimSiam 9e-5)", "DINO-init DINO"),
}
FLOORS = {"b5": "MAE (B5)", "dino": "DINO", "student": "DINO's student", "sup": "supervised ViT-B"}


@cache
def pool(where: str) -> dict[str, np.ndarray]:
    """A reading's query metadata."""
    with np.load(MAIN / where / "pool.npz") as z:
        return {k: z[k] for k in z.files}


def labels(where: str, task: str) -> np.ndarray:
    """The task's label per query frame it reads."""
    p = pool(where)
    return p[f"labels|{task}"][p[f"pos|{task}"]] if f"pos|{task}" in p else p[f"labels|{task}"]


@cache
def row(kind: str, where: str, name: str, key: str) -> np.ndarray | None:
    """One encoder's per-frame correctness, its fits (or the one fit) averaged."""
    path = ROOTS[kind] / where / f"{name}.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        return z[key].astype(np.float64).mean(axis=0) if key in z.files else None


def rows(kind: str, where: str, names: list[str], key: str) -> np.ndarray | None:
    """``[seeds, frames]``, or ``None`` if any encoder lacks the read."""
    got = [row(kind, where, n, key) for n in names]
    return None if any(g is None for g in got) else np.stack(got)


def points(x: float) -> float:
    return round(100 * float(x), 2)


def boot(first: np.ndarray, lab: np.ndarray, floor: np.ndarray | None = None, second: np.ndarray | None = None) -> dict:
    """P1.2's deciding bootstrap, in points."""
    if floor is not None:
        b = adaptation.bootstrap_delta(first, floor, lab)
    else:
        b = adaptation.bootstrap_contrast(first, second, lab)
    return {"delta": points(b["delta"]), "lo": points(b["lo"]), "hi": points(b["hi"]), "p": round(b["p_one_sided"], 4)}


def once(first: np.ndarray, lab: np.ndarray, floor: np.ndarray | None = None, second: np.ndarray | None = None) -> dict | None:
    """The count-once test, in points (two-sided p). Needs two seeds per arm."""
    if first.shape[0] < 2 or (second is not None and second.shape[0] < 2):
        return None
    t = resolution.count_once_test(resolution.split_noise(first, lab, floor=floor, second=second))
    return {"delta": points(t["delta"]), "lo": points(t["lo"]), "hi": points(t["hi"]), "p": float(f"{t['p']:.2g}")}


def contrast(first: tuple[str, list[str]], ref: tuple[str, list[str]], task: str, rung: str, frozen: bool) -> dict | None:
    """One contrast under every reading of the linear rung."""
    key, lab = f"{task}|{rung}", labels(first[0], task)
    out: dict = {}
    for kind in ("recorded", "fixed25", "tuned"):
        a, b = rows(kind, *first, key), rows(kind, *ref, key)
        if a is None or b is None:
            continue
        side = {"floor": b[0]} if frozen else {"second": b}
        out[kind] = boot(a, lab, **side)
        if kind != "tuned":
            continue
        out["count_once"] = once(a, lab, **side)
        per = [np.array([adaptation.balanced_accuracy(r, lab) for r in x]) for x in (a, b)]
        if frozen and a.shape[0] > 1:
            out["seed_p"] = float(f"{adaptation.seed_ttest(per[0], float(per[1][0]))['p_one_sided']:.2g}")
        elif not frozen and min(a.shape[0], b.shape[0]) > 1:
            out["seed_p"] = float(f"{adaptation.seed_welch(per[0], per[1])['p_one_sided']:.2g}")
    return out if "tuned" in out else None


def short(task: str) -> str:
    return SHORT.get(task, task)


def gates() -> dict:
    """Each arm's walk end against its own frozen start: gate tasks and panel, patch mean and class token."""
    out: dict = {}
    for arm, (where, start) in ARMS.items():
        for task in (*GATE, *PANEL):
            for rung in ("linear", "linear@cls"):
                if f"labels|{task}" in pool(where):
                    got = contrast((where, WALK), (where, [start]), task, rung, frozen=True)
                    if got:
                        out.setdefault(arm, {}).setdefault(rung, {})[short(task)] = got
    return out


def tokens() -> dict:
    """Post hoc: each side at the output token that reads best for it (patch mean or class token), tuned, in sample."""
    out: dict = {}
    for arm, (where, start) in ARMS.items():
        for task in GATE:
            lab, sides = labels(where, task), {}
            for name, encoders in (("arm", WALK), ("floor", [start])):
                read = {r: rows("tuned", where, encoders, f"{task}|{r}") for r in ("linear", "linear@cls")}
                score = {r: np.mean([adaptation.balanced_accuracy(x, lab) for x in v]) for r, v in read.items() if v is not None}
                best = max(score, key=score.get)
                sides[name] = (best, points(score[best]), read[best])
            if "linear@cls" in read and read["linear@cls"] is not None:
                a, f = sides["arm"], sides["floor"]
                cell = {"arm": a[:2], "floor": f[:2], "tuned": boot(a[2], lab, floor=f[2][0])}
                out.setdefault(arm, {})[short(task)] = cell | {"count_once": once(a[2], lab, floor=f[2][0])}
    return out


def between() -> dict:
    """Adapted against adapted: walk − IID, attribution, the protections, the rates, and DINO against its student."""
    out: dict = {"walk_minus_iid": {}, "attribution": {}, "pairs": {}, "student": {}, "iid_gain": {}}
    for arm, (where, start) in ARMS.items():
        iid = [f"iid_s{s}_end" for s in range(IID.get(arm, 5))]
        if rows("recorded", where, iid, f"{SCENE}|linear") is None:
            continue
        for task in GATE:
            got = contrast((where, WALK), (where, iid), task, "linear", frozen=False)
            out["walk_minus_iid"].setdefault(arm, {})[short(task)] = got
            out["iid_gain"].setdefault(arm, {})[short(task)] = contrast((where, iid), (where, [start]), task, "linear", frozen=True)
    for arm, (where, n, controls, seeds) in CONTROLS.items():
        iid = [f"iid_s{s}_end" for s in range(n)]
        for control, k in seeds.items():
            other = (controls or where, [f"{control}_s{s}_end" for s in range(k)])
            cell = {short(t): contrast((where, iid), other, t, "linear", frozen=False) for t in GATE}
            if None in cell.values():
                continue
            verdicts = {}
            for kind in ("recorded", "tuned"):
                tasks = {t: {"p_one_sided": c[kind]["p"], "hi": c[kind]["hi"] / 100} for t, c in cell.items()}
                verdicts[f"verdict_{kind}"] = adaptation.attribution_verdict(tasks)["verdict"]
            cell |= verdicts
            floor = (where, [ARMS[arm][1]])
            cell["control_gain"] = {short(t): contrast(other, floor, t, "linear", frozen=True) for t in GATE}
            out["attribution"].setdefault(arm, {})[control] = cell
    for name, (a, b) in PAIRS.items():
        for task in (*GATE, *PANEL):
            got = contrast((ARMS[a][0], WALK), (ARMS[b][0], WALK), task, "linear", frozen=False)
            out["pairs"].setdefault(name, {})[short(task)] = got
    dino, student = ARMS["DINO-init DINO"][0], ("outputs/p12audit/a2/student", ["student"])
    for task in (*GATE, *PANEL):
        for rung in ("linear", "linear@cls"):
            cell = {
                "walk_minus_student": contrast((dino, WALK), student, task, rung, frozen=True),
                "student_minus_teacher": contrast(student, (dino, ["floor"]), task, rung, frozen=True),
            }
            out["student"].setdefault(rung, {})[short(task)] = cell
    return out


def floors() -> dict:
    """The frozen encoders: every layer and readout, as recorded and by the rule, with the C chosen."""
    out: dict = {}
    for f, label in FLOORS.items():
        where = f"outputs/p12audit/b1/val/{f}"
        for task in GATE:
            lab, cells = labels(where, task), {}
            for layer in ["", *(f"@block{b:02d}" for b in range(4, 13))]:
                pair = [row(k, where, f, f"{task}|linear{layer}") for k in ("recorded", "tuned")]
                cells[layer[1:] or "output"] = [points(adaptation.balanced_accuracy(r, lab)) for r in pair if r is not None]
            out.setdefault(label, {})[short(task)] = cells
        where = {"b5": "outputs/p125/ladder/mae_je", "dino": "outputs/p125/ladder/dino_dino"}.get(f)
        where, name = (where, "floor") if where else (("outputs/p12audit/a2/student", f) if f == "student" else ("outputs/p125/floors/sup", f))
        for task in (*GATE, *PANEL):
            for rung in ("linear", "linear@cls"):
                pair = [row(k, where, name, f"{task}|{rung}") for k in ("recorded", "tuned")]
                if all(r is not None for r in pair):
                    got = [points(adaptation.balanced_accuracy(r, labels(where, task))) for r in pair]
                    out[label].setdefault("output, panel and cls", {})[f"{short(task)}|{rung}"] = got
    return out


def check() -> dict:
    """How closely the C = 1, fit-seed-0 re-read repeats the recorded reads, per reading directory."""
    out: dict = {}
    for path in sorted(ROOTS["fixed0"].glob("outputs/**/pool.npz")):
        where = str(path.parent.relative_to(ROOTS["fixed0"]))
        gaps, agree = [], []
        for file in sorted(path.parent.glob("*.npz")):
            if file.name == "pool.npz" or file.is_symlink():
                continue
            with np.load(file) as new, np.load(MAIN / where / file.name) as old:
                for key in [k for k in new.files if k.split("|")[1].startswith("linear")]:
                    lab = labels(where, key.split("|")[0])
                    a, b = new[key].mean(axis=0), old[key].mean(axis=0)
                    gaps.append(adaptation.balanced_accuracy(a, lab) - adaptation.balanced_accuracy(b, lab))
                    agree.append(float((a == b).mean()))
        if gaps:
            out[where] = {
                "reads": len(gaps),
                "mean_gap": points(np.mean(gaps)),
                "mean_abs_gap": points(np.mean(np.abs(gaps))),
                "max_abs_gap": points(np.max(np.abs(gaps))),
                "frames_agree": round(float(np.mean(agree)), 4),
            }
    return out


def strengths() -> dict:
    """The C the rule chose: how often each value won per set, and the choice for every floor and drive end on val."""
    rule, count, chosen = adaptation.StrengthRule(), {}, {}
    for path in sorted(p for d in ("fits", "fits_more") for p in (OUT / d).glob("*/*/*.npz")):
        if ".tmp" in path.name:
            continue
        frames, encoder = path.parent.parent.name, path.parent.name
        with np.load(path) as z:
            for key in [k for k in z.files if k.startswith("C|")]:
                c = float(z[key])
                tally = count.setdefault(frames, dict.fromkeys(map(str, rule.candidates), 0))
                tally[str(c)] += 1
                if frames == "val" and path.stem in ("mean", "cls", "embed") and "__step" not in encoder and key[2:] in GATE:
                    chosen.setdefault(encoder, {})[f"{short(key[2:])}, {path.stem}"] = c
    return {"wins per candidate": count, "chosen": chosen}


LAYERS = ("", *(f"@block{b:02d}" for b in range(4, 13)))  # P1.2.5's candidates: the output and blocks 4-12
N_SPLITS = 200
BLOCKS = "outputs/p12audit/b1/val"
LAYERED = {  # arm: (its per-block reading, its own start among the four floors, further floors)
    "claim arm (DINO-init SimSiam 9e-5)": (f"{BLOCKS}/dino_simsiam_p9e-5", "dino", ()),
    "DINO-init SimSiam 3e-5": (f"{BLOCKS}/dino_simsiam", "dino", ()),
    "DINO-init SimSiam unprotected": (f"{BLOCKS}/dino_simsiam_np", "dino", ()),
    "DINO-init DINO": (f"{BLOCKS}/dino_dino", "dino", ("student",)),
    "MAE-init JE protected (P1.2.5)": (f"{BLOCKS}/mae_je", "b5", ()),
    "MAE-init JE protected (P1.2.4)": ("outputs/p124/review/blocks/val/confirm", "b5", ()),
    "MAE-init JE (P1.2.1)": ("outputs/p122/blocks/je", "b5", ()),
    "MAE-init JE unprotected (P1.2.5)": (f"{BLOCKS}/mae_je_np", "b5", ()),
    "MAE (P1.2.1)": (f"{BLOCKS}/p121_mae", "b5", ()),
    "MAE repaired (P1.2.2)": ("outputs/p122/blocks_dec512/val", "b5", ()),
}
LAYERED_CONTROLS = {
    "claim arm (DINO-init SimSiam 9e-5)": "dino_simsiam_p9e-5",
    "DINO-init SimSiam 3e-5": "dino_simsiam",
    "MAE-init JE protected (P1.2.5)": "mae_je",
    "MAE-init JE unprotected (P1.2.5)": "mae_je_np",
}


def halves(lab: np.ndarray, seed: int) -> np.ndarray:
    """A split of the frames into two halves within each class; seed 0 is the one P1.2 used."""
    rng = np.random.default_rng(seed)
    half = np.zeros(lab.size, dtype=int)
    for c in np.unique(lab):
        members = rng.permutation(np.flatnonzero(lab == c))
        half[members[: members.size // 2]] = 1
    return half


def crossfit(stack: np.ndarray, lab: np.ndarray, splits: range) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Each half scored at the layer the other half chose, on the mean over seeds, averaged over ``splits``.

    ``stack`` is ``[seeds, layers, frames]``. Returns the per-frame reads ``[seeds, frames]``, the score of each split,
    and how often each layer was chosen.
    """
    out, chosen = np.zeros((stack.shape[0], lab.size)), np.zeros(stack.shape[1])
    mean, classes, per_split = stack.mean(axis=0), np.unique(lab), []
    for seed in splits:
        half, one = halves(lab, seed), np.zeros_like(out)
        for h in (0, 1):
            other = half != h
            score = np.mean([mean[:, other & (lab == c)].mean(axis=1) for c in classes], axis=0)
            best = int(np.argmax(score))  # the first layer on a tie, as P1.2's scripts
            chosen[best] += 0.5 / len(splits)
            one[:, half == h] = stack[:, best][:, half == h]
        out += one / len(splits)
        per_split.append(np.mean([adaptation.balanced_accuracy(r, lab) for r in one]))
    return out, np.array(per_split), chosen


def by_layer(where: str, names: list[str], task: str, layers: tuple[str, ...] = LAYERS) -> np.ndarray:
    """``[seeds, layers, frames]`` of the tuned linear rung."""
    return np.stack([rows("tuned", where, names, f"{task}|linear{layer}") for layer in layers], axis=1)


def layer_reads() -> dict:
    """Both sides at a layer chosen out of sample: cross-fit averaged over 200 splits, and P1.2's one split beside it."""
    out: dict = {"splits": N_SPLITS, "candidates": [x[1:] or "output" for x in LAYERS], "floors": {}, "arms": {}, "attribution": {}}
    many, first = range(N_SPLITS), range(1)
    for task in GATE:
        lab = labels(f"{BLOCKS}/b5", task)
        floor = {f: by_layer(f"{BLOCKS}/{f}", [f], task) for f in FLOORS}
        cf = {f: crossfit(x, lab, many) for f, x in floor.items()}
        one = {f: crossfit(x, lab, first) for f, x in floor.items()}
        score = {f: np.array([adaptation.balanced_accuracy(r, lab) for r in x[0]]) for f, x in floor.items()}
        top = {f: floor[f][0][int(np.argmax(score[f]))] for f in floor}  # the floor at its in-sample best layer
        for f in floor:
            out["floors"].setdefault(FLOORS[f], {})[short(task)] = {
                "output": points(score[f][0]),
                "crossfit": points(cf[f][1].mean()),
                "crossfit, split 0": points(one[f][1][0]),
                "in-sample best": [points(score[f].max()), LAYERS[int(np.argmax(score[f]))][1:] or "output"],
            }
        best = max(floor, key=lambda f: cf[f][1].mean())
        best_one = max(floor, key=lambda f: one[f][1][0])
        best_top = max(floor, key=lambda f: score[f].max())
        for arm, (where, start, extra) in LAYERED.items():
            stack = by_layer(where, WALK, task)
            arm_cf, arm_splits, arm_layers = crossfit(stack, lab, many)
            arm_one = crossfit(stack, lab, first)[0]
            blocks = crossfit(stack[:, 1:], lab, many)[1]
            cell: dict = {"layers chosen": {LAYERS[i][1:] or "output": round(float(v), 2) for i, v in enumerate(arm_layers) if v}}
            for name, f, f0, ft in (
                ("own start", start, start, start),
                *((FLOORS[e], e, e, e) for e in extra),
                ("best floor", best, best_one, best_top),
            ):
                cell[name] = {
                    "floor": [FLOORS[f], FLOORS[f0], FLOORS[ft]],
                    "crossfit": boot(arm_cf, lab, floor=cf[f][0][0]),
                    "count_once": once(arm_cf, lab, floor=cf[f][0][0]),
                    "sd over splits": points(np.std(arm_splits - cf[f][1])),
                    "crossfit, split 0": boot(arm_one, lab, floor=one[f0][0][0]),
                    "conservative": boot(arm_cf, lab, floor=top[ft]),
                    "conservative, count_once": once(arm_cf, lab, floor=top[ft]),
                    "blocks only": points(np.mean(blocks - crossfit(floor[f][:, 1:], lab, many)[1])),
                }
            out["arms"].setdefault(arm, {})[short(task)] = cell
        for arm, name in LAYERED_CONTROLS.items():
            iid = crossfit(by_layer(f"{BLOCKS}/{name}_iid", [f"iid_s{s}_end" for s in range(5)], task), lab, many)[0]
            for control, n in (("coco", 3), ("places365", 5)):
                stack = by_layer(f"{BLOCKS}/{name}_{control}", [f"{control}_s{s}_end" for s in range(n)], task)
                other = crossfit(stack, lab, many)[0]
                at_best = stack[:, int(np.argmax([np.mean([adaptation.balanced_accuracy(r, lab) for r in x]) for x in stack.swapaxes(0, 1)]))]
                cell = {"crossfit": boot(iid, lab, second=other), "count_once": once(iid, lab, second=other), "conservative": boot(iid, lab, second=at_best)}
                out["attribution"].setdefault(arm, {}).setdefault(control, {})[short(task)] = cell
    for controls in out["attribution"].values():
        for cell in controls.values():
            tasks = list(cell)
            for mode in ("crossfit", "conservative"):
                contrasts = {t: {"p_one_sided": cell[t][mode]["p"], "hi": cell[t][mode]["hi"] / 100} for t in tasks}
                cell[f"verdict, {mode}"] = adaptation.attribution_verdict(contrasts)["verdict"]
    return out


def fragility() -> dict:
    """How far each gate's deciding p moves with the bootstrap's seed and with the probe fits it averages."""
    out: dict = {}
    for arm, (where, start) in ARMS.items():
        config = OmegaConf.load(MAIN / where / ".hydra" / "config.yaml")
        spec = {n: e["spec"] for n, e in json.loads((MAIN / where / "summary.json").read_text())["encoders"].items()}
        for task in GATE:
            lab, fits = labels(where, task), {}
            for name in (*WALK, start):
                cell = fit_arrays(OUT, "val", spec_id(spec[name], config), "mean", task)
                fits[name] = np.unpackbits(cell["tuned"], axis=1, count=int(cell["n"])).astype(np.float64)

            def p(chosen: np.ndarray, seed: int = 0, n_boot: int = 4000, lab=lab, fits=fits) -> float:
                walk = np.stack([fits[n][chosen].mean(axis=0) for n in WALK])
                return adaptation.bootstrap_delta(walk, fits[start][chosen].mean(axis=0), lab, n_boot=n_boot, seed=seed)["p_one_sided"]

            every, rng = np.arange(25), np.random.default_rng(0)
            seeds = [p(every, seed) for seed in range(20)]
            half = [p(rng.permutation(25)[:12]) for _ in range(20)]
            out.setdefault(arm, {})[short(task)] = {
                "p, 40,000 resamples": round(p(every, 1, 40000), 4),
                "p over 20 bootstrap seeds": [round(float(v), 4) for v in (min(seeds), np.median(seeds), max(seeds))],
                "p over 20 random halves of the fits": [round(float(v), 4) for v in (min(half), np.median(half), max(half))],
                "share of halves at or below 0.025": round(float(np.mean(np.array(half) <= 0.025)), 2),
            }
    return out


FINE_TUNES = {  # arms whose fine-tunes were re-read at 40 label draws, with draw-aware intervals: (artifact, its part)
    "claim arm (DINO-init SimSiam 9e-5)": ("P1.2.5/draws_9e-5.json", "walk_minus_floor"),
    "MAE-init JE protected (P1.2.5)": ("P1.2.5/draws_mae_je.json", "walk_minus_floor"),
    "MAE-init JE protected (P1.2.4)": ("P1.2.4/layers.json", "draws40"),
    "MAE-init JE (P1.2.1)": ("P1.2.1/draws.json", "je_minus_b5"),
    "MAE (P1.2.1)": ("P1.2.1/draws.json", "mae_minus_b5"),
    "MAE repaired (P1.2.2)": ("P1.2.2/draws.json", None),
}


def forty_draws(arm: str, task: str, rung: str) -> dict | None:
    """The recorded 40-draw contrast against the arm's start, in points."""
    if arm not in FINE_TUNES:
        return None
    file, part = FINE_TUNES[arm]
    cells = json.loads((HERE.parent / file).read_text())
    cells = cells[part] if part else cells
    cells = cells.get("end", cells)
    cell = cells.get(f"{task}|{rung}") or cells[f"{task.replace(LIGHT, 'traffic_light')}|{rung}"]
    cell = cell["40"]
    lo, hi = cell.get("draw_aware") or cell.get("ci95") or (cell["lo"], cell["hi"])
    return {"delta": points(cell["delta"]), "lo": points(lo), "hi": points(hi)}


def rungs() -> dict:
    """The unchanged rungs beside the tuned linear one: kNN, and the fine-tunes at the recorded draws, draw-aware."""
    out: dict = {}
    for arm, (where, start) in ARMS.items():
        for task in GATE:
            lab, cell = labels(where, task), {}
            knn = [rows("recorded", where, n, f"{task}|knn") for n in (WALK, [start])]
            cell["knn"] = boot(knn[0], lab, floor=knn[1][0]) | {"once_p": once(knn[0], lab, floor=knn[1][0])["p"]}
            for rung in ("ft10", "ft100"):
                if forty := forty_draws(arm, task, rung):
                    cell[f"{rung}, 40 draws"] = forty
                    continue
                files = [np.load(MAIN / where / f"{n}.npz") for n in (*WALK, start)]
                if all(f"{task}|{rung}" in f.files for f in files):
                    arrays = [f[f"{task}|{rung}"].astype(np.float64) for f in files]
                    cell[f"{rung}, {arrays[0].shape[0]} draws"] = boot(np.stack(arrays[:-1]), lab, floor=arrays[-1])
            out.setdefault(arm, {})[short(task)] = cell
    return out


REPORTS = {  # name: (the recorded report, the same analysis on the tuned mirror, keep only paths that hold one of these)
    "P1.2.0": ("P1.2.0/adaptation_report.json", "outputs/p120/adaptation_report.json", ("|linear",)),
    "P1.2.1": ("P1.2.1/adaptation_report.json", "outputs/p121/adaptation_report.json", ("linear",)),
    "P1.2.1 per block": ("P1.2.1/iid_blocks.json", "P1.2.1/iid_blocks.json", ("|linear",)),
    "P1.2.2": ("P1.2.2/confirm/adaptation_report.json", "outputs/p122/confirm/adaptation_report.json", ("linear",)),
    "P1.2.2 per block": ("P1.2.2/blocks_dec512.json", "P1.2.2/blocks_dec512.json", ("|linear",)),
    "P1.2.4 gate": ("P1.2.4/confirm/adaptation_report.json", "outputs/p124/confirm/adaptation_report.json", ("linear",)),
    "P1.2.4 claim": ("P1.2.4/adaptation_report.json", "outputs/p124/adaptation_report.json", ("",)),
    "P1.2.4 floor test, unprotected": ("P1.2.4/floor_test_p121.json", "P1.2.4/floor_test_p121.json", ("",)),
    "P1.2.4 layers": ("P1.2.4/layers.json", "P1.2.4/layers.json", ("|linear",)),
    "P1.2.4 layer floors": ("P1.2.4/floor_layers_val.json", "P1.2.4/floor_layers_val.json", ("|linear",)),
    "P1.2.5": ("P1.2.5/adaptation_report.json", "outputs/p125/adaptation_report.json", ("linear", "attribution", "carry")),
    "P1.2.5 Part G": ("P1.2.5/partG.json", "outputs/p125/partG.json", ("linear", "attribution")),
    "P1.2.5 layer floors": ("P1.2.5/layer_floors_val.json", "P1.2.5/layer_floors_val.json", ("|linear",)),
    "P1.2.5 attribution layers": ("P1.2.5/attribution_layers.json", "P1.2.5/attribution_layers.json", ("/linear",)),
    "P1.2.5 walk - IID": ("P1.2.5/walk_iid_label.json", "P1.2.5/walk_iid_label.json", ("/linear",)),
    "P1.2.5 windows": ("P1.2.5/partF_p125_gate.json", "outputs/p125/partF_ladder.json", ("linear/windows",)),
    "P1.2.5 windows, P1.2.1's drives": ("P1.2.5/partF_p121_gate.json", "outputs/p121/partF_ladder.json", ("linear/windows",)),
    "P1.2.5 sizes": ("P1.2.5/partF_p125_sizes.json", "outputs/p125/partF_ladderF.json", ("linear/curve/all/end",)),
    "P1.2.5 sizes, P1.2.1's drives": ("P1.2.5/partF_p121_sizes.json", "outputs/p121/partF_ladderF.json", ("linear/curve/all/end",)),
    "P1.2.5 sizes, Part G": ("P1.2.5/partG_sizes.json", "outputs/p125/partG_ladderF.json", ("linear/curve/all/end",)),
}
WORDS = ("verdict", "claim", "level", "backbone", "vehicle", "time_to_payoff", "gains", "reads", "attribution_claim", "beats",
         "bootstrap", "holm", "max_upper", "floor", "cls_reverses", "arm_crossfit_layers", "floor_crossfit_layers")  # fmt: skip


def pair(recorded, tuned, path: str, keep: tuple[str, ...], out: dict) -> None:
    """Walk two reports together; keep every contrast (Δ, interval, p) and every verdict they share."""
    if not isinstance(recorded, dict) or not isinstance(tuned, dict):
        return
    if "delta" in recorded and "delta" in tuned:
        if any(k in path for k in keep):
            cells = []
            for d in (recorded, tuned):
                lo, hi = d.get("ci95", (d.get("lo"), d.get("hi")))
                p = d.get("p_one_sided")
                cells.append([points(d["delta"]), points(lo), points(hi), *([round(p, 4)] if p is not None else [])])
            out["contrasts"][path] = cells
        return
    for key in recorded:
        if key in WORDS and key in tuned and not (isinstance(recorded[key], dict) and "delta" in recorded[key]):
            out["verdicts"][f"{path}/{key}"] = [recorded[key], tuned[key]]
        if key in tuned:
            pair(recorded[key], tuned[key], f"{path}/{key}", keep, out)


def reports() -> dict:
    """Every analysis P1.2 ran, recorded beside its re-run on the tuned mirror."""
    out: dict = {}
    for name, (old, new, keep) in REPORTS.items():
        tuned = ROOTS["tuned"] / (new if new.startswith("outputs") else f"docs/experiments/phase1/P1.2/artifacts/{new}")
        if tuned.is_file() and tuned.stat().st_mtime > (ROOTS["tuned"] / "dropped.json").stat().st_mtime:  # re-run there
            out[name] = {"contrasts": {}, "verdicts": {}}
            pair(json.loads((HERE.parent / old).read_text()), json.loads(tuned.read_text()), "", keep, out[name])
    return out


SELECTIONS = {  # the recipe choices read on scene linear: (reading, its frozen start, cells)
    "P1.2.4 arms (one seed)": ("outputs/p124/select/arms", "b5", None),
    "P1.2.4 interpolation (five seeds)": ("outputs/p124/select/interp", "b5", {a: [f"walk_s{s}_a{a}" for s in range(5)] for a in ("0.25", "0.5", "0.75", "1.0")}),
    "P1.2.4 interpolation on the protections": ("outputs/p124/select/interp_protect", None, None),
    "P1.2.5 Part A, DINO-init DINO": ("outputs/p125/select/dino_dino", "floor", None),
    "P1.2.5 Part A, DINO-init SimSiam": ("outputs/p125/select/dino_simsiam", "floor", None),
    "P1.2.5 Part G (three seeds)": ("outputs/p125/partG/select", "floor", {c: [f"{c}_s{s}" for s in (0, 6, 7)] for c in ("prot_lr1e-5", "prot_lr3e-5", "prot_lr9e-5", "noprot_lr3e-6", "noprot_lr1e-5", "noprot_lr3e-5")}),
}  # fmt: skip


def selections() -> dict:
    """The selection-set reads behind each recipe choice, and the cell each reading of the rung picks."""
    out: dict = {}
    for name, (where, start, cells) in SELECTIONS.items():
        lab = labels(where, SCENE)
        names = json.loads((MAIN / where / "summary.json").read_text())["encoders"]
        cells = cells or {n: [n] for n in names if n != start}
        table: dict = {}
        for cell, members in (({start: [start]} if start else {}) | cells).items():
            read = [rows(k, where, members, f"{SCENE}|linear") for k in ("recorded", "tuned")]
            if all(r is not None for r in read):
                table[cell] = [points(np.mean([adaptation.balanced_accuracy(x, lab) for x in r])) for r in read]
        picks = [max((c for c in table if c != start), key=lambda c, i=i: table[c][i], default=None) for i in (0, 1)]
        out[name] = {"reads [recorded, tuned]": table, "picked [recorded, tuned]": picks}
        if picks[0] and picks[1]:
            first = rows("tuned", where, cells[picks[0]], f"{SCENE}|linear")
            best = rows("tuned", where, cells[picks[1]], f"{SCENE}|linear")
            if picks[0] != picks[1]:
                out[name]["tuned pick minus recorded pick, tuned"] = boot(best, lab, second=first)
    return out


def screens() -> dict:
    """The task screens' headroom (fine-tuned ceiling minus the frozen linear read) with the linear read tuned."""
    out: dict = {}
    for where, name in (("outputs/p120/screen2/squash", "train14k"), ("outputs/p120/screen2/center_crop", "train14k_crop"), ("outputs/p125/screen", "train14k_boxes")):  # fmt: skip
        screen = json.loads((MAIN / where / "screen.json").read_text())
        key = "dino" if where.startswith("outputs/p125") else "mae"
        frames = np.load(OUT / "pools" / f"{name}.npz")
        for task, cell in screen["tasks"].items():
            fit = fit_arrays(OUT, name, key, "mean", task)
            if fit is None:
                continue
            lab = frames[f"labels|{task}"][frames[f"query|{task}"]]
            read = np.unpackbits(fit["tuned"], axis=1, count=int(fit["n"])).mean(axis=0)
            linear = adaptation.balanced_accuracy(read, lab)
            out.setdefault(where, {})[short(task)] = {
                "ceiling": points(cell["ceiling"]),
                "linear [recorded, tuned]": [points(cell["b5_linear"]), points(linear)],
                "headroom [recorded, tuned]": [points(cell["headroom"]), points(cell["ceiling"] - linear)],
                "overlap": round(cell["overlap"], 3),
                "C": float(fit["C"]),
            }
    return out


def collapse() -> dict:
    """collapse_read.py's reads of Part E's end states."""
    return json.loads((OUT / "parte/read.json").read_text())


def main() -> None:
    """Assemble the JSON."""
    kinds = sys.argv[1:] or ["check", "gates", "tokens", "fragility", "rungs", "between", "layers", "floors", "selections", "screens", "collapse", "reports", "strengths"]
    path = HERE / "tuned_probe.json"
    out = json.loads(path.read_text()) if path.is_file() else {}
    steps = {"check": check, "gates": gates, "between": between, "floors": floors, "strengths": strengths}
    steps |= {"collapse": collapse, "tokens": tokens, "layers": layer_reads, "fragility": fragility, "rungs": rungs, "selections": selections, "screens": screens, "reports": reports}
    with threadpool_limits(1):
        for kind in kinds:
            out[kind] = steps[kind]()
            path.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print("wrote", path, list(out))


if __name__ == "__main__":
    main()
