"""The job list of run_p125_ft_lr_all.sh (as run: jobs.py beside it), and the choice of rates. `select`: name|start|backbone|checkpoint|task|draws|grid. `extend`, `read`: from the scores."""
import json, sys
from pathlib import Path
O = Path(__file__).parent; OLD = O.parent / "ft_lr/select"; S = "/mnt/pr_2018_scaleout_workdir/cafl4ds/outputs"
TASKS = {"scene": "scene", "light": "presence_cell:traffic light"}
ARMS = {"dino_dino": ("dino", "dino", "p125/drive/dino_dino_walk"), "dino_simsiam_3e-5": ("dino", "je", "p125/drive/dino_simsiam_walk"),
        "dino_simsiam_9e-5": ("dino", "je", "p125/partG/drive/dino_simsiam_p9e-5_walk"), "mae_je": ("mae", "je", "p125/drive/mae_je_walk"),
        "mae": ("mae", "mae", "p122/confirm/drive/mae_walk")}
RECORD = {"dino": "1e-05", "mae": "3e-05"}
GRID = "3e-6,1e-5,3e-5,1e-4"
encoders = [(f"frozen_{s}", s, "je", "-", 10) for s in ("dino", "mae")] + [
    (f"{a}_s{i}", s, b, f"outputs/{d}/checkpoints/s{i}/final.pt", 4) for a, (s, b, d) in ARMS.items() for i in range(1, 6)]
mean = lambda v: sum(v) / len(v)
def scores(enc, task):
    files = sorted((O / "select").glob(f"{enc}.{task}*/lr_select.json"))
    old = OLD / {"frozen_dino": "frozen"}.get(enc, enc.replace("dino_dino_s", "walk_s")) / "lr_select.json"
    if task == "scene" and (enc == "frozen_dino" or enc.startswith("dino_dino")): files.append(old)
    return {f"{float(lr):.0e}": v for f in files for lr, v in json.loads(f.read_text())["scores"].items()}
def sides():
    for s in ("dino", "mae"): yield f"frozen_{s}", s, [f"frozen_{s}"]
    for a, (s, _, _) in ARMS.items(): yield a, s, [f"{a}_s{i}" for i in range(1, 6)]
def pick(start, members, task):
    c = [scores(e, task) for e in members]; m = {lr: mean([mean(x[lr]) for x in c]) for lr in c[0]}
    return max(m, key=lambda lr: (round(m[lr], 12), lr == RECORD[start])), m
if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "select":
        for t in TASKS:
            for e, s, b, p, d in encoders:
                done = t == "scene" and (e == "frozen_dino" or e.startswith("dino_dino"))
                print("|".join([f"{e}.{t}", s, b, p, TASKS[t], str(d), "1e-4" if done else GRID]))
    if mode == "extend":
        info = {e: (s, b, p, d) for e, s, b, p, d in encoders}
        for t in TASKS:
            for name, s, members in sides():
                best, m = pick(s, members, t); lrs = sorted(m, key=float)
                new = {lrs[0]: "1e-6" if float(lrs[0]) > 2e-6 else "3e-7", lrs[-1]: "3e-4"}.get(best)
                if new:
                    for e in members: print("|".join([f"{e}.{t}.edge", info[e][0], info[e][1], info[e][2], TASKS[t], str(info[e][3]), new]))
    if mode == "read":
        out = {}
        for t in TASKS:
            for name, s, members in sides():
                best, m = pick(s, members, t); out[f"{name}.{t}"] = {"pick": best, "record": RECORD[s], "means": m}
                on_file = {RECORD[s]} | ({"3e-05"} if name == "frozen_dino" else set())
                if best in on_file: continue
                enc = O / "enc" / f"{name}.yaml"
                enc.write_text("- {name: floor, kind: pretrained}\n" if name.startswith("frozen") else "".join(
                    f"- {{name: walk_s{i - 1}_end, kind: checkpoint, path: outputs/{ARMS[name][2]}/checkpoints/s{i}/final.pt}}\n" for i in range(1, 6)))
                print("|".join([f"{name}.{t}", s, "je" if name.startswith("frozen") else ARMS[name][1], str(enc.relative_to(O)), TASKS[t], "-", best]))
        (O / "picks.json").write_text(json.dumps(out, indent=1))
