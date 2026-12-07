"""Extract the deck's numbers into assets/data.js.

Run from the repo root: `uv run python slides/p1-findings/make_p1_data.py`.

The deck itself never runs Python: its ECharts charts read `window.DeckData` from that file. Re-run this when the
numbers change, and whenever the phase index or an audit changes: the status slide parses both.

Each table cites its source. Everything is read from tracked files: the phase index and audits, the promoted run
artifacts under docs/experiments/phase1/artifacts/ (including the P1.2 audit's re-reads: the layer-chosen floors, the
student floor and the 40-label-draw fine-tunes), and, where a substudy doc's table is the record (P1.1.1, P1.2.1,
P1.2.2, P1.2.4 linear gates), numbers transcribed from that doc.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets" / "data.js"
EXP = ROOT / "docs/experiments"
ART = EXP / "phase1/artifacts"
P125 = ART / "P1.2.5"

# The checkpoints of a P1.2.5 drive, as steps and as frames streamed (32 per step).
STEPS = {"t00100": 100, "t00212": 212, "t00423": 423, "t00846": 846, "t01269": 1269, "end": 1692}
FRAMES = {"t00100": 3200, "t00212": 6800, "t00423": 13500, "t00846": 27100, "t01269": 40600, "end": 53900}

TABLES: dict[str, list[dict[str, Any]]] = {}


def _clean(v: object) -> object:
    """Plain JSON values, floats rounded to 4 places (the deck shows at most 0.1 pt)."""
    if isinstance(v, np.floating | float):
        return round(float(v), 4)
    if isinstance(v, np.integer):
        return int(v)
    return v


def write(name: str, rows: list[dict[str, Any]]) -> None:
    """Register one table for data.js, under `name`."""
    TABLES[name] = [{k: _clean(v) for k, v in r.items()} for r in rows]
    print(f"{name}: {len(rows)} rows")


def load(rel: str) -> dict[str, Any]:
    """A tracked JSON artifact, relative to docs/experiments/phase1/artifacts/."""
    data: dict[str, Any] = json.loads((ART / rel).read_text())
    return data


# --- Phase status, parsed from the phase index and the audits -------------------------------------------------------

STUDY_LABELS = {
    "P1.0": "Build the loop",
    "P1.1": "Read degradation",
    "P1.2": "Adapt vs freeze",
    "P1.3": "Stability–plasticity",
    "P1.4": "Collapse",
    "P1.5": "Init × pressure",
    "P1.6": "Monitor track",
}


def _cells(line: str) -> list[str]:
    """Split a markdown table row on its unescaped pipes."""
    return [c.strip() for c in re.split(r"(?<!\\)\|", line.strip().strip("|"))]


def _status(cell: str) -> tuple[str, str, str]:
    """(category, label, note) from a Status / Outcome cell: `<marker> **<label>** (<finding>)`."""
    m = re.match(r"(✅\\?\*?|🟡|🔲)\s*\*\*(.+?)\*\*\s*(.*)", cell)
    if not m:
        raise SystemExit(f"unparsed status cell: {cell[:80]!r}")
    marker, label, note = m.groups()
    note = note.strip()
    if note.startswith("(") and note.endswith(")"):
        note = note[1:-1]
    if marker.startswith("✅"):
        cat = "complete"
    elif marker == "🟡":
        cat = "runs complete"
    elif "Designed" in label:
        cat = "designed"
    elif note.startswith("folded"):
        cat = "folded"
    else:
        cat = "not started"
    return cat, label.strip(" —-"), note


def _title(cell: str) -> str:
    """A study cell's short title: the link text, or the text before its tag or dash."""
    m = re.match(r"\[(.+?)\]\(", cell)
    t = m.group(1) if m else re.split(r" `\[| — ", cell)[0]
    return t.strip()


def _audit(study: str) -> dict[str, Any]:
    """An audit's state: none, open (findings pending, no disposition yet) or closed."""
    p = EXP / f"audits/{study}.md"
    if not p.exists():
        return {"audit": "none", "pending": 0, "findings": 0}
    s = p.read_text()
    findings = len(re.findall(r"^- \*\*[A-Z]\d+ — ", s, flags=re.M)) or len(
        re.findall(r"^\*\*[A-Z]\d+ — ", s, flags=re.M)
    )
    pending = len(re.findall(r"\*\*Conclusion\.?\*\*\s*(?:—\s*)?\*Pending", s))
    disp = re.search(r"^## [A-Z]\. Disposition\s*\n+(.*)", s, flags=re.M)
    placeholder = bool(disp and disp.group(1).startswith("*Placeholder"))
    return {"audit": "open" if placeholder or pending else "closed", "pending": pending, "findings": findings}


def status() -> None:
    """One row per sub-study (or not-yet-split study) in the Phase 1 index, with its study's audit state.

    Source: docs/experiments/phase1/index.md (Studies table) and docs/experiments/audits/P1.x.md.
    """
    rows = []
    for line in (EXP / "phase1/index.md").read_text().splitlines():
        if not line.startswith("| P1."):
            continue
        sid, study_cell, _, status_cell = _cells(line)[:4]
        study = ".".join(sid.split(".")[:2])
        cat, label, note = _status(status_cell)
        rows.append(
            {
                "id": sid,
                "study": study,
                "study_label": STUDY_LABELS.get(study, study),
                "title": _title(study_cell),
                "status": cat,
                "label": label,
                "note": note,
                **_audit(study),
            }
        )
    write("status", rows)


def audit_p11() -> None:
    """The P1.1 audit's findings: group, title, the remediation work types it asks for, and whether it is worked.

    Source: docs/experiments/audits/P1.1.md (lettered sections; `[tag]` remediation types; Conclusion lines).
    """
    s = (EXP / "audits/P1.1.md").read_text()
    groups = dict(re.findall(r"^## ([A-Z])\. (.+)$", s, flags=re.M))
    blocks = re.split(r"^- \*\*(?=[A-Z]\d+ — )", s, flags=re.M)[1:]
    rows = []
    for b in blocks:
        head = b.split("**", 1)[0]
        fid, title = head.split(" — ", 1)
        rem = re.search(r"\*\*Remediation\.\*\*(.*?)\*\*Conclusion\.\*\*", b, flags=re.S)
        tags = re.findall(r"`\[([^\]]+)\]`", rem.group(1) if rem else "")
        kinds = sorted({re.sub(r"defer.*", "defer", t) for t in tags}) or ["none"]
        rows.append(
            {
                "id": fid,
                "group": fid[0],
                "group_name": groups[fid[0]],
                "title": title.rstrip("."),
                "kinds": kinds,
                "pending": bool(re.search(r"\*\*Conclusion\.\*\*\s*\*Pending", b)),
            }
        )
    write("audit_p11", rows)


def coverage() -> None:
    """What P1.1.4 delivered, per arm P1.3 runs and per reading tool.

    Transcribed from P1.1.4.md (Findings: 1b, Parts 2 and 3, Part 4) and the P1.1 audit (G5, G8, G9); the healthy-bands
    notes add each label rule's false-alarm count from label_sensitivity.json. `state`: `pass`
    (meets its bar on P1.3's setup), `qualified` (delivered with a stated caveat), `none` (searched; nothing passed).
    """
    no_control = "Lands at the designed sizes on the referee; no re-init specificity control survived (Part 2)"
    table = [
        (
            "DINO-init SimSiam",
            "Healthy bands",
            "pass",
            "All panels within their bars on 15 healthy drives; the degradation bar at its limit, 1 of 15 (G5)",
        ),
        ("DINO-init SimSiam", "Damage of known size", "qualified", no_control),
        (
            "DINO-init SimSiam",
            "Label-free reader",
            "none",
            "None passes: the healthy walk leaves the IID bands as far as damage does",
        ),
        (
            "DINO-init SimSiam",
            "Referee power, past regimes",
            "pass",
            "100-shot fine-tune reaches 2 pts on the daytime slice (1.5-1.9); about 3 pts on dawn/dusk",
        ),
        ("MAE-init JE", "Healthy bands", "pass", "All panels within their bars on 15 healthy drives"),
        ("MAE-init JE", "Damage of known size", "qualified", no_control),
        (
            "MAE-init JE",
            "Label-free reader",
            "none",
            "None passes: the healthy walk leaves the IID bands by steps 100-423",
        ),
        (
            "MAE-init JE",
            "Referee power, past regimes",
            "pass",
            "100-shot fine-tune reaches 2 pts on the daytime slice (1.2-1.9); about 3 pts on dawn/dusk",
        ),
        ("MAE", "Healthy bands", "pass", "All panels within their bars on 15 healthy drives, repaired recipe"),
        ("MAE", "Damage of known size", "qualified", no_control),
        (
            "MAE",
            "Label-free reader",
            "qualified",
            "CKA drift, debiased CKA drift and the middle-block panel pass; a recipe change confounds the natural fire;"
            " which reader passes hangs on a rule set after the results; no specificity anchor (G9)",
        ),
        ("MAE", "Referee power, past regimes", "pass", "1-2 pts on the daytime slice, every rung"),
        (
            "DINO-init DINO",
            "Healthy bands",
            "pass",
            "All panels within their bars on 15 healthy drives; also its collapse watch",
        ),
        ("DINO-init DINO", "Damage of known size", "qualified", "Student and teacher damaged alike; " + no_control),
        (
            "DINO-init DINO",
            "Label-free reader",
            "qualified",
            "Middle-block panel passes, provisionally: an encoder going still, a rule set after the results (G8);"
            " no specificity anchor (its re-init became a dose)",
        ),
        (
            "DINO-init DINO",
            "Referee power, past regimes",
            "qualified",
            "Tight only because its encoder goes still; says nothing for P1.3's horizon",
        ),
    ]
    # The label's definition, read from the sensitivity report: healthy IID drives labelled `degradation` per rule.
    sens = load("P1.1.4/label_sensitivity.json")
    keys = {"DINO-init SimSiam": "dino_simsiam", "MAE-init JE": "mae_je", "MAE": "mae", "DINO-init DINO": "dino_dino"}
    rows = []
    for a, p, st, n in table:
        note = n
        if p == "Healthy bands":
            iid = sens[keys[a]]["iid"]
            deg = iid["degradation"]
            note += (
                f". False alarms by label rule, A/B/L/C: {deg['A']}/{deg['B']}/{deg['L']}/{deg['C']} of {iid['of']}"
                " (bar 1; B is the label; C's count is a lower bound where fine-tunes are unreadable)"
            )
        rows.append({"arm": a, "piece": p, "state": st, "note": note})
    write("coverage", rows)


def referee_tod() -> None:
    """MAE-init JE: the walk minus its IID control on the val referee, scene linear, per time of day and checkpoint.

    Source: P1.1.4/bands_1b.json `referee_null` (5 walks against 10 IID drives, exact permutation per checkpoint), the
    P1.2.5 walk's regime map for where each time of day sits, and P1.1.4.md Part 4 for the read's MDD.
    """
    ref = load("P1.1.4/bands_1b.json")["mae_je"]["referee_null"]
    rows = []
    for tod in ("daytime", "dawn/dusk", "night"):
        e = ref[f"scene|linear|tod:{tod}"]
        for ck, gap, p in zip(e["checkpoints"], e["walk_minus_iid"], e["p_per_checkpoint"], strict=True):
            rows.append({"tod": tod, "checkpoint": ck, "step": STEPS[ck], "gap_pts": 100 * gap, "p": p})
    segs = load("P1.2.5/walk_segments.json")["segments"]
    for tod in ("daytime", "dawn/dusk", "night"):
        g = [x for x in segs if x["time_of_day"] == tod]
        rows.append({"tod": tod, "span_from": g[0]["start_step"], "span_to": g[-1]["end_step"] + 25})
    rows.append({"mdd_pts": 1.4, "mdd_note": "MDD of this read on the daytime slice (P1.1.4, Part 4)"})
    write("referee_tod", rows)


def walk() -> None:
    """The correlated walk: one full pass of BDD train in regime order; P1.2.5/walk_segments.json."""
    rows, start = [], 0
    for s in load("P1.2.5/walk_segments.json")["segments"]:
        rows.append(
            {
                "regime": s["regime"],
                "time_of_day": s["time_of_day"],
                "weather": s["weather"],
                "start": start,
                "end": start + s["n_images"],
                "n_images": s["n_images"],
            }
        )
        start += s["n_images"]
    write("walk", rows)


# --- P1.1 ---------------------------------------------------------------------------------------------------------


def canary_power() -> None:
    """P1.1.1 surgical damage: linear dent (mean over the branch) against its dose-0 twin; P1.1.1.md tables."""
    table = {
        ("JE", "IID"): [(0.3, -0.028, 0), (0.5, -0.075, 3), (0.75, -0.141, 3), (1.0, -0.158, 3)],
        ("JE", "walk"): [(0.3, -0.030, 1), (0.5, -0.084, 3), (0.75, -0.134, 3), (1.0, -0.175, 3)],
        ("MAE", "IID"): [(0.3, 0.004, 0), (0.5, -0.027, 0), (0.75, -0.068, 3), (1.0, -0.109, 3)],
        ("MAE", "walk"): [(0.3, -0.006, 0), (0.5, -0.037, 1), (0.75, -0.086, 3), (1.0, -0.104, 3)],
    }
    rows = [
        {"backbone": b, "order": o, "sigma": s, "dent_pts": 100 * d, "fires": f}
        for (b, o), pts in table.items()
        for s, d, f in pts
    ]
    write("canary_power", rows)


def collapse_reversion() -> None:
    """P1.1 audit C6: projector uniformity's gap to its control under the recovery pass, seeds 0-2 mean.

    The walk (vs IID) against a size-matched forced collapse (alpha 1 at step 100, vs its alpha-0 twin), the pass at
    the walk's lr and at the collapse's own. Windows: the start state, recovery steps 8-12 and 48-52; c6_report.json.
    """
    r = load("P1.1.1/c6/c6_report.json")
    arms = [
        ("walk_lr3e-5", "Correlated walk"),
        ("alpha1_step00100_lr3e-5", "Forced collapse, size-matched"),
        ("alpha1_step00100_lr1e-4", "Forced collapse, pass at its own lr"),
    ]
    rows = []
    for key, label in arms:
        seeds = r[key]["uniformity_proj"]["per_seed"].values()
        for step, field in ((0, "start"), (10, "at_8_12"), (50, "at_48_52")):
            gaps = [s[field] for s in seeds]
            rows.append({"arm": label, "step": step, "gap": sum(gaps) / len(gaps)})
    write("collapse_reversion", rows)


def cka_blocks() -> None:
    """P1.1.3 item 5: per-block CKA drift, forgetting (PC) vs healthy arm, 5 seeds; forgetting_lenses.json."""
    r = load("P1.1.3/forgetting_lenses.json")
    rows = []
    for layer in [f"block{i:02d}" for i in range(1, 13)] + ["backbone"]:
        e = r["per_reader"][f"cka_drift@{layer}"]
        rows.append(
            {
                "layer": "output" if layer == "backbone" else str(int(layer[5:])),
                "forgetting": e["pc_mean"],
                "healthy": e["healthy_mean"],
                "seeds_separating": e["n_positive"],
            }
        )
    write("cka_blocks", rows)


# --- P1.2 ---------------------------------------------------------------------------------------------------------

GATE_TASKS = (("scene", "scene"), ("traffic light", "presence_cell:traffic light"))


def gates() -> None:
    """Linear-rung gain over the init's own frozen start, scene and traffic light, 95% seed x image intervals.

    P1.2.1 / P1.2.2 / P1.2.4 from their docs' tables; P1.2.5 from P1.2.5/adaptation_report.json and partG.json.
    """
    rows = [
        ("P1.2.1", "JE (MAE-init), first recipe", "scene", 0.025, 0.008, 0.041),
        ("P1.2.1", "JE (MAE-init), first recipe", "traffic light", 0.040, 0.022, 0.061),
        ("P1.2.1", "MAE, first recipe", "scene", -0.043, -0.060, -0.026),
        ("P1.2.1", "MAE, first recipe", "traffic light", -0.011, -0.030, 0.007),
        ("P1.2.2", "MAE, repaired recipe", "scene", -0.014, -0.029, 0.002),
        ("P1.2.2", "MAE, repaired recipe", "traffic light", -0.005, -0.023, 0.012),
        ("P1.2.4", "JE (MAE-init), protections", "scene", 0.038, 0.023, 0.053),
        ("P1.2.4", "JE (MAE-init), protections", "traffic light", 0.031, 0.011, 0.051),
    ]
    out = [{"study": s, "arm": a, "task": t, "delta": d, "lo": lo, "hi": hi} for s, a, t, d, lo, hi in rows]
    for rel, study, names in (
        (
            "P1.2.5/adaptation_report.json",
            "P1.2.5",
            {"mae_je": "JE (MAE-init), re-run", "dino_simsiam": "SimSiam (DINO-init)", "dino_dino": "DINO (DINO-init)"},
        ),
        (
            "P1.2.5/partG.json",
            "P1.2.5 G",
            {
                "dino_simsiam_p9e-5": "SimSiam (DINO-init), lr 9e-5",
                "dino_simsiam_np": "SimSiam (DINO-init), no protections",
                "mae_je_np": "JE (MAE-init), no protections",
            },
        ),
    ):
        rep = load(rel)
        for arm, label in names.items():
            for task, key in GATE_TASKS:
                c = rep["arms"][arm]["gate_contrasts"][key]["linear"]
                out.append(
                    {"study": study, "arm": label, "task": task, "delta": c["delta"], "lo": c["lo"], "hi": c["hi"]}
                )
    write("gates", out)


def protections() -> None:
    """P1.2.5 Part G: protected minus unprotected (both lr 3e-5), scene, per checkpoint and rung; partG.json recipe."""
    rep = load("P1.2.5/partG.json")
    rows = []
    for arm, label in (("dino_simsiam_np", "SimSiam (DINO-init)"), ("mae_je_np", "JE (MAE-init)")):
        for point, tasks in rep["recipe"][arm]["points"].items():
            for rung, d in tasks["scene"].items():
                if rung in ("linear", "knn", "ft100"):
                    rows.append(
                        {
                            "arm": label,
                            "rung": rung,
                            "frames": FRAMES[point],
                            "delta": d["delta"],
                            "lo": d["lo"],
                            "hi": d["hi"],
                        }
                    )
    write("protections", rows)


def curve() -> None:
    """P1.2.5 Part B: scene gain over the frozen start at each checkpoint, linear and kNN (5 seeds).

    Source: P1.2.5/adaptation_report.json.
    """
    rep = load("P1.2.5/adaptation_report.json")
    rows = []
    for arm, label in (
        ("mae_je", "JE (MAE-init)"),
        ("dino_simsiam", "SimSiam (DINO-init)"),
        ("dino_dino", "DINO (DINO-init)"),
    ):
        for point, c in rep["arms"][arm]["curve"]["scene"]["points"].items():
            for rung in ("linear", "knn"):
                d = c[rung]
                rows.append(
                    {
                        "arm": label,
                        "rung": rung,
                        "frames": FRAMES[point],
                        "delta": d["delta"],
                        "lo": d["lo"],
                        "hi": d["hi"],
                    }
                )
    write("curve", rows)


SIZE_BINS = {"0:0.005102": "under 1 patch", "0.005102:0.02": "1–4 patches", "0.02:inf": "4+ patches"}


def sizes() -> None:
    """P1.2.5 Part F1: end-of-drive gain by object size, averaged over the read categories; partF_*_sizes.json."""
    drives = (
        ("partF_p125_sizes.json", "dino_simsiam", "SimSiam (DINO-init)"),
        ("partF_p125_sizes.json", "mae_je", "JE (MAE-init)"),
        ("partF_p121_sizes.json", "je", "JE (MAE-init), P1.2.1 recipe"),
        ("partF_p121_sizes.json", "mae", "MAE"),
    )
    rows = []
    for fname, arm, label in drives:
        r = load(f"P1.2.5/{fname}")
        for task, t in r["arms"][arm].items():
            if not task.startswith("size_cell:"):
                continue
            category, lo, hi = task.split(":")[1:]
            for rung in ("linear", "knn"):
                end = t[rung]["curve"]["all"]["end"]
                rows.append(
                    {
                        "drive": label,
                        "category": category,
                        "size": SIZE_BINS[f"{lo}:{hi}"],
                        "rung": rung,
                        "delta": end["delta"],
                        "lo": end["lo"],
                        "hi": end["hi"],
                    }
                )
    write("sizes", rows)


def regime_curve() -> None:
    """P1.2.5 Part F2: scene gain by time-of-day slice at each checkpoint; partF_p125_gate.json."""
    r = load("P1.2.5/partF_p125_gate.json")
    rows = []
    for arm, label in (("dino_simsiam", "SimSiam (DINO-init)"), ("mae_je", "JE (MAE-init)")):
        for rung in ("linear", "knn"):
            for sl, name in (("tod:daytime", "daytime"), ("tod:night", "night")):
                for point, d in r["arms"][arm]["scene"][rung]["curve"][sl].items():
                    rows.append(
                        {
                            "arm": label,
                            "rung": rung,
                            "slice": name,
                            "step": STEPS[point],
                            "delta": d["delta"],
                            "lo": d["lo"],
                            "hi": d["hi"],
                        }
                    )
    write("regime_curve", rows)


def breadth() -> None:
    """P1.2.5 Part C: linear and kNN gain on the panel (5 seeds); P1.2.5/adaptation_report.json."""
    rep = load("P1.2.5/adaptation_report.json")
    labels = {
        "weather": "weather",
        "large_cell:car,bus,truck:0.02": "large vehicle",
        "presence_cell:bus": "bus",
        "presence_cell:pedestrian": "pedestrian",
    }
    rows = []
    for arm, label in (("mae_je", "JE (MAE-init)"), ("dino_simsiam", "SimSiam (DINO-init)")):
        tasks = rep["arms"][arm]["breadth"]["tasks"]
        for key, name in labels.items():
            for rung in ("linear", "knn"):
                c = tasks[key][rung]
                rows.append(
                    {"arm": label, "task": name, "rung": rung, "delta": c["delta"], "lo": c["lo"], "hi": c["hi"]}
                )
    write("breadth", rows)


def attribution() -> None:
    """P1.2.5 Part D: BDD IID gain minus each generic-image control's (linear); P1.2.5/adaptation_report.json."""
    rep = load("P1.2.5/adaptation_report.json")
    rows = []
    for arm, label in (("mae_je", "JE (MAE-init)"), ("dino_simsiam", "SimSiam (DINO-init)")):
        for ctrl, cname in (("coco", "COCO"), ("places365", "Places365")):
            for task, key in GATE_TASKS:
                c = rep["arms"][arm]["attribution"]["controls"][ctrl]["tasks"][key]
                rows.append(
                    {"arm": label, "control": cname, "task": task, "delta": c["delta"], "lo": c["lo"], "hi": c["hi"]}
                )
    write("attribution", rows)


def student_floor() -> None:
    """P1.2.5 Part E (P1.2 audit, A2): DINO-init DINO's walk end against two frozen floors.

    The released teacher is its frozen start (the gate's floor); DINO's released student, toward which the read encoder
    drifts over the drive, stands in for a floor without that drift. Source: P1.2.5/student_floor.json.
    """
    r = load("P1.2.5/student_floor.json")
    tasks = (
        ("scene|linear", "scene · linear"),
        ("scene|knn", "scene · kNN"),
        ("scene|ft10", "scene · 10-shot"),
        ("scene|ft100", "scene · 100-shot"),
        ("presence_cell:traffic light|linear", "traffic light · linear"),
        ("presence_cell:traffic light|ft100", "traffic light · 100-shot"),
        ("large_cell:car,bus,truck:0.02|linear", "large vehicle · linear"),
    )
    rows = []
    for key, label in tasks:
        for floor, name in (("walk_minus_teacher", "frozen start"), ("walk_minus_student", "released student")):
            c = r[key][floor]
            rows.append({"read": label, "floor": name, "delta": c["delta"], "lo": c["lo"], "hi": c["hi"]})
    write("student_floor", rows)


LAYER_ARMS = (
    ("dino_init_simsiam_9e-5_claim", "SimSiam (DINO-init), lr 9e-5"),
    ("dino_init_simsiam_3e-5", "SimSiam (DINO-init), lr 3e-5"),
    ("mae_init_je_p121", "JE (MAE-init), P1.2.1 recipe"),
    ("mae_init_je_protected_p125", "JE (MAE-init), protections"),
)


def layer_gain() -> None:
    """P1.2.5 (P1.2 audit, B1): linear gain of each gain-carrying arm against its frozen start, read three ways.

    The arm is read at its output; its frozen start at the output, at the layer chosen on the selection set, and at its
    val-best layer (a conservative bound).

    Source: P1.2.5/layer_floors.json `arms`.
    """
    arms = load("P1.2.5/layer_floors.json")["arms"]
    floors = (
        ("output_vs_start_output", "floor at its output (as gated)"),
        ("output_vs_start_selection_layer", "floor at its layer chosen on the selection set"),
        ("output_vs_start_val_best_layer", "floor at its best layer on val (conservative)"),
    )
    rows = []
    for key, label in LAYER_ARMS:
        for task, tkey in (("scene", "scene|linear"), ("traffic light", "traffic_light|linear")):
            e = arms[key][tkey]
            for fkey, fname in floors:
                c = e[fkey]
                rows.append(
                    {"arm": label, "task": task, "floor": fname, "delta": c["delta"], "lo": c["lo"], "hi": c["hi"]}
                )
    write("layer_gain", rows)


def draws() -> None:
    """Fine-tune rungs re-read with 40 label draws (P1.2 audit, A3), beside the same contrasts at 3 draws.

    Both are scored draw-aware: 95% intervals that count which labelled frames were picked.

    Source: P1.2.2/draws.json (`draw_aware`), P1.2.1/draws.json and P1.2.5/draws_9e-5.json (`ci95`).
    """
    tl = "presence_cell:traffic light"
    picks = (
        ("P1.2.2/draws.json", None, "scene|ft100", "MAE, repaired (P1.2.2) · scene · 100-shot"),
        ("P1.2.2/draws.json", None, f"{tl}|ft10", "MAE, repaired (P1.2.2) · traffic light · 10-shot"),
        ("P1.2.1/draws.json", "mae_minus_b5", "scene|ft100", "MAE (P1.2.1) · scene · 100-shot"),
        ("P1.2.1/draws.json", "mae_minus_b5", f"{tl}|ft100", "MAE (P1.2.1) · traffic light · 100-shot"),
        ("P1.2.1/draws.json", "je_minus_b5", "scene|ft100", "JE (P1.2.1) · scene · 100-shot"),
        ("P1.2.1/draws.json", "je_minus_b5", f"{tl}|ft100", "JE (P1.2.1) · traffic light · 100-shot"),
        ("P1.2.1/draws.json", "je_walk_minus_iid", "scene|ft10", "JE (P1.2.1), walk − IID · scene · 10-shot"),
        ("P1.2.5/draws_9e-5.json", "walk_minus_floor", "scene|ft10", "SimSiam (DINO-init), 9e-5 · scene · 10-shot"),
        ("P1.2.5/draws_9e-5.json", "walk_minus_floor", "scene|ft100", "SimSiam (DINO-init), 9e-5 · scene · 100-shot"),
        (
            "P1.2.5/draws_9e-5.json",
            "walk_minus_floor",
            f"{tl}|ft100",
            "SimSiam (DINO-init), 9e-5 · traffic light · 100-shot",
        ),
    )
    rows = []
    for rel, contrast, key, label in picks:
        src = load(rel)
        by_n = (src[contrast] if contrast else src)[key]
        for n in ("3", "40"):
            c = by_n[n]
            lo, hi = c["draw_aware"] if "draw_aware" in c else c["ci95"]
            rows.append({"read": label, "draws": int(n), "delta": c["delta"], "lo": lo, "hi": hi})
    write("draws", rows)


def floors() -> None:
    """P1.2.5: pooled val reads (scene, linear and kNN) of the frozen floors and the adapted walk ends (5-seed mean).

    Frozen floors at their output and at the layer chosen on the selection set (P1.2 audit, B1 and E1); the adapted
    arms at their output, as the gates read them. Source: P1.2.5/layer_floors.json `floors` and
    P1.2.5/ladder/<arm>/summary.json.
    """
    fl = load("P1.2.5/layer_floors.json")["floors"]
    rows = []
    for label, key in (
        ("B5 (MAE)", "b5"),
        ("DINO", "dino"),
        ("DINO's student", "student"),
        ("Supervised ViT-B", "sup"),
    ):
        lin, knn = fl["scene|linear"][key], fl["scene|knn"][key]
        rows.append(
            {
                "encoder": label,
                "kind": "frozen",
                "scene_linear": lin["val_by_layer"]["output"],
                "scene_knn": knn["val_by_layer"]["output"],
                "scene_linear_best": lin["val_at_chosen"],
                "scene_knn_best": knn["val_at_chosen"],
                "layer_linear": lin["chosen_layer"],
                "layer_knn": knn["chosen_layer"],
            }
        )
    for arm, label in (
        ("mae_je", "JE (MAE-init)"),
        ("dino_simsiam", "SimSiam (DINO-init), 3e-5"),
        ("dino_simsiam_p9e-5", "SimSiam (DINO-init), 9e-5"),
    ):
        enc = load(f"P1.2.5/ladder/{arm}/summary.json")["encoders"]
        ends = [enc[f"walk_s{i}_end"]["bacc"] for i in range(5)]
        rows.append(
            {
                "encoder": label,
                "kind": "adapted",
                "scene_linear": float(np.mean([e["scene|linear"] for e in ends])),
                "scene_knn": float(np.mean([e["scene|knn"] for e in ends])),
            }
        )
    write("floors", rows)


if __name__ == "__main__":
    for fn in (
        status,
        audit_p11,
        coverage,
        referee_tod,
        walk,
        canary_power,
        collapse_reversion,
        cka_blocks,
        gates,
        curve,
        sizes,
        regime_curve,
        breadth,
        attribution,
        student_floor,
        layer_gain,
        draws,
        floors,
        protections,
    ):
        fn()
    OUT.write_text(
        "/* Generated by make_p1_data.py from the phase index, the audits, the run artifacts and substudy docs; "
        "do not edit. */\n"
        f"window.DeckData = {json.dumps(TABLES, separators=(',', ':'))};\n"
    )
    print(f"wrote {OUT}")
