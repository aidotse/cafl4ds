"""Extract the deck's numbers into assets/data.js.

Run from the repo root: `uv run python slides/p1-findings/make_p1_data.py`.

The deck itself never runs Python: its ECharts charts read `window.DeckData` from that file. Re-run this when the
numbers change, and whenever the phase index or an audit changes: the status slide parses both.

Each table cites its source. Everything is read from tracked files: the phase index and audits, the promoted run
artifacts under docs/experiments/phase1/P1.x/artifacts/, and, where a substudy doc's table is the record (P1.1.1, and
P1.2.2's one-seed arms), numbers transcribed from that doc.

P1.2's linear probes are read with a regularization of each encoder's own. Those reads are in P1.2's
artifacts/tuned_probe/: one JSON with every contrast (tuned_probe.json, in points), and the reports on the tuned reads
under reports/<substudy ID>/, with the same names and schemas as the reports at C = 1. The kNN and fine-tune rungs do
not depend on the regularization. They come from artifacts/<substudy ID>/: among them the 40-label-draw fine-tunes and
DINO-init DINO's fine-tunes at a learning rate per side.
"""

from __future__ import annotations

import json
import re
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "assets" / "data.js"
EXP = ROOT / "docs/experiments"
P125 = EXP / "phase1/P1.2/artifacts/P1.2.5"

# The checkpoints of a P1.2.5 drive, as steps and as frames streamed (32 per step).
STEPS = {"t00100": 100, "t00212": 212, "t00423": 423, "t00846": 846, "t01269": 1269, "end": 1692}
FRAMES = {"t00100": 3200, "t00212": 6800, "t00423": 13500, "t00846": 27100, "t01269": 40600, "end": 53900}

TABLES: dict[str, list[dict[str, Any]]] = {}


def _clean(v: object, places: int) -> object:
    """Plain JSON values, floats rounded."""
    if isinstance(v, np.floating | float):
        return round(float(v), places)
    if isinstance(v, np.integer):
        return int(v)
    return v


def write(name: str, rows: list[dict[str, Any]], places: int = 4) -> None:
    """Register one table for data.js, under `name` (the deck shows at most 0.1 pt, so 4 places of a fraction)."""
    TABLES[name] = [{k: _clean(v, places) for k, v in r.items()} for r in rows]
    print(f"{name}: {len(rows)} rows")


def art(rel: str) -> Path:
    """A tracked artifact path, given as `<substudy ID>/...` (each study keeps its artifacts in its own folder)."""
    sub = rel.split("/", 1)[0]
    study = ".".join(sub.split(".")[:2])
    return EXP / f"phase1/{study}/artifacts" / rel


def load(rel: str) -> dict[str, Any]:
    """A tracked JSON artifact, given as `<substudy ID>/...` (see `art`)."""
    data: dict[str, Any] = json.loads(art(rel).read_text())
    return data


@cache
def tuned(rel: str = "tuned_probe.json") -> dict[str, Any]:
    """A P1.2 artifact whose linear probes are read at a C of each encoder's own (`artifacts/tuned_probe/`).

    Without an argument, the JSON that holds every such contrast, in points. Otherwise a report on the tuned reads,
    given as `<substudy ID>/...`: the same names and schemas as the reports at C = 1 that `load` reads, in fractions.
    """
    folder = EXP / "phase1/P1.2/artifacts/tuned_probe"
    path = folder / rel if rel == "tuned_probe.json" else folder / "reports" / rel
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def points(c: dict[str, Any]) -> dict[str, float]:
    """A contrast in points (Δ and its 95% interval) as the fractions the deck plots."""
    return {k: c[k] / 100 for k in ("delta", "lo", "hi")}


def bounds(c: dict[str, Any]) -> dict[str, float]:
    """A contrast's Δ and 95% interval, already in fractions."""
    return {k: c[k] for k in ("delta", "lo", "hi")}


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
    elif note.startswith(("folded", "read in")):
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
    """The state of a study's audits: none, open (a finding or a disposition pending), partial or closed.

    A study has one audit (`audit.md`), or one per step (`P1.x.y-audit.md`) and a closing `audit.md`. *Partial* means
    that every audit so far is closed and the closing one is still to come. `scope` names the steps audited so far.
    """
    folder = EXP / f"phase1/{study}"
    whole = folder / "audit.md"
    steps = sorted(folder.glob(f"{study}.*-audit.md"))
    files = [*steps, *([whole] if whole.exists() else [])]
    if not files:
        return {"audit": "none", "pending": 0, "findings": 0, "scope": ""}
    findings = pending = 0
    placeholder = False
    for p in files:
        s = p.read_text()
        findings += len(re.findall(r"^- \*\*[A-Z]\d+ — ", s, flags=re.M)) or len(
            re.findall(r"^\*\*[A-Z]\d+ — ", s, flags=re.M)
        )
        pending += len(re.findall(r"\*\*Conclusion\.?\*\*\s*(?:—\s*)?\*(?:Pending|Open)\b", s))
        disp = re.search(r"^## [A-Z]\. Disposition\s*\n+(.*)", s, flags=re.M)
        placeholder |= bool(disp and disp.group(1).startswith("*Placeholder"))
    state = "open" if placeholder or pending else "closed" if whole.exists() else "partial"
    scope = "" if whole.exists() else ", ".join(p.name.removesuffix("-audit.md") for p in steps)
    return {"audit": state, "pending": pending, "findings": findings, "scope": scope}


def status() -> None:
    """One row per sub-study (or not-yet-split study) in the Phase 1 index, with its study's audit state.

    Source: docs/experiments/phase1/index.md (Studies table) and the audits in docs/experiments/phase1/P1.x/.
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

    Source: docs/experiments/phase1/P1.1/audit.md (lettered sections; `[tag]` remediation types; Conclusion lines).
    """
    s = (EXP / "phase1/P1.1/audit.md").read_text()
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

    Transcribed from P1.1.4.md (Findings: 1b, Parts 2 and 3) and the P1.1 audit (G5, G8, G9). Two notes are read from
    P1.1.4's artifacts: the healthy bands' false-alarm count per label rule (label_sensitivity.json), and the referee's
    power (tuned_referee.json for the linear rung on 25 fits at each encoder's own C, power_4.json for the fine-tune).
    `state`: `pass` (meets its bar on P1.3's setup), `qualified` (delivered with a stated caveat), `none` (searched;
    nothing passed).
    """
    no_control = "no re-init specificity control survived (Part 2)"
    dose = "Lands near the designed sizes on the referee, in order; " + no_control
    jes = "None passes: the healthy walk leaves the IID bands "
    states = {
        "DINO-init SimSiam": (
            "All panels within their bars on 15 healthy drives; the degradation bar at its limit, 1 of 15 (G5)",
            ("qualified", dose),
            ("none", jes + "as far as damage does"),
            ("pass", ""),
        ),
        "MAE-init JE": (
            "All panels within their bars on 15 healthy drives",
            ("qualified", dose),
            ("none", jes + "by steps 100-423"),
            ("pass", ""),
        ),
        "MAE": (
            "All panels within their bars on 15 healthy drives, repaired recipe",
            ("qualified", dose),
            (
                "qualified",
                "CKA drift, debiased CKA drift and the middle-block panel pass; a recipe change confounds the natural"
                " fire; which reader passes hangs on a rule set after the results; no specificity anchor (G9)",
            ),
            ("pass", ""),
        ),
        "DINO-init DINO": (
            "All panels within their bars on 15 healthy drives; collapse is watched apart, on its projector",
            (
                "qualified",
                "Student and teacher damaged alike; on the referee about a third smaller than designed, in order on"
                " scene; " + no_control,
            ),
            (
                "qualified",
                "Middle-block panel passes, provisionally: an encoder going still, a rule set after the results (G8);"
                " no specificity anchor (its re-init became a dose)",
            ),
            ("qualified", ". Tight because its encoder goes still, so it says nothing for P1.3's horizon"),
        ),
    }
    sens = load("P1.1.4/label_sensitivity.json")
    linear = load("P1.1.4/tuned_referee.json")["reports"]["power"]["tuned_25_fits"]
    few_shot = load("P1.1.4/power_4.json")

    def spread(mdds: list[float]) -> str:
        lo, hi = (f"{x:.1f}" for x in (min(mdds), max(mdds)))
        return lo if lo == hi else f"{lo}-{hi}"

    rows = []
    for arm, (bands, damage, reader, power) in states.items():
        key = {label: k for k, label in P13_ARMS.items()}[arm]
        # Healthy IID drives labelled `degradation`, per label rule.
        iid = sens[key]["iid"]
        deg = iid["degradation"]
        alarms = (
            f". False alarms by label rule, A/B/L/C: {deg['A']}/{deg['B']}/{deg['L']}/{deg['C']} of {iid['of']}"
            " (bar 1; B is the label; C's count is a lower bound where fine-tunes are unreadable)"
        )
        # The smallest past-regime loss resolved, as the range over the two gate tasks.
        sizes = []
        for tod in ("daytime", "dawn/dusk"):
            lin = [linear[key][f"{t}|tod:{tod}"]["mdd"] for _, t in GATE_TASKS]
            ft = [100 * few_shot[key][f"{t}|ft100|tod:{tod}"]["mdd"]["sustained"] for _, t in GATE_TASKS]
            sizes.append(f"{spread(lin)} pts on {tod} by the linear probe (25 fits), {spread(ft)} by the 100-shot")
        rows += [
            {"arm": arm, "piece": "Healthy bands", "state": "pass", "note": bands + alarms},
            {"arm": arm, "piece": "Damage of known size", "state": damage[0], "note": damage[1]},
            {"arm": arm, "piece": "Label-free reader", "state": reader[0], "note": reader[1]},
            {
                "arm": arm,
                "piece": "Referee power, past regimes",
                "state": power[0],
                "note": "Resolves " + "; ".join(sizes) + power[1],
            },
        ]
    write("coverage", rows)


def fixed_probe() -> None:
    """MAE-init JE on daytime scenes: walk minus IID on the val referee, linear rung, by how the probe is regularized.

    `fixed_probe`: at every checkpoint, in points, with 95% count-once intervals (5 walks against 10 IID drives), in
    three versions: one fit at C = 1, 25 fits at C = 1, and 25 fits at each encoder's own C. `fixed_probe_sweep`: the
    same gap at step 1,269 with one C shared by every drive (5 fits), beside each group's accuracy.
    Source: P1.1.4/tuned_referee.json (`null.mae_je`, `sweep.t01269`).
    """
    ref = load("P1.1.4/tuned_referee.json")
    null = ref["null"]["mae_je"]
    rows = []
    for key, label in (
        ("c1_one_fit", "C = 1, one fit"),
        ("c1_25_fits", "C = 1, 25 fits averaged"),
        ("tuned_25_fits", "each encoder's own C, 25 fits"),
    ):
        e = null[key]["scene|daytime"]
        for ck, gap, (lo, hi) in zip(null["checkpoints"], e["points"], e["ci95_count_once"], strict=True):
            rows.append({"version": label, "step": STEPS[ck], "gap_pts": gap, "lo": lo, "hi": hi})
    write("fixed_probe", rows)
    sweep = ref["sweep"]
    e = sweep["t01269"]["daytime"]
    write(
        "fixed_probe_sweep",
        [
            {"C": c, "gap_pts": g, "walk": w, "iid": i}
            for c, g, w, i in zip(sweep["C"], e["gap"], e["walk"], e["iid"], strict=True)
        ],
    )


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
    """P1.1.1 surgical damage: linear dent (mean over the branch) against its dose-0 twin; P1.1.1.md tables.

    The canary's linear probe is held at C = 1 on every drive.
    """
    table = {
        ("MAE-init JE", "IID"): [(0.3, -0.028, 0), (0.5, -0.075, 3), (0.75, -0.141, 3), (1.0, -0.158, 3)],
        ("MAE-init JE", "walk"): [(0.3, -0.030, 1), (0.5, -0.084, 3), (0.75, -0.134, 3), (1.0, -0.175, 3)],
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

# P1.2's arms: the deck's label, the arm's name in tuned_probe.json, and the reports that hold its gate and its verdict.
P12_ARMS = (
    ("DINO-init DINO", "DINO-init DINO", "P1.2.5/adaptation_report.json", "dino_dino"),
    ("DINO-init SimSiam, 3e-5", "DINO-init SimSiam 3e-5", "P1.2.5/adaptation_report.json", "dino_simsiam"),
    ("DINO-init SimSiam, 9e-5", "claim arm (DINO-init SimSiam 9e-5)", "P1.2.5/partG.json", "dino_simsiam_p9e-5"),
    ("DINO-init SimSiam, unprotected", "DINO-init SimSiam unprotected", "P1.2.5/partG.json", "dino_simsiam_np"),
    (
        "MAE-init JE, protected (P1.2.4)",
        "MAE-init JE protected (P1.2.4)",
        "P1.2.4/confirm/adaptation_report.json",
        "je",
    ),
    ("MAE-init JE, protected (P1.2.5)", "MAE-init JE protected (P1.2.5)", "P1.2.5/adaptation_report.json", "mae_je"),
    ("MAE-init JE, unprotected (P1.2.1)", "MAE-init JE (P1.2.1)", "P1.2.1/adaptation_report.json", "je"),
    ("MAE-init JE, unprotected (P1.2.5)", "MAE-init JE unprotected (P1.2.5)", "P1.2.5/partG.json", "mae_je_np"),
    ("MAE, repaired (P1.2.2)", "MAE repaired (P1.2.2)", "P1.2.2/confirm/adaptation_report.json", "mae"),
    ("MAE, first recipe (P1.2.1)", "MAE (P1.2.1)", "P1.2.1/adaptation_report.json", "mae"),
)


# Reads whose bootstrap clears zero on both tasks but which are no gate, by P1.2.5's own rules. They are leads.
NO_GATE = {
    # Bar E: an arm on DINO's objective is gated only if its collapse control fires on the canary too. It stayed quiet.
    "DINO-init DINO": "no gate",
    # Part G: DINO-init SimSiam's gate is read at the rate its three-seed grid chose, 9e-5.
    "DINO-init SimSiam, 3e-5": "not the gate's rate",
}


def gates() -> None:
    """Linear-rung gain over the arm's own frozen start, scene and traffic light, 95% seed x image intervals.

    Source: P1.2's artifacts/tuned_probe/: the contrasts and verdicts of the reports on the tuned reads. Two rules
    decide what the chart calls an arm. A verdict reads INCONCLUSIVE where the bootstrap's own random seed decides it:
    the smaller of the two tasks' p-values sits on both sides of the bar over 20 bootstrap seeds (`fragility` in
    tuned_probe.json). Which side one seed lands on is luck, so it is not read as a pass (P1.2.1's JE). And a read that
    is no gate says so (`NO_GATE`), whatever the report's own verdict is. MAE's verdicts are judged on its fine-tune
    rung, which has no C.
    """
    bar = 0.025  # Holm's first step over the two gate tasks
    rows = []
    for label, name, rel, key in P12_ARMS:
        rep = tuned(rel)
        arm = rep["arms"][key] if "arms" in rep else rep[key]
        contrasts = arm["gate_contrasts"] if "gate_contrasts" in arm else arm["contrasts"]
        verdict = arm["gate"]["verdict"]
        lowest, _, highest = min(
            (t["p over 20 bootstrap seeds"] for t in tuned()["fragility"][name].values()), key=lambda p: p[1]
        )
        if lowest <= bar < highest:
            verdict = "INCONCLUSIVE"
        verdict = NO_GATE.get(label, verdict)
        for task, tkey in GATE_TASKS:
            rows.append({"arm": label, "task": task, "verdict": verdict, **bounds(contrasts[tkey]["linear"])})
    write("gates", rows, places=5)


def protections() -> None:
    """P1.2.5 Part G: protected minus unprotected (both lr 3e-5), scene, per checkpoint and rung.

    Source: P1.2's artifacts/tuned_probe/reports/P1.2.5/partG.json, `recipe`.
    """
    rep = tuned("P1.2.5/partG.json")
    rows = []
    for arm, label in (("dino_simsiam_np", "DINO-init SimSiam"), ("mae_je_np", "MAE-init JE")):
        for point, tasks in rep["recipe"][arm]["points"].items():
            for rung in ("linear", "knn", "ft100"):
                if rung in tasks["scene"]:
                    rows.append({"arm": label, "rung": rung, "frames": FRAMES[point], **bounds(tasks["scene"][rung])})
    write("protections", rows, places=5)


CURVE_ARMS = (
    ("DINO-init DINO", "P1.2.5/adaptation_report.json", "dino_dino"),
    ("DINO-init SimSiam, 3e-5", "P1.2.5/adaptation_report.json", "dino_simsiam"),
    ("DINO-init SimSiam, 9e-5", "P1.2.5/partG.json", "dino_simsiam_p9e-5"),
    ("MAE-init JE", "P1.2.5/adaptation_report.json", "mae_je"),
)


def curve() -> None:
    """P1.2.5 Part B: gain over the frozen start at each checkpoint (5 seeds): both gate tasks' linear, scene kNN.

    Source: P1.2's artifacts/tuned_probe/reports/P1.2.5/: adaptation_report.json (Part A's drives), partG.json (9e-5).
    """
    rows = []
    for label, rel, arm in CURVE_ARMS:
        curves = tuned(rel)["arms"][arm]["curve"]
        for task, tkey, rung in (
            ("scene", "scene", "linear"),
            ("traffic light", GATE_TASKS[1][1], "linear"),
            ("scene", "scene", "knn"),
        ):
            for point, c in curves[tkey]["points"].items():
                rows.append({"arm": label, "task": task, "rung": rung, "frames": FRAMES[point], **bounds(c[rung])})
    write("curve", rows, places=5)


SIZE_BINS = {"0:0.005102": "under 1 patch", "0.005102:0.02": "1–4 patches", "0.02:inf": "4+ patches"}


def sizes() -> None:
    """P1.2.5 Part F1: end-of-drive gain on the size-binned object tasks.

    Sources: linear from P1.2's artifacts/tuned_probe/tuned_probe.json (`reports`, the three "sizes" entries); kNN from
    P1.2.5/partF_p125_sizes.json, partF_p121_sizes.json and partG_sizes.json.
    """
    drives = (
        ("DINO-init DINO", "P1.2.5 sizes", "partF_p125_sizes.json", "dino_dino"),
        ("DINO-init SimSiam, 3e-5", "P1.2.5 sizes", "partF_p125_sizes.json", "dino_simsiam"),
        ("DINO-init SimSiam, 9e-5", "P1.2.5 sizes, Part G", "partG_sizes.json", "dino_simsiam_p9e-5"),
        ("MAE-init JE", "P1.2.5 sizes", "partF_p125_sizes.json", "mae_je"),
        ("MAE-init JE (P1.2.1)", "P1.2.5 sizes, P1.2.1's drives", "partF_p121_sizes.json", "je"),
        ("MAE", "P1.2.5 sizes, P1.2.1's drives", "partF_p121_sizes.json", "mae"),
    )
    rows = []
    for label, entry, fname, arm in drives:
        linear = tuned()["reports"][entry]["contrasts"]
        for task, t in load(f"P1.2.5/{fname}")["arms"][arm].items():
            if not task.startswith("size_cell:"):
                continue
            category, lo, hi = task.split(":")[1:]
            _, read = linear[f"/arms/{arm}/{task}/linear/curve/all/end"]  # [at C = 1, at a C per encoder]
            ends = {
                "linear": points(dict(zip(("delta", "lo", "hi"), read[:3], strict=True))),
                "knn": bounds(t["knn"]["curve"]["all"]["end"]),
            }
            for rung, end in ends.items():
                rows.append(
                    {"drive": label, "category": category, "size": SIZE_BINS[f"{lo}:{hi}"], "rung": rung, **end}
                )
    write("sizes", rows, places=5)


def regime_curve() -> None:
    """P1.2.5 Part F2: the gate tasks' linear gain by time-of-day slice at each checkpoint.

    Source: P1.2's artifacts/tuned_probe/reports/P1.2.5/regime_curves.json, a slim extract of the full tuned report.
    """
    arms = tuned("P1.2.5/regime_curves.json")["arms"]
    rows = []
    for arm, label in (("dino_dino", "DINO-init DINO"), ("dino_simsiam", "DINO-init SimSiam, 3e-5")):
        for task, tkey in GATE_TASKS:
            for sl, name in (("tod:daytime", "daytime"), ("tod:night", "night")):
                for point, d in arms[arm][tkey][sl].items():
                    rows.append({"arm": label, "task": task, "slice": name, "step": STEPS[point], **bounds(d)})
    write("regime_curve", rows, places=5)


def breadth() -> None:
    """P1.2.5 Part C: linear and kNN gain on the panel (5 seeds).

    Source: P1.2's artifacts/tuned_probe/reports/P1.2.5/: adaptation_report.json (Part A's drives), partG.json (9e-5).
    """
    labels = {
        "weather": "weather",
        "large_cell:car,bus,truck:0.02": "large vehicle",
        "presence_cell:bus": "bus",
        "presence_cell:pedestrian": "pedestrian",
    }
    rows = []
    for label, rel, arm in CURVE_ARMS:
        tasks = tuned(rel)["arms"][arm]["breadth"]["tasks"]
        for key, name in labels.items():
            for rung in ("linear", "knn"):
                rows.append({"arm": label, "task": name, "rung": rung, **bounds(tasks[key][rung])})
    write("breadth", rows, places=5)


def attribution() -> None:
    """P1.2.5 Parts D and G: BDD IID gain minus each generic-image control's (linear), the four arms with controls.

    Read two ways: both sides at the output (the pre-registered read, `between.attribution`), and each side at a layer
    chosen by cross-fit on val, averaged over 200 splits (`layers.attribution`). Source: P1.2's
    artifacts/tuned_probe/tuned_probe.json.
    """
    at_output, at_layers = tuned()["between"]["attribution"], tuned()["layers"]["attribution"]
    rows = []
    for name, label in (
        ("DINO-init SimSiam 3e-5", "DINO-init SimSiam, 3e-5"),
        ("claim arm (DINO-init SimSiam 9e-5)", "DINO-init SimSiam, 9e-5"),
        ("MAE-init JE protected (P1.2.5)", "MAE-init JE, protected"),
        ("MAE-init JE unprotected (P1.2.5)", "MAE-init JE, unprotected"),
    ):
        for ctrl, cname in (("coco", "COCO"), ("places365", "Places365")):
            for task in ("scene", "traffic light"):
                for read, c in (
                    ("both at the output", at_output[name][ctrl][task]["tuned"]),
                    ("each at its best layer", at_layers[name][ctrl][task]["crossfit"]),
                ):
                    rows.append({"arm": label, "control": cname, "task": task, "read": read, **points(c)})
    write("attribution", rows, places=5)


def student_floor() -> None:
    """P1.2.5 Part E: DINO-init DINO's walk end against two frozen floors.

    The released teacher is its frozen start; DINO's released student, toward which the read encoder
    drifts over the drive, stands in for a floor without that drift. Sources: linear and kNN from P1.2's
    artifacts/tuned_probe/reports/P1.2.5/student_floor.json; the fine-tunes from P1.2.5/ft_lr.json, each side at a
    learning rate of its own, per task. The student's own rate was not checked, so its fine-tune rows are left out.
    """
    r = tuned("P1.2.5/student_floor.json")
    rows = []
    for key, label in (
        ("scene|linear", "scene · linear"),
        ("scene|knn", "scene · kNN"),
        ("presence_cell:traffic light|linear", "traffic light · linear"),
        ("presence_cell:traffic light|knn", "traffic light · kNN"),
    ):
        for floor, name in (("walk_minus_teacher", "frozen start"), ("walk_minus_student", "released student")):
            rows.append({"read": label, "floor": name, **bounds(r[key][floor])})
    shots = {"ft10": "10-shot", "ft100": "100-shot"}
    for g in (g for g in load("P1.2.5/ft_lr.json")["gains"] if g["arm"] == "DINO-init DINO"):
        task = "scene" if g["task"] == "scene" else "traffic light"
        read = f"{task} · {shots[g['rung']]}"
        rows.append({"read": read, "floor": "frozen start", **points(g["each at its own rate"])})
    write("student_floor", rows, places=5)


FLOOR_NAMES = {
    "MAE (B5)": "MAE (B5)",
    "DINO": "DINO",
    "DINO's student": "DINO's student",
    "supervised ViT-B": "Supervised ViT-B",
}

LAYER_ARMS = (  # the six of ten arms that gain one to two points of traffic light at the best layers
    "DINO-init DINO",
    "DINO-init SimSiam, 3e-5",
    "DINO-init SimSiam, 9e-5",
    "MAE-init JE, protected (P1.2.4)",
    "MAE-init JE, protected (P1.2.5)",
    "MAE-init JE, unprotected (P1.2.1)",
)


def layer_gain() -> None:
    """P1.2.5 (P1.2 audit, B1): linear gain of six arms against frozen floors, read three ways.

    Against its own frozen start: both sides at the output (as the gates read them), and both sides' layers chosen out
    of sample by cross-fit on val, averaged over 200 splits (the main read). And against the best of the four frozen
    floors, both sides by cross-fit. Source: P1.2's artifacts/tuned_probe/tuned_probe.json (`gates`, `layers.arms`).
    """
    names = {label: name for label, name, _, _ in P12_ARMS}
    rows = []
    for label in LAYER_ARMS:
        for task, _ in GATE_TASKS:
            at_layers = tuned()["layers"]["arms"][names[label]][task]
            for floor, which, c in (
                ("own frozen start, both at the output", None, tuned()["gates"][names[label]]["linear"][task]["tuned"]),
                ("own frozen start, each at its best layer", None, at_layers["own start"]["crossfit"]),
                (
                    "best frozen encoder, each at its best layer",
                    FLOOR_NAMES[at_layers["best floor"]["floor"][0]],
                    at_layers["best floor"]["crossfit"],
                ),
            ):
                rows.append({"arm": label, "task": task, "floor": floor, "which": which, **points(c)})
    write("layer_gain", rows, places=5)


def draws() -> None:
    """Fine-tune rungs read with 40 label draws (P1.2 audit, A3), beside the same contrasts at 3 draws.

    Both are scored draw-aware: 95% intervals that count which labelled frames were picked.

    Source: P1.2.2/draws.json (`draw_aware`), P1.2.1/draws.json, P1.2.5/draws_9e-5.json and P1.2.5/draws_mae_je.json
    (`ci95`; the protected repeat at the end of its drive), and P1.2.4's protected recipe against B5 from
    P1.2.4/layers.json (`draws40`, `lo`/`hi`).
    """
    tl = "presence_cell:traffic light"
    picks: tuple[tuple[str, str | tuple[str, ...] | None, str, str], ...] = (
        ("P1.2.2/draws.json", None, "scene|ft100", "MAE, repaired (P1.2.2) · scene · 100-shot"),
        ("P1.2.2/draws.json", None, f"{tl}|ft100", "MAE, repaired (P1.2.2) · traffic light · 100-shot"),
        ("P1.2.1/draws.json", "mae_minus_b5", "scene|ft100", "MAE (P1.2.1) · scene · 100-shot"),
        ("P1.2.1/draws.json", "mae_minus_b5", f"{tl}|ft100", "MAE (P1.2.1) · traffic light · 100-shot"),
        ("P1.2.1/draws.json", "je_minus_b5", "scene|ft100", "MAE-init JE, unprotected (P1.2.1) · scene · 100-shot"),
        (
            "P1.2.1/draws.json",
            "je_minus_b5",
            f"{tl}|ft100",
            "MAE-init JE, unprotected (P1.2.1) · traffic light · 100-shot",
        ),
        (
            "P1.2.1/draws.json",
            "je_walk_minus_iid",
            "scene|ft10",
            "MAE-init JE, unprotected, walk − IID · scene · 10-shot",
        ),
        ("P1.2.4/layers.json", "draws40", "scene|ft10", "MAE-init JE, protected (P1.2.4) · scene · 10-shot"),
        ("P1.2.4/layers.json", "draws40", "scene|ft100", "MAE-init JE, protected (P1.2.4) · scene · 100-shot"),
        (
            "P1.2.4/layers.json",
            "draws40",
            "traffic_light|ft10",
            "MAE-init JE, protected (P1.2.4) · traffic light · 10-shot",
        ),
        (
            "P1.2.4/layers.json",
            "draws40",
            "traffic_light|ft100",
            "MAE-init JE, protected (P1.2.4) · traffic light · 100-shot",
        ),
        (
            "P1.2.5/draws_mae_je.json",
            ("walk_minus_floor", "end"),
            "scene|ft10",
            "MAE-init JE, protected (P1.2.5) · scene · 10-shot",
        ),
        (
            "P1.2.5/draws_mae_je.json",
            ("walk_minus_floor", "end"),
            "scene|ft100",
            "MAE-init JE, protected (P1.2.5) · scene · 100-shot",
        ),
        ("P1.2.5/draws_9e-5.json", "walk_minus_floor", "scene|ft10", "DINO-init SimSiam, 9e-5 · scene · 10-shot"),
        ("P1.2.5/draws_9e-5.json", "walk_minus_floor", "scene|ft100", "DINO-init SimSiam, 9e-5 · scene · 100-shot"),
        (
            "P1.2.5/draws_9e-5.json",
            "walk_minus_floor",
            f"{tl}|ft100",
            "DINO-init SimSiam, 9e-5 · traffic light · 100-shot",
        ),
    )
    rows = []
    for rel, contrast, key, label in picks:
        src = load(rel)
        path = (contrast,) if isinstance(contrast, str) else (contrast or ())
        for step in path:
            src = src[step]
        by_n = src[key]
        for n in ("3", "40"):
            c = by_n[n]
            if "draw_aware" in c:
                lo, hi = c["draw_aware"]
            elif "ci95" in c:
                lo, hi = c["ci95"]
            else:
                lo, hi = c["lo"], c["hi"]
            rows.append({"read": label, "draws": int(n), "delta": c["delta"], "lo": lo, "hi": hi})
    write("draws", rows)


def mae_decoder() -> None:
    """P1.2.2: why adapting MAE lost to B5, and what the paper's decoder repaired.

    `mae_arms`: each one-seed arm's scene 100-shot fine-tune minus B5 on the selection set, with its image-bootstrap
    95% interval, transcribed from P1.2.2.md's arms table (the per-arm summaries in P1.2.2/select/*/summary.json carry
    the point reads but not the intervals). `mae_blocks`: scene linear and kNN, adapted minus B5 read at the same block,
    on val, 5 seeds; the small decoder is P1.2.1's walk, the large one P1.2.2's confirmation. Source: P1.2's
    artifacts/tuned_probe/reports/P1.2.2/blocks_dec512.json (`cells[...].small_decoder_same_layer_delta`,
    `.same_layer_delta`).
    """
    arms = (
        ("P1.2.1's recipe (lr 1e-4)", "small", -0.067, -0.099, -0.038),
        ("lr ⅓×", "small", -0.059, -0.090, -0.030),
        ("lr 3×", "small", -0.092, -0.127, -0.057),
        ("warmup", "small", -0.063, -0.094, -0.033),
        ("protections", "small", -0.045, -0.072, -0.019),
        ("paper's decoder", "large", -0.014, -0.039, 0.010),
        ("paper's decoder + protections", "large", -0.007, -0.029, 0.015),
    )
    write("mae_arms", [{"arm": a, "decoder": d, "delta": v, "lo": lo, "hi": hi} for a, d, v, lo, hi in arms])
    cells = tuned("P1.2.2/blocks_dec512.json")["cells"]
    layers = [f"block{i:02d}" for i in range(4, 13)] + ["output"]
    rows = []
    for rung in ("linear", "knn"):
        c = cells[f"scene|{rung}"]
        for key, dec in (
            ("small_decoder_same_layer_delta", "64-d × 2 (P1.2.1)"),
            ("same_layer_delta", "512-d × 8 + protections (P1.2.2)"),
        ):
            for layer in layers:
                label = "out" if layer == "output" else str(int(layer[5:]))
                rows.append({"rung": rung, "decoder": dec, "layer": label, **bounds(c[key][layer])})
    write("mae_blocks", rows, places=5)


F3_DRIVES = (
    ("mae_je", "MAE-init JE, protected", "gentle"),
    ("dino_simsiam", "DINO-init SimSiam, 3e-5", "gentle"),
    ("dino_simsiam_p9e-5", "DINO-init SimSiam, 9e-5", "plastic"),
    ("mae_je_np", "MAE-init JE, unprotected", "plastic"),
    ("dino_simsiam_np", "DINO-init SimSiam, unprotected", "plastic"),
)


def f3() -> None:
    """P1.2.5 Part F3: adapt once or keep learning, on scene, for P1.2.5's five drives.

    Three reads per drive, each "kept learning minus frozen earlier" in points: night linear and night 10-shot (kept
    learning from step 846, before night, to the end; window `tracking`), and pooled kNN (kept learning from step 423
    to the end; window `early_freeze`). `bh05` marks the reads that survive Benjamini-Hochberg at 5% in the F3 family.
    Sources, in P1.2's artifacts/tuned_probe/reports/P1.2.5/: partF3_windows.json (`drives.<drive>.scene.<rung>.
    <window>`) and fdr_check.json (`families.F3.reads`, which lists every read with p < 0.10).
    """
    win = tuned("P1.2.5/partF3_windows.json")["drives"]
    kept = {r["id"]: r["bh05"] for r in tuned("P1.2.5/fdr_check.json")["families"]["F3"]["reads"]}
    rows = []
    for drive, label, kind in F3_DRIVES:
        for rung, window, read in (
            ("linear", "tracking", "night · linear"),
            ("ft10", "tracking", "night · 10-shot"),
            ("knn", "early_freeze", "all frames · kNN"),
        ):
            d = win[drive]["scene"][rung][window]
            survives = kept.get(f"{drive}|scene|{rung}|{window}", False)
            rows.append({"drive": label, "kind": kind, "read": read, **bounds(d), "bh05": survives})
    write("f3", rows, places=5)


def floors() -> None:
    """P1.2.5: pooled val reads (scene, linear and kNN) of the frozen floors and the adapted walk ends (5-seed mean).

    Frozen floors at their output and at their best layer, chosen out of sample by cross-fit on val; the adapted arms at
    their output, as the gates read them. Linear, from P1.2's artifacts/tuned_probe/: the floors at their best layer
    from tuned_probe.json (`layers.floors`, 200 splits), at their output from reports/P1.2.5/layer_floors_val.json; an
    adapted end is its frozen start plus its gate's gain (reports/P1.2.5/adaptation_report.json, partG.json). kNN:
    P1.2.5/layer_floors_val.json `floors` (one split) and P1.2.5/ladder/<arm>/summary.json.
    """
    knn = load("P1.2.5/layer_floors_val.json")["floors"]["scene|knn"]["floors"]
    linear = tuned("P1.2.5/layer_floors_val.json")["floors"]["scene|linear"]["floors"]
    best = tuned()["layers"]["floors"]
    rows = []
    for key, name in (("b5", "MAE (B5)"), ("dino", "DINO"), ("student", "DINO's student"), ("sup", "supervised ViT-B")):
        rows.append(
            {
                "encoder": FLOOR_NAMES[name],
                "kind": "frozen",
                "scene_linear": linear[key]["output"],
                "scene_knn": knn[key]["output"],
                "scene_linear_best": best[name]["scene"]["crossfit"] / 100,
                "scene_knn_best": knn[key]["crossfit"],
            }
        )
    for label, rel, arm in CURVE_ARMS:
        gain = tuned(rel)["arms"][arm]["gate_contrasts"]["scene"]["linear"]["delta"]
        enc = load(f"P1.2.5/ladder/{arm}/summary.json")["encoders"]
        rows.append(
            {
                "encoder": label,
                "kind": "adapted",
                "scene_linear": linear["b5" if arm == "mae_je" else "dino"]["output"] + gain,
                "scene_knn": float(np.mean([enc[f"walk_s{i}_end"]["bacc"]["scene|knn"] for i in range(5)])),
            }
        )
    write("floors", rows, places=5)


# --- P1.3 ---------------------------------------------------------------------------------------------------------

P13_ARMS = {
    "dino_simsiam": "DINO-init SimSiam",
    "mae_je": "MAE-init JE",
    "dino_dino": "DINO-init DINO",
    "mae": "MAE",
}


def video_streams() -> None:
    """P1.3.0: how long each video stream can run without repeating a frame, against P1.3's target and P1.2's pass.

    Source: P1.3.0/stream_capacity.json, at 5 frames per second, one clip per batch and P1.2.5-sized reservations.
    """
    names = {
        "fleet_day": "A day in one city",
        "fleet_day_reversed": "The same day, reversed",
        "fleet_day_uneven": "The same day, uneven stays",
        "weather_by_day": "Weather, by day then by night",
        "weather_by_weather": "Weather by weather",
        "place_nyc_bay": "New York, then the Bay Area",
    }
    caps = json.loads(art("P1.3.0/stream_capacity.json").read_text())
    kept = {
        r["path"]: r["frames"] for r in caps if (r["fps"], r["clips_per_batch"], r["reservation"]) == (5, 1, "today")
    }
    rows = [{"stream": label, "frames": kept[path]} for path, label in names.items()]
    write("video_streams", [*rows, {"target": 512_000, "one_pass": FRAMES["end"]}])


def detectable() -> None:
    """P1.3.0: the smallest effect the referee's linear rung detects at five seeds, all val frames, and the one seen.

    `mdd_pts` and `seen_pts` are read as P1.3 reads: 25 probe fits averaged, at each encoder's own C
    (P1.3.0/resolution_tuned.json). `mdd_one_fit` is the resolution of one fit at C = 1
    (P1.3.0/resolution_baseline.json); its effects are left out, since that C also credits an encoder for being easier
    to fit. Count-once test, two-sided 5%, 80% power, on P1.2.5's and P1.1.4's drives.
    """
    own = load("P1.3.0/resolution_tuned.json")["arms"]
    one = load("P1.3.0/resolution_baseline.json")["arms"]
    rows = []
    for contrast in ("gain", "walk_minus_iid"):
        for arm, label in P13_ARMS.items():
            for task, key in GATE_TASKS:
                cell = f"{contrast}|{key}|linear|pooled"
                rows.append(
                    {
                        "contrast": contrast,
                        "arm": label,
                        "task": task,
                        "mdd_pts": own[arm][cell]["mdd_at_seeds"]["5"],
                        "seen_pts": own[arm][cell]["delta"],
                        "mdd_one_fit": 100 * one[arm]["referee"][cell]["at"]["5"]["mdd"],
                    }
                )
    write("detectable", rows)


def long_drive() -> None:
    """P1.3.0's three drives at the target horizon: the encoder's RankMe along them, and what the referee reads.

    `long_rank`: the mean of the readings within 100 steps (P1.3.0/smoke_rankme.json, `long_drives`). `long_reads`: on
    scene, the change from the shared start in points, for DINO-init SimSiam's walk and its shuffled twin, with the 95%
    margin over the test frames (P1.3.0/smoke_twin.json; the linear rung at each encoder's own C). One drive per order.
    """
    names = {
        "walk": f"{P13_ARMS['dino_simsiam']}, walk",
        "shuffled twin": f"{P13_ARMS['dino_simsiam']}, shuffled",
        "DINO": f"{P13_ARMS['dino_dino']}, walk",
    }
    drives = load("P1.3.0/smoke_rankme.json")["long_drives"]
    write(
        "long_rank",
        [
            {"drive": label, "step": int(step), "rankme": v}
            for key, label in names.items()
            for step, v in drives[key]["encoder"].items()
        ],
    )
    rungs = {"knn": "kNN", "linear": "linear probe", "ft10": "10-shot fine-tune", "ft100": "100-shot fine-tune"}
    orders = {"walk": names["walk"], "shuffled": names["shuffled twin"]}
    write(
        "long_reads",
        [
            {
                "drive": orders[r["order"]],
                "rung": rungs[r["rung"]],
                "checkpoint": r["checkpoint"],
                "change": r["change"],
                "margin": r["margin_95_frames"],
            }
            for r in load("P1.3.0/smoke_twin.json")["rows"]
            if r["task"] == "scene" and r["rung"] in rungs
        ],
    )


def one_pass_rank() -> None:
    """The encoder's RankMe over P1.2.5's one-pass drives of DINO-init SimSiam, mean and range over seeds.

    Source: P1.3.0/smoke_rankme.json `one_pass`.
    """
    t = load("P1.3.0/smoke_rankme.json")["one_pass"]
    rows = []
    for key, e in t["drives"].items():
        if not key.startswith("P1.2.5"):
            continue
        for step, mean, lo, hi in zip(t["steps"], e["mean"], e["min"], e["max"], strict=True):
            rows.append({"drive": key, "seeds": e["seeds"], "step": step, "rankme": mean, "lo": lo, "hi": hi})
    write("one_pass_rank", rows)


def drive_cost() -> None:
    """P1.3.0's cost model: hours per 500,000-frame drive, training and health readings (batch 32, no memory saver).

    Source: P1.3.0/cost_model.json (`steps` for the training, `drives` for the readings).
    """
    names = {"mae": P13_ARMS["mae"], "simsiam_dino": P13_ARMS["dino_simsiam"], "dino": P13_ARMS["dino_dino"]}
    sizes = {"224": "224 px", "224x400": "224 × 400", "384": "384 px"}
    kept = {
        (d["arm"], d["size"]): d
        for d in load("P1.3.0/cost_model.json")["drives"]
        if d["batch"] == 32 and d["saver"] == "none"
    }
    steps = {
        (s["arm"], s["size"]): s["batches"]["32"]["step_s"]
        for s in load("P1.3.0/cost_model.json")["steps"]
        if s["saver"] == "none"
    }
    rows = []
    for size, size_label in sizes.items():
        for arm, label in names.items():
            training = 500_000 / 32 * steps[arm, size] / 3600
            readings = kept[arm, size]["health_reads_h"]
            rows.append({"drive": f"{label}, {size_label}", "training": training, "readings": readings})
    write("drive_cost", rows)


if __name__ == "__main__":
    for fn in (
        status,
        audit_p11,
        coverage,
        fixed_probe,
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
        mae_decoder,
        f3,
        video_streams,
        detectable,
        long_drive,
        one_pass_rank,
        drive_cost,
    ):
        fn()
    OUT.write_text(
        "/* Generated by make_p1_data.py from the phase index, the audits, the run artifacts and substudy docs; "
        "do not edit. */\n"
        f"window.DeckData = {json.dumps(TABLES, separators=(',', ':'))};\n"
    )
    print(f"wrote {OUT}")
