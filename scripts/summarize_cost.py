r"""P1.3.0's cost model, the summary: from the measured cells to the cost of a drive, a read and a checkpoint.

``summary <cells>`` writes ``cost_summary.json`` and ``cost_table.txt`` beside the folder of cells
(``scripts/measure_cost.py`` writes those). ``both_cards <cells>`` compares one cell alone and beside a busy second
card, and writes ``both_cards.json`` and ``cards``, the number of cards the launcher may measure on at once.

Measured and scaled numbers are kept apart. A scaled one, such as the hours of a 0.5M-frame drive, is
``{"value": ..., "scaled_from": "..."}`` in the JSON and carries a ``~`` in the table.
"""

from __future__ import annotations

import sys
from statistics import fmean
from typing import Any

from cafl4ds.cost import Cells
from cafl4ds.jsonio import dumps_valid

DRIVE_FRAMES = 500_000
FRAMES_PER_HEALTH_READ = 800  # P1.2's and P1.3.0's drives: every 25 steps of 32 frames
DRIVE_WORKERS = 8  # the stream's default (configs/stream/video.yaml)
READ_DRAWS = (3, 40)
GATE_FINE_TUNES = 4  # per label draw: two tasks at 10 and at 100 labels per class
QUIET_CORES = 2.0  # a cell measured while the rest of the machine used more cores than this is flagged
FULL_SPEED = 0.9  # a batch runs at full speed if it reaches this share of the best frames/s of its row
SLOWDOWN = 1.03  # the second card may run if it slows a step by no more than this
GB = 1e9
Results = dict[str, dict[str, Any]]


def scaled(value: float, source: str) -> dict[str, Any]:
    """A number that was not measured but worked out, with where it comes from."""
    return {"value": value, "scaled_from": source}


def _size(result: dict[str, Any]) -> str:
    height, width = result["size"]
    return str(height) if height == width else f"{height}x{width}"


def _ok(results: Results, kind: str) -> list[dict[str, Any]]:
    return [{**r, "cell": n} for n, r in results.items() if r.get("kind") == kind and r["status"] == "ok"]


def _grid(results: Results) -> dict[tuple[str, str, str], list[dict[str, Any]]]:
    """The timed and the fitted batches of every arm, input size and saver; the two-card test's repeats left out."""
    out: dict[tuple[str, str, str], list[dict[str, Any]]] = {}
    for name, r in results.items():
        if r.get("kind") not in ("compute", "fit"):
            continue
        key = (r["arm"], _size(r), r["saver"])
        if name == f"{r['kind']}_{'_'.join(key)}_b{r['batch']}":
            out.setdefault(key, []).append(r)
    return out


def steps(results: Results) -> list[dict[str, Any]]:
    """Per arm, input size and saver: the timed batches and the largest batch that fits.

    Close to the limit the allocator has to wait for memory, and a batch can run at a fraction of the speed of a smaller
    one. So the largest batch at full speed stands beside the largest that ran.
    """
    rows = []
    for (arm, size, saver), cells in _grid(results).items():
        timed = sorted((r for r in cells if r["kind"] == "compute" and r["status"] == "ok"), key=lambda r: r["batch"])
        rates = {r["batch"]: r["frames_per_s"] for r in cells if r["status"] == "ok"}
        fast = [b for b, rate in rates.items() if rate >= FULL_SPEED * max(rates.values())]
        fails = [r["batch"] for r in cells if r["status"] == "out_of_memory"]
        rows.append(
            {
                "arm": arm,
                "size": size,
                "saver": saver,
                "batches": {
                    str(r["batch"]): {
                        "step_s": r["step_s"],
                        "first_step_s": r["warmup_steps_s"][0] if r["warmup_steps_s"] else None,
                        "free_running_step_s": r.get("free_running_step_s"),
                        "frames_per_s": r["frames_per_s"],
                        "peak_gb": r["memory"]["peak"] / GB if r.get("memory") else None,
                        "phases_s": r.get("phases_s"),
                        "cpu_fallbacks": r.get("cpu_fallbacks"),
                        "other_cores": r["host"]["other_cores"],
                    }
                    for r in timed
                },
                "searched": any(r["kind"] == "fit" for r in cells),
                "largest_batch_that_ran": max(rates, default=None),
                "frames_per_s_there": rates[max(rates)] if rates else None,
                "largest_batch_at_full_speed": max(fast, default=None),
                "smallest_batch_that_did_not_fit": min(fails, default=None),
            }
        )
    order = {name: i for i, name in enumerate(("simsiam_dino", "simsiam_mae", "dino", "mae"))}
    savers = {name: i for i, name in enumerate(("none", "checkpoint", "bf16"))}
    return sorted(rows, key=lambda r: (order.get(r["arm"], 9), r["arm"], r["size"], savers.get(r["saver"], 9)))


def drives(rows: list[dict[str, Any]], results: Results) -> list[dict[str, Any]]:
    """A 0.5M-frame drive per arm, input size, saver and timed batch, in hours: its training and its health reads."""
    reads = {(_size(r), r["arm"]): r["health_read_s"]["mean"] for r in _ok(results, "feed") if r["health_read_s"]["n"]}
    out = []
    for row in rows:
        for batch, cell in row["batches"].items():
            n_steps = DRIVE_FRAMES // int(batch)
            read_from = next(
                (k for k in ((row["size"], row["arm"]), (row["size"], "simsiam_dino")) if k in reads), None
            )
            n_reads = DRIVE_FRAMES // FRAMES_PER_HEALTH_READ
            out.append(
                {
                    "arm": row["arm"],
                    "size": row["size"],
                    "saver": row["saver"],
                    "batch": int(batch),
                    "training_h": scaled(
                        n_steps * cell["step_s"]["mean"] / 3600, f"{n_steps} steps at the mean of the timed ones"
                    ),
                    "health_reads_h": None
                    if read_from is None
                    else scaled(
                        n_reads * reads[read_from] / 3600,
                        f"{n_reads} reads, one per {FRAMES_PER_HEALTH_READ} frames, timed on {read_from[1]}",
                    ),
                }
            )
    return out


def data(results: Results) -> list[dict[str, Any]]:
    """The stream's rate alone, per input size, batch rule and worker count."""
    keep = ("rule", "workers", "batch", "frames_per_s", "cpu_ms_per_frame", "first_batch_s", "planning_s")
    rows = [
        {"size": _size(r), **{k: r[k] for k in keep}, "other_cores": r["host"]["other_cores"]}
        for r in _ok(results, "data")
    ]
    return sorted(rows, key=lambda r: (r["size"], r["rule"], r["workers"]))


def feeds(results: Results) -> list[dict[str, Any]]:
    """The stream feeding a drive: the wait against the step, and the step against the same step without a stream."""
    rows = []
    for r in _ok(results, "feed"):
        alone = results.get(f"compute_{r['arm']}_{_size(r)}_{r['saver']}_b{r['batch']}")
        rows.append(
            {
                "arm": r["arm"],
                "size": _size(r),
                "saver": r["saver"],
                "rule": r["rule"],
                "batch": r["batch"],
                "workers": r["workers"],
                "wait_s": r["late_wait_s"],
                "step_s": r["step_s"],
                "wait_share": r["late_wait_s"]["mean"] / (r["late_wait_s"]["mean"] + r["step_s"]["mean"]),
                "step_without_stream_s": alone["step_s"] if alone and alone["status"] == "ok" else None,
                "health_read_s": r["health_read_s"],
                "canary_frames": r["canary_frames"],
                "other_cores": r["host"]["other_cores"],
            }
        )
    return sorted(rows, key=lambda r: (r["arm"], r["size"], r["batch"], r["rule"]))


def limits(rows: list[dict[str, Any]], stream: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """What limits a drive, per timed step and batch rule: the frames/s it trains against those the stream delivers.

    The stream's rate is the one measured alone, in batches of 32 frames, with the drives' own number of workers.
    """
    delivered = {(d["size"], d["rule"]): d["frames_per_s"] for d in stream if d["workers"] == DRIVE_WORKERS}
    return [
        {
            "arm": row["arm"],
            "size": row["size"],
            "saver": row["saver"],
            "batch": int(batch),
            "rule": rule,
            "trains_frames_per_s": cell["frames_per_s"],
            "stream_frames_per_s": rate,
            "limited_by": "data" if rate < cell["frames_per_s"] else "compute",
        }
        for row in rows
        for batch, cell in row["batches"].items()
        for (size, rule), rate in sorted(delivered.items())
        if size == row["size"]
    ]


def read_cost(result: dict[str, Any]) -> dict[str, Any]:
    """One encoder's ladder: the fixed part as timed, and the fine-tunes scaled to the draw counts.

    The first fine-tune of a process may also warm the device up, so it is left out of the average and reported beside.
    """
    calls = result["calls"]
    tunes = [c for c in calls if c["call"].startswith("fine_tune")]
    by_call = {
        name: [c["seconds"] for c in calls if c["call"] == name]
        for name in ("build_pool", "load_encoder", "_frozen_features", "frozen_reads")
    }
    fixed = sum(sum(v) for k, v in by_call.items() if k != "build_pool")
    later: dict[int, list[float]] = {}  # by query size, which is what tells the tasks' costs apart
    for c in tunes[1:]:
        later.setdefault(c["query_images"], []).append(c["seconds"])
    per_tune = fmean(fmean(v) for v in later.values()) if later else None
    source = f"{max(0, len(tunes) - 1)} fine-tunes on tasks of {sorted(later)} query frames"
    return {
        "size": _size(result),
        "pool_s": sum(by_call["build_pool"]),
        "load_s": sum(by_call["load_encoder"]),
        "features_s": sum(by_call["_frozen_features"]),
        "frozen_fits": len(by_call["frozen_reads"]),
        "frozen_fits_s": sum(by_call["frozen_reads"]),
        "first_fine_tune_s": tunes[0]["seconds"] if tunes else None,
        "fine_tune_s": per_tune,
        "fine_tunes_timed": len(tunes),
        "per_encoder_min": {
            str(d): scaled((fixed + d * GATE_FINE_TUNES * per_tune) / 60, f"the fixed part and {source}")
            for d in READ_DRAWS
        }
        if per_tune is not None
        else None,
        "other_cores": result["host"]["other_cores"],
    }


def linear_check(result: dict[str, Any]) -> dict[str, Any]:
    """Whether every label draw costs the same: the later half of the draws against the earlier (the first left out)."""
    seconds = [c["seconds"] for c in result["calls"] if c["call"].startswith("fine_tune")][1:]
    half = len(seconds) // 2
    early, late = fmean(seconds[:half]), fmean(seconds[-half:])
    return {
        "draws": len(seconds) + 1,
        "seconds": seconds,
        "late_over_early": late / early,
        "largest_departure": max(abs(s / fmean(seconds) - 1) for s in seconds),
    }


def both_cards(results: Results, cell: str = "compute_simsiam_dino_224_none") -> dict[str, Any]:
    """The same cell alone, beside a busy second card, and alone again: may both cards measure at once?

    Only if the second card was measuring for as long as the cell beside it ran, the two runs alone agree (or nothing
    can be said about a difference of a few percent), and the run beside is no slower than the faster of them allows.
    """
    runs = {tag: results.get(f"{cell}_{tag}_b32", {}) for tag in ("alone1", "beside", "alone2")}
    step = {tag: r.get("step_s", {}).get("mean") for tag, r in runs.items()}
    if any(v is None for v in step.values()):
        return {"step_s": step, "cards": 1, "why": "a run is missing"}
    beside = runs["beside"]
    others = [r for n, r in results.items() if n.startswith(f"{cell}_other_card") and r["status"] == "ok"]
    busy = any(r["started"] <= beside["started"] and r["finished"] >= beside["finished"] for r in others)
    fastest, slowest = sorted((step["alone1"], step["alone2"]))
    out = {"step_s": step, "slowdown": step["beside"] / fastest, "alone_differ_by": slowest / fastest - 1}
    if not busy:
        return {**out, "cards": 1, "why": "the second card was not busy throughout"}
    if slowest > SLOWDOWN * fastest:
        return {**out, "cards": 1, "why": "the two runs alone disagree"}
    if out["slowdown"] > SLOWDOWN:
        return {**out, "cards": 1, "why": "a busy second card slows the step"}
    return {**out, "cards": 2, "why": "a busy second card does not slow the step"}


def summarize(results: Results) -> dict[str, Any]:
    """Everything the cells say, measured numbers and scaled ones."""
    rows, stream = steps(results), data(results)
    reads = [r for r in _ok(results, "read") if not r["cell"].endswith("_linear")]
    linear = [linear_check(r) for r in _ok(results, "read") if r["cell"].endswith("_linear")]
    timed = {n: r["host"]["other_cores"] for n, r in results.items() if r["status"] == "ok" and "host" in r}
    commits = sorted({str(r["about"]["git_sha"]) for r in results.values() if "about" in r})
    return {
        "commits": commits,
        "notes": sorted({r["about"]["note"] for r in results.values() if r.get("about", {}).get("note")}),
        "steps": rows,
        "drives": drives(rows, results),
        "data": stream,
        "limits": limits(rows, stream),
        "feeds": feeds(results),
        "reads": [read_cost(r) for r in sorted(reads, key=_size)],
        "read_linear": linear[0] if linear else None,
        "storage": {r["arm"]: {k: r[k] for k in ("model", "full_state")} for r in _ok(results, "storage")},
        "both_cards": both_cards(results),
        "busy_cells": {n: c for n, c in sorted(timed.items()) if c > QUIET_CORES},
        "out_of_memory": sorted(n for n, r in results.items() if r["status"] == "out_of_memory"),
    }


def _columns(header: list[str], rows: list[list[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in [header, *rows]) for i in range(len(header))]
    lines = ["  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip() for r in [header, *rows]]
    return [lines[0], "  ".join("-" * w for w in widths), *lines[1:]]


def _n(value: Any, form: str = ".2f") -> str:  # noqa: ANN401 — a number, a scaled one, or none
    if isinstance(value, dict) and "scaled_from" in value:
        return f"~{value['value']:{form}}"
    return "-" if value is None else f"{value:{form}}"


def table(summary: dict[str, Any]) -> str:
    """The summary as fixed-width text."""
    out = ["P1.3.0 cost model.  ~ marks a number that was scaled, not measured.  Step times: mean [p10-p90] seconds."]
    out += [f"NOTE: {note}" for note in summary["notes"]]
    if summary["busy_cells"]:
        out.append(
            f"{len(summary['busy_cells'])} cells ran while the rest of the machine used over {QUIET_CORES:g} cores."
        )

    out += ["", "TRAINING STEP"]
    batches = sorted({int(b) for r in summary["steps"] for b in r["batches"]})
    header = ["arm", "input", "saver"]
    for b in batches:
        header += [f"step b{b}", f"frames/s b{b}", f"peak GB b{b}"]
    rows = []
    for r in summary["steps"]:
        line = [r["arm"], r["size"], r["saver"]]
        for b in batches:
            c = r["batches"].get(str(b))
            line += (
                [f"{c['step_s']['mean']:.2f} [{c['step_s']['p10']:.2f}-{c['step_s']['p90']:.2f}]"]
                + [_n(c["frames_per_s"], ".0f"), _n(c["peak_gb"], ".1f")]
                if c
                else ["-"] * 3
            )
        open_end = ">=" if r["searched"] and r["smallest_batch_that_did_not_fit"] is None else ""  # nothing failed
        line += [_n(r["largest_batch_at_full_speed"], "d"), open_end + _n(r["largest_batch_that_ran"], "d")]
        rows.append([*line, _n(r["frames_per_s_there"], ".0f"), _n(r["smallest_batch_that_did_not_fit"], "d")])
    out += _columns(
        [*header, "largest at full speed", "largest that ran", "frames/s there", "smallest too large"], rows
    )

    out += ["", "WHERE A STEP GOES (seconds per phase, the device waited for between phases)"]
    phases = [
        [r["arm"], r["size"], r["saver"], b, *(_n(v, ".3f") for v in c["phases_s"].values())]
        + [_n(c["first_step_s"], ".2f"), _n(c["step_s"]["mean"], ".2f"), _n(c["free_running_step_s"], ".2f")]
        for r in summary["steps"]
        for b, c in r["batches"].items()
        if c["phases_s"]
    ]
    out += _columns(
        [
            "arm",
            "input",
            "saver",
            "batch",
            "load",
            "augment",
            "forward",
            "backward",
            "update",
            "first step",
            "later steps",
            "no waiting",
        ],
        phases,
    )

    out += ["", f"A DRIVE OF {DRIVE_FRAMES:,} FRAMES (hours on one card)"]
    out += _columns(
        ["arm", "input", "saver", "batch", "training", "health reads"],
        [
            [
                d["arm"],
                d["size"],
                d["saver"],
                str(d["batch"]),
                _n(d["training_h"], ".1f"),
                _n(d["health_reads_h"], ".1f"),
            ]
            for d in summary["drives"]
        ],
    )

    out += ["", "THE VIDEO STREAM ALONE"]
    out += _columns(
        ["input", "batch rule", "workers", "frames/s", "CPU ms/frame"],
        [
            [d["size"], d["rule"], str(d["workers"]), _n(d["frames_per_s"], ".0f"), _n(d["cpu_ms_per_frame"], ".1f")]
            for d in summary["data"]
        ],
    )

    slow = [r for r in summary["limits"] if r["limited_by"] == "data"]
    out += ["", f"WHERE DATA LIMITS A DRIVE, at {DRIVE_WORKERS} workers: {len(slow)} of {len(summary['limits'])} cases"]
    out += _columns(
        ["arm", "input", "saver", "batch", "batch rule", "trains frames/s", "stream frames/s"],
        [
            [r["arm"], r["size"], r["saver"], str(r["batch"]), r["rule"]]
            + [_n(r["trains_frames_per_s"], ".0f"), _n(r["stream_frames_per_s"], ".0f")]
            for r in slow
        ],
    )

    out += ["", "THE VIDEO STREAM FEEDING A DRIVE (seconds per step; the wait over the later half of the steps)"]
    out += _columns(
        ["arm", "input", "batch", "batch rule", "wait", "step", "step without stream", "wait share", "health read"],
        [
            [f["arm"], f["size"], str(f["batch"]), f["rule"], _n(f["wait_s"]["mean"], ".3f"), _n(f["step_s"]["mean"])]
            + [_n((f["step_without_stream_s"] or {}).get("mean")), f"{100 * f['wait_share']:.0f}%"]
            + [_n(f["health_read_s"].get("mean"), ".1f")]
            for f in summary["feeds"]
        ],
    )

    out += ["", "THE LADDER, PER ENCODER (seconds; minutes at a draw count, two tasks at 10 and 100 labels per class)"]
    out += _columns(
        ["input", "load", "features", "frozen fits", "one fine-tune", *(f"min at {d} draws" for d in READ_DRAWS)],
        [
            [r["size"], _n(r["load_s"], ".1f"), _n(r["features_s"], ".1f"), _n(r["frozen_fits_s"], ".1f")]
            + [_n(r["fine_tune_s"], ".1f")]
            + [_n((r["per_encoder_min"] or {}).get(str(d)), ".1f") for d in READ_DRAWS]
            for r in summary["reads"]
        ],
    )
    if summary["read_linear"]:
        check = summary["read_linear"]
        out.append(
            f"{check['draws']} draws in a row: the later half took {check['late_over_early']:.3f} of the earlier."
        )

    out += ["", "STORAGE PER CHECKPOINT (GB, and seconds to save and to delete it on the share)"]
    out += _columns(
        ["arm", "model only", "save", "delete", "with optimizer state", "save", "delete"],
        [
            [arm]
            + [
                _n(value, form)
                for kind in ("model", "full_state")
                for value, form in (
                    (s[kind]["bytes"] / GB, ".2f"),
                    (s[kind]["seconds"], ".1f"),
                    (s[kind]["delete_s"], ".1f"),
                )
            ]
            for arm, s in summary["storage"].items()
        ],
    )
    return "\n".join(out) + "\n"


def main(mode: str, folder: str) -> None:
    """Write the summary, or the two-card verdict, beside the folder of cells."""
    cells = Cells(folder)
    out = cells.folder.parent
    results = cells.results()
    if mode == "both_cards":
        verdict = both_cards(results)
        (out / "both_cards.json").write_text(dumps_valid(verdict), encoding="utf-8")
        (out / "cards").write_text(str(verdict["cards"]), encoding="utf-8")
        print(verdict)
        return
    if mode != "summary":
        raise SystemExit(f"mode must be summary or both_cards; got {mode!r}.")
    summary = summarize(results)
    (out / "cost_summary.json").write_text(dumps_valid(summary), encoding="utf-8")
    (out / "cost_table.txt").write_text(table(summary), encoding="utf-8")
    print(table(summary))


if __name__ == "__main__":
    main(*sys.argv[1:3])
