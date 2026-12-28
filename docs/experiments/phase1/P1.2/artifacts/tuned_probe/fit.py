"""P1.2, tuned probe — step 2 (CPU): every linear rung P1.2 read, re-read by P1.3.1's rule from the saved features.

The rule and the probe are the reader's own (``adaptation.choose_strength``, ``adaptation.linear_correctness``). A cell
is one encoder, task and readout or layer. Per cell it saves the 25 probe fits at the chosen C (correct or not, per
query frame), the choice, and the C = 1 read of fit seed 0, which must reproduce the recorded one (``check.py``). At the
output, on the two gate tasks, it saves C = 1 for all 25 fits too: that separates averaging the fits from tuning C.

Resumable: a job is one encoder and readout, and writes one file. Usage: fit.py <workers> [readings.txt] [options]
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from names import feature_of, fit_files, spec_id  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from cafl4ds import adaptation  # noqa: E402

MAIN = Path(os.environ.get("MAIN", "/home/mauricio/projects/cafl4ds"))
OUT = MAIN / "outputs/p12tuned"
GATE = ("scene", "presence_cell:traffic light")
SEEDS = list(range(25))
RULE = adaptation.StrengthRule()
POOLS: dict[str, dict[str, np.ndarray]] = {}  # loaded before the fork, shared by the workers


def job(pool: str, key: str, feature: str, tasks: list[str], path: str) -> tuple[str, float]:
    """Every missing task of one encoder and readout."""
    start = time.time()
    x = np.load(OUT / "features" / pool / key / f"{feature}.npy")
    frames, target = POOLS[pool], Path(path)
    done: dict[str, np.ndarray] = {}
    for task in tasks:
        y, query = frames[f"labels|{task}"], frames[f"query|{task}"]
        fits = [frames[f"sub{s}|{task}"] for s in SEEDS]
        choice = adaptation.choose_strength(x, y, fits, SEEDS, RULE)

        def read(seeds: list[int], c: float, y=y, query=query, fits=fits) -> np.ndarray:
            return np.packbits(
                np.stack([adaptation.linear_correctness(x, y, fits[s], query, c) for s in seeds]).astype(bool), axis=1
            )

        every = task in GATE and feature in ("mean", "embed")
        done[f"tuned|{task}"] = read(SEEDS, choice["C"])
        done[f"fixed|{task}"] = read(SEEDS if every else SEEDS[:1], 1.0)
        done[f"C|{task}"] = np.array(choice["C"])
        done[f"cv|{task}"] = np.array(choice["cv"])
        done[f"n|{task}"] = np.array(query.size)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **done)
    tmp.replace(target)
    return f"{pool}/{key}/{feature}", time.time() - start


def linear_reads(where: str) -> list[tuple[str, dict, str | None, list[str]]]:
    """Per encoder of a reading: its name in the features, its spec, the readout, and the linear rungs read."""
    config = OmegaConf.load(MAIN / where / ".hydra" / "config.yaml")
    if (MAIN / where / "screen.json").is_file():  # a task screen: its one encoder, one linear read per task
        screen = json.loads((MAIN / where / "screen.json").read_text())
        encoders = {screen["encoder"]["name"]: (screen["encoder"], [f"{t}|linear" for t in screen["tasks"]])}
        readout = screen.get("readout")
    else:
        summary = json.loads((MAIN / where / "summary.json").read_text())
        encoders = {n: (e["spec"], list(e["bacc"])) for n, e in summary["encoders"].items()}
        readout = summary.get("readout")
    linear = {n: (s, [r for r in rungs if r.split("|")[1].startswith("linear")]) for n, (s, rungs) in encoders.items()}
    return [(spec_id(spec, config), spec, readout, rungs) for spec, rungs in linear.values()]


def cells(readings: list[tuple[str, str]], tasks_only: list[str] | None) -> list[tuple]:
    """The jobs still to do, in the readings' order (floors and drive ends first), each cell once."""
    wanted: dict[tuple[str, str, str], list[str]] = {}
    for where, pool in readings:
        if not (OUT / "pools" / f"{pool}.npz").is_file():
            continue
        if pool not in POOLS:
            POOLS[pool] = dict(np.load(OUT / "pools" / f"{pool}.npz"))
        for key, spec, readout, rungs in linear_reads(where):
            for rung in rungs:
                task, _, probe = rung.partition("|")
                if (tasks_only and task not in tasks_only) or f"labels|{task}" not in POOLS[pool]:
                    continue
                group = wanted.setdefault((pool, key, feature_of(probe, spec, key, readout)), [])
                if task not in group:
                    group.append(task)
    jobs = []
    for (pool, key, feature), tasks in wanted.items():
        if not (OUT / "features" / pool / key / f"{feature}.npy").is_file():
            continue
        files = fit_files(OUT, pool, key, feature)
        have = {name for file in files for name in np.load(file).files}
        path = OUT / ("fits_more" if files else "fits") / pool / key / f"{feature}.npz"
        todo = [t for t in tasks if f"tuned|{t}" not in have]
        if todo:
            if path.is_file():
                raise FileExistsError(f"{path} is already written; a third round of tasks needs its own folder.")
            jobs.append((pool, key, feature, todo, str(path)))
    return sorted(jobs, key=lambda j: "__step" in j[1])


def main() -> None:
    """Fit until no job is left (``--follow``: until the extraction says it is done, too)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("workers", type=int)
    parser.add_argument("readings", nargs="?", default=str(OUT / "readings.txt"))
    parser.add_argument("--tasks", nargs="*", default=None)
    parser.add_argument("--ends-only", action="store_true", help="floors and drive ends, no mid-drive checkpoint")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--follow", default=None, help="the extraction's log: wait for more features until it is done")
    args = parser.parse_args()
    lines = [ln.split() for ln in Path(args.readings).read_text().splitlines() if ln.strip() and ln[0] != "#"]
    readings = [(where, pool) for where, pool in lines]
    total, start = 0, time.time()
    while True:
        finished = args.follow is None or "EXTRACT_DONE" in Path(args.follow).read_text(errors="ignore")
        jobs = [j for j in cells(readings, args.tasks) if not (args.ends_only and "__step" in j[1])][: args.limit]
        if args.follow:  # short passes, so that features that arrive meanwhile take their place in the readings' order
            finished, jobs = finished and len(jobs) <= 4 * args.workers, jobs[: 4 * args.workers]
        if jobs:
            with ProcessPoolExecutor(args.workers) as pool:  # forked here: the pools above are already in memory
                for future in as_completed([pool.submit(job, *j) for j in jobs]):
                    name, seconds = future.result()
                    total += 1
                    print(f"FIT {name} {seconds:.0f} s", flush=True)
        if finished or args.limit is not None:
            break
        if not jobs:
            time.sleep(30)
    print(f"FITS_DONE {total} jobs {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
