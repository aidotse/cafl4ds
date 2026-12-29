"""P1.1.3, item 5 — does the forgetting depend on how the linear probe is set? The task-A loss read again, at every C.

The runs score task A with one linear probe at C = 1, on 600 fit images and 600 query images. This reads the same saved
states three ways: at a C of each state's own (P1.3.1's rule, inside the fit images), at each of the rule's nine
candidates shared by all states, and with kNN, which has no C. The states are the pretrained start, post-A (one per
seed, shared by both arms) and post-B of the forgetting arm and of its replay twin, seeds 0-4. Two sets of images:

* ``own``: each run's own task-A images, rebuilt from its seed and checked against the fingerprint the run saved. One
  probe fit, as behind BWT. A C from a second cross-validation (ten folds, separate code) stands beside the rule's;
* ``new``: images no run ever loaded. 25 probe fits of 60 per class, drawn from a pool of 150 per class of Imagenette
  *train*, scored on 150 per class of Imagenette *val*, and averaged. The nine shared C use the first five fits.

Features are the encoder's normed output (``backbone``). Every number is in points of accuracy on ten balanced classes.

Run from the repo root (CPU; every step skips what is on disk)::

    R=docs/experiments/phase1/P1.1/artifacts/P1.1.3/forgetting_own_c.py
    .venv/bin/python $R extract                     # the features, ~20 min on 12 cores
    .venv/bin/python $R fit own                     # then: fit new. ``--seeds 0`` does one seed at a time
    .venv/bin/python $R report                      # writes forgetting_own_c.json
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"  # before numpy: one thread per worker

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402
from functools import cache  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from hydra.utils import instantiate  # noqa: E402
from omegaconf import DictConfig, OmegaConf  # noqa: E402
from scipy import stats  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[5]
sys.path[:0] = [str(REPO), str(HERE.parent / "P1.1.1")]

from canary_own_c import second_c  # noqa: E402

from cafl4ds import measurements, warmup  # noqa: E402
from cafl4ds.adaptation import StrengthRule, choose_strength  # noqa: E402
from cafl4ds.block_features import block_features  # noqa: E402
from cafl4ds.data.sources import ImagenetteSource  # noqa: E402
from scripts.read_forgetting_lenses import _harness, remap_mounts  # noqa: E402

RUN = "outputs/p113/forgetting/epochsb40_seed{}"
FILES = {"post_a": "mae_pc_forget_post_a", "forgetting": "mae_pc_forget_post_b", "twin": "mae_healthy_replay_r1_post_b"}
# the name each state's features carry on disk
STEMS = {"start": "start", "post_a": "post_a", "forgetting": "pc_b", "twin": "healthy_b"}
RULE = StrengthRule()
SEEDS = range(5)
N_FITS, PER_CLASS, CHUNK = 25, 60, 300


def same(x: torch.Tensor) -> torch.Tensor:
    """The features are already encoded."""
    return x


@cache
def run_config(seed: int) -> DictConfig:
    """One re-run's resolved config, with its data mounts mapped to this host's paths."""
    mounts = OmegaConf.load(REPO / "cafl4ds/configs/forgetting_lenses.yaml").mounts
    return remap_mounts(OmegaConf.load(Path(RUN.format(seed)) / ".hydra/config.yaml"), list(mounts))


@cache
def images(which: str) -> tuple[torch.Tensor, torch.Tensor]:
    """One image set with its labels: ``own<seed>`` (fit images first, then query), ``pool`` or ``test``."""
    if which.startswith("own"):
        seed, harness = int(which[3:]), _harness()
        split = harness._task_split(run_config(seed))
        saved = json.loads((Path(RUN.format(seed)) / "states/task_a_probe.json").read_text())
        if harness.task_a_fingerprint(split) != saved:
            raise ValueError(f"seed {seed}: the rebuilt task-A images are not the run's.")
        parts = [split["A"]["support"], split["A"]["query"]]
        return torch.cat([p.images for p in parts]), torch.cat([p.labels for p in parts])
    root = str(run_config(0).data.root)
    if which == "test":
        return ImagenetteSource(root, "val", 160, 150).load()
    x, y = ImagenetteSource(root, "train", 160, 410).load()  # the runs load the first 260 per class
    keep = torch.cat([(y == c).nonzero()[260:410, 0] for c in range(10)])
    return x[keep].clone(), y[keep]


def extract_chunk(job: tuple[Path, int, str, str, int]) -> None:
    """One chunk of one image set through one state."""
    root, seed, state, which, low = job
    path = root / f"s{seed}_{STEMS[state]}_{which}_{low:05d}.pt"
    if path.is_file():
        return
    torch.set_num_threads(1)
    config = run_config(seed)
    torch.manual_seed(0)
    method = instantiate(config.ssl, encoder=instantiate(config.encoder))
    if state != "start":
        warmup.load_well(method, Path(RUN.format(seed)) / "states" / f"{FILES[state]}.pt")
    got = block_features(method, images(which)[0][low : low + CHUNK], batch_size=50)
    partial = path.with_suffix(".tmp")
    torch.save({k: got[k].clone() for k in ("block08", "block12", "backbone")}, partial)
    partial.rename(path)


def extract(root: Path, workers: int, seeds: list[int]) -> None:
    """Every state's features on its own images and on the new ones, in chunks."""
    root.mkdir(parents=True, exist_ok=True)
    sets = [f"own{s}" for s in SEEDS] + ["pool", "test"]
    if not (root / "labels.pt").is_file():
        torch.save({k: images(k)[1] for k in sets}, root / "labels.pt")
    jobs = []
    for seed in seeds:
        for state in STEMS:
            wanted = [f"own{seed}"] if state == "start" and seed else [f"own{seed}", "pool", "test"]
            jobs += [(root, seed, state, w, low) for w in wanted for low in range(0, images(w)[0].shape[0], CHUNK)]
    with ProcessPoolExecutor(workers) as pool:
        list(pool.map(extract_chunk, jobs))


def load(root: Path, seed: int, state: str, which: str) -> tuple[torch.Tensor, torch.Tensor]:
    """One state's output features on one image set, with the labels."""
    files = sorted(root.glob(f"s{seed}_{STEMS[state]}_{which}_*.pt"))
    x, y = torch.cat([torch.load(f)["backbone"] for f in files]).float(), torch.load(root / "labels.pt")[which]
    if x.shape[0] != y.shape[0]:
        raise ValueError(f"{seed} {state} {which}: {x.shape[0]} rows of features for {y.shape[0]} images.")
    return x, y


def linear(fit: tuple[torch.Tensor, torch.Tensor], query: tuple[torch.Tensor, torch.Tensor], c: float) -> float:
    """Accuracy of one linear probe, in points."""
    predicted, truth = measurements.linear_predict(same, fit, query, C=c)
    return 100 * float((predicted == truth).mean())


def knn(fit: tuple[torch.Tensor, torch.Tensor], query: tuple[torch.Tensor, torch.Tensor]) -> float:
    """Accuracy of kNN (k = 20), in points."""
    predicted, truth = measurements.knn_predict(same, fit, query, k=20)
    return 100 * float((np.asarray(predicted) == np.asarray(truth)).mean())


def fit_state(job: tuple[Path, str, int, str]) -> tuple[str, dict[str, Any]]:
    """Every read of one state on one image set."""
    root, kind, seed, state = job
    torch.set_num_threads(1)
    if kind == "own":
        x, y = load(root, seed, state, f"own{seed}")
        half = 600  # the fit images come first
        fit, query, rows = (x[:half], y[:half]), (x[half:], y[half:]), np.arange(half)
        chosen = choose_strength(fit[0].numpy(), fit[1].numpy(), [rows] * RULE.n_fits, range(RULE.n_fits), RULE)
        second, probe = second_c(fit[0].numpy(), fit[1].numpy())
        return f"{seed}/{state}", {
            "C": chosen["C"],
            "C_second": second,
            "linear_own": linear(fit, query, chosen["C"]),
            "linear_own_second": 100 * float(probe.score(query[0].numpy(), query[1].numpy())),
            "knn": knn(fit, query),
            **{f"linear_C{c:g}": linear(fit, query, c) for c in RULE.candidates},
        }
    x, y = load(root, seed, state, "pool")
    query = load(root, seed, state, "test")
    fits = []
    for k in range(N_FITS):
        draw = np.random.default_rng(1000 + k)
        fits.append(
            np.concatenate([draw.choice(np.flatnonzero(y.numpy() == c), PER_CLASS, replace=False) for c in range(10)])
        )
    chosen = choose_strength(x.numpy(), y.numpy(), fits, range(N_FITS), RULE)
    return f"{seed}/{state}", {
        "C": chosen["C"],
        "linear_own": float(np.mean([linear((x[r], y[r]), query, chosen["C"]) for r in fits])),
        "linear_c1_25_fits": float(np.mean([linear((x[r], y[r]), query, 1.0) for r in fits])),
        "knn": float(np.mean([knn((x[r], y[r]), query) for r in fits])),
        **{
            f"linear_C{c:g}": float(np.mean([linear((x[r], y[r]), query, c) for r in fits[:5]]))
            for c in RULE.candidates
        },
    }


def fit(root: Path, workers: int, seeds: list[int], kind: str, cache_dir: Path) -> None:
    """Fit every state of the given seeds, and keep the reads."""
    path = cache_dir / f"{kind}.json"
    table = json.loads(path.read_text()) if path.is_file() else {}
    jobs = [(root, kind, s, st) for s in seeds for st in STEMS if kind == "own" or st != "start" or s == 0]
    with ProcessPoolExecutor(workers) as pool:
        table.update(dict(pool.map(fit_state, [j for j in jobs if f"{j[2]}/{j[3]}" not in table])))
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(table))
    print(kind, len(table), "states")


def summary(values: list[float]) -> dict[str, Any]:
    """Per seed, the mean, and the half-width of its 95% t interval over the seeds."""
    v = np.asarray(values, dtype=float)
    half = float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / v.size**0.5)
    return {"per_seed": [round(float(x), 2) for x in v], "mean": round(float(v.mean()), 2), "half_95": round(half, 2)}


def report(cache_dir: Path, out: Path) -> None:
    """The change over phase B per arm, and the forgetting arm minus its twin, per read."""
    result: dict[str, Any] = {"what": "task-A accuracy, points; change over phase B, seeds 0-4", "k_nn": 20}
    runs = [HERE / "forgetting" / f"comparison_epochsb40_seed{s}.json" for s in SEEDS]
    gates = [json.loads(run.read_text())["gate"] for run in runs]
    result["recorded_bwt"] = {
        arm: [round(100 * g[f"{key}_backward_transfer"], 2) for g in gates]
        for arm, key in (("forgetting", "pc"), ("twin", "healthy"))
    }
    for kind in ("own", "new"):
        table = json.loads((cache_dir / f"{kind}.json").read_text())
        reads = [r for r in table["0/post_a"] if not r.startswith("C")]
        result[kind] = {
            "C": {st: [table[f"{s}/{st}"]["C"] for s in SEEDS if f"{s}/{st}" in table] for st in STEMS},
            "post_a": {r: round(float(np.mean([table[f"{s}/post_a"][r] for s in SEEDS])), 2) for r in reads},
            "change": {
                r: {
                    "forgetting": summary([table[f"{s}/forgetting"][r] - table[f"{s}/post_a"][r] for s in SEEDS]),
                    "twin": summary([table[f"{s}/twin"][r] - table[f"{s}/post_a"][r] for s in SEEDS]),
                    "forgetting_minus_twin": summary(
                        [table[f"{s}/forgetting"][r] - table[f"{s}/twin"][r] for s in SEEDS]
                    ),
                }
                for r in reads
            },
        }
    recorded, again = result["recorded_bwt"], result["own"]["change"]["linear_C1"]
    result["largest_gap_to_recorded"] = max(
        round(abs(a - b), 2) for arm in recorded for a, b in zip(recorded[arm], again[arm]["per_seed"], strict=True)
    )
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("wrote", out)


def main() -> None:
    """Dispatch one step."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("extract", "fit", "report"))
    parser.add_argument("kind", nargs="?", choices=("own", "new"), default="own")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--features", type=Path, default=Path("outputs/p114_tuned/fallout/features"))
    parser.add_argument("--cache", type=Path, default=Path("outputs/p114_tuned/fallout/forgetting_own_c"))
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".json"))
    args = parser.parse_args()
    if args.step == "extract":
        extract(args.features, args.workers, args.seeds)
    elif args.step == "fit":
        fit(args.features, args.workers, args.seeds, args.kind, args.cache)
    else:
        report(args.cache, args.out)


if __name__ == "__main__":
    main()
