"""P1.2, tuned probe — step 1: the features of every encoder P1.2 read, once each, from its saved reading configs.

Runs in the Gaudi container. It walks P1.2's reading directories (each holds the reader's config, its pool and its
encoder list; a task screen, its one encoder), builds every encoder with the reader's own ``load_encoder`` and saves the pooled features of every frame
of its pool: the patch-token mean and the class token at the output and, where a reading probed inner blocks, the mean
after each. No fit, no training. Frames are asserted equal to the ones each reading recorded.

Out: ``<out>/features/<pool>/<encoder>/{mean,cls,block04,...}.npy``, ``<out>/pools/<pool>.npz`` (labels, task frames,
probe-fit subsamples for seeds 0-24) and ``<out>/index.json`` (reading -> encoder name -> features). Resumable.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "2"  # before numpy and torch: the card does the work

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

sys.path[:0] = ["/workspace", "/workspace/scripts"]
import read_adaptation as reader  # noqa: E402
from names import SHARE, spec_id  # noqa: E402

from cafl4ds import adaptation  # noqa: E402
from cafl4ds.data.attributes import as_float  # noqa: E402

BDD = SHARE + "data/bdd100k"
WEIGHTS = {
    "mae_pretrain_vit_base.pth": SHARE + "data/cifar100/mae_pretrain_vit_base.pth",
    "dino_vitbase16_pretrain.pth": SHARE + "data/weights/dino_vitbase16_pretrain.pth",
    "dino_vitbase16_student_backbone.pth": SHARE + "data/weights/dino_vitbase16_student_backbone.pth",
    "vit_b_16-c867db91.pth": "/home/mauricio/.cache/torch/hub/checkpoints/vit_b_16-c867db91.pth",
}
CHUNK = 256
N_FITS = 25


def load_config(directory: Path, out: Path):
    """The reading's own config, its paths moved to where the data lives now."""
    config = OmegaConf.load(directory / ".hydra" / "config.yaml")
    OmegaConf.set_struct(config, False)
    config.bdd_root = BDD
    config.device = "hpu"
    config.encoder.state_dict_path = WEIGHTS[os.path.basename(str(config.encoder.state_dict_path))]
    if config.ssl.get("checkpoint"):  # DINO's released checkpoint, which the drive's own weights then replace
        config.ssl.checkpoint = SHARE + "data/weights/" + os.path.basename(str(config.ssl.checkpoint))
    if config.data.get("labels_file"):
        config.data.labels_file = f"{BDD}/geometry/{os.path.basename(str(config.data.labels_file))}"
    if config.data.get("drivable_dir"):
        config.data.drivable_dir = f"{BDD}/geometry/drivable/labels/{os.path.basename(str(config.data.drivable_dir))}"
    split = {"split": config.pool.split, "max_images": config.pool.max_images} if config.pool.kind == "heldout" else {}
    source = reader.instantiate(config.data, **{k: v for k, v in split.items() if v is not None})
    if source._cache_path() is None or not source._cache_path().is_file():  # never write into the shared cache
        config.data.cache_dir = str(out / "cache")
    return config


@torch.no_grad()
def features(encoder: torch.nn.Module, images: torch.Tensor, blocks: list[int], own: bool) -> dict[str, np.ndarray]:
    """Pooled features of ``images`` (on the card), one pass: ``mean``, ``cls``, ``blockNN`` and, if asked, ``embed``."""
    encoder.eval()
    parts: dict[str, list[torch.Tensor]] = {}

    def keep(name: str, value: torch.Tensor) -> None:
        parts.setdefault(name, []).append(value.float())

    hooks = [
        encoder.blocks[b - 1].register_forward_hook(
            lambda _m, _i, out, b=b: keep(f"block{b:02d}", out[:, 1:, :].mean(dim=1))
        )
        for b in blocks
    ]
    try:
        for chunk in images.split(CHUNK):
            tokens = encoder.tokens(as_float(chunk)).float()
            keep("mean", tokens[:, 1:].mean(dim=1))
            keep("cls", tokens[:, 0])
            for name in parts:
                parts[name][-1] = parts[name][-1].cpu()
    finally:
        for hook in hooks:
            hook.remove()
    out = {name: torch.cat(value).numpy() for name, value in parts.items()}
    if own:
        out["embed"] = adaptation.encode(encoder, images, "hpu")
    return out


def save_pool(path: Path, pool, fit: np.ndarray, query: np.ndarray, tasks: list[str], config) -> None:
    """Labels, each task's fit / query frames and its probe-fit subsamples (as the reader draws them)."""
    done = dict(np.load(path)) if path.is_file() else {"fit": fit, "query": query, "stratum": pool.stratum.numpy()}
    for task in tasks:
        if f"labels|{task}" in done or adaptation.is_patch_task(task):
            continue
        labels = adaptation.task_labels(pool, task).numpy()
        t_fit = adaptation.task_indices(pool, task, fit, int(config.pool.seed))
        done[f"labels|{task}"] = labels
        done[f"query|{task}"] = adaptation.task_indices(pool, task, query, int(config.pool.seed))
        for seed in range(N_FITS):
            done[f"sub{seed}|{task}"] = reader._fit_subsample(labels, t_fit, config, seed)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **done)
    tmp.replace(path)


def main() -> None:
    """Extract every reading listed in the file given (one ``<directory> <pool name>`` per line)."""
    parser = argparse.ArgumentParser()
    parser.add_argument("readings")
    parser.add_argument("--out", default="/workspace/outputs/p12tuned")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    torch.set_num_threads(2)
    out = Path(args.out)
    (out / "pools").mkdir(parents=True, exist_ok=True)
    index_file = out / "index.json"
    pools: dict[str, tuple] = {}
    made = 0
    for line in Path(args.readings).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        where, name = line.split()
        directory = Path("/workspace") / where
        config = load_config(directory, out)
        screen = json.loads((directory / "screen.json").read_text()) if (directory / "screen.json").is_file() else None
        if screen is None:
            recorded = np.load(directory / "pool.npz")
            tasks = [k.split("|", 1)[1] for k in recorded.files if k.startswith("labels|")]
        else:  # a task screen saved no frames: its fit and query counts per task are checked instead
            tasks = [t for t in screen["tasks"] if not adaptation.is_patch_task(t)]
        geometry = bool(config.data.get("labels_file"))
        if pools.get(name, (None, None))[1] is None or (geometry and not pools[name][1]):
            pools.clear()
            pools[name] = (reader.build_pool(config), geometry)
            on_card = pools[name][0][0].images.to("hpu")
        (pool, fit, query), _ = pools[name]
        if screen is None:
            assert np.array_equal(query, recorded["query_index"]), where
            if recorded["regime"].min() >= 0:  # P1.2.2's and P1.2.4's selection reads recorded placeholders (-1) here
                assert np.array_equal(pool.stratum.numpy()[query], recorded["stratum"]), where
                assert np.array_equal(pool.regime.numpy()[query], recorded["regime"]), where
        for task in tasks:
            if screen is None:
                got = adaptation.task_labels(pool, task).numpy()[query]
                assert np.array_equal(got, recorded[f"labels|{task}"]), task
            else:
                sizes = [adaptation.task_indices(pool, task, idx, int(config.pool.seed)).size for idx in (fit, query)]
                assert sizes == [screen["tasks"][task]["n_fit"], screen["tasks"][task]["n_query"]], task
        save_pool(out / "pools" / f"{name}.npz", pool, fit, query, tasks, config)
        blocks = [int(b) for b in (config.get("blocks") or [])]
        if screen is None:
            encoders = json.loads((directory / "summary.json").read_text())["encoders"]
        else:
            encoders = {screen["encoder"]["name"]: {"spec": screen["encoder"]}}
        for encoder_name, entry in encoders.items():
            spec = entry["spec"]
            key = spec_id(spec, config)
            target = out / "features" / name / key
            own = key == "sup" and config.get("readout") != "mean"
            want = ["mean", "cls", *[f"block{b:02d}" for b in blocks], *(["embed"] if own else [])]
            if not all((target / f"{w}.npy").is_file() for w in want):
                start = time.time()
                if spec["kind"] == "random":
                    config.isolate_rng = True  # P1.2.0's draw depended on the fine-tunes before it: another init
                encoder = reader.load_encoder(config, dict(spec)).to("hpu")
                got = features(encoder, on_card, blocks, own)
                target.mkdir(parents=True, exist_ok=True)
                for w in want:
                    assert np.isfinite(got[w]).all(), (key, w)
                    np.save(target / f".{w}.tmp.npy", got[w].astype(np.float32))
                    (target / f".{w}.tmp.npy").replace(target / f"{w}.npy")
                del encoder
                made += 1
                print(f"FEATS {name} {key} {len(want)} {time.time() - start:.1f} s", flush=True)
            index = json.loads(index_file.read_text()) if index_file.is_file() else {}
            index.setdefault(where, {"pool": name, "encoders": {}})["encoders"][encoder_name] = key
            index_file.write_text(json.dumps(index, indent=1))
            if args.limit is not None and made >= args.limit:
                return
        print(f"READING_DONE {where} {len(encoders)}", flush=True)
    print("EXTRACT_DONE", flush=True)


if __name__ == "__main__":
    main()
