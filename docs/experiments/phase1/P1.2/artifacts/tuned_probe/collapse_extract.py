"""P1.2, tuned probe — P1.2.5 Part E's end states (forced and natural collapse), features on its train-side selection set.

Runs in the Gaudi container, as extract.py does and with its functions. Out: ``outputs/p12tuned/parte/<state>.npy``.
"""

from pathlib import Path

import extract
import numpy as np
import torch

OUT, RUNS = Path("/workspace/outputs/p12tuned"), Path("/workspace/outputs/p125")
READING = RUNS / "select/dino_dino"  # the selection set, as Part A read it


def main() -> None:
    """Read every saved end state."""
    torch.set_num_threads(2)
    config = extract.load_config(READING, OUT)
    pool, _, query = extract.reader.build_pool(config)
    recorded = np.load(READING / "pool.npz")
    assert np.array_equal(query, recorded["query_index"])
    assert np.array_equal(pool.regime.numpy()[query], recorded["regime"])
    images = pool.images.to("hpu")
    (OUT / "parte").mkdir(exist_ok=True)
    groups = (RUNS / "partE", RUNS / "partE/hi")  # the entries are links, which ** does not follow
    for path in sorted(p for g in groups for p in g.glob("*/checkpoints/s0/final.pt")):
        name = "__".join(path.relative_to(RUNS / "partE").parts[:-3])
        encoder = extract.reader.load_encoder(config, {"kind": "checkpoint", "path": str(path)}).to("hpu")
        np.save(OUT / "parte" / f"{name}.npy", extract.features(encoder, images, [], False)["mean"].astype(np.float32))
        print("STATE", name, flush=True)


if __name__ == "__main__":
    main()
