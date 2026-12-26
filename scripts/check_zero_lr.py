"""P1.3.0's zero-lr certificate: a drive at learning rate 0 must return its start's encoder bit for bit.

Compares the read encoder (every ``encoder.*`` tensor of a saved full-method state) of one or more drive checkpoints
against the start the drive resumed (its well, or any full-method checkpoint). Prints one line per checkpoint and
writes a JSON record with the largest absolute difference per checkpoint; exits non-zero if any tensor differs.

    uv run python scripts/check_zero_lr.py --start wells/p125/mae_je_heads.pt \
        --end 'outputs/p130/cert/zero_lr/mae_je/checkpoints/s*/final.pt' --out outputs/p130/cert/zero_lr/mae_je.json
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Any

import torch

PREFIX = "encoder."


def load_encoder(path: str | Path) -> dict[str, torch.Tensor]:
    """The read encoder's tensors of a full-method state dict (keys ``encoder.*``), on the CPU."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    encoder = {k: v for k, v in state.items() if k.startswith(PREFIX)}
    if not encoder:
        raise ValueError(f"{path}: no '{PREFIX}*' tensors (not a full-method state dict?)")
    return encoder


def compare(start: dict[str, torch.Tensor], end: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Bit-for-bit comparison of two encoders: the differing tensors and the largest absolute difference."""
    if start.keys() != end.keys():
        missing, extra = sorted(start.keys() - end.keys()), sorted(end.keys() - start.keys())
        return {"identical": False, "max_abs_diff": None, "differing": [], "missing": missing, "extra": extra}
    differing, max_diff = [], 0.0
    for key, value in start.items():
        other = end[key]
        if value.shape != other.shape or value.dtype != other.dtype or not torch.equal(value, other):
            differing.append(key)
            if value.shape == other.shape:
                max_diff = max(max_diff, float((value.double() - other.double()).abs().max()))
    return {"identical": not differing, "max_abs_diff": max_diff, "differing": differing, "missing": [], "extra": []}


def main(argv: list[str] | None = None) -> int:
    """Check every ``--end`` checkpoint against ``--start``; 0 if all are bit-for-bit identical."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", required=True, help="the full-method state the drive resumed (e.g. its well)")
    parser.add_argument("--end", required=True, nargs="+", help="drive checkpoints (globs allowed)")
    parser.add_argument("--out", help="write the JSON record here")
    args = parser.parse_args(argv)

    ends = sorted({p for pattern in args.end for p in glob.glob(pattern)})
    if not ends:
        parser.error(f"no checkpoint matches {args.end}")
    start = load_encoder(args.start)
    record: dict[str, Any] = {"start": args.start, "checkpoints": {}}
    for path in ends:
        result = compare(start, load_encoder(path))
        record["checkpoints"][path] = result
        verdict = "PASS" if result["identical"] else "FAIL"
        print(f"{verdict} {path}: {len(result['differing'])} differing tensors, max |diff| {result['max_abs_diff']}")
    record["passed"] = all(r["identical"] for r in record["checkpoints"].values())
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, indent=2) + "\n")
    return 0 if record["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
