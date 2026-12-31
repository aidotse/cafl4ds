#!/bin/bash
# P1.2, tuned probe — step 1 on one Gaudi card: the features of every encoder P1.2 read (extract.py). No training.
# Runs from the checkout this script sits in. The share, the wells and P1.2's outputs are mounted read-only; only
# outputs/p12tuned is written. Usage: bash run_extract.sh <card> [extract.py options]
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
MAIN=${MAIN:-/home/mauricio/projects/cafl4ds}; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; CARD=$1; shift
mkdir -p outputs wells "$MAIN/outputs/p12tuned"
./scripts/run_gaudi_dev.sh -m $SHARE -m /home/mauricio/.cache/torch -m "$MAIN/outputs:/workspace/outputs:ro" \
  -m "$MAIN/outputs/p12tuned:/workspace/outputs/p12tuned" -m "$MAIN/wells:/workspace/wells:ro" \
  gaudi-env-cafl4ds:latest "$CARD" \
  python docs/experiments/phase1/P1.2/artifacts/tuned_probe/extract.py "/workspace/outputs/p12tuned/${READINGS:-readings.txt}" "$@"
