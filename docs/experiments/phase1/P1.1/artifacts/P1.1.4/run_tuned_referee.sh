#!/bin/bash
# P1.1.4, tuned referee — the val features of every state its ladder read, on one Gaudi card. No training, no fit.
# The extraction is P1.2's (P1.2/artifacts/tuned_probe/extract.py): the patch mean and the class token of each encoder,
# with the frames asserted equal to the ones each ladder recorded. Card 0 reads the two SimSiam-objective arms, card 1
# DINO-init DINO and MAE; P1.2's re-read already holds their P1.2.5 drives (outputs/p12tuned). Everything but
# outputs/p114_tuned is mounted read-only. Resumable. Usage: bash run_tuned_referee.sh <card> [extract.py options]
set -u
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
MAIN=${MAIN:-/home/mauricio/projects/cafl4ds}; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; CARD=$1; shift
case $CARD in
  0) SETS="mae_je_iid branch_mae_je branch_dino_simsiam dino_simsiam_iid mae_fail" ;;
  1) SETS="branch_dino_dino branch_mae mae dino_dino_iid" ;;
  *) echo "card 0 or 1"; exit 1 ;;
esac
OUT=outputs/p114_tuned/card$CARD
mkdir -p outputs wells "$MAIN/$OUT"
for s in $SETS; do echo "outputs/p114/ladder/$s val"; done > "$MAIN/$OUT/readings.txt"
./scripts/run_gaudi_dev.sh -m $SHARE -m /home/mauricio/.cache/torch -m "$MAIN/outputs:/workspace/outputs:ro" \
  -m "$MAIN/$OUT:/workspace/$OUT" -m "$MAIN/wells:/workspace/wells:ro" \
  gaudi-env-cafl4ds:latest "$CARD" \
  python docs/experiments/phase1/P1.2/artifacts/tuned_probe/extract.py "/workspace/$OUT/readings.txt" \
  --out "/workspace/$OUT" "$@"
