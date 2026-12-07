#!/usr/bin/env bash
# P1.2 audit A3b (docs/experiments/audits/P1.2.md): P1.2.2's confirmation re-read with 40 label draws on the fine-tune
# rungs (draw d is seeded by d, so draws 0-9 repeat A3's 10-draw read). Reads on saved checkpoints only, no drives.
# The encoders are split over two cards; both reads build the same pool from the same config.
#   card0: B5 and walk ends s1-s2;  card1: walk ends s3-s5.
# Usage: bash outputs/p12audit/run_p12audit_a3b.sh <card0|card1>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p12audit/a3b
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
GATE122="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache device=hpu img_size=224 \
 encoder=vit_b16_mae backbone=mae pool.split=val pool.fit_fraction=0.4 threads=8 fewshot.enabled=true fewshot.lr=3e-5"
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'
GATET='tasks=[scene,"presence_cell:traffic light"]'
DRIVE=outputs/p122/confirm/drive/mae_walk/checkpoints

read40() {  # card, part name, encoder-list lines...
  card=$1; part=$2; shift 2
  f=$OUT/encoders_$part.yaml; printf '%s\n' "$@" > $f
  [ -f $OUT/$part/summary.json ] || run $card python scripts/read_adaptation.py $GATE122 "$SCENES" $DEC "$GATET" \
    fewshot.draws=40 '~encoders' encoders_file=$f hydra.run.dir=$OUT/$part
}

card0() {
  read40 0 part0 "- {name: b5, kind: well, path: wells/p122/mae_dec512_heads.pt}" \
    "- {name: walk_s0_end, kind: checkpoint, path: $DRIVE/s1/final.pt}" \
    "- {name: walk_s1_end, kind: checkpoint, path: $DRIVE/s2/final.pt}"
}

card1() {
  read40 1 part1 "- {name: walk_s2_end, kind: checkpoint, path: $DRIVE/s3/final.pt}" \
    "- {name: walk_s3_end, kind: checkpoint, path: $DRIVE/s4/final.pt}" \
    "- {name: walk_s4_end, kind: checkpoint, path: $DRIVE/s5/final.pt}"
}

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ mkdir -p $OUT; "$1" > $OUT/$1.log 2>&1; echo "P12AUDIT_A3B_$1_DONE" >> $OUT/$1.log; exit; }
