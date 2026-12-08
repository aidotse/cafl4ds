#!/usr/bin/env bash
# P1.2.1's walk vs IID, read per block: JE's three IID ends (and B5, as a repeat check) at blocks 4-12 and the output,
# on val (card0) and on P1.2.1's train-side selection set (card1). The walk ends' per-block reads already exist:
# outputs/p122/blocks/je (val, P1.2.2) and outputs/p12audit/b1/sel/p121_je (selection set, P1.2 audit B1).
# Reads saved checkpoints only, no drives. Then: uv run python docs/experiments/phase1/artifacts/P1.2.1/iid_blocks.py
# Usage: bash docs/experiments/phase1/artifacts/P1.2.1/run_iid_blocks.sh <card0|card1>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p121/iid_blocks
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds  # outputs/p121 links into the share; mounted read-write
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
BASE="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 threads=8"
VAL="$BASE pool.split=val pool.fit_fraction=0.4"
SEL="$BASE data.split=train stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=150 stream.select_query_per_canary=150 pool.kind=selection \
 readout=mean"
GATET='tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'

mkdir -p $OUT

encoders() {  # one list per card, so the two workers never write the same file
  f=$OUT/encoders_$1.yaml
  echo "- {name: b5, kind: well, path: wells/p121/je_heads.pt}" > $f
  for s in 0 1 2; do echo "- {name: iid_s${s}_end, kind: checkpoint, path: outputs/p121/drive/je_iid/checkpoints/s${s}/final.pt}" >> $f; done
}

read_set() {  # card, set name, flags
  card=$1; set=$2; shift 2; encoders $set
  [ -f $OUT/$set/summary.json ] || run $card python scripts/read_adaptation.py $@ "$SCENES" encoder=vit_b16_mae backbone=je \
    "$GATET" "$BLOCKS" '~encoders' encoders_file=$f hydra.run.dir=$OUT/$set
}

card0() { read_set 0 val $VAL; }
card1() { read_set 1 sel $SEL; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ "$1" > $OUT/$1.log 2>&1; echo "IIDBLOCKS_$1_DONE" >> $OUT/$1.log; exit; }
