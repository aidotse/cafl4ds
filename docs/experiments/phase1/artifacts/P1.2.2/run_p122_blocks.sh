#!/usr/bin/env bash
# P1.2.2's repaired recipe, read per block: B5 (via the 512-d x 8 well, whose encoder is the untouched B5) and the
# confirmation's five walk ends (seeds 1-5) at blocks 4-12 and the output, frozen rungs, on val (card0) and on P1.2.1's
# train-side selection set (card1). Reads saved checkpoints only, no drives.
# Then: uv run python docs/experiments/phase1/artifacts/P1.2.2/blocks_dec512.py
# Usage: bash docs/experiments/phase1/artifacts/P1.2.2/run_p122_blocks.sh <card0|card1>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p122/blocks_dec512
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds  # outputs/p122 links into the share; mounted read-write
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
BASE="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 threads=8 readout=mean encoder=vit_b16_mae backbone=mae"
VAL="$BASE pool.split=val pool.fit_fraction=0.4"
SEL="$BASE data.split=train stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=150 stream.select_query_per_canary=150 pool.kind=selection"
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'
GATET='tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'

mkdir -p $OUT

encoders() {  # one list per card, so the two workers never write the same file
  f=$OUT/encoders_$1.yaml
  echo "- {name: b5, kind: well, path: wells/p122/mae_dec512_heads.pt}" > $f
  for i in 0 1 2 3 4; do
    echo "- {name: walk_s${i}_end, kind: checkpoint, path: outputs/p122/confirm/drive/mae_walk/checkpoints/s$((i + 1))/final.pt}" >> $f
  done
}

read_set() {  # card, set name, flags
  card=$1; set=$2; shift 2; encoders $set
  [ -f $OUT/$set/summary.json ] || run $card python scripts/read_adaptation.py $@ "$SCENES" $DEC "$GATET" "$BLOCKS" \
    '~encoders' encoders_file=$f hydra.run.dir=$OUT/$set
}

card0() { read_set 0 val $VAL; }
card1() { read_set 1 sel $SEL; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ "$1" > $OUT/$1.log 2>&1; echo "P122BLOCKS_$1_DONE" >> $OUT/$1.log; exit; }
