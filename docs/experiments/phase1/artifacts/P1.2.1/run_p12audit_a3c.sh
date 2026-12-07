#!/usr/bin/env bash
# P1.2 audit A3c (docs/experiments/audits/P1.2.md, A3 and C1): 40-label-draw re-reads on saved checkpoints, no drives.
#   P1.2.1: B5 and the five MAE walk ends (its FAIL bar); B5, the five hybrid (JE) walk ends and its three IID ends
#           (the walk - IID 10-shot cost, C1's second route). Same flags as run_p121.sh's ladder read.
#   P1.2.5: DINO-init SimSiam at 9e-5, its floor, five walk ends and five IID ends, the IID ends fine-tuned for the first
#           time (C1: geometry or the label's second route). Same flags as run_p125_fourth.sh's ladder read.
# Draw d is seeded by d, so draws 0-2 must repeat the original three-draw reads. Parts on one card run in order.
#   card0: p121_mae, p121_je_iid, p125_iid;  card1: p121_je_walk, p125_walk.
# Usage: bash outputs/p12audit/run_p12audit_a3c.sh <card0|card1>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p12audit/a3c
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
GATE121="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache device=hpu img_size=224 \
 encoder=vit_b16_mae pool.split=val pool.fit_fraction=0.4 threads=8 fewshot.enabled=true fewshot.lr=3e-5"
GATET='tasks=[scene,"presence_cell:traffic light"]'
VAL125="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean"
TASKS125='tasks=[scene,"presence_cell:traffic light",weather,"large_cell:car,bus,truck:0.02","presence_cell:bus","presence_cell:pedestrian"]'
FT125='fewshot.tasks=[scene,"presence_cell:traffic light"]'
D121=outputs/p121/drive; D125=outputs/p125/partG/drive

ck() {  # name, path -> one encoder-list line
  echo "- {name: $1, kind: checkpoint, path: $2}"
}

read121() {  # card, part, backbone (the encoder list is already in $OUT/encoders_<part>.yaml)
  card=$1; part=$2; bb=$3
  [ -f $OUT/$part/summary.json ] || run $card python scripts/read_adaptation.py $GATE121 "$SCENES" backbone=$bb "$GATET" \
    fewshot.draws=40 '~encoders' encoders_file=$OUT/encoders_$part.yaml hydra.run.dir=$OUT/$part
}

read125() {  # card, part (the encoder list is already in $OUT/encoders_<part>.yaml)
  card=$1; part=$2
  [ -f $OUT/$part/summary.json ] || run $card python scripts/read_adaptation.py $VAL125 cls_rungs=true "$SCENES" \
    encoder=vit_b16_dino backbone=je "$TASKS125" "$FT125" fewshot.enabled=true fewshot.lr=1e-5 fewshot.draws=40 \
    '~encoders' encoders_file=$OUT/encoders_$part.yaml hydra.run.dir=$OUT/$part
}

lists() {
  { echo "- {name: b5, kind: well, path: wells/p121/mae_heads.pt}"
    for s in 0 1 2 3 4; do ck walk_s${s}_end $D121/mae_walk/checkpoints/s$s/final.pt; done; } > $OUT/encoders_p121_mae.yaml
  for s in 0 1 2; do ck iid_s${s}_end $D121/je_iid/checkpoints/s$s/final.pt; done > $OUT/encoders_p121_je_iid.yaml
  { echo "- {name: b5, kind: well, path: wells/p121/je_heads.pt}"
    for s in 0 1 2 3 4; do ck walk_s${s}_end $D121/je_walk/checkpoints/s$s/final.pt; done; } > $OUT/encoders_p121_je_walk.yaml
  for i in 0 1 2 3 4; do ck iid_s${i}_end $D125/dino_simsiam_p9e-5_iid/checkpoints/s$((i+1))/final.pt; done \
    > $OUT/encoders_p125_iid.yaml
  { echo "- {name: floor, kind: well, path: wells/p125/dino_simsiam_heads.pt}"
    for i in 0 1 2 3 4; do ck walk_s${i}_end $D125/dino_simsiam_p9e-5_walk/checkpoints/s$((i+1))/final.pt; done; } \
    > $OUT/encoders_p125_walk.yaml
}

card0() {
  read121 0 p121_mae mae
  read121 0 p121_je_iid je
  read125 0 p125_iid
}

card1() {
  read121 1 p121_je_walk je
  read125 1 p125_walk
}

dry() { lists; for f in $OUT/encoders_*.yaml; do echo "== $f"; cat $f; done; }

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ mkdir -p $OUT; lists; [ "$1" = dry ] && { dry; exit; }; "$1" > $OUT/$1.log 2>&1; echo "P12AUDIT_A3C_$1_DONE" >> $OUT/$1.log; exit; }
