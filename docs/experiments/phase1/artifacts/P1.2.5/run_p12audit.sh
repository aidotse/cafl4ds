#!/usr/bin/env bash
# P1.2 audit reads (docs/experiments/audits/P1.2.md): reads on saved checkpoints only, no drives.
#   card0: A2 — DINO's released student read frozen on P1.2.5's val ladder (all rungs, the fine-tune at B5-DINO's 1e-5);
#          B1 — the frozen floors (B5, DINO, its student, the supervised ViT-B) per block, on val and on P1.2.5's
#          train-side selection set.
#   card1: B1 — the adapted arms' walk ends per block (P1.2.5's MAE-init JE and DINO-init SimSiam at 3e-5 and 9e-5 on
#          P1.2.5's sets; P1.2.1's JE and its B5 on P1.2.1's selection set); A3 — P1.2.2's confirmation re-read with
#          10 label draws on the fine-tune rungs.
# Usage: bash outputs/p12audit/run_p12audit.sh <card0|card1>  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p12audit
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; W=$SHARE/data/weights
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
# P1.2.5's val pool and train-side selection set, as P1.2.5 read them
VAL125="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean"
DIET125="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=450 stream.select_query_per_canary=450 pool.kind=selection threads=8 readout=mean"
DIET121="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=150 stream.select_query_per_canary=150 pool.kind=selection threads=8 readout=mean"
GATE122="data=bdd bdd_root=$BDD data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache device=hpu img_size=224 \
 encoder=vit_b16_mae backbone=mae pool.split=val pool.fit_fraction=0.4 threads=8 fewshot.enabled=true fewshot.lr=3e-5"
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'
TASKS='tasks=[scene,"presence_cell:traffic light",weather,"large_cell:car,bus,truck:0.02","presence_cell:bus","presence_cell:pedestrian"]'
GATET='tasks=[scene,"presence_cell:traffic light"]'
FT='fewshot.tasks=[scene,"presence_cell:traffic light"]'
BLOCKS='blocks=[4,5,6,7,8,9,10,11,12]'
STUDENT="encoder=vit_b16_dino encoder.state_dict_path=$W/dino_vitbase16_student_backbone.pth"

ends() {  # name prefix, drive dir, first seed -> five walk-end entries
  for i in 0 1 2 3 4; do echo "- {name: walk_s${i}_end, kind: checkpoint, path: $2/checkpoints/s$(($3 + i))/final.pt}"; done
}

floors() {  # set (val|sel), base flags... : the four frozen floors per block
  set=$1; shift
  for fl in "b5:encoder=vit_b16_mae" "dino:encoder=vit_b16_dino" "student:$STUDENT" "sup:encoder=vit_b16_pretrained"; do
    name=${fl%%:*}; enc=${fl#*:}
    [ -f $OUT/b1/$set/$name/summary.json ] || run 0 python scripts/read_adaptation.py "$@" "$SCENES" $enc "$GATET" "$BLOCKS" \
      '~encoders' "+encoders=[{name:$name,kind:pretrained}]" hydra.run.dir=$OUT/b1/$set/$name
  done
}

arms() {  # set (val|sel), base flags... : P1.2.5's adapted arms per block
  set=$1; shift
  for a in "mae_je:encoder=vit_b16_mae:wells/p125/mae_je_heads.pt:outputs/p125/drive/mae_je_walk" \
           "dino_simsiam:encoder=vit_b16_dino:wells/p125/dino_simsiam_heads.pt:outputs/p125/drive/dino_simsiam_walk" \
           "dino_simsiam_p9e-5:encoder=vit_b16_dino:wells/p125/dino_simsiam_heads.pt:outputs/p125/partG/drive/dino_simsiam_p9e-5_walk"; do
    IFS=: read name enc well drive <<< "$a"
    f=$OUT/b1/encoders_$name.yaml; mkdir -p $OUT/b1
    echo "- {name: floor, kind: well, path: $well}" > $f; ends x $drive 1 >> $f
    [ -f $OUT/b1/$set/$name/summary.json ] || run 1 python scripts/read_adaptation.py "$@" "$SCENES" $enc backbone=je "$GATET" \
      "$BLOCKS" '~encoders' encoders_file=$f hydra.run.dir=$OUT/b1/$set/$name
  done
}

card0() {
  mkdir -p $OUT/a2
  [ -f $OUT/a2/student/summary.json ] || run 0 python scripts/read_adaptation.py $VAL125 cls_rungs=true "$SCENES" $STUDENT \
    "$TASKS" "$FT" fewshot.enabled=true fewshot.lr=1e-5 '~encoders' "+encoders=[{name:student,kind:pretrained}]" \
    hydra.run.dir=$OUT/a2/student
  floors val $VAL125
  floors sel $DIET125
}

card1() {
  arms val $VAL125
  arms sel $DIET125
  f=$OUT/b1/encoders_p121_je.yaml
  echo "- {name: b5, kind: well, path: wells/p121/je_heads.pt}" > $f; ends x outputs/p121/drive/je_walk 0 >> $f
  [ -f $OUT/b1/sel/p121_je/summary.json ] || run 1 python scripts/read_adaptation.py $DIET121 "$SCENES" encoder=vit_b16_mae \
    backbone=je "$GATET" "$BLOCKS" '~encoders' encoders_file=$f hydra.run.dir=$OUT/b1/sel/p121_je
  mkdir -p $OUT/a3; f=$OUT/a3/encoders_mae.yaml
  echo "- {name: b5, kind: well, path: wells/p122/mae_dec512_heads.pt}" > $f; ends x outputs/p122/confirm/drive/mae_walk 1 >> $f
  [ -f $OUT/a3/p122_mae/summary.json ] || run 1 python scripts/read_adaptation.py $GATE122 "$SCENES" $DEC "$GATET" \
    fewshot.draws=10 '~encoders' encoders_file=$f hydra.run.dir=$OUT/a3/p122_mae
}

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ "$1" > $OUT/$1.log 2>&1; echo "P12AUDIT_$1_DONE" >> $OUT/$1.log; exit; }
