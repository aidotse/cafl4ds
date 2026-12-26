#!/bin/bash
# P1.3.0, Track A — the certification reads, on the new image, with P1.2.5's gate reader (val pool, the gate tasks, every
# rung at every checkpoint, 3 label draws, readout mean + cls rungs), as P1.2.5 ran it, plus per-image probabilities
# (save_proba: the same fits, so the same correctness; P1.3.1's Question 1 reads them).
# Card 0: DINO-init SimSiam — its floor (the well, and the released DINO as a check), the zero-lr drive's end (must read
#   the floor exactly, fine-tunes included), and the reference drives' checkpoints (seeds 1-3 and the seed-1 repeat).
#   Then DINO-init DINO's zero-lr end against the released DINO.
# Card 1: MAE-init JE the same (floor: its well, and the released MAE), then MAE's zero-lr end against its well.
# Waits for run_p130_cert.sh to finish. Each read is skipped if its summary exists.
set -uf  # -f: the Hydra list overrides below hold brackets; no globbing
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p130/cert
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
GATE="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean cls_rungs=true save_proba=true"
GATETASKS='tasks=[scene,"presence_cell:traffic light"]'
FT='fewshot.tasks=[scene,"presence_cell:traffic light"]'
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'

ckpts() {  # drive dir, name prefix, seeds...: one entry per saved checkpoint, the fine-tunes at every one
  d=$1; p=$2; shift 2
  for s in "$@"; do
    for c in $(python3 -c "import json;print(' '.join(e['file'][:-3] for e in json.load(open('$d/checkpoints/s$s/index.json'))))"); do
      t=${c/step/t}; [ "$c" = final ] && t=end
      echo "- {name: ${p}_s${s}_$t, kind: checkpoint, path: $d/checkpoints/s$s/$c.pt, fewshot: true}"
    done
  done
}

arm() {  # card arm well encoder backbone ft-lr [extra flags...]
  card=$1; a=$2; well=$3; enc=$4; bb=$5; lr=$6; shift 6
  f=$OUT/ladder/encoders_$a.yaml; mkdir -p $OUT/ladder
  {
    [ -z "$well" ] || echo "- {name: floor, kind: well, path: $well, fewshot: true}"
    echo "- {name: released, kind: pretrained, fewshot: true}"
    echo "- {name: zero_lr_end, kind: checkpoint, path: $OUT/zero_lr/$a/checkpoints/s1/final.pt, fewshot: true}"
    if [ -d $OUT/drive/${a}_walk ]; then
      ckpts $OUT/drive/${a}_walk walk 1 2 3
      ckpts $OUT/drive/${a}_walk_rep rep 1
    fi
  } > $f
  [ -f $OUT/ladder/$a/summary.json ] || run $card python scripts/read_adaptation.py $GATE "$SCENES" encoder=$enc \
    backbone=$bb "$@" "$GATETASKS" "$FT" fewshot.enabled=true fewshot.lr=$lr '~encoders' encoders_file=$f \
    hydra.run.dir=$OUT/ladder/$a
}

until grep -q P130_CERT_DONE $OUT/card0.log 2>/dev/null; do sleep 120; done
card0() {
  arm 0 dino_simsiam wells/p125/dino_simsiam_heads.pt vit_b16_dino je 1e-5
  arm 0 dino_dino '' vit_b16_dino dino 1e-5
}
card1() {
  arm 1 mae_je wells/p125/mae_je_heads.pt vit_b16_mae je 3e-5
  arm 1 mae wells/p122/mae_dec512_heads.pt vit_b16_mae mae 3e-5 $DEC
}
case "${1:-all}" in
  card0) card0 >> $OUT/reads_card0.log 2>&1 ;;
  card1) card1 >> $OUT/reads_card1.log 2>&1 ;;
  all) card0 >> $OUT/reads_card0.log 2>&1 & card1 >> $OUT/reads_card1.log 2>&1 & wait; echo P130_READS_DONE >> $OUT/reads_card0.log ;;
esac
