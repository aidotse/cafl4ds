#!/bin/bash
# P1.3.1, Question 1 — re-read saved checkpoints on the frozen rungs, with per-image probabilities and ten probe fits, on
# the 24.04 image. No drive and no fine-tune. Per arm: the frozen floor; the five walks at every checkpoint; the fifteen
# healthy IID drives at the end; P1.1.4's damaged and undamaged (dose 0) states right after the damage (step 846, seeds
# 1-3). Names carry the drive's seed: walk_s1_t00100, iid_s6_end, dmg_noise0p3_s1_t00846, dmg_dose0_s1_t00846.
# Runs from the pinned checkout, so edits in the working tree cannot reach it. An arm is skipped if its summary exists.
# The joint-embedding arms decide (P1.3.1's rule), so they come first.
set -uf  # -f: the Hydra list overrides below hold brackets; no globbing
cd /home/mauricio/projects/cafl4ds-runs
MAIN=/home/mauricio/projects/cafl4ds; CARD=${CARD:-1}
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p131/q1
run() { ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE -m $MAIN/outputs:/workspace/outputs \
  -m $MAIN/wells:/workspace/wells:ro gaudi-env-cafl4ds:latest $CARD "$@"; }
SCENES='data.scenes=["city street",highway,residential]'
GATE="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=6 readout=mean cls_rungs=true save_proba=true isolate_rng=true \
 fewshot.enabled=false pool.fit_seeds=[0,1,2,3,4,5,6,7,8,9]"
GATETASKS='tasks=[scene,"presence_cell:traffic light"]'
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'

entry() { [ -f "$MAIN/$2" ] || { echo "missing $2" >&2; exit 3; }; echo "- {name: $1, kind: checkpoint, path: $2, fewshot: false}"; }

arm() {  # arm well encoder backbone walk-dir iid-dirs(dir:first:last ...) doses [extra flags...]
  a=$1; well=$2; enc=$3; bb=$4; walk=$5; iids=$6; doses=$7; shift 7
  [ -f $MAIN/$OUT/$a/summary.json ] && return
  f=$OUT/encoders_$a.yaml
  (
    [ -z "$well" ] && echo "- {name: floor, kind: pretrained, fewshot: false}" || echo "- {name: floor, kind: well, path: $well, fewshot: false}"
    for k in $doses; do for s in 1 2 3; do entry dmg_${k}_s${s}_t00846 outputs/p114/branch/${a}_$k/checkpoints/s$s/step00846.pt; done; done
    for s in 1 2 3 4 5; do entry walk_s${s}_end $walk/checkpoints/s$s/final.pt; done
    for i in $iids; do IFS=: read -r d lo hi <<< "$i"; for s in $(seq $lo $hi); do entry iid_s${s}_end $d/checkpoints/s$s/final.pt; done; done
    for s in 1 2 3 4 5; do for t in 00100 00212 00423 00846 01269; do entry walk_s${s}_t$t $walk/checkpoints/s$s/step$t.pt; done; done
  ) > $MAIN/$f || { echo "== $a: encoder list failed"; return; }
  echo "== $a $(grep -c name: $MAIN/$f) encoders $(date -u +%FT%TZ)"
  run python scripts/read_adaptation.py $GATE "$SCENES" encoder=$enc backbone=$bb "$@" "$GATETASKS" '~encoders' encoders_file=$f \
    hydra.run.dir=$OUT/$a
  echo "== $a exit $? $(date -u +%FT%TZ)"
}

{
  arm dino_simsiam wells/p125/dino_simsiam_heads.pt vit_b16_dino je outputs/p125/partG/drive/dino_simsiam_p9e-5_walk \
    "outputs/p125/partG/drive/dino_simsiam_p9e-5_iid:1:5 outputs/p114/drive/dino_simsiam_iid_6to15:6:15" \
    "dose0 noise0p5 noise0p65 noise0p75 noise0p875 reinit4"
  arm mae_je wells/p125/mae_je_heads.pt vit_b16_mae je outputs/p125/drive/mae_je_walk \
    "outputs/p125/drive/mae_je_iid:1:5 outputs/p114/drive/mae_je_iid_6to15:6:15" \
    "dose0 noise0p3 noise0p4 noise0p5 noise0p65 reinit2"
  arm dino_dino '' vit_b16_dino dino outputs/p125/drive/dino_dino_walk \
    "outputs/p125/drive/dino_dino_iid:1:3 outputs/p114/drive/dino_dino_iid_4to15:4:15" \
    "dose0 noise0p3 noise0p5 noise0p65 noise0p75 reinit4"
  arm mae wells/p114/mae_dec512_heads.pt vit_b16_mae mae outputs/p114/drive/mae_walk "outputs/p114/drive/mae_iid:1:15" \
    "dose0 noise0p4 noise0p5 noise0p65 noise0p875 reinit2" $DEC
  n=$(ls $MAIN/$OUT/dino_simsiam/summary.json $MAIN/$OUT/mae_je/summary.json $MAIN/$OUT/dino_dino/summary.json $MAIN/$OUT/mae/summary.json 2>/dev/null | wc -l)
  echo "$n of 4 arms read"; echo "P131_Q1_READS_DONE $(date -u +%FT%TZ)"
} >> $MAIN/$OUT/reads.log 2>&1
