#!/bin/bash
# P1.3.1, Question 1, addition — MAE-init JE's shuffled drives before their end (steps 846 and 1269, seeds 6-15), for the natural-loss
# check on ten probe fits. As run_p131_q1_reads.sh: re-read saved checkpoints on the frozen rungs, with per-image probabilities and ten probe fits, on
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


{
  f=$OUT/encoders_mae_je_iid_mid.yaml
  ( for t in 00846 01269; do for s in $(seq 6 15); do entry iid_s${s}_t$t outputs/p114/drive/mae_je_iid_6to15/checkpoints/s$s/step$t.pt; done; done ) > $MAIN/$f || exit 3
  echo "== mae_je_iid_mid $(date -u +%FT%TZ)"
  run python scripts/read_adaptation.py $GATE "$SCENES" encoder=vit_b16_mae backbone=je "$GATETASKS" '~encoders' encoders_file=$f hydra.run.dir=$OUT/mae_je_iid_mid
  echo "== mae_je_iid_mid exit $? $(date -u +%FT%TZ)"; echo P131_Q1_MID_DONE
} >> $MAIN/$OUT/reads_mid.log 2>&1
