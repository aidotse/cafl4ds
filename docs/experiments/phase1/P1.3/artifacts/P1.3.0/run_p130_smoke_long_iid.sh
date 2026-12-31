#!/bin/bash
# P1.3.0 — the shuffled twin of the long DINO-init SimSiam drive (outputs/p130/smoke_long/simsiam): the same code, start,
# seed, recipe, length and frames, in shuffled order (stream.order=iid, shuffled within each cycle). One change more: this
# drive is not killed on purpose. Then the referee reads the start, step 7,200 and the end: kNN and linear on ten probe
# fits, and the fine-tunes on the walk's three label draws. One card (CARD, default 0), about 3 h 20 min.
# Runs from the pinned checkout the walk ran from. A drive that stops goes on from its last full state on relaunch.
# For a trial: OUT=... STEPS=... NO_READ=1.
set -uf
cd /home/mauricio/projects/cafl4ds-runs || exit 1
MAIN=/home/mauricio/projects/cafl4ds
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=${OUT:-outputs/p130/smoke_long_iid}; STEPS=${STEPS:-}; CARD=${CARD:-0}
mkdir -p $MAIN/$OUT
run() { ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  -m $MAIN/outputs:/workspace/outputs -m $MAIN/wells:/workspace/wells:ro gaudi-env-cafl4ds:latest $CARD "$@"; }
d=$MAIN/$OUT/simsiam; c=$OUT/simsiam/checkpoints/s1
{
  echo "== smoke_long_iid from $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
  for try in 1 2 3; do
    [ -f $d/checkpoints/s1/finished.json ] && break
    run python scripts/run_deploy_harness.py data=bdd_clips bdd_root=$BDD stream=video stream/path=fleet_day \
      stream.n_frames=512000 stream.order=iid device=hpu img_size=224 gate_arms=false eval_every=25 monitor.continuous=true \
      monitor.keep_device_rng=true batch_diversity=true param_groups.layer_decay=0.75 param_groups.no_decay=true \
      schedule=warmup_constant schedule.warmup_steps=100 checkpoint_every=800 checkpoint_start=true full_state.every=500 \
      full_state.final=true study=P1.3.0 seeds=[1] encoder=vit_b16_dino backbone=je optim.lr=9e-5 \
      well=wells/p125/dino_simsiam_heads.pt resume_check_split=false ${STEPS:+max_steps=$STEPS} \
      hydra.run.dir=$OUT/simsiam >> $MAIN/$OUT/simsiam.log 2>&1
    echo "== drive, launch $try, exit $? $(date -u +%FT%TZ)"
  done
  if [ -z "${NO_READ:-}" ] && [ -f $d/checkpoints/s1/finished.json ] && [ ! -f $MAIN/$OUT/read_simsiam/summary.json ]; then
    f=$OUT/encoders_simsiam.yaml
    for k in step00000 step07200 final; do echo "- {name: $k, kind: checkpoint, path: $c/$k.pt, fewshot: true}"; done > $MAIN/$f
    run python scripts/read_adaptation.py data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json \
      data.boxes=true data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 \
      data.cache_dir=/workspace/outputs/cache 'data.scenes=["city street",highway,residential]' device=hpu img_size=224 \
      pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean cls_rungs=true save_proba=true isolate_rng=true \
      'pool.fit_seeds=[0,1,2,3,4,5,6,7,8,9]' encoder=vit_b16_dino backbone=je 'tasks=[scene,"presence_cell:traffic light"]' \
      'fewshot.tasks=[scene,"presence_cell:traffic light"]' fewshot.enabled=true fewshot.lr=1e-5 '~encoders' \
      encoders_file=$f hydra.run.dir=$OUT/read_simsiam >> $MAIN/$OUT/read_simsiam.log 2>&1
    echo "== read, exit $? $(date -u +%FT%TZ)"
  fi
  echo "SMOKE_LONG_IID_DONE $(date -u +%FT%TZ)"
} >> $MAIN/$OUT/smoke_long_iid.log 2>&1
