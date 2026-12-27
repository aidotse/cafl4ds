#!/bin/bash
# P1.3.0, Track B — the smoke drive at the target horizon: 512,000 frames (16,000 steps at batch 32) of a fleet day, five
# cycles, with everything P1.3.3-P1.3.6 read logged. Card 0: DINO-init SimSiam. Card 1: DINO-init DINO, whose start needs
# no settled heads. An engineering check: no result is read from it.
#   - Schedules do not depend on the drive's length (100 warmup steps; DINO's momentum ramps over 1,600 steps to 0.9995).
#   - Each drive is killed once on purpose, after its first full state past KILL_AT steps, and relaunched with the same
#     command, so the long drive also tests the resume.
#   - Then the referee's frozen rungs read the start, the middle and the end.
# The recipe is P1.2.5's, not P1.3.2's choice, and the momentum's values are placeholders. SimSiam's settled start is
# P1.2.5's, whose reservations differ from this stream's: resume_check_split=false, on purpose.
# Waits for the cost model, which needs a quiet machine. Runs from the pinned checkout.
# For a trial: SKIP_WAIT=1, OUT=..., STEPS=..., KILL_AT=..., EXTRA='...'.
set -uf
cd /home/mauricio/projects/cafl4ds-runs || exit 1
MAIN=/home/mauricio/projects/cafl4ds
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=${OUT:-outputs/p130/smoke_long}; STEPS=${STEPS:-}; KILL_AT=${KILL_AT:-5000}; EVERY=${EVERY:-500}; EXTRA=${EXTRA:-}
mkdir -p $MAIN/$OUT
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  -m $MAIN/outputs:/workspace/outputs -m $MAIN/wells:/workspace/wells:ro gaudi-env-cafl4ds:latest $card "$@"; }
COMMON="data=bdd_clips bdd_root=$BDD stream=video stream/path=fleet_day stream.n_frames=512000 device=hpu img_size=224 \
 gate_arms=false eval_every=25 monitor.continuous=true monitor.keep_device_rng=true batch_diversity=true param_groups.layer_decay=0.75 param_groups.no_decay=true \
 schedule=warmup_constant schedule.warmup_steps=100 checkpoint_every=${CKPT:-800} checkpoint_start=true full_state.every=$EVERY \
 full_state.final=true study=P1.3.0 seeds=[1] ${STEPS:+max_steps=$STEPS} $EXTRA"
SIM="encoder=vit_b16_dino backbone=je optim.lr=9e-5 well=wells/p125/dino_simsiam_heads.pt resume_check_split=false"
DINO="encoder=vit_b16_dino backbone=dino optim.lr=1e-5 ssl.momentum_ramp_steps=1600 ssl.teacher_momentum_end=0.9995"

drive() {  # card, name, overrides...
  card=$1; name=$2; shift 2; d=$MAIN/$OUT/$name; log=$MAIN/$OUT/$name.log
  [ -f $d/checkpoints/s1/finished.json ] && return
  if [ ! -f $d/killed ]; then
    ( while :; do sleep 5
        s=$(grep -aoE "full state at step [0-9]+" $log 2>/dev/null | tail -1 | grep -oE "[0-9]+$")
        if [ -n "$s" ] && [ "$s" -ge "$KILL_AT" ]; then
          # only this drive's own container, found by its run directory
          for c in $(docker ps -q); do docker inspect -f '{{.Args}}' $c | grep -q "hydra.run.dir=$OUT/$name\b" && docker kill $c >/dev/null; done
          mkdir -p $d; echo "killed after the state at step $s $(date -u +%FT%TZ)" | tee -a $log > $d/killed; break
        fi
        [ -f $d/checkpoints/s1/finished.json ] && break
      done ) & w=$!
    echo "== $name $(date -u +%FT%TZ)"
    run $card python scripts/run_deploy_harness.py $COMMON "$@" hydra.run.dir=$OUT/$name >> $log 2>&1; echo "== $name first launch exit $? $(date -u +%FT%TZ)"
    sleep 6; kill $w 2>/dev/null
  fi
  [ -f $d/checkpoints/s1/finished.json ] || run $card python scripts/run_deploy_harness.py $COMMON "$@" hydra.run.dir=$OUT/$name >> $log 2>&1
  echo "== $name relaunch exit $? $(date -u +%FT%TZ)"
}
read_back() {  # card, name, backbone: the referee's frozen rungs at the start, the middle and the end
  card=$1; name=$2; c=$OUT/$name/checkpoints/s1; f=$OUT/encoders_$name.yaml
  mid=$(ls $MAIN/$c | grep -E '^step[0-9]+\.pt$' | sort | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  for k in step00000.pt $mid final.pt; do echo "- {name: ${k%.pt}, kind: checkpoint, path: $c/$k, fewshot: false}"; done > $MAIN/$f
  run $card python scripts/read_adaptation.py data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
    data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
    'data.scenes=["city street",highway,residential]' device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean \
    cls_rungs=true save_proba=true isolate_rng=true fewshot.enabled=false 'pool.fit_seeds=[0,1,2,3,4,5,6,7,8,9]' encoder=vit_b16_dino \
    backbone=$3 'tasks=[scene,"presence_cell:traffic light"]' '~encoders' encoders_file=$f hydra.run.dir=$OUT/read_$name >> $MAIN/$OUT/$name.log 2>&1
  echo "== read_$name exit $? $(date -u +%FT%TZ)"
}
{
  until [ -n "${SKIP_WAIT:-}" ] || grep -q "^P130_COST_DONE" $MAIN/outputs/p130/cost/cost.log 2>/dev/null; do sleep 60; done
  echo "== smoke_long from $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
  ( drive 0 simsiam $SIM; read_back 0 simsiam je ) & ( drive 1 dino $DINO; read_back 1 dino dino ) & wait
  echo "P130_SMOKE_LONG_DONE $(date -u +%FT%TZ)"
} >> $MAIN/$OUT/smoke_long.log 2>&1
