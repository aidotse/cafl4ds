#!/usr/bin/env bash
# P1.2 audit A2 (docs/experiments/audits/P1.2.md): the zero-lr certificate for DINO-init DINO. One card, drives only.
#   cert:    DINO's objective from DINO's released checkpoint at optim.lr=0, the fixed build (the student starts as the
#            teacher's copy, the teacher moves by an exact lerp): the read encoder (the teacher) must end bit for bit
#            at B5-DINO. 300 steps of the walk, as Part E's short drives; the momentum ramp is scheduled over the full
#            drive, so by step 300 the as-run build had replaced ~69% of the teacher with the released student.
#   control: the same drive as P1.2.5 ran it (ssl.student_from_teacher=false ssl.lerp_ema=false): the positive
#            control, whose teacher should drift toward the released student at lr 0.
# Same diet and protections recipe as run_p125_third.sh's DINO drives; each saves only its end checkpoint
# (checkpoint_legs=final). Then, on the host (CPU):
#   uv run python outputs/p12audit/check_a2cert.py outputs/p12audit/a2cert/cert/checkpoints/s0/final.pt
#   uv run python outputs/p12audit/check_a2cert.py outputs/p12audit/a2cert/control/checkpoints/s0/final.pt
# Usage: bash outputs/p12audit/run_p12audit_a2cert.sh <cert|control|both|dry> [card, default 0]  (from the repo root)
set -u
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p12audit/a2cert
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; SH=$SHARE/outputs/p12audit/a2cert
CARD=${2:-0}
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
DIET="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=450 stream.select_query_per_canary=450"
PROTECT="gate_arms=false eval_every=25 param_groups.layer_decay=0.75 param_groups.no_decay=true study=P1.2-audit"
DINO="encoder=vit_b16_dino backbone=dino"

link() {  # a run dir on the share (a DINO checkpoint is ~0.85 GB), linked from $OUT
  mkdir -p $SH/$1 $OUT; [ -e $OUT/$1 ] || ln -s $SH/$1 $OUT/$1
}

drive() {  # name, extra flags...
  name=$1; shift; link $name
  [ -f $OUT/$name/checkpoints/s0/final.pt ] || run $CARD python scripts/run_deploy_harness.py $DIET "$SCENES" $DINO \
    $PROTECT optim.lr=0 stream.order=walk max_steps=300 checkpoint_legs=final 'seeds=[0]' "$@" hydra.run.dir=$SH/$name
}

cert() { drive cert; }
control() { drive control ssl.student_from_teacher=false ssl.lerp_ema=false; }
both() { cert; control; }

dry() {
  echo "card $CARD; cert -> $SH/cert, control -> $SH/control"
  echo "flags: $DIET $SCENES $DINO $PROTECT optim.lr=0 stream.order=walk max_steps=300 checkpoint_legs=final seeds=[0]"
}

# One braced block ending in exit: bash parses it whole before running, so editing this file mid-run is safe.
{ mkdir -p $OUT; [ "$1" = dry ] && { dry; exit; }; "$1" > $OUT/$1.log 2>&1; echo "P12AUDIT_A2CERT_$1_DONE" >> $OUT/$1.log; exit; }
