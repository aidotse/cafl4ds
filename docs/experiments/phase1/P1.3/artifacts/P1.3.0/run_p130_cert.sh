#!/bin/bash
# P1.3.0, Track A — certification on the new image (Ubuntu 24.04, PyTorch 2.13).
# Card 0: the zero-lr certificate on every arm (60 steps at lr 0 from each arm's start, each start saved before its first
#   step; scripts/check_zero_lr.py then compares the read encoder bit for bit), then the DINO-init SimSiam reference
#   drives (P1.2.5's claim arm: protections, lr 9e-5, walk, seeds 1-3, P1.2.5's checkpoints) and a repeat of seed 1.
# Card 1: the MAE-init JE reference drives (protections, lr 3e-5, walk, seeds 1-3) and a repeat of seed 1.
# The reference drives run P1.2.5's recipes and wells unchanged, so they compare with P1.2.5's seeds 1-3 directly. The
# repeats give the run-to-run floor (same seed, same config, run twice on this image). At batch 32 they are also the
# batch scout's first level (P1.3.1, Question 8). The audit's drive flags change nothing on these JE drives (no EMA, no
# MAE decoder, no max_images), so they hold under P1.3's flags too.
set -uf  # -f: the Hydra list overrides below hold brackets; no globbing
cd /home/mauricio/projects/cafl4ds
SCENES='data.scenes=["city street",highway,residential]'
BDD=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k; OUT=outputs/p130/cert
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds
mkdir -p $OUT
run() { card=$1; shift; ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE \
  gaudi-env-cafl4ds:latest $card "$@"; }
DIET="data=bdd data.split=train data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache bdd_root=$BDD \
 device=hpu img_size=224 stream.support_per_canary=100 stream.query_per_canary=100 stream.stratify_canary=true \
 stream.well_fraction=0.05 stream.select_support_per_canary=450 stream.select_query_per_canary=450"
DIET122="${DIET/select_support_per_canary=450/select_support_per_canary=150}"; DIET122="${DIET122/select_query_per_canary=450/select_query_per_canary=150}"
PROTECT="gate_arms=false eval_every=25 param_groups.layer_decay=0.75 param_groups.no_decay=true study=P1.3.0"
SIM="encoder=vit_b16_dino backbone=je"; MAEJE="encoder=vit_b16_mae backbone=je"
DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'
WS=wells/p125/dino_simsiam_heads.pt; WM=wells/p125/mae_je_heads.pt; WMAE=wells/p122/mae_dec512_heads.pt
ZERO="optim.lr=0.0 stream.order=walk checkpoint_legs=final checkpoint_start=true max_steps=60 seeds=[1]"
CKPT="checkpoint_legs=steps checkpoint_steps=[100,0.125,0.25,0.5,0.75]"

zero() {  # name, well ('' = none), drive overrides...
  name=$1; well=$2; shift 2
  d=$OUT/zero_lr/$name
  [ -f $d/checkpoints/s1/final.pt ] || run 0 python scripts/run_deploy_harness.py "$@" $PROTECT $ZERO \
    ${well:+well=$well} hydra.run.dir=$d
  uv run python scripts/check_zero_lr.py --start $d/checkpoints/s1/step00000.pt --end $d/checkpoints/s1/final.pt \
    --out $OUT/zero_lr/$name.json
  [ -z "$well" ] || uv run python scripts/check_zero_lr.py --start $well --end $d/checkpoints/s1/final.pt \
    --out $OUT/zero_lr/${name}_vs_well.json
}

card0() {
  zero dino_simsiam $WS $DIET "$SCENES" $SIM
  zero mae_je $WM $DIET "$SCENES" $MAEJE
  zero mae $WMAE $DIET122 "$SCENES" encoder=vit_b16_mae backbone=mae $DEC param_groups.decoder_pos_embed_no_decay=true
  zero dino_dino '' $DIET "$SCENES" encoder=vit_b16_dino backbone=dino
  [ -f $OUT/drive/dino_simsiam_walk/checkpoints/s3/final.pt ] || run 0 python scripts/run_deploy_harness.py $DIET "$SCENES" \
    $SIM $PROTECT optim.lr=9e-5 stream.order=walk well=$WS $CKPT 'seeds=[1,2,3]' hydra.run.dir=$OUT/drive/dino_simsiam_walk
  [ -f $OUT/drive/dino_simsiam_walk_rep/checkpoints/s1/final.pt ] || run 0 python scripts/run_deploy_harness.py $DIET \
    "$SCENES" $SIM $PROTECT optim.lr=9e-5 stream.order=walk well=$WS $CKPT 'seeds=[1]' \
    hydra.run.dir=$OUT/drive/dino_simsiam_walk_rep
}

card1() {
  [ -f $OUT/drive/mae_je_walk/checkpoints/s3/final.pt ] || run 1 python scripts/run_deploy_harness.py $DIET "$SCENES" \
    $MAEJE $PROTECT optim.lr=3e-5 stream.order=walk well=$WM $CKPT 'seeds=[1,2,3]' hydra.run.dir=$OUT/drive/mae_je_walk
  [ -f $OUT/drive/mae_je_walk_rep/checkpoints/s1/final.pt ] || run 1 python scripts/run_deploy_harness.py $DIET "$SCENES" \
    $MAEJE $PROTECT optim.lr=3e-5 stream.order=walk well=$WM $CKPT 'seeds=[1]' hydra.run.dir=$OUT/drive/mae_je_walk_rep
}

case "${1:-all}" in
  card0) card0 >> $OUT/card0.log 2>&1 ;;
  card1) card1 >> $OUT/card1.log 2>&1 ;;
  all) card0 >> $OUT/card0.log 2>&1 & card1 >> $OUT/card1.log 2>&1 & wait; echo P130_CERT_DONE >> $OUT/card0.log ;;
esac
