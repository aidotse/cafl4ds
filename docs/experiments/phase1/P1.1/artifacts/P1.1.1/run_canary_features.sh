#!/bin/bash
# Features of the C6 states (audit C6: the shuffled branches at lr 1e-4, with and without forced collapse, at step 100 and
# at the end) on the canary's frames, for canary_own_c.py. CPU, about 7 minutes; the damage branches' features are P1.1.2's.
# Run from the repo root: bash docs/experiments/phase1/P1.1/artifacts/P1.1.1/run_canary_features.sh
set -euo pipefail
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-8} MKL_NUM_THREADS=${MKL_NUM_THREADS:-8}
OUT=${OUT:-outputs/p114_tuned/fallout/c6}
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds/data
.venv/bin/python scripts/extract_block_features.py data=bdd data.split=val data.min_canary_count=50 \
  bdd_root=$SHARE/bdd100k device=cpu img_size=224 encoder=vit_b16_mae \
  encoder.state_dict_path=$SHARE/cifar100/mae_pretrain_vit_base.pth \
  stream.support_per_canary=45 stream.query_per_canary=45 stream.stratify_canary=true stream.well_fraction=0.5 \
  stream.select_support_per_canary=150 stream.select_query_per_canary=150 stream.well_overlap=0.0 gate_arms=false \
  eval_every=1 study=P1.1.1 backbone=je well=wells/p110_deep/je_o0.0.pt \
  "lens.drives=[outputs/p111/c6/dial_iid_alpha0.0_lr1e-4,outputs/p111/c6/dial_iid_alpha1.0_lr1e-4]" "lens.branches=[]" \
  hydra.run.dir=$OUT
