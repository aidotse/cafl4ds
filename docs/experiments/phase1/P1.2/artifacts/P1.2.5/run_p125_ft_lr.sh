#!/bin/bash
# The fine-tune learning-rate check (READING.md beside this file). Usage: run_ft_lr.sh <card>. Skips what exists.
set -uf
cd /home/mauricio/projects/cafl4ds-runs || exit 1
MAIN=/home/mauricio/projects/cafl4ds; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=outputs/p12tuned/ft_lr; CARD=$1; CK=$SHARE/outputs/p125/drive/dino_dino_walk/checkpoints
run() { ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE:ro -m $MAIN/outputs:/workspace/outputs \
  gaudi-env-cafl4ds:latest $CARD "$@"; }
POOL="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true data.drivable_dir=$GEO/drivable/labels/val
 data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4
 threads=6 readout=mean isolate_rng=true encoder=vit_b16_dino"
SCENES='data.scenes=["city street",highway,residential]'
pick() { # name draws extra...
  local n=$1 d=$2; shift 2
  [ -f $MAIN/$OUT/select/$n/lr_select.json ] || run python scripts/read_adaptation.py $POOL "$SCENES" mode=select_lr probe_per_class=250 \
    fewshot.select_task=scene fewshot.select_k=100 fewshot.val_per_class=200 'fewshot.lr_grid=[1e-6,3e-6,1e-5,3e-5]' fewshot.draws=$d "$@" \
    hydra.run.dir=$OUT/select/$n >> $MAIN/$OUT/$n.log 2>&1
  echo "== pick $n, exit $? $(date -u +%T)"
}
{
  echo "== ft_lr from $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
  pick frozen 10
  for s in 1 2 3 4 5; do pick walk_s$s 4 backbone=dino '~encoders' "+encoders=[{name: walk_s$s, kind: checkpoint, path: $CK/s$s/final.pt}]"; done
  python3 - $MAIN/$OUT <<'P'
import json, sys
from pathlib import Path
o = Path(sys.argv[1]); mean = lambda v: sum(v) / len(v)
def best(files):
    s = [json.loads(f.read_text())["scores"] for f in files]
    m = {lr: mean([mean(x[lr]) for x in s]) for lr in s[0]}
    return max(m, key=lambda lr: (round(m[lr], 12), float(lr) == 1e-5)), m
f, fm = best([o / "select/frozen/lr_select.json"]); a, am = best([o / f"select/walk_s{i}/lr_select.json" for i in range(1, 6)])
(o / "picks.json").write_text(json.dumps({"frozen": f, "adapted": a, "frozen_means": fm, "adapted_means": am}, indent=1)); print("picks", f, a, fm, am)
P
  for side in frozen adapted; do
    lr=$(python3 -c "import json;print(json.load(open('$MAIN/$OUT/picks.json'))['$side'])") || break
    python3 -c "import sys;sys.exit(float('$lr')==1e-5)" || { echo "$side stays at 1e-5: on file"; continue; }
    l=$OUT/encoders_$side.yaml
    if [ $side = frozen ]; then echo "- {name: floor, kind: pretrained}" > $MAIN/$l
    else for s in 1 2 3 4 5; do echo "- {name: walk_s$((s-1))_end, kind: checkpoint, path: $CK/s$s/final.pt}"; done > $MAIN/$l; fi
    [ -f $MAIN/$OUT/read_$side/summary.json ] || run python scripts/read_adaptation.py $POOL "$SCENES" backbone=dino 'tasks=[scene,"presence_cell:traffic light"]' \
      'fewshot.tasks=[scene,"presence_cell:traffic light"]' fewshot.enabled=true fewshot.lr=$lr '~encoders' encoders_file=$l \
      hydra.run.dir=$OUT/read_$side >> $MAIN/$OUT/read_$side.log 2>&1
    echo "== read $side at $lr, exit $? $(date -u +%T)"
  done
  echo "FT_LR_DONE $(date -u +%FT%TZ)"
} >> $MAIN/$OUT/ft_lr.log 2>&1
