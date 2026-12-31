#!/bin/bash
# The tuned linear rung of the two long DINO-init SimSiam drives (walk and shuffled twin), one pass, one reader: C by P1.3.1's rule, 25 probe fits.
set -uf
cd /home/mauricio/projects/cafl4ds-runs-tuned || exit 1
MAIN=/home/mauricio/projects/cafl4ds; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p130/long_tuned; CARD=$1
f=$MAIN/$OUT/encoders.yaml; W=outputs/p130/smoke_long/simsiam/checkpoints/s1; T=outputs/p130/smoke_long_iid/simsiam/checkpoints/s1
{ echo "- {name: start, kind: checkpoint, path: $W/step00000.pt}"
  for k in step07200 final; do echo "- {name: walk_$k, kind: checkpoint, path: $W/$k.pt}"; echo "- {name: twin_$k, kind: checkpoint, path: $T/$k.pt}"; done; } > $f
{ echo "== long_tuned from $(git rev-parse --short HEAD) $(date -u +%FT%TZ)"
  ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE -m $MAIN/outputs:/workspace/outputs gaudi-env-cafl4ds:latest $CARD \
    python scripts/read_adaptation.py data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
    data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
    'data.scenes=["city street",highway,residential]' device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean cls_rungs=true \
    isolate_rng=true "pool.fit_seeds=[$(seq -s, 0 24)]" probe_strength.rule=cv encoder=vit_b16_dino backbone=je 'tasks=[scene,"presence_cell:traffic light"]' \
    '~encoders' encoders_file=$OUT/encoders.yaml hydra.run.dir=$OUT/read
  echo "LONG_TUNED_DONE exit $? $(date -u +%FT%TZ)"; } >> $MAIN/$OUT/long_tuned.log 2>&1
