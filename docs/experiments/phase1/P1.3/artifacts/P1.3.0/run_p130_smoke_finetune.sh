#!/bin/bash
# P1.3.0: the referee's fine-tune rungs on the long SimSiam drive's three saved checkpoints, with the
# certification reads' own settings (3 label draws, lr 1e-5, 10 and 100 labels per class). One card, about 15 minutes.
set -uf
MAIN=/home/mauricio/projects/cafl4ds; cd ${PIN:-$MAIN} || exit 1  # PIN: a clean checkout at c39f0c3, as run
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry; OUT=outputs/p130/smoke_long
C=$OUT/simsiam/checkpoints/s1; F=$OUT/encoders_simsiam_ft.yaml
for k in step00000 step07200 final; do echo "- {name: $k, kind: checkpoint, path: $C/$k.pt, fewshot: true}"; done > $MAIN/$F
./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE -m $MAIN/outputs:/workspace/outputs \
  -m $MAIN/wells:/workspace/wells:ro gaudi-env-cafl4ds:latest 0 python scripts/read_adaptation.py data=bdd bdd_root=$BDD \
  data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true data.drivable_dir=$GEO/drivable/labels/val \
  data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
  'data.scenes=["city street",highway,residential]' device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 \
  readout=mean cls_rungs=true save_proba=true isolate_rng=true encoder=vit_b16_dino backbone=je \
  'tasks=[scene,"presence_cell:traffic light"]' 'fewshot.tasks=[scene,"presence_cell:traffic light"]' fewshot.enabled=true \
  fewshot.lr=1e-5 '~encoders' encoders_file=$F hydra.run.dir=$OUT/read_simsiam_ft
echo "exit $?"
