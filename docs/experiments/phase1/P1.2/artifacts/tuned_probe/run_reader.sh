#!/bin/bash
# P1.2, tuned probe — the reader itself, by the rule, on P1.2.5's end checkpoints: the check that fit.py (which fits in
# parallel, on saved features) reads what scripts/read_adaptation.py reads. Usage: bash run_reader.sh <card>
set -uf  # -f: the Hydra lists hold brackets
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)" || exit 1
MAIN=${MAIN:-/home/mauricio/projects/cafl4ds}; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=outputs/p12tuned/reader; mkdir -p outputs wells
for b in je dino; do
  ./scripts/run_gaudi_dev.sh -m $SHARE -m /home/mauricio/.cache/torch -m "$MAIN/outputs:/workspace/outputs:ro" \
    -m "$MAIN/outputs/p12tuned:/workspace/outputs/p12tuned" -m "$MAIN/wells:/workspace/wells:ro" gaudi-env-cafl4ds:latest "$1" \
    python scripts/read_adaptation.py data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
    data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
    'data.scenes=["city street",highway,residential]' device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4 threads=${THREADS:-2} \
    readout=mean encoder=vit_b16_dino backbone=$b 'tasks=[scene,"presence_cell:traffic light"]' fewshot.enabled=false \
    'pool.fit_seeds=[0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24]' probe_strength.rule=cv \
    '~encoders' encoders_file=$OUT/encoders_$b.yaml hydra.run.dir=$OUT/$b
done
