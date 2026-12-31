#!/bin/bash
# The same ceilings at one lower rate, 3e-6, since 1e-5 won at the grid's edge; no frozen layers here. Usage: run_ceilings.sh <card> <name> <task>...
set -uf
cd /home/mauricio/projects/cafl4ds-runs-ceiling || exit 1
MAIN=/home/mauricio/projects/cafl4ds; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; OUT=outputs/p131/ceilings; CARD=$1; N=$2; shift 2
tasks=$(printf '"%s",' "$@"); [ -f $MAIN/$OUT/$N/DONE ] && exit 0
./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE -m $MAIN/outputs:/workspace/outputs gaudi-env-cafl4ds:latest $CARD \
  python scripts/read_adaptation.py mode=ceiling data=bdd bdd_root=$BDD data.boxes=true data.min_canary_count=50 data.pixel_dtype=uint8 \
  data.cache_dir=/workspace/outputs/cache 'data.scenes=["city street",highway,residential]' device=hpu img_size=224 pool.split=train pool.max_images=14000 \
  threads=6 readout=mean cls_rungs=false "blocks=[12]" 'ceiling.lr_grid=[3e-6]' encoder=vit_b16_dino "tasks=[${tasks%,}]" \
  hydra.run.dir=$OUT/$N > $MAIN/$OUT/$N.log 2>&1
rc=$?; [ $rc = 0 ] && touch $MAIN/$OUT/$N/DONE; echo "CEILING_DONE $N exit $rc $(date -u +%FT%TZ)" >> $MAIN/$OUT/ceilings.log
