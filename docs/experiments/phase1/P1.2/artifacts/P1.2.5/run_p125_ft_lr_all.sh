#!/bin/bash
# Every arm's fine-tunes with a learning rate of its own, per task (outputs/p12tuned/ft_lr_all/READING.md, written before the first result). Usage: run_p125_ft_lr_all.sh <card>, once per card.
# Both workers draw from one list; a job is claimed by its lock folder. Finished jobs are skipped: to resume, empty lock/ and start again.
set -uf
cd /home/mauricio/projects/cafl4ds-runs || exit 1
MAIN=/home/mauricio/projects/cafl4ds; SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=outputs/p12tuned/ft_lr_all; H=$MAIN/$OUT; CARD=$1; LOG=$H/card$CARD.log
run() { ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE:ro -m $MAIN/outputs:/workspace/outputs gaudi-env-cafl4ds:latest $CARD "$@"; }
POOL="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true data.drivable_dir=$GEO/drivable/labels/val
 data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache device=hpu img_size=224 pool.split=val pool.fit_fraction=0.4
 threads=6 readout=mean isolate_rng=true"
SCENES='data.scenes=["city street",highway,residential]'
MAE="ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0"
say() { echo "$* $(date -u +%FT%TZ)" >> $LOG; }
work() { # phase
  local phase=$1 name start bb path task draws lr extra rc
  while IFS='|' read -r name start bb path task draws lr <&3; do
    mkdir $H/lock/$phase.$name 2>/dev/null || continue
    extra=""; [ $bb = mae ] && extra=$MAE
    if [ $phase = read ]; then
      [ -f $H/read/$name/summary.json ] || run python scripts/read_adaptation.py $POOL "$SCENES" encoder=vit_b16_$start backbone=$bb $extra "tasks=[\"$task\"]" \
        "fewshot.tasks=[\"$task\"]" fewshot.enabled=true fewshot.lr=$lr '~encoders' encoders_file=$OUT/$path hydra.run.dir=$OUT/read/$name > $H/read/$name.log 2>&1
    else
      local who=(); [ "$path" = - ] || who=('~encoders' "+encoders=[{name: x, kind: checkpoint, path: $path}]")
      [ -f $H/select/$name/lr_select.json ] || run python scripts/read_adaptation.py $POOL "$SCENES" encoder=vit_b16_$start backbone=$bb $extra mode=select_lr \
        probe_per_class=250 "fewshot.select_task=\"$task\"" fewshot.select_k=100 fewshot.val_per_class=200 "fewshot.lr_grid=[$lr]" fewshot.draws=$draws "${who[@]}" \
        hydra.run.dir=$OUT/select/$name > $H/select/$name.log 2>&1
    fi
    rc=$?; [ $rc = 0 ] && touch $H/lock/$phase.$name/done || touch $H/lock/$phase.$name/failed; say "$phase $name exit $rc"
  done 3< $H/$phase.txt
}
settle() { # phase: wait until every job of it is done; stop if one failed
  while IFS='|' read -r name _ <&4; do
    until [ -f $H/lock/$1.$name/done ]; do [ -f $H/lock/$1.$name/failed ] && { say "STOP: $1 $name failed"; exit 1; }; sleep 5; done
  done 4< $H/$1.txt
}
list() { # phase: one worker writes the list, the other waits for it
  if mkdir $H/lock/list.$1 2>/dev/null; then python3 $H/jobs.py $1 > $H/$1.tmp && mv $H/$1.tmp $H/$1.txt || { say "STOP: list $1"; exit 1; }
  else until [ -f $H/$1.txt ]; do sleep 1; done; fi
}
say "start card $CARD from $(git rev-parse --short HEAD)"
for phase in select extend read; do list $phase; work $phase; settle $phase; done
say FT_LR_ALL_DONE
