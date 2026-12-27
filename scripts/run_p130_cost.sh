#!/bin/bash
# P1.3.0's cost model, the whole grid. It waits for the machine to be quiet, measures, and ends in P130_COST_DONE.
#
#   setsid nohup bash /home/mauricio/projects/cafl4ds-runs/scripts/run_p130_cost.sh > /dev/null 2>&1 &
#
# It runs from the checkout it lies in, which must hold the commit to be measured: start it from the pinned checkout, not
# from a working tree. Log: outputs/p130/cost/cost.log. Results: outputs/p130/cost/cells, one JSON per cell. Stopped and
# started again, it measures only the cells that have no result; cells that failed are tried again.
#
# Quiet means: the extraction and P1.3.1's Question 1 reads have written their end marks, no container holds a card, no
# process runs on one, and the host's CPUs are at most MAX_BUSY % busy over ten seconds. That must hold twice in a row,
# half a minute apart, before the first measurement. It is checked once more before every later group, so work that
# starts in between pauses the run. Every result also records how many cores the rest of the machine used meanwhile.
#
# For a trial: GROUPS_ONLY='regex' runs the groups whose names match; SKIP_WAIT=1 starts at once; DRY_RUN=1 prints the
# grid; OUT=... writes elsewhere; NOTE=... is kept in every result; EXTRA='...' adds overrides to every group;
# PREFIX='nice -n 15' puts a command before python in the container. The real run sets none of these.
set -uf  # -f: the Hydra list overrides below hold brackets; no globbing
CODE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); cd "$CODE" || exit 1
MAIN=/home/mauricio/projects/cafl4ds
SHARE=/mnt/pr_2018_scaleout_workdir/cafl4ds; BDD=$SHARE/data/bdd100k; GEO=$BDD/geometry
OUT=${OUT:-outputs/p130/cost}; NOTE=${NOTE:-}; CARD=${CARD:-0}; SKIP_WAIT=${SKIP_WAIT:-}; DRY_RUN=${DRY_RUN:-}
GROUPS_ONLY=${GROUPS_ONLY:-.}; MAX_BUSY=${MAX_BUSY:-8}; EXTRA=${EXTRA:-}; PREFIX=${PREFIX:-}; LOG=$MAIN/$OUT/cost.log
EXTRACT_LOG=${EXTRACT_LOG:-$MAIN/outputs/p130/extract/extract.log}; READS_LOG=${READS_LOG:-$MAIN/outputs/p131/q1/reads.log}
[ -n "$DRY_RUN" ] || mkdir -p "$MAIN/$OUT/cells" outputs wells  # the last two: where the container mounts the shared ones
[ -n "$DRY_RUN" ] || { exec 9> "$MAIN/$OUT/launcher.lock"; flock -n 9 || { echo "a launcher already writes to $OUT" | tee -a "$LOG" >&2; exit 1; }; }

run() {  # card, command...
  local card=$1; shift
  ./scripts/run_gaudi_dev.sh -m $BDD -m /home/mauricio/.cache/torch -m $SHARE:$SHARE -m $MAIN/outputs:/workspace/outputs \
    gaudi-env-cafl4ds:latest "$card" "$@"
}

# ---- is the machine quiet? ----

cpu_ticks() { awk '/^cpu /{printf "%.0f %.0f", $2+$3+$4+$7+$8+$9, $2+$3+$4+$5+$6+$7+$8+$9}' /proc/stat; }  # busy, all
busy_percent() {  # seconds: the host's CPU use over that time, in whole percent
  local a; a=$(cpu_ticks); sleep "$1"
  echo "$a $(cpu_ticks)" | awk '{printf "%d", 100*($3-$1)/($4-$2)}'
}
why_not_quiet() {  # seconds to watch the CPUs: the first reason found, or nothing
  grep -q P130_EXTRACT_DONE "$EXTRACT_LOG" 2>/dev/null || { echo "the extraction is running"; return; }
  grep -q P131_Q1_READS_DONE "$READS_LOG" 2>/dev/null || { echo "P1.3.1's reads are running"; return; }
  local id smi busy
  for id in $(docker ps -q); do
    docker inspect -f '{{range .HostConfig.Devices}}{{.PathOnHost}} {{end}}' "$id" 2>/dev/null | grep -q /dev/accel &&
      { echo "container $id holds a card"; return; }
  done
  mkdir -p "/tmp/hllog_$(id -u)"  # hl-smi needs a log folder it can write
  smi=$(HABANA_LOGS=/tmp/hllog_$(id -u) hl-smi 2>&1) || { echo "hl-smi fails"; return; }
  echo "$smi" | grep -q 'Compute Processes' || { echo "hl-smi lists no processes"; return; }
  echo "$smi" | sed -n '/Compute Processes/,$p' | grep -Eq '^\| +[0-9]+ +[0-9]+ ' && { echo "a process runs on a card"; return; }
  busy=$(busy_percent "$1")
  [ "$busy" -le "$MAX_BUSY" ] || echo "the host is $busy% busy"
}
wait_quiet() {  # checks in a row, seconds each: returns once that many found nothing
  [ -n "$SKIP_WAIT$DRY_RUN" ] && return
  local good=0 last='' why kind
  while [ $good -lt "$1" ]; do
    why=$(why_not_quiet "$2")
    if [ -z "$why" ]; then
      good=$((good + 1)); [ $good -lt "$1" ] && sleep "${QUIET_GAP:-30}"
    else
      good=0; kind=${why//[0-9]/}
      [ "$kind" = "$last" ] || echo "-- waiting: $why $(date -u +%FT%TZ)"
      last=$kind; sleep "${QUIET_POLL:-20}"
    fi
  done
}

# ---- the grid ----

DEC='ssl.decoder_dim=512 ssl.decoder_depth=8 ssl.decoder_heads=16 ssl.decoder_mlp_ratio=4.0'
declare -A ARM=(
  [simsiam_dino]='encoder=vit_b16_dino backbone=je'
  [simsiam_mae]='encoder=vit_b16_mae backbone=je'
  [mae]="encoder=vit_b16_mae backbone=mae $DEC"
  [dino]='encoder=vit_b16_dino backbone=dino'
)
declare -A SIZE=([224]='[224,224]' [384]='[384,384]' [224x400]='[224,400]')
CLIPS="data=bdd_clips bdd_root=$BDD stream=video stream/path=weather_by_weather stream.n_cycles=1 ${EXTRACTED_ONLY:+stream.extracted_only=true}"
SCENES='data.scenes=["city street",highway,residential]'; GATETASKS='tasks=[scene,"presence_cell:traffic light"]'
GATE="data=bdd bdd_root=$BDD data.labels_file=$GEO/bdd100k_labels_images_val_box2d.json data.boxes=true \
 data.drivable_dir=$GEO/drivable/labels/val data.min_canary_count=50 data.pixel_dtype=uint8 data.cache_dir=/workspace/outputs/cache \
 img_size=224 pool.split=val pool.fit_fraction=0.4 threads=8 readout=mean cls_rungs=true fewshot.enabled=true encoder=vit_b16_dino \
 backbone=je fewshot.lr=1e-5"

TOGETHER=''  # set while both cards measure: then the machine is never quiet, and is not asked to be
group() {  # card, name, command arguments...: one group in a container of its own
  local card=$1 name=$2; shift 2
  echo "$name" | grep -Eq "$GROUPS_ONLY" || return 0
  [ -n "$DRY_RUN" ] && { echo "card $card: $name: $*"; return 0; }
  [ -n "$TOGETHER" ] || wait_quiet 1 5
  echo "== $name card $card $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  run "$card" $PREFIX python scripts/measure_cost.py "$@" $EXTRA device=hpu cost.out=$OUT/cells "cost.note='$NOTE'" \
    hydra.run.dir=$OUT/hydra/$name \
    > "$MAIN/$OUT/log_$name.txt" 2>&1
  echo "== $name exit $? $(date -u +%FT%TZ)"
}
compute() {  # card, arm, size, saver, more overrides...
  local card=$1 arm=$2 size=$3 saver=$4; shift 4
  # shellcheck disable=SC2086
  group "$card" "compute_${arm}_${size}_$saver" ${ARM[$arm]} encoder.input_size=${SIZE[$size]} cost.kind=compute cost.arm=$arm cost.saver=$saver "$@"
}

both_cards() {  # is one cell's step as fast with the other card busy? alone, beside a second drive, alone again
  local one="${ARM[simsiam_dino]} encoder.input_size=[224,224] cost.kind=compute cost.arm=simsiam_dino cost.batches=[32]" t beside
  one="$one cost.free_steps=0 cost.phase_steps=0"
  # shellcheck disable=SC2086
  for t in alone1 beside alone2; do
    [ -f "$MAIN/$OUT/cells/compute_simsiam_dino_224_none_${t}_b32.json" ] && continue
    wait_quiet 1 5
    if [ $t = beside ]; then
      TOGETHER=1
      group 1 both_cards_other $one cost.tag=other_card_$(date +%s) cost.steps=400 cost.budget_s=${OTHER_CARD_S:-120} & beside=$!
      sleep "${HEAD_START:-40}"  # until its warm-up is over
    fi
    group 0 "both_cards_$t" $one cost.tag=$t cost.steps=40 cost.budget_s=45
    [ $t = beside ] && { wait $beside; TOGETHER=''; }
  done
  run "$CARD" python scripts/summarize_cost.py both_cards "$OUT/cells"
}

# The training steps. Batch 32 and 128 are timed. The largest batch is looked for without a saver and with each saver.
compute_groups() {  # a list of "arm size saver overrides", the ones that matter most first
  local size arm
  for size in 224 384 224x400; do for arm in simsiam_dino dino mae; do
    echo "$arm $size none cost.find_max=true$([ $size = 224 ] && echo ' cost.storage=true')"
  done; done
  for size in 224 384 224x400; do for arm in simsiam_dino dino mae; do
    echo "$arm $size checkpoint cost.find_max=true"; echo "$arm $size bf16 cost.find_max=true"
  done; done
  echo "simsiam_mae 224 none cost.batches=[32] cost.storage=true"  # the same network as simsiam_dino: a check, not a grid
}
one_card() {  # card, every-nth, offset: works through its share of the list
  local card=$1 n=$2 at=$3 i=0 line
  while read -r line; do
    i=$((i + 1)); [ $(((i - 1) % n)) -eq "$at" ] || continue
    # shellcheck disable=SC2086
    compute $card $line < /dev/null
  done < <(compute_groups)
}

main() {
  echo "== P1.3.0 cost model: $(git rev-parse --short HEAD 2>/dev/null) from $CODE $(date -u +%FT%TZ)"
  [ -z "$DRY_RUN" ] && find "$MAIN/$OUT/cells" \( -name '*.failed.json' -o -name '*.running' \) -delete
  wait_quiet 2 10
  echo "== quiet $(date -u +%FT%TZ) load $(cut -d' ' -f1-3 /proc/loadavg)"
  # shellcheck disable=SC2086
  {
    group $CARD data $CLIPS cost.kind=data
    group $CARD feed_simsiam_b32 $CLIPS ${ARM[simsiam_dino]} cost.kind=feed cost.arm=simsiam_dino 'cost.rules=[walk1,walk4,iid]' \
      batch_size=32 cost.steps=60 monitor.continuous=true
    for s in 384 224x400; do
      group $CARD feed_simsiam_$s $CLIPS ${ARM[simsiam_dino]} encoder.input_size=${SIZE[$s]} cost.kind=feed cost.arm=simsiam_dino \
        'cost.rules=[walk1]' batch_size=32 cost.steps=30 monitor.continuous=true
    done
    group $CARD feed_mae_b128 $CLIPS ${ARM[mae]} cost.kind=feed cost.arm=mae 'cost.rules=[walk1,iid]' batch_size=128 cost.steps=100 \
      monitor.continuous=true
    for s in 224 384 224x400; do  # two label draws at 224 px, one at the larger inputs: eight and four fine-tunes
      group $CARD read_$s --config-name cost_read $GATE "$SCENES" "$GATETASKS" encoder.input_size=${SIZE[$s]} \
        fewshot.draws=$([ $s = 224 ] && echo 2 || echo 1)
    done
    group $CARD read_linear --config-name cost_read $GATE "$SCENES" 'tasks=[scene]' encoder.input_size=[224,224] fewshot.ks=[10] \
      fewshot.draws=10 cost.tag=linear
  }
  local cards=1
  if echo compute | grep -Eq "$GROUPS_ONLY" && [ -z "$DRY_RUN" ]; then
    both_cards; [ "$(cat "$MAIN/$OUT/cells/../cards" 2>/dev/null)" = 2 ] && cards=2
  fi
  echo "== compute on $cards card(s)"
  if [ $cards = 2 ]; then
    wait_quiet 1 5; TOGETHER=1; one_card 0 2 0 & one_card 1 2 1 & wait; TOGETHER=''
  else one_card $CARD 1 0; fi
  [ -n "$DRY_RUN" ] && return
  run $CARD python scripts/summarize_cost.py summary "$OUT/cells"
  echo "P130_COST_DONE $(date -u +%FT%TZ)"
}
if [ -n "$DRY_RUN" ]; then main; else main >> "$LOG" 2>&1; fi
