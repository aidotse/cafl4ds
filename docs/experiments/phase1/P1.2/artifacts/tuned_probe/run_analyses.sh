#!/bin/bash
# P1.2, tuned probe — step 4 (CPU): every analysis P1.2 ran, with its own commands, on a mirror of its readings
# (mirror.py). Usage: JOBS=2 bash run_analyses.sh <mirror root>. Reports land where P1.2's did, under the mirror. At most
# JOBS analyses run at once, one thread each, at the lowest priority.
set -u
REPO=$(git -C "$(dirname "$(readlink -f "$0")")" rev-parse --show-toplevel); PY=${PY:-/home/mauricio/projects/cafl4ds/.venv/bin/python}
cd "$1" || exit 1
export PYTHONPATH=$REPO OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
A="$PY $REPO/scripts/analyze_adaptation.py overwrite=true threads=1"
S=docs/experiments/phase1/P1.2/artifacts
mkdir -p logs
JOBS=${JOBS:-2}; STEPS=${STEPS:-123}  # STEPS picks the numbered parts below; 3 needs the reports of 1 and 2
run() { name=$1; shift; nice -n 19 "$@" > logs/$name.log 2>&1 || echo "FAILED $name"; }
job() { while [ "$(jobs -rp | wc -l)" -ge "$JOBS" ]; do wait -n; done; run "$@" & }
PANEL='p125.panel=[weather,"large_cell:car,bus,truck:0.02","presence_cell:bus","presence_cell:pedestrian"]'
GATE='p125f.tasks=[scene,"presence_cell:traffic light"]'; RUNGS='p125f.rungs=[knn,linear,ft10,ft100]'
NEW='+p125f.windows.refresh={from:t00846,to:t01269,slices:["tod:night"]}'
NEW2='+p125f.windows.after_refresh={from:t01269,to:end,slices:["tod:night"]}'
NEW3='+p125f.windows.early_freeze={from:t00423,to:end,slices:[all]}'
P121="p125f.floor_name=b5 p125f.windows.tracking.from=t00874 p125f.windows.forgetting.from=t00874 \
 p125f.windows.pooled_late.from=t00874 p125f.windows.weather_rainy.from=t00437 p125f.windows.weather_rainy.to=t00874 \
 p125f.windows.weather_snowy.from=t00437 p125f.windows.weather_snowy.to=t00874 p125f.windows.night_rainy.from=t01311 \
 p125f.windows.night_snowy.from=t01311"
# 1. the pre-registered gates and claims
if [[ $STEPS == *1* ]]; then
job p120 $A mode=p120 root=outputs/p120
job p121 $A mode=p121 root=outputs/p121
job p122 $A mode=p121 root=outputs/p122/confirm 'backbones=[mae]' n_iid_seeds=0
job p124gate $A mode=p121 root=outputs/p124/confirm 'backbones=[je]' n_iid_seeds=0
job p124 $A mode=p124 root=outputs/p124 n_iid_seeds=3 p124.confirm_ladder=outputs/p124/confirm/ladder/je \
  +p124.floors.dino=outputs/p124/floors/dino +p124.floors.sup=outputs/p124/floors/sup
job p125 $A mode=p125 root=outputs/p125 n_iid_seeds=5 "$PANEL" \
  '+p125.attribution={mae_je:{coco:3,places365:5},dino_simsiam:{coco:3,places365:5}}' \
  '+p125.reference_floors={sup:outputs/p125/floors/sup}'
job p125g $A mode=p125g root=outputs/p125 n_iid_seeds=5 report=partG.json "$PANEL" \
  "p125g.arms=[dino_simsiam_np,dino_simsiam_p9e-5,mae_je_np]" \
  "+p125g.attribution={dino_simsiam_p9e-5:{coco:3,places365:5},mae_je_np:{coco:3,places365:5}}" \
  "+p125g.pairs={mae_je_np:mae_je,dino_simsiam_np:dino_simsiam}" "p125g.ft_arms=[dino_dino,dino_simsiam,mae_je]"
fi
wait
# 2. Part F: windows and object sizes
if [[ $STEPS == *2* ]]; then
job F125gate $A mode=p125f root=outputs/p125 n_iid_seeds=5 report=partF_ladder.json
job F125sizes $A mode=p125f root=outputs/p125 n_iid_seeds=5 p125f.ladder_dir=ladderF report=partF_ladderF.json
job FGsizes $A mode=p125f root=outputs/p125 n_iid_seeds=5 p125f.ladder_dir=ladderF report=partG_ladderF.json \
  "p125f.arms=[dino_simsiam_np,dino_simsiam_p9e-5,mae_je_np]"
job F121gate $A mode=p125f root=outputs/p121 n_iid_seeds=3 "p125f.arms=[je,mae]" $P121 report=partF_ladder.json
job F121sizes $A mode=p125f root=outputs/p121 n_iid_seeds=3 "p125f.arms=[je,mae]" p125f.ladder_dir=ladderF $P121 \
  report=partF_ladderF.json
job F3a $A mode=p125f root=outputs/p125 n_iid_seeds=0 p125f.ladder_dir=ladder_ft "p125f.arms=[mae_je,dino_simsiam]" \
  "$GATE" "$RUNGS" "$NEW" "$NEW2" "$NEW3" report=partF3_ladder_ft.json
job F3b $A mode=p125f root=outputs/p125 n_iid_seeds=0 "p125f.arms=[dino_simsiam_p9e-5,mae_je_np,dino_simsiam_np]" \
  "$GATE" "$RUNGS" "$NEW" "$NEW2" "$NEW3" report=partF3_partG.json
job F3c $A mode=p125f root=outputs/p121 n_iid_seeds=0 "p125f.arms=[je,mae]" $P121 "$GATE" report=partF3_ladder.json \
  '+p125f.windows.refresh={from:t00874,to:t01311,slices:["tod:night"]}' \
  '+p125f.windows.after_refresh={from:t01311,to:end,slices:["tod:night"]}' \
  '+p125f.windows.early_freeze={from:t00437,to:end,slices:[all]}'
fi
wait
[[ $STEPS == *3* ]] || { echo "ANALYSES_DONE $1 (parts $STEPS)"; exit; }
# 3. the reports the per-layer scripts check themselves against, then those scripts (each writes beside itself)
cp outputs/p125/adaptation_report.json outputs/p125/partG.json $S/P1.2.5/
run layer_floors $PY $S/P1.2.5/layer_floors.py
run floor_test_p121 $PY $S/P1.2.4/floor_test_p121.py
run floor_test_confirm_layers $PY $S/P1.2.4/floor_test_confirm_layers.py
run floor_layers_val $PY $S/P1.2.4/floor_layers_val.py  # layer_floors_val.py checks its floors against this one
for s in P1.2.5/layer_floors_val P1.2.5/attribution_layers P1.2.5/student_floor P1.2.5/walk_iid_label P1.2.5/selection_noise \
  P1.2.4/layers P1.2.2/blocks_dec512 P1.2.1/iid_blocks; do
  job "$(basename $s)" $PY $S/$s.py
done
wait
run promote $PY "$REPO/docs/experiments/phase1/P1.2/artifacts/tuned_probe/promote.py"
run fdr_check $PY $S/P1.2.5/fdr_check.py
echo "ANALYSES_DONE $1"
