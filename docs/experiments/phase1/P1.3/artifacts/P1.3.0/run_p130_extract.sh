#!/bin/bash
# P1.3.0, Track B — extract every BDD100K train clip (70,000) into .clip files, 5 fps, short side 384.
# Order: the rare-regime pool first (all dawn/dusk, rainy, snowy and foggy clips, plus a seeded 5,000 of the rest), then
# the remaining clips in a seeded random order. So a run stopped early still leaves the rare regimes in full and a random
# sample of the rest. Resumable: a clip whose file exists is skipped. A clip that failed is retried by the next pass.
# To stop: kill the process group (its id is the PID in extract.pid):  kill -TERM -- -$(cat outputs/p130/extract/extract.pid)
set -uf
cd /home/mauricio/projects/cafl4ds
OUT=outputs/p130/extract; mkdir -p $OUT
CLIPS=/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k/videos/clips_train_rare_first.txt
echo $$ > $OUT/extract.pid
{
  [ -f $CLIPS ] || uv run --no-sync python - "$CLIPS" <<'E'
import json, random, sys
from pathlib import Path
from cafl4ds.data import video
labels = json.loads(Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k/labels/bdd100k_labels_images_train.json").read_text())
records = [(Path(r["name"]).stem, r["attributes"]["timeofday"], r["attributes"]["weather"]) for r in labels]
first = video.pool_clips(records, ["dawn/dusk"], ["rainy", "snowy", "foggy"], 5000, 0)
rest = sorted({r[0] for r in records} - set(first))
random.Random(0).shuffle(rest)
names = first + rest
assert len(names) == len(set(names)) == 70000
Path(sys.argv[1]).write_text("\n".join(names) + "\n")
print(f"{len(first)} rare-first clips, {len(rest)} others")
E
  for pass in 1 2 3 4; do
    echo "pass $pass $(date -u +%FT%TZ)"
    nice -n 10 uv run --no-sync python scripts/extract_bdd_video.py clips_file=$CLIPS workers=${WORKERS:-16}
  done
  echo "P130_EXTRACT_DONE $(date -u +%FT%TZ)"
} >> $OUT/extract.log 2>&1
