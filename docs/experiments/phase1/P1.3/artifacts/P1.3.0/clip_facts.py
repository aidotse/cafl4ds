"""Facts about BDD's 70,000 train clips that P1.3.0's page quotes: length, stored rotation, and dusk by the sun.

Reads the extraction's manifest and the clip catalogue on the share. "Setting" is an afternoon or evening clip by solar
time (longitude and the equation of time), and "near the horizon" is within 6 degrees of it.

    .venv/bin/python docs/experiments/phase1/P1.3/artifacts/P1.3.0/clip_facts.py
"""

from __future__ import annotations

import json
import math
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BDD = Path("/mnt/pr_2018_scaleout_workdir/cafl4ds/data/bdd100k")


def solar_hour(clip: dict[str, Any]) -> float:
    """The clip's hour of the day by the sun, 12 when it stands highest."""
    t = datetime.fromtimestamp(clip["start_ms"] / 1000, timezone.utc)
    b = 2 * math.pi * (t.timetuple().tm_yday - 81) / 364
    minutes = 9.87 * math.sin(2 * b) - 7.53 * math.cos(b) - 1.5 * math.sin(b)
    return (t.hour + t.minute / 60 + t.second / 3600 + clip["lon"] / 15 + minutes / 60) % 24


def main() -> None:
    """Count, and write the table beside this script."""
    stored = [json.loads(line) for line in (BDD / "frames/fps5_s384/manifest.jsonl").open()]
    seconds = [clip["duration"] for clip in stored]
    clips = [json.loads(line) for line in (BDD / "catalogue/clips_train.jsonl").open()]
    placed = [c for c in clips if c.get("sun_elevation") is not None and c.get("lon") is not None]
    dusk = [c for c in placed if abs(c["sun_elevation"]) <= 6 and solar_hour(c) > 12]
    out = {
        "clips": len(stored),
        "share_of_40_s_or_longer": round(sum(s >= 40 for s in seconds) / len(seconds), 4),
        "share_of_20_s_or_longer": round(sum(s >= 20 for s in seconds) / len(seconds), 4),
        "stored_rotation_degrees": {str(k): n for k, n in Counter(c["rotation"] for c in stored).most_common()},
        "setting_sun_within_6_degrees": {"clips": len(dusk), "label": dict(Counter(c["timeofday"] for c in dusk))},
    }
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
