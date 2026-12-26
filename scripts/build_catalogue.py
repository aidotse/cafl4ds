"""P1.3.0: build BDD100K's clip catalogue, check it, and price example reservations.

Config: ``cafl4ds/configs/build_catalogue.yaml``. Writes, under ``out_dir``:

- ``clips_train.jsonl``: one row per train clip (:class:`cafl4ds.data.catalogue.Clip`);
- ``build.json`` (``mode=build``): the place boxes, the linking rule and the rides it linked, and the counts over all
  three splits;
- ``check.json`` (``mode=build`` and ``mode=check``): what is missing, the counts per place, time of day, weather and
  local hour, and the labels against the sun;
- ``reservation_examples.json`` (``mode=reserve``): what each example reservation costs the stream.
"""

from __future__ import annotations

import json
import multiprocessing
import statistics
import time
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import hydra
from loguru import logger
from omegaconf import DictConfig, OmegaConf

from cafl4ds.data import catalogue as cat
from cafl4ds.data.reservations import parse_request, reserve, stream_cost

_archive: zipfile.ZipFile | None = None  # one open archive per worker process
CHUNK = 250


def _open(path: str) -> None:
    global _archive  # noqa: PLW0603
    _archive = zipfile.ZipFile(path)


def _scan(members: Sequence[str]) -> list[cat.InfoRecord]:
    if _archive is None:
        raise RuntimeError("the worker has no open archive.")
    return [cat.parse_info(m, _archive.read(m)) for m in members]


def scan_info(path: str, workers: int) -> list[cat.InfoRecord]:
    """Every clip's record, read straight from the info zip."""
    members = cat.info_members(path)
    chunks = [members[i : i + CHUNK] for i in range(0, len(members), CHUNK)]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=context, initializer=_open, initargs=(path,)) as pool:
        return [record for chunk in pool.map(_scan, chunks) for record in chunk]


def _keyed(counts: Counter[tuple[Any, ...]]) -> dict[str, int]:
    return {"|".join(map(str, k)): n for k, n in sorted(counts.items(), key=lambda item: tuple(map(str, item[0])))}


def _write(path: Path, content: dict[str, Any]) -> None:
    path.write_text(json.dumps(content, indent=1) + "\n", encoding="utf-8")
    logger.info(f"wrote {path}")


def release_counts(records: Sequence[cat.InfoRecord]) -> dict[str, Any]:
    """Figures over all three splits: coverage, clips per ride, the gaps between a ride's clips, rides across splits."""
    rides: dict[str, list[cat.InfoRecord]] = defaultdict(list)
    for r in records:
        if r.ride is not None:
            rides[r.ride].append(r)
    gaps: list[float] = []
    for members in rides.values():
        starts = sorted(r.start_ms for r in members if r.start_ms is not None)
        gaps += [(b - a) / 1000 for a, b in zip(starts, starts[1:], strict=False)]
    return {
        "clips": dict(Counter(r.split for r in records)),
        "with_track": dict(Counter(r.split for r in records if r.track is not None)),
        "with_start_time": dict(Counter(r.split for r in records if r.start_ms is not None)),
        "without_ride": [f"{r.split}/{r.name}" for r in records if r.ride is None],
        "rides": len(rides),
        "clips_per_ride": dict(sorted(Counter(len(m) for m in rides.values()).items())),
        "median_gap_min": statistics.median(gaps) / 60 if gaps else None,
        "gaps_under_45s": sum(g < 45 for g in gaps) / len(gaps) if gaps else None,
        "gaps_under_5min": sum(g < 300 for g in gaps) / len(gaps) if gaps else None,
        "rides_across_splits": {
            ride: dict(Counter(r.split for r in members))
            for ride, members in sorted(rides.items())
            if len({r.split for r in members}) > 1
        },
    }


def build(config: DictConfig, path: Path) -> None:
    """Scan the info zip, link the rides that travelled together, and write the catalogue."""
    started = time.perf_counter()
    records = scan_info(str(config.info_zip), int(config.workers))
    logger.info(f"{len(records)} info files read in {time.perf_counter() - started:.0f} s")
    pairs = cat.companion_rides(records, **OmegaConf.to_container(config.companions))
    sessions = cat.link_sessions(pairs)
    places = [cat.Place.from_config(p) for p in config.places]
    clips = cat.build_clips(records, cat.load_labels(config.labels_file), places, sessions)
    cat.write_catalogue(clips, path)
    splits: dict[str, set[str]] = defaultdict(set)
    for r in records:
        if r.ride is not None:
            splits[r.ride].add(r.split)
    _write(
        path.with_name("build.json"),
        {
            "places": OmegaConf.to_container(config.places),
            "companions": OmegaConf.to_container(config.companions),
            "companion_rides": [{ride: sorted(splits[ride]) for ride in pair} for pair in pairs],
            "release": release_counts(records),
        },
    )
    logger.info(
        f"{len(clips)} clips catalogued in {time.perf_counter() - started:.0f} s; {len(pairs)} ride pairs linked"
    )


def check(clips: list[cat.Clip]) -> dict[str, Any]:
    """The catalogue's own figures, and its two clock tests (the sun for UTC, solar time for the zones)."""
    usable = [c for c in clips if c.usable]
    timed = [c for c in usable if c.local_time is not None]
    nyc = [c for c in timed if c.place == "nyc"]
    by_place: dict[str, list[cat.Clip]] = defaultdict(list)
    for c in clips:
        by_place[c.place].append(c)
    offsets: dict[str, list[float]] = defaultdict(list)
    for c in clips:
        if (offset := cat.clock_minus_solar_hours(c)) is not None:
            offsets[f"{c.place}|{c.timezone}"].append(offset)
    days = Counter(c.local_date for c in nyc)
    return {
        "clips": len(clips),
        "usable": len(usable),
        "usable_with_local_time": len(timed),
        "not_usable": {
            "ride_unknown": sum(c.ride is None for c in clips),
            "ride_has_val_or_test_clips": sum(bool(c.ride_cross_split) for c in clips),
            "only_a_companion_ride_has": sum(bool(c.session_cross_split and not c.ride_cross_split) for c in clips),
        },
        "extracted_so_far": sum(c.n_frames is not None for c in clips),
        "missing": cat.missing_counts(clips),
        "place_share": {place: round(len(group) / len(clips), 4) for place, group in sorted(by_place.items())},
        "place_timeofday_weather": _keyed(cat.count_by(clips, "place", "timeofday", "weather")),
        "place_month": _keyed(Counter((c.place, (c.start_utc or "None")[:7]) for c in clips)),
        "weather_month": _keyed(Counter((c.weather, (c.start_utc or "None")[:7]) for c in clips)),
        "nyc_day": {
            "clips": len(nyc),
            "rides": len({c.ride for c in nyc}),
            "dates": len(days),
            "clips_per_date_median_max": [statistics.median(days.values()), max(days.values())] if days else None,
            "timeofday": _keyed(cat.count_by(nyc, "timeofday")),
            "weather": _keyed(cat.count_by(nyc, "weather")),
            "hour_timeofday": _keyed(Counter((f"{c.local_hour:02d}", c.timeofday) for c in nyc)),
        },
        "hour_place": _keyed(Counter((f"{c.local_hour:02d}", c.place) for c in timed)),
        "sun_against_label": {place: cat.sun_against_label(group) for place, group in sorted(by_place.items())},
        "sun_agreement_if_clocks_moved_hours": {
            place: {
                str(h): cat.sun_against_label(group, shift_hours=h)["day_night_agreement"]
                for h in (-3, -2, -1, 0, 1, 2, 3)
            }
            for place, group in [("all", clips), *sorted(by_place.items())]
        },
        "contradicting_clips": sorted(
            c.name
            for c in clips
            if c.sun_elevation is not None
            and (
                (c.timeofday == "daytime" and c.sun_elevation < -6) or (c.timeofday == "night" and c.sun_elevation > 6)
            )
        ),
        "clock_minus_solar_hours_min_max": {
            k: [round(min(v), 2), round(max(v), 2)] for k, v in sorted(offsets.items())
        },
    }


def price(clips: list[cat.Clip], config: DictConfig) -> dict[str, Any]:
    """Draw every example reservation and price it, for all usable clips and for NYC's alone."""
    out: dict[str, Any] = {}
    nyc = [c for c in clips if c.place == "nyc"]
    for name, spec in config.examples.items():
        requests = {str(k): parse_request(OmegaConf.to_container(v)) for k, v in spec.items()}
        drawn = reserve(clips, requests, seed=int(config.reservation_seed))
        out[str(name)] = {
            "seed": drawn.seed,
            "digest": drawn.digest(),
            "sets": {k: {"clips": len(v), "rides": len(drawn.sessions[k])} for k, v in drawn.sets.items()},
            "timeofday": stream_cost(clips, drawn, "timeofday"),
            "weather": stream_cost(clips, drawn, "weather"),
            "timeofday_weather": stream_cost(clips, drawn, "timeofday", "weather"),
            "nyc_timeofday": stream_cost(nyc, drawn, "timeofday"),
            "nyc_weather": stream_cost(nyc, drawn, "weather"),
            "all": stream_cost(clips, drawn),
        }
        logger.info(f"{name}: {sum(map(len, drawn.sets.values()))} clips reserved; stream cost {out[str(name)]['all']}")
    return out


@hydra.main(version_base=None, config_path="../cafl4ds/configs", config_name="build_catalogue")  # type: ignore[misc]
def main(config: DictConfig) -> None:
    """Hydra entry point."""
    if config.mode not in ("build", "check", "reserve"):
        raise ValueError(f"mode must be build, check or reserve; got {config.mode!r}.")
    path = Path(config.out_dir) / "clips_train.jsonl"
    if config.mode == "build":
        build(config, path)
    clips = cat.load_catalogue(path, config.manifest)
    if config.mode == "reserve":
        _write(path.with_name("reservation_examples.json"), price(clips, config))
    else:
        _write(path.with_name("check.json"), check(clips))


if __name__ == "__main__":
    main()
