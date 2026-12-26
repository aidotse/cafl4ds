"""Labelled clips set aside by ride, never streamed (P1.3.0).

Consecutive frames of a video are near-duplicates, and clips of one ride share a car, a day and often a place. So a
held-out set (the canary, the selection set, the head-settle slice, a breadth pool) is drawn by ride: a ride with one
clip in a set gives nothing to any other set, nor to a stream. The unit is the catalogue's ``session``, a ride plus
any ride that travelled with it (:mod:`cafl4ds.data.catalogue`).

A set is a list of cells, each a filter on the clips' labels or place, with an exact count. The clips a reserved ride
holds beyond the counts are ``idle``: neither used nor streamed. They are part of what a set costs. A probe's support
and query are two sets, so that they share no ride either.

The draw depends on the catalogue, the requests and one seed, which is no drive's seed. Each set shuffles the rides
with its own generator, and each cell takes the first clips that fit. So growing the first set only adds clips to it,
and leaves the later sets alone except where they now collide.
"""

from __future__ import annotations

import hashlib
import itertools
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from cafl4ds.data.catalogue import Clip, count_by

CELL_KEYS = ("timeofday", "weather", "scene", "place")


@dataclass(frozen=True)
class Cell:
    """``count`` clips whose attributes match ``where`` (attribute to value; empty matches every clip)."""

    where: Mapping[str, str]
    count: int

    def holds(self, clip: Clip) -> bool:
        """Whether the clip belongs to the cell."""
        return all(getattr(clip, key) == value for key, value in self.where.items())


def parse_request(spec: Mapping[str, Any]) -> list[Cell]:
    """A set's cells from its config entry, in one of three forms.

    * ``{total: 5000}``: clips of any kind;
    * ``{axes: {timeofday: [...], scene: [...]}, per_cell: 100}``: the same count in every combination;
    * ``{cells: [{where: {weather: rainy}, count: 300}, ...]}``: a count for each named cell.

    Raises:
        ValueError: If the entry has none of the forms or more than one, an unknown attribute, or a negative count.
    """
    forms = [set(spec) == {"total"}, set(spec) == {"axes", "per_cell"}, set(spec) == {"cells"}]
    if not any(forms):
        raise ValueError(f"a request is {{total}}, {{axes, per_cell}} or {{cells}}; got the keys {sorted(spec)}.")
    if forms[0]:
        cells = [Cell({}, int(spec["total"]))]
    elif forms[1]:
        axes = {str(key): [str(v) for v in values] for key, values in spec["axes"].items()}
        cells = [
            Cell(dict(zip(axes, values, strict=True)), int(spec["per_cell"]))
            for values in itertools.product(*axes.values())
        ]
    else:
        cells = [Cell({str(k): str(v) for k, v in c["where"].items()}, int(c["count"])) for c in spec["cells"]]
    for cell in cells:
        if unknown := set(cell.where) - set(CELL_KEYS):
            raise ValueError(f"unknown attributes {sorted(unknown)}; a cell filters on {CELL_KEYS}.")
        if cell.count < 0:
            raise ValueError(f"a cell's count cannot be negative; got {cell.count}.")
    return cells


@dataclass(frozen=True)
class Reservations:
    """The drawn sets: each one's clip names (sorted) and the sessions it holds."""

    seed: int
    sets: dict[str, tuple[str, ...]]
    sessions: dict[str, frozenset[str]]

    @property
    def held_sessions(self) -> frozenset[str]:
        """Every session no stream may touch."""
        return frozenset().union(*self.sessions.values())

    def digest(self) -> str:
        """A hash of the drawn sets, to check that two runs held out the same clips."""
        lines = [f"{name}:{','.join(clips)}" for name, clips in sorted(self.sets.items())]
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()

    def stream_clips(self, clips: Sequence[Clip]) -> list[Clip]:
        """The clips left for streams: usable, and of no reserved session."""
        held = self.held_sessions
        return [c for c in clips if c.usable and c.session not in held]


def reserve(clips: Sequence[Clip], requests: Mapping[str, Sequence[Cell]], seed: int) -> Reservations:
    """Draw disjoint labelled sets by ride, in the order of ``requests``.

    Args:
        clips: The catalogue. Clips that are not ``usable`` are never drawn.
        requests: Set name to its cells (:func:`parse_request`).
        seed: The reservation seed, fixed across drives.

    Returns:
        The drawn sets, each with exactly the clips asked for.

    Raises:
        ValueError: If a cell cannot be filled from the rides left, or if two cells of a set overlap.
    """
    by_session: dict[str, list[Clip]] = defaultdict(list)
    for clip in sorted(clips, key=lambda c: c.name):
        if clip.usable and clip.session is not None:
            by_session[clip.session].append(clip)

    taken: set[str] = set()
    sets: dict[str, tuple[str, ...]] = {}
    sessions: dict[str, frozenset[str]] = {}
    for name, cells in requests.items():
        order = sorted(by_session)
        random.Random(f"{seed}:{name}").shuffle(order)  # noqa: S311  (a seeded draw, not crypto)
        short = [cell.count for cell in cells]
        drawn: list[str] = []
        held: set[str] = set()
        for session in order:
            if session in taken:
                continue
            for clip in by_session[session]:
                matches = [i for i, cell in enumerate(cells) if cell.holds(clip)]
                if len(matches) > 1:
                    raise ValueError(f"{name}: clip {clip.name} fits {len(matches)} cells; cells must not overlap.")
                if matches and short[matches[0]] > 0:
                    short[matches[0]] -= 1
                    drawn.append(clip.name)
                    held.add(session)
        if any(short):
            gaps = [
                f"{dict(cell.where) or 'any clip'}: {cell.count - gap} of {cell.count}"
                for cell, gap in zip(cells, short, strict=True)
                if gap
            ]
            raise ValueError(f"{name}: not enough clips on unreserved rides ({'; '.join(gaps)}).")
        taken |= held
        sets[name] = tuple(sorted(drawn))
        sessions[name] = frozenset(held)
    return Reservations(seed, sets, sessions)


def stream_cost(clips: Sequence[Clip], reservations: Reservations, *keys: str) -> dict[str, dict[str, float]]:
    """What the reservations cost the stream, per combination of the named attributes.

    Returns:
        Per combination (values joined by ``|``): ``usable`` clips before, ``reserved`` ones in a set, ``idle`` ones on
        a reserved ride but in no set, ``left`` for streams, and ``lost``, the share no longer available.
    """
    usable = [c for c in clips if c.usable]
    in_sets = {name for names in reservations.sets.values() for name in names}
    before = count_by(usable, *keys)
    reserved = count_by((c for c in usable if c.name in in_sets), *keys)
    left = count_by(reservations.stream_clips(clips), *keys)
    return {
        "|".join(map(str, cell)): {
            "usable": n,
            "reserved": reserved[cell],
            "idle": n - reserved[cell] - left[cell],
            "left": left[cell],
            "lost": round(1 - left[cell] / n, 4),
        }
        for cell, n in sorted(before.items(), key=lambda item: tuple(map(str, item[0])))
    }
