"""P1.3.0: labelled reservations by ride — disjoint, reproducible, exact, and loud when they cannot be met."""

from __future__ import annotations

from collections import Counter
from typing import Any

import pytest

from cafl4ds.data.catalogue import Clip
from cafl4ds.data.reservations import Cell, parse_request, reserve, stream_cost

TOD = ("daytime", "night")
SCENES = ("highway", "residential")


def _clip(name: str, ride: str | None, **values: str | bool | None) -> Clip:
    fields: dict[str, Any] = dict.fromkeys(Clip.__dataclass_fields__)
    fields |= {"name": name, "ride": ride, "session": ride, "place": "nyc", "n_fixes": 40}
    fields |= {"ride_cross_split": False, "session_cross_split": False, "weather": "clear"}
    return Clip(**(fields | values))


def _catalogue(rides: int = 200) -> list[Clip]:
    """Rides of one to four clips; a ride's clips take different labels, so the sets compete for rides."""
    clips = []
    for r in range(rides):
        for k in range(1 + r % 4):
            clips.append(
                _clip(f"c{r:03d}-{k}", f"r{r:03d}", timeofday=TOD[(r + k) % 2], scene=SCENES[(r // 2 + k) % 2])
            )
    return clips


REQUESTS = {
    "canary": parse_request({"axes": {"timeofday": TOD, "scene": SCENES}, "per_cell": 10}),
    "selection": parse_request({"axes": {"scene": SCENES}, "per_cell": 20}),
    "breadth": parse_request({"total": 60}),
}


def test_no_ride_is_in_two_sets_or_in_a_set_and_the_stream() -> None:
    """The sets and the stream partition the rides they use."""
    clips = _catalogue()
    drawn = reserve(clips, REQUESTS, seed=0)
    ride = {c.name: c.ride for c in clips}
    groups = [{ride[n] for n in names} for names in drawn.sets.values()]
    groups.append({c.ride for c in drawn.stream_clips(clips)})
    assert all(groups)
    assert sum(map(len, groups)) == len(set().union(*groups))


def test_every_cell_gets_exactly_its_count() -> None:
    """Each cell holds the count asked for, no more."""
    clips = {c.name: c for c in _catalogue()}
    drawn = reserve(list(clips.values()), REQUESTS, seed=0)
    canary = Counter((clips[n].timeofday, clips[n].scene) for n in drawn.sets["canary"])
    assert canary == {(t, s): 10 for t in TOD for s in SCENES}
    assert Counter(clips[n].scene for n in drawn.sets["selection"]) == dict.fromkeys(SCENES, 20)
    assert len(drawn.sets["breadth"]) == 60


def test_the_draw_depends_on_the_seed_and_not_on_the_row_order() -> None:
    """The same seed gives the same sets from a reordered catalogue; another seed gives others."""
    clips = _catalogue()
    first, again = reserve(clips, REQUESTS, seed=0), reserve(clips[::-1], REQUESTS, seed=0)
    assert first == again and first.digest() == again.digest()
    other = reserve(clips, REQUESTS, seed=1)
    assert first.sets != other.sets and first.digest() != other.digest()


def test_a_larger_set_keeps_the_smaller_ones_clips() -> None:
    """Growing a set only adds clips to it."""
    clips = _catalogue()
    small, large = (
        reserve(clips, {"s": parse_request({"axes": {"scene": SCENES}, "per_cell": n})}, seed=0) for n in (10, 40)
    )
    assert set(small.sets["s"]) < set(large.sets["s"])


def test_unusable_clips_are_neither_reserved_nor_streamed() -> None:
    """Cross-split rides, their companions and a clip of unknown ride go nowhere."""
    clips = [
        _clip("own", "r1", ride_cross_split=True, session_cross_split=True),
        _clip("companion", "r2", session="r0", session_cross_split=True),
        _clip("no-ride", None, ride_cross_split=None, session_cross_split=None),
        _clip("good", "r3"),
        _clip("spare", "r4"),
    ]
    drawn = reserve(clips, {"s": [Cell({}, 1)]}, seed=0)
    assert set(drawn.sets["s"]) | {c.name for c in drawn.stream_clips(clips)} == {"good", "spare"}
    with pytest.raises(ValueError, match="2 of 3"):
        reserve(clips, {"s": [Cell({}, 3)]}, seed=0)


def test_rides_that_travelled_together_are_held_together() -> None:
    """Reserving one ride of a session keeps the other out of the stream."""
    clips = [_clip("a", "r1", session="r1"), _clip("b", "r2", session="r1", scene="highway"), _clip("c", "r3")]
    drawn = reserve(clips, {"s": [Cell({"scene": "highway"}, 1)]}, seed=0)
    assert drawn.sets["s"] == ("b",)
    assert [c.name for c in drawn.stream_clips(clips)] == ["c"]


def test_a_clip_without_gps_can_be_reserved_but_not_by_place() -> None:
    """A clip without a track still has a ride and labels."""
    clips = [_clip("a", "r1", place="unknown", scene="highway")]
    assert reserve(clips, {"s": [Cell({"scene": "highway"}, 1)]}, seed=0).sets["s"] == ("a",)
    with pytest.raises(ValueError, match="0 of 1"):
        reserve(clips, {"s": [Cell({"place": "nyc"}, 1)]}, seed=0)


def test_an_impossible_request_fails_and_names_the_cell() -> None:
    """A cell that cannot be filled raises, alone or because earlier sets took the rides."""
    clips = _catalogue()
    with pytest.raises(ValueError, match=r"big: not enough clips .*'weather': 'snowy'.*0 of 5"):
        reserve(clips, {"big": [Cell({"weather": "clear"}, 5), Cell({"weather": "snowy"}, 5)]}, seed=0)
    # Each set fits alone; together they need more rides than there are.
    alone = {"a": parse_request({"total": 300})}
    assert len(reserve(clips, alone, seed=0).sets["a"]) == 300
    with pytest.raises(ValueError, match="b: not enough"):
        reserve(clips, {**alone, "b": alone["a"]}, seed=0)


def test_overlapping_cells_are_refused() -> None:
    """A clip that fits two cells of one set makes the counts ambiguous."""
    with pytest.raises(ValueError, match="must not overlap"):
        reserve(_catalogue(), {"s": [Cell({"scene": "highway"}, 1), Cell({"timeofday": "night"}, 1)]}, seed=0)


@pytest.mark.parametrize(
    "spec",
    [
        {"total": 5, "per_cell": 5},
        {"per_cell": 5},
        {"total": -1},
        {"axes": {"colour": ["red"]}, "per_cell": 1},
        {"cells": [{"where": {"name": "a"}, "count": 1}]},
    ],
)
def test_a_malformed_request_is_refused(spec: dict[str, Any]) -> None:
    """Mixed forms, negative counts and unknown attributes raise."""
    with pytest.raises(ValueError):
        parse_request(spec)


def test_the_stream_cost_adds_up() -> None:
    """Reserved, idle and left clips sum to the usable ones, overall and per time of day."""
    clips = _catalogue()
    drawn = reserve(clips, REQUESTS, seed=0)
    (total,) = stream_cost(clips, drawn).values()
    assert total["usable"] == len(clips)
    assert total["reserved"] == 40 + 40 + 60
    assert total["reserved"] + total["idle"] + total["left"] == total["usable"]
    assert total["left"] == len(drawn.stream_clips(clips))
    by_time = stream_cost(clips, drawn, "timeofday")
    assert set(by_time) == set(TOD)
    assert sum(cell["left"] for cell in by_time.values()) == total["left"]
