"""P1.3.0's batch diversity: known answers for the label-free number, and what the frame keys count."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from cafl4ds.batch_diversity import batch_diversity, effective_images


def _scenes(n: int, seed: int = 0, side: int = 32) -> torch.Tensor:
    """``n`` unrelated images: coarse random colour patterns, so averaging down keeps them."""
    coarse = torch.rand(n, 3, 8, 8, generator=torch.Generator().manual_seed(seed))
    return torch.nn.functional.interpolate(coarse, size=side)


def test_groups_of_identical_images_count_as_one_each() -> None:
    """One repeated image gives 1, ``k`` unrelated ones repeated equally give ``k`` (they are nearly uncorrelated)."""
    scenes = _scenes(4)
    assert effective_images(scenes[:1].repeat(8, 1, 1, 1)) == pytest.approx(1.0)
    assert effective_images(scenes[:1]) == pytest.approx(1.0)
    assert effective_images(scenes.repeat(8, 1, 1, 1)) == pytest.approx(effective_images(scenes))
    assert 3.8 < effective_images(scenes) <= 4.0
    assert effective_images(_scenes(16)) > effective_images(_scenes(16)[[0] * 8 + list(range(8))])


def test_brightness_tint_and_contrast_do_not_count() -> None:
    """The same scene dimmed, tinted or flattened is the same scene; a mirrored one is another."""
    scene = _scenes(1)[0]
    tint = torch.tensor([0.10, 0.02, 0.0])[:, None, None]
    same = torch.stack([scene, 0.3 * scene, 0.5 * scene + 0.2, 0.5 * scene + tint])
    assert effective_images(same) == pytest.approx(1.0, abs=1e-3)
    assert effective_images(torch.stack([scene, scene.flip(-1)])) > 1.8


def test_blank_images_are_alike_and_unlike_the_rest() -> None:
    """A blank frame has no correlation with anything, so its place is fixed by hand: no NaN, one group."""
    scene, blank = _scenes(1), torch.full((1, 3, 32, 32), 0.4)
    assert effective_images(torch.cat([blank, 0.5 * blank, blank])) == pytest.approx(1.0)
    assert effective_images(torch.cat([scene, scene, blank, 0 * blank])) == pytest.approx(2.0, abs=1e-3)


def test_the_keys_count_what_was_delivered_and_the_images_what_was_trained_on() -> None:
    """Six frames of three clips, two sessions and one regime, of which a filter kept four."""
    clips, sessions = ("a", "a", "b", "b", "c", "c"), ("x", "x", "x", "x", "y", "y")
    keys = [SimpleNamespace(clip=c, session=s, regime="day") for c, s in zip(clips, sessions, strict=True)]
    record = batch_diversity(_scenes(6)[:4], keys)
    assert (record["n_images"], record["n_clips"], record["n_sessions"], record["n_regimes"]) == (4, 3, 2, 1)
    assert 1.0 <= record["effective_images"] <= 4.0
    bare = batch_diversity(_scenes(6))  # a keyframe stream's batch carries no keys
    assert (bare["n_images"], bare["n_clips"], bare["n_sessions"], bare["n_regimes"]) == (6, None, None, None)


def test_reading_a_batch_changes_nothing() -> None:
    """No random draw, and the images are left as they were."""
    images, state = _scenes(8), torch.get_rng_state()
    copy = images.clone()
    batch_diversity(images)
    assert torch.equal(images, copy) and torch.equal(state, torch.get_rng_state())
