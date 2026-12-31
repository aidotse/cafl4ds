"""P1.3.0 — the resolution baseline: the noise split, the decision rules, and the MDD, on drives with known noise."""

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest
from omegaconf import OmegaConf
from scipy.stats import nct
from scipy.stats import t as student_t

from cafl4ds import resolution as rs
from cafl4ds.adaptation import bootstrap_contrast, bootstrap_delta
from scripts.analyze_resolution import detectable_spread_ratio, floor_row, gather, spread_ratio

LABELS = np.repeat([0, 1, 2], [300, 200, 100])


def _known(drive: float = 0.02, flip: float = 0.01, frame: float = 0.01, arms: int = 1) -> rs.Noise:
    return rs.Noise(0.0, frame**2, (flip**2,) * arms, (flip**2 + drive**2,) * arms, (5,) * arms)


@pytest.mark.parametrize("arms", [1, 2])
def test_split_recovers_the_known_parts(arms: int) -> None:
    """Over many simulated contrasts, each noise part and Δ's own variance average to the values simulated."""
    rng, drive_sd, n = np.random.default_rng(0), 0.03, (4,) * arms
    truth = rs.simulated_noise(LABELS, arms=arms, drive_sd=drive_sd)
    found = []
    for _ in range(1500):
        drives, floor = rs.simulate_drives(rng, LABELS, seeds=n, drive_sd=drive_sd)
        found.append(
            rs.split_noise(drives[0], LABELS, floor=floor)
            if arms == 1
            else rs.split_noise(drives[0], LABELS, second=drives[1])
        )
    assert np.mean([x.flips[0] for x in found]) == pytest.approx(truth.flips[0], rel=0.03)
    assert np.mean([x.spread[0] - x.flips[0] for x in found]) == pytest.approx(drive_sd**2, rel=0.08)
    assert np.mean([x.shared for x in found]) == pytest.approx(truth.shared, rel=0.05, abs=0.05 * truth.flips[0])
    assert np.var([x.delta for x in found]) == pytest.approx(truth.frames_part(n) + truth.seeds_part(n), rel=0.12)


def test_double_counting_adds_the_flips_once_more() -> None:
    """P1.1.4's sum of a seed resample and a frame resample exceeds the split by exactly one share of flips."""
    noise = _known(arms=2)
    split = noise.frames_part((5, 5)) + noise.seeds_part((5, 5))
    assert noise.double_counted((5, 5)) - split == pytest.approx(2 * 0.01**2 / 5)


def test_more_frames_and_more_seeds_shrink_their_own_parts() -> None:
    """At many seeds only the shared frames' part is left; the drive's part goes as one over the seeds."""
    noise = _known()
    assert noise.seeds_part((10,)) == pytest.approx(noise.seeds_part((5,)) / 2)
    assert noise.frames_part((10**6,)) == pytest.approx(noise.shared, rel=1e-3)


@pytest.mark.parametrize(("k", "alpha"), [(3, 0.05), (5, 0.05), (10, 0.05 / 3)])
def test_mdd_is_the_noncentral_t_when_only_seeds_are_noise(k: int, alpha: float) -> None:
    """With no frame noise the count-once test is Student's t: its MDD has the textbook 80% power."""
    noise = rs.Noise(0.0, 0.0, (0.0,), (0.02**2,), (k,))
    shift = rs.rule_mdd(noise, (k,), alpha=alpha) / (0.02 / math.sqrt(k))
    critical = student_t.ppf(1 - alpha / 2, k - 1)
    assert nct.sf(critical, k - 1, shift) + nct.cdf(-critical, k - 1, shift) == pytest.approx(0.8, abs=0.003)
    assert rs.rule_power(noise, 0.0, (k,), alpha=alpha) == pytest.approx(alpha, rel=0.02)


def test_mdd_is_the_normal_formula_when_only_frames_are_noise() -> None:
    """With no seed noise there is no spread to estimate, and every rule falls to 2.80 standard errors."""
    noise = rs.Noise(0.0, 0.01**2, (0.0,), (0.0,), (5,))
    for rule in ("count_once", "bootstrap"):
        assert rs.rule_mdd(noise, (5,), rule=rule) == pytest.approx(0.02802, abs=2e-5)
    assert rs.known_noise_mdd(0.01**2) == pytest.approx(0.02802, abs=2e-5)


@pytest.mark.parametrize(("arms", "k", "drive_sd"), [(1, 3, 0.03), (1, 5, 0.0), (2, 3, 0.03), (2, 5, 0.03)])
def test_simulated_false_alarms_and_power(arms: int, k: int, drive_sd: float) -> None:
    """The count-once test on simulated reads: at most ~5% false alarms, and ~80% power at the MDD."""
    n, rng = (k,) * arms, np.random.default_rng(k)
    truth = rs.simulated_noise(LABELS, arms=arms, drive_sd=drive_sd)

    def rate(delta: float) -> float:
        hits = []
        for _ in range(1200):
            drives, floor = rs.simulate_drives(rng, LABELS, seeds=n, drive_sd=drive_sd, delta=delta)
            second = drives[1] if arms == 2 else None
            hits.append(
                rs.count_once_test(
                    rs.split_noise(drives[0], LABELS, floor=None if second is not None else floor, second=second)
                )["p"]
                < 0.05
            )
        return float(np.mean(hits))

    assert 0.02 <= rate(0.0) <= 0.07
    assert rate(rs.rule_mdd(truth, n)) == pytest.approx(0.8, abs=0.04)


@pytest.mark.parametrize("arms", [1, 2])
@pytest.mark.parametrize("alpha", [0.05, 0.01])
def test_the_count_once_interval_leaves_zero_out_exactly_when_the_test_rejects(arms: int, alpha: float) -> None:
    """The interval and the p-value are one test: at a contrast just short of significance 0 is in, just past it out."""
    noise = _known(arms=arms)
    read = rs.count_once_test(noise, alpha=alpha)
    assert (read["lo"], read["hi"]) == pytest.approx((-read["hi"], read["hi"]))  # around the contrast, which is 0 here
    edge = float(student_t.ppf(1 - alpha / 2, read["df"])) * read["se"]
    for sign in (-1, 1):
        for size, rejected in ((0.99, False), (1.01, True)):
            read = rs.count_once_test(dataclasses.replace(noise, delta=sign * size * edge), alpha=alpha)
            assert (read["p"] < alpha) is rejected
            assert (read["lo"] > 0 or read["hi"] < 0) is rejected
            assert (read["lo"] + read["hi"]) / 2 == pytest.approx(read["delta"])


def test_bootstrap_threshold_matches_the_bootstrap() -> None:
    """The closed-form bootstrap variance reproduces the project's percentile intervals, flips counted as they are."""
    rng = np.random.default_rng(3)
    drives, floor = rs.simulate_drives(rng, LABELS, seeds=(5, 8), drive_sd=0.03)
    for boot, noise in (
        (bootstrap_delta(drives[0], floor, LABELS, n_boot=8000), rs.split_noise(drives[0], LABELS, floor=floor)),
        (
            bootstrap_contrast(drives[0], drives[1], LABELS, n_boot=8000),
            rs.split_noise(drives[0], LABELS, second=drives[1]),
        ),
    ):
        half = float(rs.rule_threshold(noise, np.asarray(noise.spread), noise.n_seeds, 0.05, "bootstrap"))
        assert (boot["hi"] - boot["lo"]) / 2 == pytest.approx(half, rel=0.04)
        assert boot["delta"] == pytest.approx(noise.delta)


@pytest.mark.parametrize(("seeds", "flips", "drives"), [(3, 7 / 3, 2 / 3), (5, 2.6, 0.8), (10, 2.8, 0.9)])
def test_bootstrap_over_counts_flips_and_under_counts_drives(seeds: int, flips: float, drives: float) -> None:
    """How often the bootstrap counts each noise part: the figures the docs explain the count-once test with."""

    def counted(noise: rs.Noise) -> float:
        half = float(rs.rule_threshold(noise, np.asarray(noise.spread), (seeds,), 0.05, "bootstrap"))
        return (half / 1.959964) ** 2 / (noise.frames_part((seeds,)) + noise.seeds_part((seeds,)))

    assert counted(rs.Noise(0.0, 0.0, (0.01**2,), (0.01**2,), (seeds,))) == pytest.approx(flips)
    assert counted(rs.Noise(0.0, 0.0, (0.0,), (0.02**2,), (seeds,))) == pytest.approx(drives)
    assert counted(rs.Noise(0.0, 0.01**2, (0.0,), (0.0,), (seeds,))) == pytest.approx(1.0)


def test_bootstrap_under_covers_at_three_seed_led_seeds_and_the_standing_rule_repairs_it() -> None:
    """Seed-led noise at 3 seeds: the bootstrap alone calls far too much; with the seed-level t-test it does not."""
    noise = _known(drive=0.05, flip=0.001, frame=0.001)
    assert rs.rule_power(noise, 0.0, (3,), rule="bootstrap") > 0.15
    assert rs.rule_power(noise, 0.0, (3,), rule="standing") <= 0.051
    assert rs.rule_power(noise, 0.0, (3,), rule="count_once") == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize(("arms", "drive_sd", "level"), [(1, 0.05, 0.9), (2, 0.0, 0.5)])
def test_mdd_interval_covers_the_true_mdd(arms: int, drive_sd: float, level: float) -> None:
    """The interval from 5 drives holds the true MDD.

    Drives that add no noise of their own put the true MDD at its lowest possible value: the interval's lower end
    then sits a few percent above it in many draws, and its upper end still covers.
    """
    rng, n = np.random.default_rng(1), (5,) * arms
    truth = rs.rule_mdd(rs.simulated_noise(LABELS, arms=arms, drive_sd=drive_sd), n)
    bounds = []
    for i in range(250):
        drives, floor = rs.simulate_drives(rng, LABELS, seeds=n, drive_sd=drive_sd)
        second = drives[1] if arms == 2 else None
        noise = rs.split_noise(drives[0], LABELS, floor=floor if arms == 1 else None, second=second)
        bounds.append(rs.mdd_interval(noise, n, seed=i))
    lo, hi = np.array(bounds).T / truth
    assert np.mean(hi >= 1) >= 0.94
    assert np.mean((lo <= 1) & (hi >= 1)) >= level
    assert np.median(lo[lo > 1]) < 1.1


def test_draw_variance_finds_the_draws_and_only_them() -> None:
    """A shift per label draw is recovered; without one, disagreement between draws and seeds is not mistaken for it."""
    rng = np.random.default_rng(2)
    found: dict[float, list[float]] = {0.0: [], 0.05: []}
    for sd, values in found.items():
        for _ in range(400):
            p = (
                0.5
                + rng.uniform(-0.2, 0.2, LABELS.size)
                + rng.normal(0, sd, (1, 3, 1))
                + rng.normal(0, 0.02, (4, 1, 1))
            )
            walk = (rng.random((4, 3, LABELS.size)) < p).astype(float)
            values.append(rs.draw_variance(walk, np.full((1, 3, LABELS.size), 0.5), LABELS))
    assert np.mean(found[0.05]) == pytest.approx(0.05**2 / 3, rel=0.2)
    assert np.mean(found[0.0]) < 0.15 * 0.05**2 / 3


def test_draws_widen_the_mdd_by_their_own_uncertainty() -> None:
    """No draw noise leaves the count-once MDD; draw noise adds more than its variance, at two degrees of freedom."""
    noise = _known()
    plain = rs.rule_mdd(noise, (5,))
    assert rs.mdd_with_draws(noise, 0.0, 3, (5,)) == pytest.approx(plain, rel=0.03)
    widened = plain * math.sqrt(1 + 0.02**2 / (noise.frames_part((5,)) + noise.seeds_part((5,))))
    assert rs.mdd_with_draws(noise, 0.02**2, 3, (5,)) > widened


def test_split_noise_refuses_ambiguous_or_single_drive_input() -> None:
    """One reference at a time, and a spread needs two drives."""
    rows = np.zeros((2, LABELS.size))
    with pytest.raises(ValueError, match="exactly one"):
        rs.split_noise(rows, LABELS)
    with pytest.raises(ValueError, match="at least 2 seeds"):
        rs.split_noise(rows[:1], LABELS, floor=rows[0])


def test_spread_ratio_and_its_detectable_size() -> None:
    """Three seeds against five: only a several-fold change of spread is detectable, and equal spreads read as such."""
    assert 6 < detectable_spread_ratio(3, 5) < 7.5
    assert detectable_spread_ratio(30, 30) < 2
    rng = np.random.default_rng(0)
    old = {str(i): rng.normal(size=5) for i in range(40)}
    wider = spread_ratio({k: 3 * rng.normal(size=3) for k in old}, old)
    out = spread_ratio({k: rng.normal(size=3) for k in old}, old)
    assert 1.8 < wider["median_ratio"] < 4.5
    assert 0.6 < out["median_ratio"] < 1.5
    assert out["relabellings_as_extreme"] > wider["relabellings_as_extreme"]
    assert out["interval_factors"][0] == pytest.approx(0.306, abs=0.01)


def test_gather_maps_both_namings_and_skips_unread_rungs(tmp_path: Path) -> None:
    """A drive is found by seed index or by drive seed, from the first dir that read the rung; others are left out."""
    from scripts.analyze_p114 import LadderSet  # noqa: PLC0415

    def ladder(name: str, encoders: dict[str, dict[str, np.ndarray]]) -> None:
        path = tmp_path / name
        path.mkdir()
        np.savez(
            path / "pool.npz",
            query_index=np.arange(4),
            stratum=np.zeros(4),
            regime=np.zeros(4),
            **{"labels|scene": np.array([0, 0, 1, 1])},
        )
        (path / "summary.json").write_text(json.dumps({}), encoding="utf-8")
        for encoder, arrays in encoders.items():
            np.savez(path / f"{encoder}.npz", **arrays)

    one = np.ones((1, 4))
    ladder(
        "index", {"iid_s0_end": {"scene|knn": one}, "iid_s1_end": {"scene|knn": 0 * one}, "floor": {"scene|knn": one}}
    )
    ladder("seed", {f"iid_s{s}_end": {"scene|knn": one, "scene|ft10": np.eye(3, 4)} for s in (6, 7)})
    ladders = LadderSet(tmp_path, OmegaConf.create(["index", {"dir": "seed", "names": "seed"}]))
    seeds, rows = gather(ladders, "iid", [1, 2, 3, 6, 7], "end", "scene|knn")
    assert seeds == [1, 2, 6, 7]
    assert rows is not None and rows.mean(axis=1).tolist() == [1, 0, 1, 1]
    seeds, rows = gather(ladders, "iid", [1, 2, 6, 7], "end", "scene|ft10", per_draw=True)
    assert seeds == [6, 7]
    assert rows is not None and rows.shape == (2, 3, 4)
    assert floor_row(ladders, "scene|knn").tolist() == [1, 1, 1, 1]
