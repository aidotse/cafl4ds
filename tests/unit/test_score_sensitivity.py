"""P1.3.1, Question 1 — the relative sensitivity of a score, its intervals, the rule and the probe fits."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from omegaconf import DictConfig, OmegaConf
from scipy.special import softmax

from cafl4ds import resolution as rs
from cafl4ds import score_sensitivity as ss
from scripts.analyze_p131_q1 import analyze, load_scores, restate

TASK = ss.Simulated((360, 170, 120), (0.3, 0.6))


def _redraw(rng: np.random.Generator, reads: ss.Reads, n_boot: int) -> ss.Redraw:
    images = ss.draw_images(rng, n_boot, int(reads.frames.max()) + 1)
    return ss.draw_arm(rng, images, (reads.twin.shape[1], reads.walk.shape[1], reads.iid.shape[1]))


def _study(task: ss.Simulated, n_sims: int, seed: int, n_boot: int = 250) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Two arms' average per simulated study: the estimates ``[sims, 2]`` and each interval ``[sims, 2, ends]``."""
    rng, points, ends = np.random.default_rng(seed), [], {"joint": [], "count_once": []}  # type: ignore[var-annotated]
    for _ in range(n_sims):
        parts = []
        for _arm in range(2):
            reads = ss.simulate_reads(rng, task)
            parts.append(ss.sensitivity_cells(reads, _redraw(rng, reads, n_boot), 5))
        cells = ss.Cells.join(parts)
        joint = [ss.average_ratio(cells, k) for k in (1, 2)]
        once = [ss.count_once_ratio(cells, k, df=4) for k in (1, 2)]
        points.append([j["average"] for j in joint])
        ends["joint"].append([[j["lo"], j["hi"]] for j in joint])
        ends["count_once"].append([[c["lo"], c["hi"]] for c in once])
    return np.array(points, dtype=float), {k: np.array(v, dtype=float) for k, v in ends.items()}


def _true_ratio(task: ss.Simulated) -> np.ndarray:
    truth = ss.true_sensitivity(task, 5)
    return np.asarray(np.exp(np.log(truth[1:] / truth[0]).mean(axis=1)))


def test_every_score_is_oriented_so_that_higher_is_better() -> None:
    """A more confident right answer never scores lower, and a wrong one never higher."""
    labels = np.zeros(4, dtype=int)
    proba = np.array([[0.9, 0.1], [0.6, 0.4], [0.4, 0.6], [0.0, 1.0]], dtype=np.float16)
    scores = ss.image_scores((proba.argmax(axis=1) == labels).astype(float), proba, labels)
    assert (np.diff(scores, axis=1) <= 0).all()
    assert scores[1] == pytest.approx([-0.02, -0.32, -0.72, -2.0], abs=1e-3)
    assert scores[2, 3] == pytest.approx(np.log(1e-6))  # a vote share of 0 sits at the clip


def test_float16_barely_moves_the_scores() -> None:
    """Rounding stored probabilities to float16 moves no image's Brier by 0.002 or its log-loss by 0.04."""
    rng = np.random.default_rng(0)
    proba = softmax(rng.normal(0, 6, size=(20000, 3)), axis=1)
    labels = rng.integers(0, 3, 20000)
    correct = (proba.argmax(axis=1) == labels).astype(float)
    exact, stored = (ss.image_scores(correct, p, labels) for p in (proba, proba.astype(np.float16)))
    moved = np.abs(exact - stored)
    assert moved[1].max() < 2e-3
    assert moved[2].max() < 0.04  # just above the clip, where float16's steps are 6e-8
    assert np.abs((exact - stored).mean(axis=1)).max() < 1e-4


def test_rescaling_confidence_leaves_the_information() -> None:
    """Two probes that differ only in how sure they are score alike once rescaled, and predict what they did."""
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1, (6000, 3))
    labels = (logits + rng.gumbel(size=logits.shape)).argmax(axis=1)  # the logits are calibrated as they are
    proba = np.stack([softmax(k * logits, axis=1) for k in (1.0, 4.0)]).astype(np.float16)
    rescaled, temperature = ss.rescale_confidence(proba, labels)
    assert temperature == pytest.approx([1.0, 4.0], rel=0.08)
    assert (rescaled.argmax(axis=-1) == logits.argmax(axis=1)).mean() > 0.999  # ties of the stored float16 aside
    correct = (logits.argmax(axis=1) == labels).astype(float)
    before, after = (ss.image_scores(np.stack([correct, correct]), p, labels).mean(axis=-1) for p in (proba, rescaled))
    assert before[2, 0] - before[2, 1] > 0.3
    assert after[2, 0] == pytest.approx(after[2, 1], abs=0.005)


def test_equal_weights_give_back_the_count_once_noise() -> None:
    """The weighted noise at every drive and image once is ``split_noise``'s, and the signals are the plain means."""
    reads = ss.simulate_reads(np.random.default_rng(1), TASK)
    once = ss.Redraw(
        np.ones((1, reads.labels.size)), np.full((1, 3), 1 / 3), np.full((1, 5), 0.2), np.full((1, 15), 1 / 15)
    )
    signal, log_mdd = ss.redrawn_logs(reads, once, 5)
    assert signal[0] == pytest.approx(ss.signals(reads))
    assert np.exp(log_mdd[0]) == pytest.approx(ss.detectable(reads, 5), rel=1e-9)
    assert ss.detectable(reads, 5)[0, 0] == pytest.approx(
        rs.rule_mdd(rs.split_noise(reads.walk[0], reads.labels, floor=reads.floor[0]), (5,))
    )
    signal, _ = ss.redrawn_logs(reads, ss.draw_arm(np.random.default_rng(0), np.ones((40, 650)), (3, 5, 15)), 5)
    assert signal.shape == (40, 3, 2)


def test_redraws_centre_on_the_estimate() -> None:
    """Few drives drawn twice, and frames flipped twice, do not shift the redrawn detectable effects."""
    rng, gaps = np.random.default_rng(2), []
    for _ in range(12):
        reads = ss.simulate_reads(rng, ss.Simulated((500, 300, 200), (0.3,), drive_sd=0.1))
        _, log_mdd = ss.redrawn_logs(reads, _redraw(rng, reads, 300), 5)
        gaps.append(np.exp(2 * log_mdd).mean(axis=0) / ss.detectable(reads, 5) ** 2)
    assert np.mean(gaps, axis=0) == pytest.approx(np.ones((3, 2)), abs=0.12)


def test_one_drive_fewer_gives_the_mean_its_full_spread() -> None:
    """Redrawn ``n − 1`` at a time, a mean varies as ``s² / n``; ``n`` at a time, by ``(n − 1) / n`` of that."""
    values, rng = np.array([0.0, 1.0, 4.0]), np.random.default_rng(0)
    for one_fewer, share in ((True, 1.0), (False, 2 / 3)):
        weights = ss.draw_drives(rng, 60000, 3, one_fewer=one_fewer)
        assert weights.sum(axis=1) == pytest.approx(np.ones(60000))
        assert (weights @ values).var() == pytest.approx(share * values.var(ddof=1) / 3, rel=0.03)
    assert ss.draw_drives(rng, 4000, 5, distinct=True).max() < 1
    with pytest.raises(ValueError, match="never hold two"):
        ss.draw_drives(rng, 10, 2, distinct=True)


def test_damaged_seeds_can_follow_their_walks() -> None:
    """Coupled, a damaged seed weighs what its walk does among the damaged seeds; a redraw without any is even."""
    walk = np.array([[0.5, 0.25, 0.0, 0.25, 0.0], [0.0, 0.0, 0.0, 0.5, 0.5]])
    assert ss.couple_damaged(walk, 3) == pytest.approx(np.array([[2 / 3, 1 / 3, 0], [1 / 3, 1 / 3, 1 / 3]]))


def test_a_truly_more_sensitive_score_is_found_so_at_its_ratio() -> None:
    """Confidence that carries more than its sign: the ratio is recovered, and the rule's bar is cleared."""
    true = _true_ratio(TASK)
    points, ends = _study(TASK, 25, seed=3)
    assert (true > 1.4).all()
    assert np.exp(np.log(points).mean(axis=0)) == pytest.approx(true, rel=0.06)
    adopted = (points >= 1.1) & (ends["count_once"][:, :, 0] > 1)
    assert adopted.mean() > 0.9


def test_noise_added_to_the_score_is_not_adopted() -> None:
    """A score that is accuracy plus noise reads the same damage against more noise."""
    task = ss.Simulated(TASK.per_class, TASK.doses, kind="noisy")
    assert (_true_ratio(task) < 0.8).all()
    points, ends = _study(task, 12, seed=4)
    assert (points < 1.1).all()
    assert (ends["count_once"][:, :, 0] < 1).all()


@pytest.mark.parametrize(
    "task", [TASK, ss.Simulated(TASK.per_class, TASK.doses, drive_sd=0.05, flip_sd=0.3, sharpness_sd=0.1)]
)
def test_intervals_cover_the_true_ratio(task: ss.Simulated) -> None:
    """Counting each source once covers at about 95%, whichever source leads; the joint redraw covers more."""
    true = _true_ratio(task)
    _, ends = _study(task, 30, seed=5, n_boot=150)
    covers = {k: ((v[:, :, 0] <= true) & (true <= v[:, :, 1])).mean() for k, v in ends.items()}
    assert covers["joint"] >= 0.93
    assert 0.88 <= covers["count_once"] <= 1.0


def test_an_average_needs_a_loss_on_every_cell() -> None:
    """Where accuracy reads the damage as a gain the average is undefined; the ratio of the means is not."""
    point = np.array([[1.0, -0.5, 2.0], [2.0, 1.0, 3.0], [1.0, 1.0, 1.0]])
    cells = ss.Cells(point, np.repeat(point[None], 100, axis=0))
    found = ss.average_ratio(cells, 1)
    assert found["average"] is None
    assert (found["cells_undefined"], found["redraws_undefined"]) == (1, 1.0)
    assert found["median_redraw"] is None
    assert ss.pooled_ratio(cells, 1)["average"] == pytest.approx(6 / 2.5)
    assert ss.average_ratio(cells.pick([0, 2]), 1)["average"] == pytest.approx(np.sqrt(2 * 1.5))


def test_a_redraw_without_a_ratio_sits_at_the_end_it_runs_to() -> None:
    """Accuracy alone reading no loss widens the top of the interval only; neither score reading one, both ends."""
    point = np.array([[1.0], [1.2]])
    drawn = np.repeat(point[None], 100, axis=0)
    drawn[:10, 0] = -0.1
    top = ss.average_ratio(ss.Cells(point, drawn), 1)
    assert top["hi"] == np.inf
    assert top["lo"] == pytest.approx(1.2)
    drawn[:10, 1] = -0.1
    both = ss.average_ratio(ss.Cells(point, drawn), 1)
    assert (both["lo"], both["hi"]) == (0.0, np.inf)


def _entry(average: float | None, lo: float = 0.0, hi: float = 9.0) -> dict[str, float | None]:
    return {"average": average, "lo": lo, "hi": hi}


@pytest.mark.parametrize(
    ("brier", "log_loss", "versus", "candidate"),
    [
        (_entry(1.2, 1.05), _entry(1.3, 1.1), _entry(1.08, 0.9), "brier"),  # both pass, a tie: Brier
        (_entry(1.2, 1.05), _entry(1.4, 1.1), _entry(1.15, 1.01), "log_loss"),  # the log-loss clearly better
        (_entry(1.2, 0.95), _entry(1.3, 1.1), _entry(1.1, 0.9), "log_loss"),  # only one passes
        (_entry(1.09, 1.02), _entry(1.05, 1.01), _entry(1.0, 0.9), None),  # better, but by too little
        (_entry(None), _entry(None), _entry(1.0), None),  # no average: nothing to adopt on
    ],
)
def test_the_rule_picks_the_score(
    brier: dict[str, float | None],
    log_loss: dict[str, float | None],
    versus: dict[str, float | None],
    candidate: str | None,
) -> None:
    """Steps 1 and 2: the average and its interval, then Brier unless the log-loss excludes a tie."""
    averages = {"brier": brier, "log_loss": log_loss, "log_loss_over_brier": versus}
    found = ss.decide(averages, {}, dict.fromkeys(ss.SCORES, -0.01))
    assert found["candidate"] == candidate
    assert found["verdict"] == ("adopt" if candidate else "keep accuracy")
    assert found["averages_exist"] == {
        "brier": brier["average"] is not None,
        "log_loss": log_loss["average"] is not None,
    }


def test_the_rule_raises_exceptions() -> None:
    """Step 3 and the natural loss: worse on one arm and task, or a loss read as a gain, stops the adoption."""
    wins = {"brier": _entry(1.3, 1.1), "log_loss": _entry(1.0), "log_loss_over_brier": _entry(0.8)}
    worse = {"mae_je|scene": {"brier": _entry(0.7, 0.5, 0.9), "log_loss": _entry(1.0)}}
    loss = dict.fromkeys(ss.SCORES, -0.01)
    raised = ss.decide(wins, worse, loss)
    assert (raised["verdict"], raised["worse_on"]) == ("raise as a decision", {"brier": ["mae_je|scene"]})
    assert ss.decide(wins, {}, loss | {"brier": 0.002})["verdict"] == "wait for more evidence"
    assert ss.decide(wins, {}, loss | {"log_loss": 0.002})["verdict"] == "adopt"


def test_smallest_detected_dose_is_given_in_accuracy_points() -> None:
    """A score that detects the first dose is worth the accuracy that dose costs, and accuracy detects the second."""
    block = {
        "signal": {"a": {"accuracy": 0.01}, "b": {"accuracy": 0.03}},
        "contrasts": {
            "gain": {
                "detectable": {"accuracy": 0.02},
                "sensitivity": {
                    "a": {"accuracy": 0.5, "brier": 1.0, "log_loss": -0.1},
                    "b": {"accuracy": 1.5, "brier": 3.0, "log_loss": 0.9},
                },
            }
        },
    }
    found = restate(block, ["a", "b"])["gain"]
    assert (found["accuracy"]["smallest_detected"], found["accuracy"]["accuracy_loss"]) == ("b", 0.03)
    assert (found["brier"]["smallest_detected"], found["brier"]["accuracy_loss"]) == ("a", 0.01)
    assert found["brier"]["equivalent_loss"] == pytest.approx({"a": 0.01, "b": 0.01})
    assert found["log_loss"]["smallest_detected"] is None
    assert found["log_loss"]["equivalent_loss"]["a"] is None


def _fitted(rng: np.random.Generator, shift_sd: float, flip_sd: float, n_fits: int = 10) -> tuple[np.ndarray, ...]:
    """Walks and a floor read at ``n_fits`` fits: each fit moves the contrast, and flips frames of its own."""
    labels = np.repeat([0, 1], [600, 400])
    images = rng.normal(0, 0.3, size=1000)
    walks = images + rng.normal(0, 0.01, size=(5, 1, 1)) + rng.normal(0, 0.2, size=(5, 1, 1000))
    walks = walks + rng.normal(0, shift_sd, size=(1, n_fits, 1)) + rng.normal(0, flip_sd, size=(5, n_fits, 1000))
    return walks, np.zeros((1, n_fits, 1000)), labels


def test_fit_noise_is_recovered_and_shrinks_with_the_fits() -> None:
    """The fits' shift comes back at its size, and the detectable effect falls to the limit without them."""
    rng = np.random.default_rng(6)
    found = [ss.fit_noise(*_fitted(rng, 0.01, 0.3), gain=True) for _ in range(30)]
    assert np.mean([x.shift for x in found]) == pytest.approx(0.01**2, rel=0.2)
    noise = found[0]
    direct = rs.split_noise(
        _fitted(np.random.default_rng(1), 0.01, 0.0)[0][:, 0], _fitted(rng, 0, 0)[2], floor=np.zeros(1000)
    )
    assert noise.at(np.inf).flips[0] == pytest.approx(direct.flips[0], rel=0.1)
    effects = [noise.detectable(n, 5) for n in (1, 3, 10, np.inf)]
    assert effects == sorted(effects, reverse=True)


def test_fits_needed_is_the_fewest_within_the_tolerance() -> None:
    """The count returned meets the bar and one fewer does not; without fit noise one fit is enough."""
    rng = np.random.default_rng(7)
    noise = ss.fit_noise(*_fitted(rng, 0.02, 0.3), gain=True)
    for against in ("shift", "all"):
        n = noise.fits_needed(5, 0.05, against=against)
        assert n is not None
        assert n > 1
        fits = [n, n - 1] if against == "shift" else [np.inf, np.inf]
        bare = [noise.detectable(k, 5, with_shift=False) for k in fits]
        assert noise.detectable(n, 5) <= 1.05 * bare[0]
        assert noise.detectable(n - 1, 5) > 1.05 * bare[1]
    assert ss.fit_noise(*_fitted(rng, 0.0, 0.0), gain=True).fits_needed(5, 0.05, against="all") == 1
    assert noise.fits_needed(5, 0.05, against="all", most=2) is None
    with pytest.raises(ValueError, match="unknown reference"):
        noise.fits_needed(5, 0.05, against="none")


STRATA = {0: "daytime", 1: "dawn/dusk", 2: "night"}
KEYS = {"scene": 3, "presence_cell:traffic light": 2}


def _write_arm(path: Path, arm: DictConfig, rng: np.random.Generator, n: int = 450) -> None:
    """A reader's output folder for one arm: every encoder the analysis asks for, at two probe fits."""
    path.mkdir(parents=True)
    stratum = np.arange(n) % 3
    pos = {"scene": np.arange(n), "presence_cell:traffic light": np.arange(0, n, 2)}
    labels = {t: rng.integers(0, c, n) for t, c in KEYS.items()}
    np.savez(
        path / "pool.npz",
        query_index=np.arange(n),
        stratum=stratum,
        regime=stratum,
        **{f"labels|{t}": y for t, y in labels.items()},
        **{f"pos|{t}": p for t, p in pos.items()},
    )
    names = {str(k): v for k, v in STRATA.items()}
    (path / "summary.json").write_text(json.dumps({"stratum_names": names, "regime_names": names}))
    skill = {"floor": 0.8} | {f"iid_s{s}_end": 0.9 for s in range(1, 6)}
    skill |= {f"walk_s{s}_{c}": 0.9 for s in range(1, 4) for c in ("t00846", "end")}
    for i, kind in enumerate(["dose0", *arm["doses"], arm["reinit"]]):
        skill |= {f"dmg_{kind}_s{s}_t00846": 0.9 - 0.25 * i for s in range(1, 4)}
    hard = {t: rng.normal(0, 1, (p.size, KEYS[t])) for t, p in pos.items()}
    for name, level in skill.items():
        correct, proba = {}, {}
        for t, p in pos.items():
            for rung in ("knn", "linear", "knn@cls", "linear@cls"):
                logits = hard[t] + rng.normal(0, 0.4, (2, *hard[t].shape))
                logits[:, np.arange(p.size), labels[t][p]] += level
                chances = softmax(logits, axis=-1).astype(np.float16)
                proba[f"{t}|{rung}"] = chances
                correct[f"{t}|{rung}"] = (logits.argmax(axis=-1) == labels[t][p]).astype(np.float32)
        np.savez(path / f"{name}.npz", **correct)
        np.savez(path / f"{name}.proba.npz", **proba)


@pytest.fixture(scope="module")
def config(tmp_path_factory: pytest.TempPathFactory) -> DictConfig:
    """The analysis on small written reads of every arm."""
    root = tmp_path_factory.mktemp("q1")
    out = DictConfig(OmegaConf.load(Path(ss.__file__).parent / "configs" / "analyze_p131_q1.yaml"))
    out.root, out.reads, out.n_boot, out.workers, out.min_per_class = str(root), f"{root}/reads", 60, 2, 10
    out.walk_seeds, out.iid_seeds, out.checkpoints = [1, 2, 3], [1, 2, 3, 4, 5], ["t00846", "end"]
    rng = np.random.default_rng(8)
    for name, arm in out.arms.items():
        _write_arm(root / "reads" / str(name), arm, rng)
    return out


def test_the_analysis_runs_end_to_end(config: DictConfig) -> None:
    """Every block is written, the verdict follows from its averages, and the table holds one row per cell."""
    report = analyze(config)
    assert set(report["verdict"]) == {"knn", "linear"}
    for rung in report["verdict"].values():
        averages = rung["averages"]["joint"]
        again = ss.decide(
            averages,
            {k: v["joint"] for k, v in rung["by_arm_and_task"].items()},
            {s: e["delta"] for s, e in report["natural_loss"].items()},
        )
        assert rung["by_the_rule"] == again
        assert averages["brier"]["cells"] == 2 * 2 * 2 * 2
        assert len(rung["by_arm_and_task"]) == 8
    blocks = 4 * 2 * 2 * 2 * 4  # arms, tasks, rungs, readouts, slices
    assert sum(len(a["cells"]) for a in report["arms"].values()) == blocks
    with (Path(config.reads) / "analysis" / "cells.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == blocks * 2 * 5
    checked = report["arms"]["mae"]["checks"]["scene|linear"]
    assert checked["of_which_not_tied"] == 0
    assert len(report["per_fit"]["linear"]) == 3  # two fits, and their average
    saved = json.loads((Path(config.reads) / "analysis" / "q1.json").read_text(encoding="utf-8"))
    assert saved["verdict"]["linear"]["by_the_rule"]["verdict"] == report["verdict"]["linear"]["by_the_rule"]["verdict"]


def test_the_confidence_mode_repeats_the_rule_as_read(config: DictConfig) -> None:
    """As read, at the rule's fit, it gives the analysis's own deciding average; rescaled, accuracy is unmoved."""
    saved = analyze(config)["verdict"]["linear"]["averages"]
    report = analyze(DictConfig({**config, "mode": "confidence"}))
    again = report["averages"]["as_read|one_fit"]["deciding"]
    assert again["pooled"]["brier"]["average"] == pytest.approx(saved["pooled"]["brier"]["average"])
    assert again["joint"]["log_loss"] == pytest.approx(saved["joint"]["log_loss"], nan_ok=True)
    for arm in report["arms"].values():
        read = arm["scene"]["sensitivity"]
        assert read["rescaled|one_fit"]["accuracy"] == pytest.approx(read["as_read|one_fit"]["accuracy"])


def test_correctness_that_disagrees_with_the_probabilities_is_counted(tmp_path: Path) -> None:
    """A disagreement at a tie is told apart from one where the probabilities had a clear favourite."""
    proba = np.array([[[0.5, 0.5], [0.9, 0.1], [0.2, 0.8]]], dtype=np.float16)
    np.savez(tmp_path / "a.npz", key=np.array([[0.0, 0.0, 1.0]]))
    np.savez(tmp_path / "a.proba.npz", key=proba)
    _, found = load_scores(tmp_path, ["a"], "key", np.array([0, 0, 1]), 1e-6)
    assert (found["correct_differs_from_argmax"], found["of_which_not_tied"]) == (2, 1)
    assert found["largest_lead_where_it_differs"] == pytest.approx(0.8, abs=1e-3)
