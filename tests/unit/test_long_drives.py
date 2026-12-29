"""P1.3.0's long-horizon drives: full-state resume, open-ended schedules and a checkpoint cadence, through the harness.

The standard is bit for bit, on CPU: a drive stopped and continued must be the drive that was never stopped, and a long
drive's opening must be a short drive. Every comparison is exact, and each has a control that must fail it.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import math
import random
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any, BinaryIO

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from cafl4ds import drive_state, harness
from cafl4ds.data.streams import StreamBatch
from cafl4ds.filters.accept_all import AcceptAll
from cafl4ds.filters.base import FilterContext
from cafl4ds.loop import StreamingLoop, UpdateStats
from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.null_envelope import read_corpus, seed_matrix, signal_columns
from cafl4ds.ssl.dino import DINO, build_dino, momentum_at
from cafl4ds.ssl.factory import build_simsiam

_REPO_ROOT = Path(__file__).resolve().parents[2]
_CONFIG_DIR = _REPO_ROOT / "cafl4ds" / "configs"

_STREAMS = {
    "keyframes": [
        "data=attr_synthetic",
        "data.long_tail=false",
        "stream.support_per_canary=3",
        "stream.query_per_canary=3",
        "stream.stratify_canary=true",
        "stream.well_fraction=0.3",
        "batch_size=8",
    ],
    "video": [
        "data=clip_synthetic",
        "stream=video",
        "stream/path=synthetic",
        "stream/reservations=synthetic",
        "stream.n_cycles=1",
        "stream.clips_per_batch=2",
        "stream.workers=2",
        "batch_size=16",
    ],
}
_DINO = [
    "backbone=dino",
    "ssl.checkpoint=null",
    "ssl.out_dim=32",
    "ssl.hidden_dim=16",
    "ssl.bottleneck_dim=8",
    "ssl.global_size=16",
    "ssl.local_size=8",
    "ssl.n_local=2",
    "ssl.teacher_momentum=0.9",
]
_ARMS = {
    "simsiam": ["backbone=je"],
    "mae": ["backbone=mae", "ssl.decoder_dim=16", "ssl.decoder_depth=2"],
    "dino": _DINO,
    "averaged": ["backbone=je", "ema=0.9", "ema_bias_correction=true"],
}
# What every arm shares: a real learning rate, P1.3's protections, and everything a drive can log or save.
_COMMON = [
    "img_size=16",
    "monitor.knn_k=3",
    "monitor.continuous=true",
    "optim.lr=1e-3",
    "param_groups.layer_decay=0.75",
    "param_groups.no_decay=true",
    "seeds=[1]",
    "eval_every=3",
    "checkpoint_every=4",
    "batch_diversity=true",
]
# Open-ended schedules, their ramps longer than the stop step, so that a schedule restarted there would show.
_OPEN = ["schedule=warmup_constant", "schedule.warmup_steps=9"]
_OPEN_DINO = ["ssl.momentum_ramp_steps=10", "ssl.teacher_momentum_end=0.999"]
_STEPS = 12  # the length of the drives compared
_STOP = 5  # the step they are saved and continued at
_STATES = [f"full_state.steps=[0,{_STOP}]", f"full_state.every={_STOP}", "full_state.final=true"]


def _load_script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", _REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(overrides: list[str], config_name: str = "deploy") -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_CONFIG_DIR)):
        return compose(config_name=config_name, overrides=overrides)


def _drive(out_dir: Path, overrides: list[str]) -> Path:
    _load_script("run_deploy_harness").run_deploy(_compose(overrides), out_dir)
    return out_dir


def _command(arm: str, stream: str) -> list[str]:
    momentum = _OPEN_DINO if arm == "dino" else []
    return [*_STREAMS[stream], *_COMMON, *_ARMS[arm], *_OPEN, *momentum, f"max_steps={_STEPS}", *_STATES]


def _states(out_dir: Path, seed: int = 1) -> Path:
    return out_dir / "checkpoints" / f"s{seed}"


class _KilledError(Exception):
    """Stands in for the kill: nothing in the harness catches it."""


def _kill_at(monkeypatch: pytest.MonkeyPatch, step: int, nth: int = 1) -> None:
    """Stop the ``nth`` drive that reaches ``step`` just before it trains on that batch."""
    real, reached = StreamingLoop._step_on_batch, [0]

    def step_or_die(self: StreamingLoop, batch: StreamBatch, at: int) -> UpdateStats | None:
        reached[0] += at == step
        if at == step and reached[0] == nth:
            raise _KilledError
        return real(self, batch, at)

    monkeypatch.setattr(StreamingLoop, "_step_on_batch", step_or_die)


# ---- exact comparison ----


def _differs(a: object, b: object, at: str = "") -> list[str]:
    """Every place where two nested values differ, tensors compared bit for bit."""
    if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
        same = a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
        return [] if same else [at]
    if isinstance(a, dict) and isinstance(b, dict):
        keys = sorted(a.keys() | b.keys(), key=str)
        return [d for k in keys for d in (_differs(a[k], b[k], f"{at}/{k}") if k in a and k in b else [f"{at}/{k}"])]
    if isinstance(a, list | tuple) and isinstance(b, list | tuple) and len(a) == len(b):
        return [d for i, (x, y) in enumerate(zip(a, b, strict=True)) for d in _differs(x, y, f"{at}/{i}")]
    return [] if type(a) is type(b) and a == b else [at]


def _outcome(out_dir: Path) -> dict[str, Any]:
    """Everything a finished drive leaves: its corpus, reports, logs, checkpoints and final state."""
    files: dict[str, Any] = {}
    for path in sorted(p for p in out_dir.rglob("*") if p.is_file()):
        name = str(path.relative_to(out_dir))
        if path.suffix == ".pt":
            files[name] = torch.load(path, weights_only=True)
        elif path.name != "health.parquet":  # the CSV's twin, whose bytes hold its library's version
            files[name] = path.read_text()
    files.pop("checkpoints/s1/resumes.json", None)  # the one trace a resume leaves, on purpose
    return files


_FINAL = "checkpoints/s1/state_final.pt"


def _judged(outcome: dict[str, Any]) -> dict[str, Any]:
    """What a drive is judged by: its model, optimizer, health rows, diversity rows and checkpoint index."""
    return {
        "model": outcome["checkpoints/s1/final.pt"],
        "average": outcome.get("checkpoints/s1/ema_final.pt"),
        "optimizer": outcome[_FINAL]["optimizer"],
        "health": outcome["corpus/health.csv"],
        "diversity": outcome["corpus/batch_diversity.csv"],
        "index": outcome["checkpoints/s1/index.json"],
    }


@pytest.fixture(name="whole", scope="module")
def _whole(tmp_path_factory: pytest.TempPathFactory) -> Callable[..., Path]:
    """The uninterrupted drive of an arm on a stream (run once per module)."""
    done: dict[tuple[str, ...], Path] = {}

    def get(arm: str, stream: str, *extra: str) -> Path:
        key = (arm, stream, *extra)
        if key not in done:
            done[key] = _drive(tmp_path_factory.mktemp("whole"), [*_command(arm, stream), *extra])
        return done[key]

    return get


# ---- a stopped drive is the drive that was never stopped ----


@pytest.mark.parametrize("stream", list(_STREAMS))
@pytest.mark.parametrize("arm", list(_ARMS))
def test_a_killed_and_relaunched_drive_is_the_uninterrupted_one(
    arm: str, stream: str, whole: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Killed at step 8 and relaunched with the same command, it goes on from step 5's state and ends the same.

    Everything it leaves is compared: the corpus, the reports, the run log, every checkpoint and the final full state,
    random generators included. The killed run had logged and checkpointed past the state, and that work is redone.
    """
    command = _command(arm, stream)
    with monkeypatch.context() as patch:
        _kill_at(patch, 8)
        with pytest.raises(_KilledError):
            _drive(tmp_path, command)
    left = _states(tmp_path)
    assert drive_state.load_state(left / drive_state.LATEST)["step"] == _STOP
    assert (left / "step00008.pt").is_file() and not (left / "final.pt").exists()
    lines = [json.loads(line) for line in (tmp_path / next(tmp_path.glob("*_live.jsonl")).name).open()]
    assert max(r["step"] for r in lines) == 7

    trained: list[int] = []
    real = StreamingLoop._step_on_batch

    def watched(self: StreamingLoop, batch: StreamBatch, at: int) -> UpdateStats | None:
        trained.append(at)
        return real(self, batch, at)

    monkeypatch.setattr(StreamingLoop, "_step_on_batch", watched)
    _drive(tmp_path, command)
    assert trained == list(range(_STOP, _STEPS))  # it did go on from the state
    assert _differs(_outcome(whole(arm, stream)), _outcome(tmp_path)) == []
    assert json.loads((left / "resumes.json").read_text())[0]["step"] == _STOP


def test_a_relaunched_drive_keeps_its_weight_average_behind_the_neighbour_feed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``views=neighbour`` wraps the averaging stream in a feed, and the saved average must still reach it."""
    command = [*_STREAMS["video"], *_COMMON, *_OPEN, *_STATES, f"max_steps={_STEPS}", "stream.neighbour=1"]
    command += ["backbone=vicreg", "ssl.proj_hidden=32", "ssl.proj_dim=16", "ssl.views=neighbour", "ema=0.9"]
    wanted = _outcome(_drive(tmp_path / "whole", command))
    with monkeypatch.context() as patch:
        _kill_at(patch, 8)
        with pytest.raises(_KilledError):
            _drive(tmp_path / "killed", command)
    got = _outcome(_drive(tmp_path / "killed", command))
    assert "checkpoints/s1/ema_final.pt" in wanted
    assert _differs(wanted, got) == []


def test_a_saved_average_that_nothing_would_continue_is_refused(tmp_path: Path) -> None:
    """Dropping it in silence would leave a drive whose average starts in the middle, or has none."""
    method = build_simsiam(TinyViTEncoder(img_size=16, patch_size=8, embed_dim=12, depth=1, num_heads=2))
    with pytest.raises(ValueError, match="weight average"):
        harness.run_stream_arm(
            name="resumed",
            role="live",
            method=method,
            stream=[StreamBatch(torch.rand(4, 3, 16, 16), 0, 5)],
            optimizer=torch.optim.SGD(method.parameters(), lr=0.1),
            selection_filter=AcceptAll(),
            monitor=None,  # type: ignore[arg-type]  # refused before anything is read
            out_dir=tmp_path,
            resumed={"run_log": "", "averaging": {"shadow": method.state_dict(), "folds": 5}},
        )


def _dino_step_as_run(self: DINO, imgs: torch.Tensor) -> torch.Tensor:
    """DINO's training step as P1.2.5 and P1.3.0 ran it, which logged nothing, written out apart from ours."""
    views = self.crops(imgs)
    with torch.no_grad():
        teacher = self.teacher_head(self._cls(self.encoder, torch.cat(views[:2])))
    targets = F.softmax((teacher - self.center) / self.teacher_temp, dim=-1).chunk(2)
    student, _ = self._student_logits(views)
    total = torch.zeros(())
    for i, q in enumerate(targets):
        for v, logits in enumerate(student):
            if v != i:
                total = total + torch.sum(-q * F.log_softmax(logits / self.student_temp, dim=-1), dim=-1).mean()
    with torch.no_grad():
        self.center.mul_(self.center_momentum).add_(teacher.mean(0, keepdim=True), alpha=1.0 - self.center_momentum)
    return total / (2 * len(student) - 2)


def test_logging_dinos_entropies_leaves_the_drive_as_it_was(
    whole: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same weights, optimizer, random draws, losses and readings, bit for bit, as the step that logged nothing."""
    logged = _outcome(whole("dino", "video"))
    monkeypatch.setattr(DINO, "training_step", _dino_step_as_run)
    blind = _outcome(_drive(tmp_path, _command("dino", "video")))
    mine, plain = logged[_FINAL], blind[_FINAL]
    for piece in ("method", "optimizer", "rng", "schedules", "monitor", "averaging"):
        assert _differs(mine[piece], plain[piece]) == [], piece

    lines = [[json.loads(line) for line in s["run_log"].splitlines()] for s in (mine, plain)]
    assert [r for r in lines[0] if r["series"] != "terms"] == lines[1]  # the lines there were, unchanged and in order
    terms = [r for r in lines[0] if r["series"] == "terms"]
    assert [r["step"] for r in terms] == list(range(_STEPS))
    assert all(0.0 < r[k] <= math.log(32) + 1e-5 for r in terms for k in ("target_entropy", "student_entropy"))


def test_dinos_entropies_reach_the_corpus_and_its_readers_take_them(whole: Callable[..., Path]) -> None:
    """One value per health reading, the mean over the steps since the last; the other columns are as without them."""
    out = whole("dino", "video")
    rows = read_corpus(out / "corpus" / "health.csv")
    (log,) = out.glob("*_live.jsonl")
    terms = [r for r in map(json.loads, log.read_text().splitlines()) if r["series"] == "terms"]
    assert [int(r["step"]) for r in rows] == [0, 3, 6, 9, 11]
    for key in ("target_entropy", "student_entropy"):
        assert key in signal_columns(rows)
        means = [
            np.mean([r[key] for r in terms if a <= r["step"] <= b])
            for a, b in ((0, 0), (1, 3), (4, 6), (7, 9), (10, 11))
        ]
        assert seed_matrix(rows, key)[0] == pytest.approx(means)
    others = read_corpus(whole("simsiam", "video") / "corpus" / "health.csv")
    assert set(rows[0]) - set(others[0]) == {"target_entropy", "student_entropy"}
    manifest = json.loads((out / "corpus" / "manifest.json").read_text())
    assert {"target_entropy", "student_entropy"} <= set(manifest["channels"]["label_free"])
    assert not {"target_entropy", "student_entropy"} & set(manifest["channels"]["canary"])


def _zeroth(state: dict[str, Any], start: dict[str, Any], *path: str) -> None:
    """Replace one entry of ``state`` with what it was before step 0: what a resume that forgot it would have."""
    for key in path[:-1]:
        state, start = state[key], start[key]
    assert _differs(state[path[-1]], start[path[-1]]), f"{path} never changed: dropping it would prove nothing"
    state[path[-1]] = start[path[-1]]


def _drop(*path: str) -> Callable[[dict[str, Any], dict[str, Any]], None]:
    return lambda state, start: _zeroth(state, start, *path)


def _fresh_moments(state: dict[str, Any], start: dict[str, Any]) -> None:
    """AdamW as a restart builds it: no moments, no step counts (the learning rates kept)."""
    del start
    assert state["optimizer"]["state"]
    state["optimizer"]["state"] = {}


_PIECES = [
    pytest.param("simsiam", [], _drop("method"), id="model"),
    pytest.param("simsiam", [], _drop("method", "projector.net.1.running_mean"), id="batch-norm-statistics"),
    pytest.param("dino", [], _drop("method", "center"), id="dino-centre"),
    pytest.param("dino", [], _drop("schedules", "step"), id="dino-momentum-step"),
    pytest.param("simsiam", [], _fresh_moments, id="adamw-moments-simsiam"),
    pytest.param("mae", [], _fresh_moments, id="adamw-moments-mae"),
    pytest.param("dino", [], _fresh_moments, id="adamw-moments-dino"),
    pytest.param("simsiam", [], _drop("scheduler"), id="learning-rate-schedule"),
    pytest.param("simsiam", [], _drop("rng", "torch"), id="torch-rng-simsiam"),
    pytest.param("mae", [], _drop("rng", "torch"), id="torch-rng-mae"),
    pytest.param("dino", [], _drop("rng", "torch"), id="torch-rng-dino"),
    pytest.param("averaged", [], _drop("averaging", "shadow"), id="weight-average"),
    pytest.param("averaged", [], _drop("averaging", "folds"), id="weight-average-count"),
    pytest.param("simsiam", ["filter=reservoir"], _drop("filter"), id="reservoir-filter"),
    pytest.param("simsiam", [], _drop("monitor", "reference"), id="drift-reference"),
    pytest.param("simsiam", [], _drop("run_log"), id="log"),
    pytest.param("simsiam", [], _drop("index"), id="checkpoint-index"),
]


def _continue_from(state: dict[str, Any], out_dir: Path, command: list[str]) -> Path:
    """Relaunch a drive in a directory that holds only ``state`` as its latest."""
    drive_state.save_state(state, _states(out_dir) / drive_state.LATEST)
    return _drive(out_dir, command)


@pytest.mark.parametrize("arm,extra,drop", _PIECES)
def test_a_resume_that_drops_a_piece_of_state_is_caught(
    arm: str,
    extra: list[str],
    drop: Callable[[dict[str, Any], dict[str, Any]], None],
    whole: Callable[..., Path],
    tmp_path: Path,
) -> None:
    """The check has teeth: from the whole state the drive ends the same, and without any one piece it does not."""
    reference = whole(arm, "video", *extra)
    command = [*_command(arm, "video"), *extra]
    state = drive_state.load_state(_states(reference) / f"state{_STOP:05d}.pt")
    start = drive_state.load_state(_states(reference) / "state00000.pt")
    wanted = _judged(_outcome(reference))

    kept = _continue_from(copy.deepcopy(state), tmp_path / "kept", command)
    assert _differs(wanted, _judged(_outcome(kept))) == []

    drop(state, start)
    dropped = _continue_from(state, tmp_path / "dropped", command)
    assert _differs(wanted, _judged(_outcome(dropped))) != []


@pytest.mark.parametrize("generator", ["python", "numpy"])
def test_the_other_global_generators_are_carried_too(
    generator: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No current arm draws from Python's or NumPy's global generator, so a filter that does stands in here."""

    def drop_one(self: AcceptAll, batch: StreamBatch, ctx: FilterContext) -> torch.Tensor:
        del self, ctx
        n = batch.images.shape[0]
        gone = random.randrange(n) if generator == "python" else int(np.random.randint(n))  # noqa: NPY002, S311
        return batch.images[[i for i in range(n) if i != gone]]

    monkeypatch.setattr(AcceptAll, "select", drop_one)
    command = _command("simsiam", "video")
    reference = _drive(tmp_path / "whole", command)
    wanted = _judged(_outcome(reference))
    state = drive_state.load_state(_states(reference) / f"state{_STOP:05d}.pt")
    start = drive_state.load_state(_states(reference) / "state00000.pt")
    random.seed(99)
    np.random.seed(99)  # noqa: NPY002
    assert _differs(wanted, _judged(_outcome(_continue_from(state, tmp_path / "kept", command)))) == []
    _zeroth(state, start, "rng", generator)
    assert _differs(wanted, _judged(_outcome(_continue_from(state, tmp_path / "dropped", command)))) != []


class _Card:
    """A stand-in for an accelerator's own random generator: MAE's masks come from it, and ``manual_seed`` resets it."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.generator = torch.Generator()
        real_seed, real_mask = torch.manual_seed, TinyViTEncoder.random_masking

        def seed_both(seed: int) -> torch.Generator:
            self.generator.manual_seed(seed)
            return real_seed(seed)

        def mask_from_the_card(x: torch.Tensor, ratio: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            cpu = torch.get_rng_state()
            torch.set_rng_state(self.generator.get_state())
            masked = real_mask(x, ratio)
            self.generator.set_state(torch.get_rng_state())
            torch.set_rng_state(cpu)
            return masked

        monkeypatch.setattr(torch, "manual_seed", seed_both)
        monkeypatch.setattr(TinyViTEncoder, "random_masking", staticmethod(mask_from_the_card))
        monkeypatch.setattr(drive_state, "_device_random", lambda device: self)

    def get_rng_state(self) -> torch.Tensor:
        return self.generator.get_state()

    def set_rng_state(self, state: torch.Tensor) -> None:
        self.generator.set_state(state)


def test_the_accelerators_own_generator_is_carried(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """On a card MAE's masks are drawn from the card's generator, which the CPU cannot show without a stand-in.

    The monitor's first reading seeds every generator to draw its fixed view pair, and puts back the CPU's alone. So
    the card's restarts there. A resumed drive must not restart it again at its own first reading (step 6 here).
    """
    _Card(monkeypatch)
    command = _command("mae", "video")
    reference = _drive(tmp_path / "whole", command)
    wanted = _outcome(reference)

    with monkeypatch.context() as patch:
        _kill_at(patch, 8)
        with pytest.raises(_KilledError):
            _drive(tmp_path / "killed", command)
    assert _differs(wanted, _outcome(_drive(tmp_path / "killed", command))) == []

    for step in (0, _STOP):  # as a branch, whose readings before its first step are extra ones
        point = _states(reference) / f"state{step:05d}.pt"
        branch = _outcome(_drive(tmp_path / f"branch{step}", [*command, f"resume.state={point}"]))
        for key in ("model", "optimizer", "health", "diversity"):
            assert _differs(_judged(wanted)[key], _judged(branch)[key]) == [], (step, key)

    state, start = (drive_state.load_state(_states(reference) / f"state{s:05d}.pt") for s in (_STOP, 0))
    _zeroth(state, start, "rng", "device")
    dropped = _outcome(_continue_from(state, tmp_path / "dropped", command))
    assert _differs(_judged(wanted), _judged(dropped)) != []


@pytest.mark.parametrize("keep", [False, True])
def test_seeds_share_a_cards_masks_unless_its_generator_is_kept(
    keep: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first reading reseeds the card's generator (as run before P1.3); ``monitor.keep_device_rng`` does not."""
    card, after = _Card(monkeypatch), []
    for seed in (1, 2):
        _drive(tmp_path / str(seed), [*_command("mae", "video"), f"seeds=[{seed}]", f"monitor.keep_device_rng={keep}"])
        after.append(card.get_rng_state())
    assert torch.equal(*after) is not keep


@pytest.mark.parametrize("arm", ["simsiam", "mae", "dino"])
def test_a_drive_draws_only_from_torchs_generator(arm: str, whole: Callable[..., Path]) -> None:
    """What the module says of the random draws: torch's generator moves, Python's and NumPy's do not."""
    states = _states(whole(arm, "video"))
    start, end = (drive_state.load_state(states / name)["rng"] for name in ("state00000.pt", drive_state.FINAL))
    assert _differs(start["torch"], end["torch"]) and not _differs(start["python"], end["python"])
    assert not _differs(start["numpy"], end["numpy"])


@pytest.mark.parametrize("stream", list(_STREAMS))
def test_a_drive_draws_nothing_from_the_streams_generator(stream: str) -> None:
    """So the stream's generator is rebuilt from the seed and need not be saved."""
    config = _compose(_command("simsiam", stream))
    from hydra.utils import instantiate  # noqa: PLC0415

    built = instantiate(config.stream, source=instantiate(config.data))
    before = built._generator.get_state()
    assert len(list(built)) == len(built)
    assert torch.equal(before, built._generator.get_state())


def test_a_state_saved_at_the_very_end_still_closes_the_drive(whole: Callable[..., Path], tmp_path: Path) -> None:
    """With no batch left, the closing health reading needs the last step trained: the ``progress`` entry."""
    reference = whole("simsiam", "video")  # step 11 is no multiple of 3, so the drive ends on a closing reading
    command = _command("simsiam", "video")
    end = drive_state.load_state(_states(reference) / drive_state.FINAL)
    wanted = _judged(_outcome(reference))
    assert _differs(wanted, _judged(_outcome(_continue_from(end, tmp_path / "kept", command)))) == []
    end["progress"] = {"last_step": -1, "last_era": 0, "prev_era": None}
    assert _differs(wanted, _judged(_outcome(_continue_from(end, tmp_path / "dropped", command)))) != []


def test_an_ensemble_killed_in_its_second_seed_skips_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The finished seed is read back, not driven again, and the corpus is the uninterrupted ensemble's."""
    command = [*_command("simsiam", "video"), "seeds=[1,2]"]
    whole, stopped = _drive(tmp_path / "whole", command), tmp_path / "stopped"
    with monkeypatch.context() as patch:
        _kill_at(patch, 8, nth=2)
        with pytest.raises(_KilledError):
            _drive(stopped, command)
    assert (_states(stopped) / "finished.json").is_file() and not (_states(stopped) / drive_state.LATEST).exists()
    assert (_states(stopped, 2) / drive_state.LATEST).is_file()
    _drive(stopped, command)
    a, b = _outcome(whole), _outcome(stopped)
    assert b.pop("checkpoints/s2/resumes.json")
    assert _differs(a, b) == []
    assert not list(stopped.rglob("*.tmp")) and not list(stopped.rglob(drive_state.LATEST))
    with pytest.raises(ValueError, match="another config"):  # a relaunch never overwrites another drive's results
        _drive(stopped, [*command, "optim.lr=1e-4"])


def test_a_killed_branch_goes_on_without_damaging_it_again(
    whole: Callable[..., Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A P1.1.1 branch (model only, damaged) can be killed too: its record and its damage come from its state."""
    point = _states(whole("simsiam", "video")) / "step00004.pt"
    command = [
        *_command("simsiam", "video"),
        f"resume.checkpoint={point}",
        "resume.step=4",
        "damage.mode=noise",
        "damage.k=2",
        "damage.scale=0.5",
        "max_steps=7",
        "full_state.every=3",
    ]
    reference = _drive(tmp_path / "whole", command)
    with monkeypatch.context() as patch:
        _kill_at(patch, 8)
        with pytest.raises(_KilledError):
            _drive(tmp_path / "stopped", command)
    assert drive_state.load_state(_states(tmp_path / "stopped") / drive_state.LATEST)["step"] == 6
    _drive(tmp_path / "stopped", command)
    a, b = _outcome(reference), _outcome(tmp_path / "stopped")
    assert _differs(a, b) == []
    record = json.loads(b["reports/je_deploy_s1.json"])["config"]["branch"]
    assert record["start_step"] == 4 and record["damage"]["rel_change"] > 0
    index = json.loads(b["checkpoints/s1/index.json"])
    assert [(e["file"], e["batches_seen"]) for e in index] == [("step00008.pt", 4), ("final.pt", 7)]


# ---- open-ended schedules: a long drive's opening is a short drive ----


def _opening(state: dict[str, Any]) -> dict[str, Any]:
    """A state without what a drive's length or its own checkpoints change."""
    return {k: v for k, v in state.items() if k not in ("config", "stream", "index")}


def _two_lengths(arm: str, stream: str, schedules: list[str], tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """A short drive's final state, and a longer drive's state at that step.

    The video stream lengthens by a cycle. The keyframe stream lengthens by lifting a cap on frames per regime, which
    leaves its first regime's opening as it was.
    """
    steps = 12 if stream == "video" else 6
    short, long = (
        (["stream.n_cycles=1"], ["stream.n_cycles=2"])
        if stream == "video"
        else (["max_train_per_regime=48", f"max_steps={steps}"], ["max_steps=9"])
    )
    base = [*_STREAMS[stream], *_COMMON, *_ARMS[arm], *schedules, "full_state.final=true"]
    ended = _drive(tmp_path / "short", [*base, *short])
    passed = _drive(tmp_path / "long", [*base, *long, f"full_state.steps=[{steps}]"])
    states = [_states(ended) / drive_state.FINAL, _states(passed) / f"state{steps:05d}.pt"]
    a, b = (drive_state.load_state(p) for p in states)
    assert a["step"] == b["step"] == steps and a["stream"]["length"] < b["stream"]["length"]
    return _opening(a), _opening(b)


@pytest.mark.parametrize("stream", list(_STREAMS))
@pytest.mark.parametrize("arm", list(_ARMS))
def test_a_long_drives_opening_is_a_short_drive(arm: str, stream: str, tmp_path: Path) -> None:
    """Under open-ended schedules the two agree on everything: weights, optimizer, random draws and every logged row."""
    schedules = [*_OPEN, *(_OPEN_DINO if arm == "dino" else [])]
    short, long = _two_lengths(arm, stream, schedules, tmp_path)
    assert _differs(short, long) == []


@pytest.mark.parametrize(
    "arm,schedules",
    [
        pytest.param("simsiam", ["schedule=warmup_constant"], id="a-ramp-given-as-a-fraction"),
        pytest.param("simsiam", ["schedule=warmup_cosine"], id="cosine"),
        pytest.param("dino", [], id="dinos-own-momentum"),
    ],
)
def test_the_schedules_p12_ran_tie_the_opening_to_the_length(arm: str, schedules: list[str], tmp_path: Path) -> None:
    """The control: the comparison above fails under each schedule that spans the drive."""
    short, long = _two_lengths(arm, "video", schedules, tmp_path)
    assert any(d.startswith("/method") for d in _differs(short, long))


def test_a_finished_drive_can_be_lengthened(whole: Callable[..., Path], tmp_path: Path) -> None:
    """From a short drive's final state, a longer command ends as the long drive would have."""
    command = [*_STREAMS["video"], *_COMMON, *_ARMS["averaged"], *_OPEN, "full_state.final=true"]
    long = _drive(tmp_path / "long", [*command, "stream.n_cycles=2"])
    short = _drive(tmp_path / "short", command)
    end = _states(short) / drive_state.FINAL
    grown = _drive(tmp_path / "grown", [*command, "stream.n_cycles=2", f"resume.state={end}"])
    a, b = _outcome(long), _outcome(grown)
    for key in ("model", "average", "optimizer", "health", "diversity"):
        assert _differs(_judged(a)[key], _judged(b)[key]) == [], key
    record = json.loads(b["reports/je_deploy_s1.json"])["config"]["branch"]
    assert (record["start_step"], record["changed"], record["parent"]) == (12, {}, None)
    assert [e["batches_seen"] for e in json.loads(b["checkpoints/s1/index.json"])] == [16, 20, 24]  # the drive's own


def test_a_length_tied_drive_refuses_to_be_lengthened(tmp_path: Path) -> None:
    """With DINO's momentum spanning the drive, a longer stream would be another drive from step 0."""
    command = [*_STREAMS["video"], *_COMMON, *_ARMS["dino"], "full_state.final=true"]
    end = _states(_drive(tmp_path / "short", command)) / drive_state.FINAL
    with pytest.raises(ValueError, match="open-ended"):
        _drive(tmp_path / "grown", [*command, "stream.n_cycles=2", f"resume.state={end}"])


def test_dinos_momentum_ramps_over_its_own_steps_and_stops_below_one() -> None:
    """The ramp's length and end are settings, and the defaults are DINO's own ramp to 1 over the drive."""
    assert momentum_at(3, 10, 0.996) == 1.0 - (1.0 - 0.996) * (np.cos(np.pi * 0.3) + 1.0) / 2.0
    assert [momentum_at(s, 10, 0.9, 0.99) for s in (10, 11, 5000)] == [0.99] * 3
    assert {momentum_at(s, t, 0.996, 0.996) for s in (0, 3, 50) for t in (7, 1000)} == {0.996}

    def dino(end: float = 1.0, ramp: int | None = None) -> DINO:
        encoder = TinyViTEncoder(img_size=16, patch_size=4, embed_dim=16, depth=1, num_heads=2)
        return build_dino(
            encoder, out_dim=8, hidden_dim=8, bottleneck_dim=4, teacher_momentum_end=end, momentum_ramp_steps=ramp
        )

    assert not dino().length_free and not dino(end=0.999).length_free
    assert dino(ramp=5).length_free and dino(end=0.996).length_free
    for end, ramp in ((0.9, None), (1.1, None), (1.0, 1)):
        with pytest.raises(ValueError, match="momentum"):
            dino(end, ramp)


# ---- branches from a full state ----


def test_a_branch_from_a_full_state_is_the_drive_until_something_changes(
    whole: Callable[..., Path], tmp_path: Path
) -> None:
    """Unchanged it ends as the drive did. With a collapse switch or damage it departs, and the report says so."""
    reference = whole("simsiam", "video")
    point = _states(reference) / "state00005.pt"
    command = [*_command("simsiam", "video"), f"resume.state={point}"]
    wanted = _judged(_outcome(reference))

    same = _outcome(_drive(tmp_path / "same", command))
    for key in ("model", "optimizer", "health", "diversity"):
        assert _differs(wanted[key], _judged(same)[key]) == [], key

    collapse = _outcome(_drive(tmp_path / "collapse", [*command, "ssl.anti_collapse=false"]))
    assert _differs(wanted["model"], _judged(collapse)["model"])
    record = json.loads(collapse["reports/je_deploy_s1.json"])["config"]["branch"]
    assert record["changed"] == {"ssl.anti_collapse": [True, False]} and record["start_step"] == _STOP

    noise = ["damage.mode=noise", "damage.k=1", "damage.scale=0.5", "resume.save_start=true"]
    dented = _outcome(_drive(tmp_path / "dented", [*command, *noise]))
    record = json.loads(dented["reports/je_deploy_s1.json"])["config"]["branch"]
    assert record["damage"]["rel_change"] > 0 and record["pre"] != record["post"]
    assert _differs(dented["checkpoints/s1/step00005.pt"], drive_state.load_state(point)["method"])


def test_what_the_state_carries_cannot_be_overridden(whole: Callable[..., Path], tmp_path: Path) -> None:
    """A new learning rate on the command line would silently be the saved one, so it is refused."""
    point = _states(whole("simsiam", "video")) / "state00005.pt"
    command = [*_command("simsiam", "video"), f"resume.state={point}"]
    for change in ("optim.lr=1e-4", "schedule.warmup_steps=3", "param_groups.layer_decay=null"):
        with pytest.raises(ValueError, match=change.split("=", maxsplit=1)[0]):
            _drive(tmp_path / "branch", [*command, change])
    with pytest.raises(ValueError, match="not both"):
        _drive(tmp_path / "both", [*command, "resume.checkpoint=x.pt"])


def test_a_relaunch_must_be_the_same_drive(whole: Callable[..., Path], tmp_path: Path) -> None:
    """A relaunch under another config, or over other frames, is refused rather than continued."""
    reference = whole("simsiam", "video")
    state = drive_state.load_state(_states(reference) / "state00005.pt")
    command = _command("simsiam", "video")
    with pytest.raises(ValueError, match="ssl.anti_collapse"):  # a branch may change this, a relaunch may not
        _continue_from(state, tmp_path / "a", [*command, "ssl.anti_collapse=false"])
    other = copy.deepcopy(state)
    other["stream"]["seen"] = "0" * 64
    with pytest.raises(ValueError, match="first 5 batches"):
        _continue_from(other, tmp_path / "b", command)
    other = copy.deepcopy(state)
    other["stream"]["all"] = "0" * 64
    with pytest.raises(ValueError, match="does not go on"):
        _continue_from(other, tmp_path / "c", command)


# ---- the file ----


def test_a_kill_during_a_save_leaves_the_last_whole_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The new state takes the old one's name only once it is complete."""
    path = tmp_path / drive_state.LATEST
    drive_state.save_state({"version": drive_state.VERSION, "step": 5}, path)

    def half_a_save(value: object, handle: BinaryIO) -> None:
        del value
        handle.write(b"half a state")
        raise _KilledError

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", half_a_save)
        with pytest.raises(_KilledError):
            drive_state.save_state({"version": drive_state.VERSION, "step": 10}, path)
    assert drive_state.load_state(path)["step"] == 5
    drive_state.save_state({"version": drive_state.VERSION, "step": 10}, path)  # the leftover is in nobody's way
    assert drive_state.load_state(path)["step"] == 10 and list(tmp_path.iterdir()) == [path]


def test_only_a_full_state_loads_as_one(whole: Callable[..., Path], tmp_path: Path) -> None:
    """A model checkpoint, another version and a missing file are each named for what they are."""
    with pytest.raises(ValueError, match="resume.checkpoint"):
        drive_state.load_state(_states(whole("simsiam", "video")) / "final.pt")
    torch.save({"version": 0, "step": 1}, tmp_path / "old.pt")
    with pytest.raises(ValueError, match="version 0"):
        drive_state.load_state(tmp_path / "old.pt")
    with pytest.raises(FileNotFoundError):
        drive_state.load_state(tmp_path / "none.pt")


# ---- the checkpoint cadence, and the defaults ----


@pytest.mark.parametrize(
    "legs,files",
    [
        (["checkpoint_every=5"], ["step00005.pt", "step00010.pt", "final.pt"]),
        (["checkpoint_every=5", "checkpoint_legs=true"], ["step00005.pt", "step00006.pt", "step00010.pt", "final.pt"]),
        (["checkpoint_every=5", "checkpoint_legs=final"], ["step00005.pt", "step00010.pt", "final.pt"]),
        (
            ["checkpoint_every=5", "checkpoint_legs=steps", "checkpoint_steps=[3]", "checkpoint_start=true"],
            ["step00000.pt", "step00003.pt", "step00005.pt", "step00010.pt", "final.pt"],
        ),
        (["checkpoint_legs=true"], ["step00006.pt", "final.pt"]),
        ([], None),
    ],
)
def test_checkpoints_at_a_steady_cadence_join_the_chosen_ones(
    legs: list[str], files: list[str] | None, tmp_path: Path
) -> None:
    """Every N steps, beside today's options or alone. Without either, a drive still saves nothing."""
    command = [*_STREAMS["video"], "img_size=16", "monitor.knn_k=3", "eval_every=6", "seeds=[1]", *legs]
    _drive(tmp_path, command)
    if files is None:
        assert not (tmp_path / "checkpoints").exists()
        return
    index = json.loads((_states(tmp_path) / "index.json").read_text())
    assert [e["file"] for e in index] == files
    assert {p.name for p in _states(tmp_path).iterdir()} == {*files, "index.json"}


def test_saving_states_and_logging_diversity_leave_the_drive_alone(whole: Callable[..., Path], tmp_path: Path) -> None:
    """Off by default, and when on they only add files and rows: same weights, same health readings, same losses."""
    config = _compose([])
    assert (config.checkpoint_every, config.batch_diversity, config.resume.state) == (None, False, None)
    assert dict(config.full_state) == {"steps": [], "every": None, "final": False}
    quiet = [o for o in _command("dino", "video") if not o.startswith(("full_state", "batch_diversity"))]
    a, b = _outcome(_drive(tmp_path, quiet)), _outcome(whole("dino", "video"))
    for name in ("checkpoints/s1/final.pt", "corpus/health.csv", "corpus/segments.json", "checkpoints/s1/index.json"):
        assert _differs(a[name], b[name]) == [], name
    (log,) = (name for name in a if name.endswith("_live.jsonl"))
    kept = [line for line in b[log].splitlines() if json.loads(line)["series"] != "diversity"]
    assert a[log].splitlines() == kept and len(kept) < len(b[log].splitlines())
    assert "corpus/batch_diversity.csv" not in a
