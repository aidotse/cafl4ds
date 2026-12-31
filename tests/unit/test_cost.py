"""P1.3.0's cost model: the clocks, the search for the largest batch, the results folder, and the scripts on the CPU."""

import importlib.util
import json
import sys
import time
from collections.abc import Iterable, Iterator
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import torch
from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from cafl4ds import cost, harness
from cafl4ds.data.streams import StreamBatch
from cafl4ds.filters.accept_all import AcceptAll
from cafl4ds.models.vit import TinyViTEncoder
from cafl4ds.ssl.base import SSLMethod
from cafl4ds.ssl.dino import build_dino
from cafl4ds.ssl.factory import build_mae, build_simsiam

_ROOT = Path(__file__).resolve().parents[2]
_CPU = cost.Device("cpu")


def _script(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"_script_{name}", _ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _compose(name: str, overrides: list[str]) -> DictConfig:
    GlobalHydra.instance().clear()
    with initialize_config_dir(version_base=None, config_dir=str(_ROOT / "cafl4ds" / "configs")):
        return compose(config_name=name, overrides=overrides)


def _method(kind: str = "simsiam") -> SSLMethod:
    torch.manual_seed(0)
    encoder = TinyViTEncoder(img_size=16, patch_size=8, embed_dim=16, depth=2, num_heads=2)
    if kind == "dino":
        return build_dino(encoder, out_dim=8, hidden_dim=8, bottleneck_dim=4, global_size=16, local_size=8, n_local=2)
    return build_mae(encoder, decoder_dim=8, decoder_heads=2) if kind == "mae" else build_simsiam(encoder)


def _drive(method: SSLMethod, stream: Iterable[StreamBatch], optimizer: torch.optim.Optimizer, out: Path) -> None:
    harness.run_stream_arm(
        name="t",
        role="live",
        method=method,
        stream=stream,
        optimizer=optimizer,
        selection_filter=AcceptAll(),
        monitor=cost.TimedMonitor(None, _CPU),  # type: ignore[arg-type]
        out_dir=out,
        eval_every=99,
    )


# ---- the clocks ----


class _Clock:
    """Time that passes only when told to, so that the tests hold on a busy machine."""

    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now

    def passes(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    """The clock the instruments read."""
    clock = _Clock()
    monkeypatch.setattr("cafl4ds.cost.time.perf_counter", clock)
    return clock


def _batches(n: int, clock: _Clock | None = None, wait: float = 0.0) -> Iterator[StreamBatch]:
    for step in range(n):
        if clock is not None:
            clock.passes(wait)
        yield StreamBatch(images=torch.zeros(4, 3, 16, 16), era=0, step=step)


def test_a_step_is_split_into_its_wait_its_work_and_its_health_read(clock: _Clock) -> None:
    """The wait for a batch, the loop's work on it, and the read after it are told apart."""

    class Reader:
        def measure(self, method: object, step: int) -> dict[str, float]:
            clock.passes(4.0)
            return {}

    monitor = cost.TimedMonitor(Reader(), _CPU)  # type: ignore[arg-type]
    stream = cost.TimedStream(_batches(4, clock, 2.0), _CPU, max_steps=4, warmup=1, monitor=monitor)
    for batch in stream:
        clock.passes(1.0 + batch.step)
        if batch.step == 2:
            monitor.measure(_method(), batch.step)
    assert [r.wait for r in stream.records] == [2.0] * 4
    assert [r.step for r in stream.records] == [1.0, 2.0, 3.0, 4.0]
    assert [r.read for r in stream.records] == [0.0, 0.0, 4.0, 0.0]
    assert len(stream.steady) == 3 and monitor.seconds == [4.0]
    assert stream.seconds == 3 * 2.0 + (2 + 3 + 4) + 4.0  # after the warm-up: the waits, the steps and the read


def test_a_stream_stops_on_its_budget_but_not_before_its_minimum(clock: _Clock) -> None:
    """The budget counts from the end of the warm-up, and the minimum of steady steps comes first."""
    for budget, expected in ((0.5, 2 + 3), (4.5, 2 + 5), (99.0, 9)):
        stream = cost.TimedStream(_batches(9), _CPU, max_steps=9, min_steps=3, budget_s=budget, warmup=2)
        for _ in stream:
            clock.passes(1.0)
        assert len(stream.records) == expected


def test_a_stream_shorter_than_asked_ends_quietly() -> None:
    """The batches running out ends the drive."""
    assert len(list(cost.TimedStream(_batches(2), _CPU, max_steps=5))) == 2


@pytest.mark.parametrize("kind", ["simsiam", "mae", "dino"])
def test_the_phases_add_up_to_the_step_and_leave_the_method_as_it_was(kind: str, tmp_path: Path) -> None:
    """Every arm's step is split without a gap, and the same training happens with the clock as without."""
    trained = []
    for clocked in (False, True):
        method = _method(kind)
        torch.manual_seed(1)
        batches = cost.host_batches(4, (16, 16), 3)
        optimizer = torch.optim.AdamW([p for p in method.parameters() if p.requires_grad], lr=1e-3)
        phases = cost.PhaseClock(method, optimizer, _CPU)
        start = time.perf_counter()
        if clocked:
            with phases:
                _drive(method, phases.feed(batches), optimizer, tmp_path)
            wall = time.perf_counter() - start
            assert phases.steps == 3
            assert all(phases.seconds[p] > 0 for p in ("augment", "forward", "backward", "update"))
            assert sum(phases.seconds.values()) <= wall
        else:
            _drive(method, batches, optimizer, tmp_path)
        assert not {"training_step", "after_step"} & set(vars(method))
        trained.append(method.state_dict())
    assert all(torch.equal(v, trained[1][k]) for k, v in trained[0].items())


def test_the_clock_gives_back_a_memory_savers_step() -> None:
    """The mixed-precision step put on the method before the clock is there again after it."""
    method = _method()
    cost.autocast_step(method, "cpu")
    own = method.training_step
    with cost.PhaseClock(method, torch.optim.AdamW(method.parameters()), _CPU):
        assert method.training_step is not own
    assert method.training_step is own


def test_the_host_load_tells_this_process_from_the_rest() -> None:
    """The CPU time this process uses is counted as its own, whatever else runs."""
    used = time.process_time()
    with cost.HostLoad() as load:
        while time.process_time() - used < 0.5:
            pass
    read = load.read()
    assert read["own_cores"] * read["seconds"] == pytest.approx(0.5, abs=0.15)
    assert read["other_cores"] >= 0


def test_spread_of_one_and_of_many() -> None:
    """The percentiles are inclusive, and one value has no spread."""
    assert cost.spread([])["n"] == 0
    assert cost.spread([2.0])["sd"] == 0.0 and cost.spread([2.0])["p90"] == 2.0
    many = cost.spread([float(v) for v in range(11)])
    assert (many["median"], many["p10"], many["p90"], many["max"]) == (5.0, 1.0, 9.0, 10.0)


# ---- the memory savers ----


@pytest.mark.parametrize(("kind", "blocks"), [("simsiam", 2), ("mae", 2 + 2), ("dino", 2)])
def test_recomputing_activations_changes_no_gradient(kind: str, blocks: int) -> None:
    """Every trained block is wrapped (DINO's teacher is not), and the gradients stay the same to the last bit."""
    grads = []
    for wrap in (False, True):
        method = _method(kind)
        method.set_horizon(4)
        if wrap:
            assert cost.checkpoint_blocks(method) == blocks
        torch.manual_seed(2)
        method.training_step(torch.rand(4, 3, 16, 16, generator=torch.Generator().manual_seed(1))).backward()
        grads.append([p.grad for p in method.parameters() if p.grad is not None])
    assert len(grads[0]) == len(grads[1]) > 0
    assert all(torch.equal(a, b) for a, b in zip(*grads, strict=True))


def test_mixed_precision_covers_the_forward_pass() -> None:
    """Inside the step the matrix products run in bf16; the gradients come back in fp32."""
    method = _method()
    seen = []
    method.encoder.blocks[0].mlp.fc1.register_forward_hook(lambda _m, _i, out: seen.append(out.dtype))
    cost.autocast_step(method, "cpu")
    method.training_step(torch.rand(4, 3, 16, 16)).backward()
    assert seen == [torch.bfloat16] * 2  # one per view
    assert method.encoder.blocks[0].mlp.fc1.weight.grad.dtype == torch.float32


def test_dinos_crops_follow_a_wide_input() -> None:
    """The local crop keeps its share of each side, in whole patches."""
    assert cost.scaled_local_size((224, 224)) == (96, 96)
    assert cost.scaled_local_size((384, 384)) == (160, 160)
    assert cost.scaled_local_size((224, 400)) == (96, 176)
    method = _method("dino")
    cost.resize_crops(method, (16, 32), (8, 16), {"global_scale": [0.4, 1.0], "local_scale": [0.05, 0.4]})
    views = method.crops(torch.rand(2, 3, 16, 32))
    assert [tuple(v.shape[-2:]) for v in views] == [(16, 32)] * 2 + [(8, 16)] * 2
    method.set_horizon(4)
    method.training_step(torch.rand(4, 3, 16, 32)).backward()


# ---- the largest batch ----


def _search(limit: int, slack: float = 0.0) -> tuple[int, list[int]]:
    """Run the search on a device whose peaks are linear up to ``limit`` images, and which still runs ``slack`` more."""
    base, per_image = 2000, 100
    capacity, truth = base + per_image * limit, int(limit * (1 + slack))
    search = cost.BatchSearch(capacity=capacity)
    tries: list[int] = []

    def run(batch: int) -> None:
        if batch <= truth:
            search.fits[batch] = min(capacity, base + per_image * batch)
        else:
            search.fails.add(batch)

    run(32)
    run(128)
    while (batch := search.next()) is not None and len(tries) < 20:
        tries.append(batch)
        run(batch)
    return max(search.fits, default=0), tries


@pytest.mark.parametrize("slack", [0.0, 0.2, 0.6, 3.0])
@pytest.mark.parametrize("limit", [12, 40, 100, 130, 211, 248, 333, 512, 2000])
def test_the_search_finds_the_largest_batch(limit: int, slack: float) -> None:
    """Close under the true limit, also when it lies well above what the peaks predict; no batch is tried twice."""
    truth = min(512, int(limit * (1 + slack)))
    found, tries = _search(limit, slack)
    assert truth - max(2 * 8, 0.11 * truth) <= found <= truth
    assert len(tries) <= 9 and len(set(tries)) == len(tries)


def test_peaks_near_the_limit_do_not_mislead_the_search() -> None:
    """The first trial's peaks: from 208 on they stand still, and a line through the last two pointed to 480."""
    gb = 10**9
    peaks = {32: 16.1, 128: 61.9, 192: 91.8, 208: 98.6, 224: 100.9, 240: 100.7}
    search = cost.BatchSearch(capacity=int(101.6 * gb), fits={b: int(p * gb) for b, p in peaks.items()})
    assert search.predicted() == pytest.approx(211, abs=2)
    assert search.next() == 360


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("RuntimeError: [Rank:0] FATAL ERROR :: MODULE:PT_DEVMEM Allocation failed for size::2147483648", True),
        ("torch.OutOfMemoryError: HPU out of memory", True),
        ("synStatus 26 [synOutOfDeviceMemory]", True),
        ("RuntimeError: [Rank:0] FATAL ERROR :: MODULE:PT_SYNHELPER workspace Allocation of size ::256 failed!", True),
        ("Not enough free memory for workspace extension. Requested workspace extension size: 9", True),
        ("RuntimeError: Host memory allocation failed", False),
        ("RuntimeError: mat1 and mat2 shapes cannot be multiplied", False),
    ],
)
def test_running_out_of_memory_is_told_from_other_errors(text: str, expected: bool) -> None:
    """Only a memory error counts as a result."""
    assert cost.is_out_of_memory(text) is expected


# ---- storage and results ----


def test_a_full_state_holds_two_moments_per_trained_weight(tmp_path: Path) -> None:
    """The bytes are the files', the files are gone, and the optimizer adds two copies of the weights."""
    encoder = TinyViTEncoder(img_size=16, patch_size=8, embed_dim=192, depth=2, num_heads=2)
    method = build_mae(encoder)  # large enough that the file's own bookkeeping does not matter
    optimizer = torch.optim.AdamW(method.parameters())
    _drive(method, cost.host_batches(4, (16, 16), 1), optimizer, tmp_path)
    sizes = cost.checkpoint_sizes(method, optimizer, tmp_path)
    weights = 4 * sum(p.numel() for p in method.parameters())
    assert not list(tmp_path.glob("*.pt"))
    assert sizes["model"]["bytes"] == pytest.approx(weights, rel=0.05)
    assert sizes["full_state"]["bytes"] - sizes["model"]["bytes"] == pytest.approx(2 * weights, rel=0.05)


def test_results_survive_a_crash(tmp_path: Path) -> None:
    """A cell in progress is found again, a failed cell is not a result, and both count as done."""
    cells = cost.Cells(tmp_path / "cells")
    cells.begin("a", {"kind": "compute", "batch": 8})
    assert cells.running() == {"a": {"kind": "compute", "batch": 8}} and not cells.done("a")
    cells.finish("a", {"status": "ok"})
    cells.finish("b", {"status": "failed"})
    assert cells.running() == {}
    assert cells.done("a") and cells.done("b") and not cells.done("c")
    assert cells.results() == {"a": {"status": "ok"}}


def test_evicting_keeps_the_files(tmp_path: Path) -> None:
    """Only the cache is dropped."""
    path = tmp_path / "x"
    path.write_bytes(b"abc")
    assert cost.evict([path]) == 1 and path.read_bytes() == b"abc"


# ---- the scripts ----

_CHILD = """
import json, os, sys
from pathlib import Path
from cafl4ds.cost import Cells
cells, group = Cells(sys.argv[1]), os.environ["CAFL4DS_COST_CHILD"]
for name in ("one", "two", "three"):
    if cells.done(name):
        continue
    cells.begin(name, {"kind": "compute", "group": group})
    if name == "two":
        print(sys.argv[2], flush=True)
        os.abort()
    cells.finish(name, {"status": "ok"})
"""


@pytest.mark.parametrize(
    ("last_words", "status"), [("PT_DEVMEM Allocation failed", "out_of_memory"), ("segmentation fault", "failed")]
)
def test_a_crash_is_recorded_and_the_rest_still_runs(last_words: str, status: str, tmp_path: Path) -> None:
    """The child dies in its second cell: the parent records it and a new child measures the third."""
    child = tmp_path / "child.py"
    child.write_text(_CHILD, encoding="utf-8")
    cells = cost.Cells(tmp_path / "cells")
    cells.begin("elsewhere", {"group": "another card's"})
    command = [sys.executable, str(child), str(cells.folder), last_words]
    assert _script("measure_cost").supervise(command, cells, "g", timeout_s=300, max_starts=4) == 0
    end = ".failed.json" if status == "failed" else ".json"
    assert json.loads((cells.folder / f"two{end}").read_text(encoding="utf-8"))["status"] == status
    assert cells.results()["three"] == {"status": "ok"}
    assert set(cells.running()) == {"elsewhere"}


_HANGS = """
import json, os, sys, time
from pathlib import Path
if Path(sys.argv[1], "x.failed.json").exists():
    sys.exit(0)
Path(sys.argv[1], "x.running").write_text(json.dumps({"group": os.environ["CAFL4DS_COST_CHILD"]}))
print("out of memory", flush=True)
time.sleep(600)
"""


def test_a_child_that_hangs_is_killed(tmp_path: Path) -> None:
    """Its cell is a failure, whatever it printed."""
    cells = cost.Cells(tmp_path / "cells")
    command = [sys.executable, "-c", _HANGS, str(cells.folder)]
    assert _script("measure_cost").supervise(command, cells, "g", timeout_s=10, max_starts=2) == 0
    assert json.loads((cells.folder / "x.failed.json").read_text(encoding="utf-8"))["status"] == "failed"


_ARMS = {
    "simsiam": ["backbone=je"],
    "mae": ["backbone=mae", "ssl.decoder_dim=16", "ssl.decoder_depth=2"],
    "dino": ["backbone=dino", "ssl.checkpoint=null", "ssl.out_dim=16", "ssl.hidden_dim=16", "ssl.bottleneck_dim=8"],
}


def _measure(tmp_path: Path, name: str, overrides: list[str]) -> dict[str, dict[str, Any]]:
    script = _script("measure_cost")
    config = _compose(name, [f"cost.out={tmp_path / 'cells'}", *overrides])
    group = script.Group(config, tmp_path)
    script.KINDS[str(config.cost.kind)](group)
    return cost.Cells(tmp_path / "cells").results()


@pytest.mark.parametrize("arm", list(_ARMS))
@pytest.mark.parametrize("saver", ["none", "checkpoint", "bf16"])
def test_a_compute_group_measures_every_batch_once(arm: str, saver: str, tmp_path: Path) -> None:
    """Every arm runs with every saver through the drive's own code, and a second call measures nothing again."""
    overrides = [*_ARMS[arm], f"cost.arm={arm}", f"cost.saver={saver}", "cost.batches=[4,6]", "cost.warmup=1"]
    overrides += ["cost.steps=2", "cost.min_steps=1", "cost.free_steps=2", "cost.phase_steps=1", "cost.storage=true"]
    results = _measure(tmp_path, "cost", overrides)
    assert set(results) == {f"compute_{arm}_32_{saver}_b4", f"compute_{arm}_32_{saver}_b6", f"storage_{arm}"}
    first = results[f"compute_{arm}_32_{saver}_b4"]
    assert first["status"] == "ok" and len(first["steps_s"]) == 2 and len(first["warmup_steps_s"]) == 1
    assert first["free_running_step_s"] > 0 and set(first["phases_s"]) == set(cost.PhaseClock.PHASES)
    assert "free_running_step_s" not in results[f"compute_{arm}_32_{saver}_b6"]
    stamps = {n: r["finished"] for n, r in results.items()}
    assert {n: r["finished"] for n, r in _measure(tmp_path, "cost", overrides).items()} == stamps


def test_the_optimizer_is_the_drives() -> None:
    """The protections split the weights into many groups, which cost time, so the timed step has them too."""
    script = _script("measure_cost")
    assert len(script.build_arm(_compose("cost", ["cost.arm=tiny"])).optimizer.param_groups) > 4


_CLIPS = ["data=clip_synthetic", "stream=video", "stream/path=synthetic", "stream/reservations=synthetic"]


def test_the_data_group_covers_its_grid(tmp_path: Path) -> None:
    """Every size, rule and worker count is one cell, and none reads another's batches."""
    grid = ["cost.kind=data", "cost.sizes=[[32,32],[32,48]]", "cost.workers=[0,2]", "cost.data_batches=2"]
    results = _measure(tmp_path, "cost", [*_CLIPS, *grid, "batch_size=8", "stream.n_cycles=2"])
    assert len(results) == 2 * 2 * 3
    assert all(r["frames"] == 16 and r["frames_per_s"] > 0 for r in results.values())


def test_the_feed_group_times_waits_and_health_reads(tmp_path: Path) -> None:
    """The stream feeds the drive's own loop, with the real monitor."""
    overrides = [*_CLIPS, "backbone=je", "cost.kind=feed", "cost.arm=simsiam", "cost.rules=[walk1]", "batch_size=16"]
    overrides += ["stream.n_cycles=2", "monitor.knn_k=3", "cost.warmup=1", "cost.steps=4", "cost.health_reads=1"]
    (name, result), *rest = _measure(tmp_path, "cost", overrides).items()
    assert not rest and name == "feed_simsiam_32_none_walk1_b16"
    assert len(result["waits_s"]) == 4 and result["late_wait_s"]["n"] == 2
    assert len(result["health_reads_s"]) == 3  # at the first step, after the last, and one more


def test_the_read_group_times_the_readers_own_calls(tmp_path: Path) -> None:
    """Fixed calls and fine-tunes are logged in order, and the reader is left as it was."""
    from scripts import read_adaptation  # noqa: PLC0415

    before = read_adaptation.build_pool
    overrides = ["data.per_cell=12", "probe_per_class=8", "knn_k=3", "fewshot.enabled=true", "fewshot.ks=[2]"]
    overrides += ["fewshot.draws=3", "fewshot.steps=2", "threads=2"]
    (name, result), *rest = _measure(tmp_path, "cost_read", overrides).items()
    assert not rest and name == "read_32"
    calls = [c["call"] for c in result["calls"]]
    assert calls[:2] == ["build_pool", "load_encoder"]
    assert calls.count("fine_tune_predict_proba") == 3 and calls.count("frozen_reads") >= 1
    assert [c["draw"] for c in result["calls"] if "draw" in c] == [0, 1, 2]
    assert sum(c["seconds"] for c in result["calls"]) <= result["total_s"]
    assert read_adaptation.build_pool is before


def test_the_summary_says_where_data_limits_a_drive() -> None:
    """A stream slower than the training step limits it; only the drives' own number of workers counts."""
    results: dict[str, Any] = {"compute_mae_224_none_b32": _compute("mae", 32, 0.2)}  # 160 frames/s
    for rule, workers, rate in (("walk1", 8, 500.0), ("iid", 8, 120.0), ("iid", 16, 300.0)):
        results[f"data_224_{rule}_w{workers}"] = {
            "kind": "data",
            "size": [224, 224],
            "rule": rule,
            "workers": workers,
            "batch": 32,
            "status": "ok",
            "frames_per_s": rate,
            "cpu_ms_per_frame": 4.0,
            "first_batch_s": 0.1,
            "planning_s": 1.0,
            "host": {"other_cores": 0.1},
        }
    script = _script("summarize_cost")
    out = script.summarize(results)
    assert {r["rule"]: r["limited_by"] for r in out["limits"]} == {"walk1": "compute", "iid": "data"}
    assert "1 of 2 cases" in script.table(out)


def _step(mean: float) -> dict[str, float]:
    return cost.spread([0.9 * mean, mean, 1.1 * mean])


def _compute(arm: str, batch: int, mean: float, kind: str = "compute", status: str = "ok") -> dict[str, Any]:
    if status != "ok":
        return {"kind": kind, "arm": arm, "size": [224, 224], "saver": "none", "batch": batch, "status": status}
    return {
        "kind": kind,
        "arm": arm,
        "size": [224, 224],
        "saver": "none",
        "batch": batch,
        "status": "ok",
        "step_s": _step(mean),
        "warmup_steps_s": [2.0, 1.0],
        "frames_per_s": batch / mean,
        "memory": {"peak": 10**9 * batch},
        "phases_s": None,
        "host": {"other_cores": 3.0},
        "about": {"git_sha": "abc", "note": ""},
    }


def _tune(seconds: float, frames: int, draw: int) -> dict[str, Any]:
    return {
        "call": "fine_tune_predict_proba",
        "seconds": seconds,
        "train_images": 30,
        "query_images": frames,
        "draw": draw,
    }


def test_the_summary_scales_a_drive_and_a_read() -> None:
    """Hours and minutes follow from the measured seconds, and every scaled number says so."""
    script = _script("summarize_cost")
    fixed = {"build_pool": 500.0, "load_encoder": 5.0, "_frozen_features": 40.0, "frozen_reads": 15.0}
    tunes = [_tune(90.0, 5000, 0), _tune(20.0, 5000, 1), _tune(30.0, 3000, 0), _tune(30.0, 3000, 1)]
    results = {
        "compute_simsiam_dino_224_none_b32": _compute("simsiam_dino", 32, 0.72),
        "compute_simsiam_dino_224_none_beside_b32": _compute("simsiam_dino", 32, 9.0),
        "fit_simsiam_dino_224_none_b200": _compute("simsiam_dino", 200, 4.5, kind="fit"),
        "fit_simsiam_dino_224_none_b304": _compute("simsiam_dino", 304, 20.0, kind="fit"),
        "fit_simsiam_dino_224_none_b320": _compute("simsiam_dino", 320, 0, kind="fit", status="out_of_memory"),
        "read_224": {
            "kind": "read",
            "size": [224, 224],
            "status": "ok",
            "host": {"other_cores": 0.1},
            "calls": [*({"call": k, "seconds": v} for k, v in fixed.items()), *tunes],
        },
    }
    out = script.summarize(results)
    (row,) = out["steps"]
    assert list(row["batches"]) == ["32"] and row["batches"]["32"]["step_s"]["mean"] == pytest.approx(0.72)
    assert (row["largest_batch_that_ran"], row["smallest_batch_that_did_not_fit"]) == (304, 320)
    assert row["largest_batch_at_full_speed"] == 200  # 44 frames/s; the 15 at batch 304 are not full speed
    assert out["drives"][0]["training_h"]["value"] == pytest.approx(500_000 / 32 * 0.72 / 3600)
    assert "scaled_from" in out["drives"][0]["training_h"] and out["drives"][0]["health_reads_h"] is None
    (read,) = out["reads"]  # one fine-tune: the mean of the two tasks' 20 s and 30 s, the first (compiling) left out
    assert read["fine_tune_s"] == pytest.approx(25.0)
    assert read["per_encoder_min"]["40"]["value"] == pytest.approx((60 + 40 * 4 * 25) / 60)
    assert "compute_simsiam_dino_224_none_b32" in out["busy_cells"]
    text = script.table(out)
    assert "~3.1" in text and "304" in text


def test_a_drives_health_reads_are_its_own_arms_and_a_borrowed_time_says_so() -> None:
    """500,000 frames at a reading per 800 are 625 readings; an arm that was not timed borrows SimSiam's, labelled."""
    script = _script("summarize_cost")
    timed = {"simsiam_dino": 12.0, "dino": 18.0}
    results = {f"compute_{a}_224_none_b32": _compute(a, 32, 0.5) for a in (*timed, "mae")}
    for arm, seconds in timed.items():
        results[f"feed_{arm}_224"] = {
            "kind": "feed",
            "arm": arm,
            "size": [224, 224],
            "saver": "none",
            "rule": "walk1",
            "batch": 32,
            "workers": 8,
            "status": "ok",
            "late_wait_s": _step(0.01),
            "step_s": _step(0.5),
            "health_read_s": _step(seconds),
            "canary_frames": 900,
            "host": {"other_cores": 0.1},
        }
    hours = {d["arm"]: d["health_reads_h"] for d in script.summarize(results)["drives"]}
    for arm, seconds in (("simsiam_dino", 12.0), ("dino", 18.0), ("mae", 12.0)):
        assert hours[arm]["value"] == pytest.approx(625 * seconds / 3600)
        source = arm if arm in timed else "simsiam_dino"
        assert hours[arm]["scaled_from"] == f"625 reads, one per 800 frames, timed on {source}"


def _at(result: dict[str, Any], started: str, finished: str) -> dict[str, Any]:
    return {**result, "started": started, "finished": finished}


@pytest.mark.parametrize(
    ("alone", "beside", "other", "cards"),
    [
        pytest.param((0.70, 0.71), 0.71, ("10:00", "10:09"), 2, id="undisturbed"),
        pytest.param((0.70, 0.70), 0.80, ("10:00", "10:09"), 1, id="slowed"),
        pytest.param((1.10, 0.70), 1.10, ("10:00", "10:09"), 1, id="the runs alone disagree"),
        pytest.param((0.70, 0.70), 0.70, ("10:00", "10:03"), 1, id="the other card stopped early"),
        pytest.param((0.70, 0.70), 0.70, None, 1, id="the other card never ran"),
        pytest.param((0.70, 0.70), None, ("10:00", "10:09"), 1, id="a run is missing"),
    ],
)
def test_both_cards_measure_only_if_shown_not_to_disturb_each_other(
    alone: tuple[float, float], beside: float | None, other: tuple[str, str] | None, cards: int
) -> None:
    """Two cards need a clean comparison: a second card that was busy, runs alone that agree, and no slowdown."""
    cell = "compute_simsiam_dino_224_none"
    results = {f"{cell}_alone{i}_b32": _compute("simsiam_dino", 32, step) for i, step in enumerate(alone, start=1)}
    if beside is not None:
        results[f"{cell}_beside_b32"] = _at(_compute("simsiam_dino", 32, beside), "10:02", "10:04")
    if other is not None:
        results[f"{cell}_other_card_7_b32"] = _at(_compute("simsiam_dino", 32, 0.7), *other)
    assert _script("summarize_cost").both_cards(results)["cards"] == cards
