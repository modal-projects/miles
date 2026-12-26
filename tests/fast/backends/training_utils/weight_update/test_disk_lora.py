import json
import logging
import os
import shutil
import threading
from argparse import Namespace
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import safetensors.torch
import torch
import torch.distributed as dist

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocols.disk_lora import UpdateWeightFromDiskLora
from miles.utils.lora.utils import LORA_ADAPTER_NAME

_MODULE = "miles.backends.training_utils.weight_update.protocols.disk_lora"
# Four trainer ranks in two pipeline stages; each stage exports only its own layers' adapter tensors.
_STAGES = [0, 0, 1, 1]
_STAGE_TENSORS = {
    stage: [f"model.layers.{stage}.mlp.{leaf}.lora_{factor}.weight" for leaf in ("up", "down") for factor in "AB"]
    + [f"model.layers.{stage}.self_attn.q_proj.lora_A.weight"]
    for stage in (0, 1)
}


class _FakeEngine:
    def __init__(self) -> None:
        self.server_url = "http://e:1"
        self.updates: list[dict] = []

    async def update_lora_adapter(self, **request):
        self.updates.append(request)
        return {"success": True}


def _make_args(tmp_path, **overrides) -> Namespace:
    args = Namespace(
        lora_rank=16,
        lora_alpha=32,
        lora_dropout=0.0,
        lora_adapter_targets=["q_proj", "up_proj", "down_proj"],
        update_weight_disk_dir=str(tmp_path),
        custom_update_weight_post_write_path=None,
        rollout_external_url=None,
        pause_generation_mode="in_place",
        disk_lora_keep_versions=3,
        sglang=SimpleNamespace(base_args={"attn_dp_size": 1, "dp_size": 1}),
        ft_components=[],
        update_weight_engine_request_timeout=10.0,
    )
    for key, value in overrides.items():
        setattr(args, key, value)
    return args


@contextmanager
def _as_rank(rank: int, run_tag: str = "run-a", all_reduce_max: list[int] | None = None):
    def all_gather_object(out, value, group=None):
        out[:] = _STAGES

    def broadcast_object_list(objects, src=0, group=None):
        objects[0] = run_tag

    def all_reduce(tensor, op=None, group=None):
        if all_reduce_max is not None:
            val = max(all_reduce_max[0], int(tensor.item()))
            all_reduce_max[0] = val
            tensor.fill_(val)

    with (
        patch(f"{_MODULE}.dist.get_rank", return_value=rank),
        patch(f"{_MODULE}.dist.get_world_size", return_value=len(_STAGES)),
        patch(f"{_MODULE}.dist.all_gather_object", side_effect=all_gather_object),
        patch(f"{_MODULE}.dist.broadcast_object_list", side_effect=broadcast_object_list),
        patch(f"{_MODULE}.dist.all_reduce", side_effect=all_reduce),
        patch(f"{_MODULE}.dist.barrier"),
        patch(f"{_MODULE}.get_gloo_group"),
    ):
        yield


def _connect(args: Namespace, engines: list, run_tag: str = "run-a") -> list[UpdateWeightFromDiskLora]:
    protocols = []
    for rank, stage in enumerate(_STAGES):
        protocol = UpdateWeightFromDiskLora(args)
        with _as_rank(rank, run_tag):
            protocol.connect(
                engines,
                None,
                None,
                engine_cell_ids=[f"cell-{index}" for index in range(len(engines))],
                parallel_state=SimpleNamespace(pp=SimpleNamespace(rank=stage)),
                placement=WeightUpdatePlacement(gather_pp=False),
                selector="all",
            )
        protocols.append(protocol)
    return protocols


def _sync(protocols: list[UpdateWeightFromDiskLora], weight_version: int, value: float = 1.0) -> None:
    for rank, protocol in enumerate(protocols):
        protocol.begin_sync(weight_version, None)
        names = _STAGE_TENSORS[_STAGES[rank]]
        with _as_rank(rank):
            protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", torch.full((4, 2), value)) for name in names[:2]])
            protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", torch.full((4, 2), value)) for name in names[2:]])
    for rank in (*range(1, len(protocols)), 0):
        with _as_rank(rank):
            protocols[rank].finalize(weight_version)


def _version_dir(tmp_path, weight_version: int, run_tag: str = "run-a") -> str:
    return os.path.join(tmp_path, f"{LORA_ADAPTER_NAME}_{run_tag}_v{weight_version}")


def test_each_stage_rank_writes_its_share_of_the_stage_tensors_and_the_config_marks_the_version(tmp_path):
    engine = _FakeEngine()
    protocols = _connect(_make_args(tmp_path), [engine])

    _sync(protocols, 1, value=2.0)

    version_dir = _version_dir(tmp_path, 1)
    written = {
        rank: safetensors.torch.load_file(os.path.join(version_dir, f"adapter_model-{rank:05d}.safetensors"))
        for rank in range(len(_STAGES))
    }
    for rank, stage in enumerate(_STAGES):
        turn = rank - _STAGES.index(stage)
        assert sorted(written[rank]) == sorted(_STAGE_TENSORS[stage][turn::2])
    names = [name for tensors in written.values() for name in tensors]
    assert sorted(names) == sorted(_STAGE_TENSORS[0] + _STAGE_TENSORS[1])
    assert all(
        torch.equal(tensor, torch.full((4, 2), 2.0)) for tensors in written.values() for tensor in tensors.values()
    )
    config = json.loads(open(os.path.join(version_dir, "adapter_config.json")).read())
    assert config["r"] == 16 and config["lora_alpha"] == 32
    assert engine.updates == [
        {
            "lora_name": LORA_ADAPTER_NAME,
            "lora_path": version_dir,
            "weight_version": "1",
            "pause_mode": "in_place",
            "pinned": False,
        }
    ]


def test_stage_sharding_balances_bytes_across_heterogeneous_tensors(tmp_path):
    """Alternating large/small tensors would skew 10x under round-robin; byte balancing keeps ranks even."""
    protocols = _connect(_make_args(tmp_path), [_FakeEngine()])
    specs = [(f"t{i}", (64, 64) if i % 2 == 0 else (4, 4)) for i in range(8)]
    for rank, protocol in enumerate(protocols):
        protocol.begin_sync(1, None)
        if _STAGES[rank] == 0:
            with _as_rank(rank):
                protocol.send_bucket(
                    [
                        (f"{LORA_ADAPTER_NAME}:{name}", torch.zeros(shape, dtype=torch.bfloat16))
                        for name, shape in specs
                    ]
                )
    for rank in (*range(1, len(protocols)), 0):
        with _as_rank(rank):
            protocols[rank].finalize(1)

    version_dir = _version_dir(tmp_path, 1)
    rank_bytes = [
        sum(
            t.numel() * t.element_size()
            for t in safetensors.torch.load_file(
                os.path.join(version_dir, f"adapter_model-{rank:05d}.safetensors")
            ).values()
        )
        for rank in (0, 1)
    ]
    assert rank_bytes[0] == rank_bytes[1]


def test_every_rank_publishes_its_writes_through_the_post_write_hook(tmp_path):
    seen = []

    def hook(args, version_dir, engines):
        seen.append((dist.get_rank(), sorted(os.listdir(version_dir))))

    with patch(f"{_MODULE}.load_function", return_value=hook), patch(f"{_MODULE}.compute_custom_function_config"):
        protocols = _connect(_make_args(tmp_path, custom_update_weight_post_write_path="hook"), [_FakeEngine()])
        _sync(protocols, 1)

    assert sorted(rank for rank, _ in seen) == [0, 1, 2, 3]
    for rank, files in seen:
        assert f"adapter_model-{rank:05d}.safetensors" in files
    assert "adapter_config.json" in dict(seen)[0]


def test_every_sync_restarts_byte_balancing(tmp_path):
    protocols = _connect(_make_args(tmp_path), [_FakeEngine()])

    _sync(protocols, 1)
    _sync(protocols, 2)

    first, second = (sorted(os.listdir(_version_dir(tmp_path, version))) for version in (1, 2))
    assert first == second
    for rank in range(len(_STAGES)):
        name = f"adapter_model-{rank:05d}.safetensors"
        assert sorted(safetensors.torch.load_file(os.path.join(_version_dir(tmp_path, 1), name))) == sorted(
            safetensors.torch.load_file(os.path.join(_version_dir(tmp_path, 2), name))
        )


def test_every_rank_reports_the_version_directory_to_an_external_rollout_and_no_engine_is_called(tmp_path):
    engine = _FakeEngine()
    protocols = _connect(_make_args(tmp_path, rollout_external_url="https://rollout"), [engine])

    _sync(protocols, 4)

    assert engine.updates == []
    assert all(
        protocol.publication
        == {"kind": "lora", "lora_name": LORA_ADAPTER_NAME, "path": f"{LORA_ADAPTER_NAME}_run-a_v4"}
        for protocol in protocols
    )
    assert os.path.exists(os.path.join(tmp_path, protocols[0].publication["path"], "adapter_config.json"))


def test_a_resumed_run_writes_its_versions_apart_and_prunes_only_its_own(tmp_path):
    first = _connect(_make_args(tmp_path, disk_lora_keep_versions=2), [_FakeEngine()], run_tag="run-a")
    for version in (3, 4, 5):
        _sync(first, version, value=1.0)
    # Resumed from a step-3 checkpoint: version 4 again, with other content.
    resumed = _connect(_make_args(tmp_path, disk_lora_keep_versions=2), [_FakeEngine()], run_tag="run-b")
    for version in (3, 4, 5):
        _sync(resumed, version, value=7.0)
    first[0].wait_for_prune()
    resumed[0].wait_for_prune()

    assert sorted(os.listdir(tmp_path)) == sorted(
        f"{LORA_ADAPTER_NAME}_{tag}_v{version}" for tag in ("run-a", "run-b") for version in (4, 5)
    )
    old = safetensors.torch.load_file(
        os.path.join(_version_dir(tmp_path, 4, "run-a"), "adapter_model-00000.safetensors")
    )
    assert all(torch.equal(tensor, torch.full((4, 2), 1.0)) for tensor in old.values())


def test_dp_attention_engines_get_the_adapter_pinned(tmp_path):
    engine = _FakeEngine()
    sglang = SimpleNamespace(base_args={"attn_dp_size": 4, "dp_size": 1})
    protocols = _connect(_make_args(tmp_path, sglang=sglang, pause_generation_mode="retract"), [engine])

    _sync(protocols, 1)

    assert engine.updates[0]["pinned"] is True and engine.updates[0]["pause_mode"] == "retract"


class _FakeCudaTensor:
    is_cuda = True

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype

    def numel(self) -> int:
        return self._data.numel()

    def element_size(self) -> int:
        return self._data.element_size()

    def detach(self) -> torch.Tensor:
        return self._data


def _make_recording_tensor_cls(copy_non_blocking: list[bool]):
    class _RecordingTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data: torch.Tensor):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def copy_(self, src, non_blocking=False):
            copy_non_blocking.append(non_blocking)
            return super().copy_(src, non_blocking=non_blocking)

    return _RecordingTensor


def test_cuda_tensors_stage_non_blocking_and_synchronize_once_before_save(tmp_path):
    protocols = _connect(_make_args(tmp_path), [_FakeEngine()])
    rank0 = protocols[0]

    pin_attempts: list[bool] = []
    copy_non_blocking: list[bool] = []
    recording_cls = _make_recording_tensor_cls(copy_non_blocking)
    events: list[str] = []
    real_empty = torch.empty
    real_write = __import__("miles.utils.lora.io", fromlist=["write_safetensors_file"]).write_safetensors_file

    def fake_empty(*args, **kwargs):
        pin_memory = kwargs.get("pin_memory", False)
        pin_attempts.append(pin_memory)
        if pin_memory:
            raise RuntimeError("pin_memory unavailable in CPU test")
        return recording_cls(real_empty(*args, **kwargs))

    def fake_write(path, tensors, **kwargs):
        events.append("save")
        return real_write(path, tensors, **kwargs)

    stream = SimpleNamespace(synchronize=lambda: events.append("sync"))

    with (
        patch("miles.utils.lora.io.torch.empty", side_effect=fake_empty),
        patch("miles.utils.lora.io.torch.cuda.current_stream", return_value=stream),
        patch(f"{_MODULE}.write_safetensors_file", side_effect=fake_write),
        _as_rank(0),
    ):
        rank0.begin_sync(1, None)
        names = _STAGE_TENSORS[0]
        rank0.send_bucket(
            [(f"{LORA_ADAPTER_NAME}:{name}", _FakeCudaTensor(torch.full((4, 2), 3.0))) for name in names[:2]]
        )
        rank0.send_bucket(
            [(f"{LORA_ADAPTER_NAME}:{name}", _FakeCudaTensor(torch.full((4, 2), 3.0))) for name in names[2:]]
        )
        # No stream synchronize during bucket staging; every owned tensor copied non-blocking.
        assert events == []
        owned_count = len(names[0::2])
        assert copy_non_blocking == [True] * owned_count
        assert True in pin_attempts

        rank0.finalize(1)

        assert events == ["sync", "save"]
        loaded = safetensors.torch.load_file(
            os.path.join(_version_dir(tmp_path, 1), "adapter_model-00000.safetensors")
        )
        assert sorted(loaded) == sorted(names[0::2])
        assert all(torch.equal(t, torch.full((4, 2), 3.0)) for t in loaded.values())

        # Step 2 coalesces the slab once; step 3 performs zero new allocations.
        events.clear()
        rank0.begin_sync(2, None)
        rank0.send_bucket(
            [(f"{LORA_ADAPTER_NAME}:{name}", _FakeCudaTensor(torch.full((4, 2), 5.0))) for name in names]
        )
        rank0.finalize(2)
        assert events == ["sync", "save"]

        pin_attempts.clear()
        events.clear()
        rank0.begin_sync(3, None)
        rank0.send_bucket(
            [(f"{LORA_ADAPTER_NAME}:{name}", _FakeCudaTensor(torch.full((4, 2), 6.0))) for name in names]
        )
        rank0.finalize(3)
        assert pin_attempts == []
        assert events == ["sync", "save"]
        loaded3 = safetensors.torch.load_file(
            os.path.join(_version_dir(tmp_path, 3), "adapter_model-00000.safetensors")
        )
        assert all(torch.equal(t, torch.full((4, 2), 6.0)) for t in loaded3.values())

        # A subsequent CPU-only sync must not call stream synchronize again.
        events.clear()
        rank0.begin_sync(4, None)
        rank0.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", torch.full((4, 2), 4.0)) for name in names])
        rank0.finalize(4)
        assert events == ["save"]

    rank0.wait_for_prune()


def test_pruning_runs_asynchronously_off_critical_path_and_survives_errors(tmp_path, caplog):
    protocols = _connect(_make_args(tmp_path, disk_lora_keep_versions=2), [_FakeEngine()])
    rank0 = protocols[0]

    for version in (1, 2):
        _sync(protocols, version)
    rank0.wait_for_prune()

    entered = threading.Event()
    release = threading.Event()
    real_rmtree = shutil.rmtree

    def blocking_rmtree(path, *args, **kwargs):
        entered.set()
        release.wait(timeout=5.0)
        return real_rmtree(path, *args, **kwargs)

    with patch(f"{_MODULE}.shutil.rmtree", side_effect=blocking_rmtree):
        _sync(protocols, 3)
        # finalize() returned before rmtree unblocked, proving pruning is off the critical path.
        assert entered.wait(timeout=5.0)
        assert not release.is_set()
        # Simulate next sync creating its directory while previous prune is still running.
        os.makedirs(_version_dir(tmp_path, 4), exist_ok=True)
        release.set()
        rank0.wait_for_prune()

    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{version}" for version in (2, 3, 4))

    # An error during background pruning is logged and does not kill the prune worker.
    with (
        caplog.at_level(logging.WARNING, logger=_MODULE),
        patch(f"{_MODULE}.os.listdir", side_effect=OSError("transient fs error")),
    ):
        _sync(protocols, 4)
        rank0.wait_for_prune()

    assert "Failed to prune old disk-lora versions" in caplog.text

    # The background worker remains alive and prunes on subsequent syncs.
    _sync(protocols, 5)
    rank0.wait_for_prune()
    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{version}" for version in (4, 5))


def test_bpxz_mode_writes_deltas_and_preserves_keyframe_until_rollover(tmp_path, monkeypatch):
    from miles.utils.lora.bpxz import zstd_available

    if not zstd_available():
        return
    monkeypatch.setenv("MILES_DISK_LORA_CODEC", "bpxz")
    monkeypatch.setenv("MILES_DISK_LORA_MIN_BYTES", "0")
    monkeypatch.setenv("MILES_DISK_LORA_KEYFRAME_INTERVAL", "3")

    protocols = _connect(_make_args(tmp_path, disk_lora_keep_versions=2), [_FakeEngine()])
    base = torch.randn((32, 32), dtype=torch.bfloat16)

    def sync_version(version: int, tensor: torch.Tensor) -> None:
        for rank, protocol in enumerate(protocols):
            protocol.begin_sync(version, None)
            names = _STAGE_TENSORS[_STAGES[rank]]
            with _as_rank(rank):
                protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", tensor.clone()) for name in names])
        for rank in (*range(1, len(protocols)), 0):
            with _as_rank(rank):
                protocols[rank].finalize(version)

    # v1=keyframe, v2=delta, v3=delta (v1 must NOT be pruned yet even though keep_versions=2!)
    sync_version(1, base)
    sync_version(2, base)  # exact-zero XOR compresses massively
    sync_version(3, base)
    protocols[0].wait_for_prune()

    from miles.utils.lora.bpxz import parse_bpxz_header

    v1_shard = os.path.join(_version_dir(tmp_path, 1), "adapter_model-00000.safetensors.bpxz")
    assert os.path.exists(v1_shard)
    assert parse_bpxz_header(open(v1_shard, "rb").read())[0]["base_rel"] is None
    assert os.path.exists(os.path.join(_version_dir(tmp_path, 2), "adapter_model-00000.safetensors.bpxz"))
    assert os.path.exists(os.path.join(_version_dir(tmp_path, 3), "adapter_model-00000.safetensors.bpxz"))
    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{v}" for v in (1, 2, 3))

    # v4=scheduled keyframe rollover -> v1 & v2 can now be pruned, leaving v3 & v4.
    sync_version(4, base)
    protocols[0].wait_for_prune()
    v4_shard = os.path.join(_version_dir(tmp_path, 4), "adapter_model-00000.safetensors.bpxz")
    assert os.path.exists(v4_shard)
    assert parse_bpxz_header(open(v4_shard, "rb").read())[0]["base_rel"] is None
    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{v}" for v in (3, 4))


def test_bpxz_preserves_keyframe_when_only_nonzero_rank_writes_delta(tmp_path, monkeypatch):
    from miles.utils.lora.bpxz import zstd_available

    if not zstd_available():
        return
    # Stage 0 (ranks 0, 1) stays below min_bytes and writes plain keyframes;
    # stage 1 (ranks 2, 3) exceeds min_bytes and writes .bpxz deltas.
    monkeypatch.setenv("MILES_DISK_LORA_CODEC", "bpxz")
    monkeypatch.setenv("MILES_DISK_LORA_MIN_BYTES", "4096")
    monkeypatch.setenv("MILES_DISK_LORA_KEYFRAME_INTERVAL", "4")

    protocols = _connect(_make_args(tmp_path, disk_lora_keep_versions=2), [_FakeEngine()])
    small = torch.randn((8, 8), dtype=torch.bfloat16)
    large = torch.randn((64, 64), dtype=torch.bfloat16)

    def sync_version(version: int) -> None:
        reduced = [0]
        for rank, protocol in enumerate(protocols):
            protocol.begin_sync(version, None)
            names = _STAGE_TENSORS[_STAGES[rank]]
            tensor = small if _STAGES[rank] == 0 else large
            with _as_rank(rank, all_reduce_max=reduced):
                protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", tensor.clone()) for name in names])
        for rank in (*range(1, len(protocols)), 0):
            with _as_rank(rank, all_reduce_max=reduced):
                protocols[rank].finalize(version)

    for v in (1, 2, 3, 4):
        sync_version(v)
    protocols[0].wait_for_prune()

    # Rank 0 wrote plain safetensors on v2..v4, while stage 1 (rank 2/3) wrote .bpxz deltas:
    # rank 0 MUST still preserve v1..v4 until the scheduled keyframe rollover at v5!
    assert os.path.exists(os.path.join(_version_dir(tmp_path, 4), "adapter_model-00000.safetensors"))
    assert os.path.exists(os.path.join(_version_dir(tmp_path, 4), "adapter_model-00002.safetensors.bpxz"))
    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{v}" for v in (1, 2, 3, 4))

    sync_version(5)
    protocols[0].wait_for_prune()
    assert sorted(os.listdir(tmp_path)) == sorted(f"{LORA_ADAPTER_NAME}_run-a_v{v}" for v in (4, 5))


def test_skipped_optimizer_step_does_not_overwrite_existing_bpxz_version(tmp_path, monkeypatch):
    monkeypatch.setenv("MILES_DISK_LORA_CODEC", "bpxz")
    monkeypatch.setenv("MILES_DISK_LORA_MIN_BYTES", "0")
    monkeypatch.setenv("MILES_DISK_LORA_KEYFRAME_INTERVAL", "8")
    engine = _FakeEngine()
    args = _make_args(tmp_path)
    protocol = UpdateWeightFromDiskLora(args)
    with _as_rank(0, "run-skip"):
        protocol.connect(
            [engine],
            None,
            None,
            ["cell-0"],
            SimpleNamespace(pp=SimpleNamespace(rank=0)),
            WeightUpdatePlacement(gather_pp=False),
            "lora",
        )

    w0 = torch.randn((32, 64), dtype=torch.bfloat16)
    w1 = w0 + 1e-3
    for version, tensor in ((0, w0), (1, w1)):
        protocol.begin_sync(version, None)
        with _as_rank(0, "run-skip"):
            protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:layer.lora_A.weight", tensor)])
            protocol.finalize(version)
    v1_dir = _version_dir(tmp_path, 1, "run-skip")
    v1_bpxz = os.path.join(v1_dir, "adapter_model-00000.safetensors.bpxz")
    orig_bytes = open(v1_bpxz, "rb").read()

    # Repeat version 1 (skipped optimizer step): must NOT overwrite v1_dir or create self-referential BPXZ.
    protocol.begin_sync(1, None)
    with _as_rank(0, "run-skip"):
        protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:layer.lora_A.weight", w1)])
        protocol.finalize(1)
    assert open(v1_bpxz, "rb").read() == orig_bytes
    assert not os.path.exists(os.path.join(v1_dir, "adapter_model-00000.safetensors"))


def test_gather_pp_mode_shards_across_all_world_ranks(tmp_path):
    engine = _FakeEngine()
    args = _make_args(tmp_path)
    protocols = [UpdateWeightFromDiskLora(args) for _ in _STAGES]
    for rank, protocol in enumerate(protocols):
        with _as_rank(rank, "run-g"):
            protocol.connect(
                [engine],
                None,
                None,
                ["cell-0"],
                SimpleNamespace(pp=SimpleNamespace(rank=_STAGES[rank])),
                WeightUpdatePlacement(gather_pp=True),
                "lora",
            )
    all_names = [n for names in _STAGE_TENSORS.values() for n in names]
    for rank, protocol in enumerate(protocols):
        protocol.begin_sync(1, None)
        with _as_rank(rank, "run-g"):
            protocol.send_bucket([(f"{LORA_ADAPTER_NAME}:{name}", torch.ones((4, 2))) for name in all_names])
    for rank in (*range(1, len(protocols)), 0):
        with _as_rank(rank, "run-g"):
            protocols[rank].finalize(1)
    vdir = _version_dir(tmp_path, 1, "run-g")
    loaded = {}
    for rank in range(len(protocols)):
        shard = os.path.join(vdir, f"adapter_model-{rank:05d}.safetensors")
        assert os.path.exists(shard), f"rank {rank} should own a balanced share of tensors"
        loaded.update(safetensors.torch.load_file(shard))
    assert set(loaded) == set(all_names)
