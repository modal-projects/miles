"""Async host-snapshot capture and background DCP persist on a dedicated Gloo group."""

import asyncio
import threading
import time
from functools import partial
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from tests.fast.dist_utils import init_gloo, run_multiprocess
from torch.distributed.checkpoint.api import CheckpointException

from miles.backends.training_utils.checkpoint.adapter.adapter_dir import (
    capture_adapter_dir,
    load_adapter_source,
    persist_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.adapter_state import (
    STEP_KEY,
    AdapterState,
    LocalShardSpec,
    RanksFailedError,
    SnapshotIdMismatchError,
    gloo_group,
    read_adapter_state_keys,
)
from miles.backends.training_utils.checkpoint.adapter.commit import (
    tenant_digest,
    write_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    PARAMETRIZATION_FILENAME,
    AdapterParametrization,
)
from miles.backends.training_utils.checkpoint.adapter.source_error import AdapterSourceError
from miles.ray.train.cell import TrainerCell
from miles.ray.train.cell_state import StateAllocatedAlive
from miles.utils import reloadable_process_group as rpg
from miles.utils.async_utils import CancellableTasks
from miles.utils.distributed_utils import init_gloo_group
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets
from miles.utils.workers.rpc.client.misc import RpcWorkerCallError
from miles.utils.workers.rpc.common.protocol import exception_type_name
from miles.utils.workers.worker_handle import BaseWorkerHandle, WorkerUnreachableError

MODULE = "model.layers.0.self_attn.q_proj"
RUN = AdapterParametrization("m", 2, 4.0, "canonical_lora", (MODULE,), False)
TARGETS = get_hf_lora_targets({"model_type": "qwen3", "num_hidden_layers": 1})
FULL = {
    "lora_A": torch.arange(2 * 6, dtype=torch.float32).reshape(2, 6),
    "lora_B": torch.arange(4 * 2, dtype=torch.float32).reshape(4, 2),
}


class MutableFakeMembers:
    """Tracks live tensors so tests can mutate them after capture and assert moment-skipping."""

    head_rows = None

    def __init__(self) -> None:
        self.rank, self.world = (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)
        rows = 4 // self.world
        self.specs = [
            LocalShardSpec(f"{MODULE}.lora_A", (2, 6), (0, 0), (2, 6), is_primary=self.rank == 0),
            LocalShardSpec(f"{MODULE}.lora_B", (4, 2), (self.rank * rows, 0), (rows, 2)),
        ]
        self.weights = [FULL[s.key.rsplit(".", 1)[1]][s.offsets[0] : s.offsets[0] + s.local_shape[0]].clone() for s in self.specs]
        self.exp_avgs = [w * 2 for w in self.weights]
        self.exp_avg_sqs = [w * 3 for w in self.weights]
        self.moments_read = False
        self.imported: AdapterState | None = None
        self.finished = False

    def get_local_shard_specs(self, slot: int) -> list[LocalShardSpec]:
        return self.specs

    def export_adapter_state(self, slot: int, *, include_optimizer: bool = True) -> AdapterState:
        if not include_optimizer:
            return AdapterState(self.specs, self.weights, [], [], step=5, has_optimizer_state=False)
        self.moments_read = True
        return AdapterState(self.specs, self.weights, self.exp_avgs, self.exp_avg_sqs, step=5)

    def import_adapter_state(self, slot: int, state: AdapterState) -> None:
        self.imported = state

    def finish_import_adapter_state(self, slot: int) -> None:
        self.finished = True

    def export_bf16_adapter(self, slot: int):
        raise NotImplementedError


def _concurrent_persist_worker(rank: int, world_size: int, port: int, *, target_dir: str) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    ckpt_group = dist.new_group(backend="gloo")
    members = MutableFakeMembers()
    captured = capture_adapter_dir(members, 0, RUN)

    # Mutate live tensors immediately after capture to verify detached host-copy isolation.
    for tensor in (*members.weights, *members.exp_avgs, *members.exp_avg_sqs):
        tensor.fill_(-999.0)

    errors: list[BaseException] = []

    def bg_persist() -> None:
        try:
            persist_adapter_dir(captured, Path(target_dir), group=ckpt_group, snapshot_id="snap-1")
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    thread = threading.Thread(target=bg_persist)
    thread.start()

    # Main thread concurrently runs collectives on the main Gloo group while DCP persists on ckpt_group.
    for step in range(8):
        gathered = [None] * world_size
        dist.all_gather_object(gathered, (rank, step), group=gloo_group())
        assert gathered == [(r, step) for r in range(world_size)]

    thread.join(timeout=30)
    assert not thread.is_alive()
    assert not errors, f"background persist failed: {errors}"
    dist.destroy_process_group()


def test_concurrent_background_persist_isolated_from_main_gloo_and_mutations(tmp_path: Path) -> None:
    target = tmp_path / "tenant-a-ckpt"
    run_multiprocess(partial(_concurrent_persist_worker, target_dir=str(target)))

    members = MutableFakeMembers()
    source = load_adapter_source(target, members, 0, RUN, TARGETS, load_optimizer=True)
    assert source == RUN
    assert members.imported is not None and members.imported.step == 5
    for spec, weight, exp_avg, exp_avg_sq in zip(
        members.imported.shard_specs,
        members.imported.weights,
        members.imported.exp_avgs,
        members.imported.exp_avg_sqs,
        strict=True,
    ):
        expected = FULL[spec.key.rsplit(".", 1)[1]]
        assert torch.equal(weight, expected)
        assert torch.equal(exp_avg, expected * 2)
        assert torch.equal(exp_avg_sq, expected * 3)


def _snapshot_id_mismatch_worker(rank: int, world_size: int, port: int, *, target_dir: str) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    ckpt_group = dist.new_group(backend="gloo")
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    with pytest.raises(ValueError, match="ranks disagree on snapshot_id"):
        persist_adapter_dir(captured, Path(target_dir), group=ckpt_group, snapshot_id=f"snap-{rank}")
    assert not Path(target_dir).exists()
    dist.destroy_process_group()


def test_snapshot_id_mismatch_fails_before_dcp(tmp_path: Path) -> None:
    run_multiprocess(partial(_snapshot_id_mismatch_worker, target_dir=str(tmp_path / "mismatch")))


def _checkpoint_exception_worker(rank: int, world_size: int, port: int, *, target_dir: str) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    ckpt_group = dist.new_group(backend="gloo")
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    original_save = dcp.save

    def failing_save(*args, **kwargs):
        raise CheckpointException("save", {rank: (OSError("disk full"), None)})

    dcp.save = failing_save
    try:
        with pytest.raises(RanksFailedError, match="CheckpointException"):
            persist_adapter_dir(captured, Path(target_dir), group=ckpt_group, snapshot_id="snap-err")
    finally:
        dcp.save = original_save
    dist.destroy_process_group()


def test_checkpoint_exception_cleans_up_persist_and_write_adapter_dir(tmp_path: Path, monkeypatch) -> None:
    target = tmp_path / "failed-persist"
    run_multiprocess(partial(_checkpoint_exception_worker, target_dir=str(target)))
    assert not target.exists()

    with pytest.raises(RanksFailedError, match="CheckpointException"):
        with write_adapter_dir(tmp_path, "tenant-a", tenant_digest=tenant_digest("tenant-a")) as written:
            (written.path / "partial").write_text("x")
            raise CheckpointException("save", {0: (OSError("disk full"), None)})
    assert list(tmp_path.iterdir()) == []


def test_weights_only_capture_skips_optimizer_moments(tmp_path: Path) -> None:
    members = MutableFakeMembers()
    captured = capture_adapter_dir(members, 0, RUN, include_optimizer=False)
    assert not members.moments_read
    assert captured.total_bytes > 0

    target = tmp_path / "weights-only"
    persist_adapter_dir(captured, target)
    assert read_adapter_state_keys(target) == {f"{MODULE}.lora_A.weight", f"{MODULE}.lora_B.weight"}

    loader_members = MutableFakeMembers()
    load_adapter_source(target, loader_members, 0, RUN, TARGETS, load_optimizer=False)
    assert loader_members.imported is not None
    assert torch.equal(loader_members.imported.weights[0], FULL["lora_A"])

    with pytest.raises(RanksFailedError, match="no optimizer state") as exc_info:
        load_adapter_source(target, MutableFakeMembers(), 0, RUN, TARGETS, load_optimizer=True)
    assert isinstance(exc_info.value.__cause__, AdapterSourceError)


def test_persist_adapter_dir_refuses_and_preserves_existing_directory(tmp_path: Path) -> None:
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    existing = tmp_path / "existing-ckpt"
    existing.mkdir()
    marker = existing / "keep.txt"
    marker.write_text("do-not-delete")

    with pytest.raises(RanksFailedError, match="already exists") as exc_info:
        persist_adapter_dir(captured, existing)
    assert isinstance(exc_info.value.__cause__, FileExistsError)
    assert marker.read_text() == "do-not-delete"


def test_persist_adapter_dir_disables_cuda_copy_ahead_on_filesystem_writer(
    tmp_path: Path, monkeypatch
) -> None:
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    seen_writers: list[dcp.FileSystemWriter] = []
    original_save = dcp.save

    def spy_save(*args, **kwargs):
        writer = kwargs.get("storage_writer")
        assert isinstance(writer, dcp.FileSystemWriter)
        seen_writers.append(writer)
        return original_save(*args, **kwargs)

    monkeypatch.setattr(dcp, "save", spy_save)
    persist_adapter_dir(captured, tmp_path / "no-cuda-copy-ahead")
    assert len(seen_writers) == 1
    assert seen_writers[0].per_thread_copy_ahead == 0


def test_persist_adapter_dir_step_tensor_stays_on_cpu_under_ambient_default_device(
    tmp_path: Path, monkeypatch
) -> None:
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    seen_step_devices: list[torch.device] = []
    original_save = dcp.save

    def spy_save(state_dict, *args, **kwargs):
        seen_step_devices.append(state_dict[STEP_KEY].device)
        assert all(
            v.device.type == "cpu" for v in state_dict.values() if isinstance(v, torch.Tensor)
        )
        return original_save(state_dict, *args, **kwargs)

    monkeypatch.setattr(dcp, "save", spy_save)
    torch.set_default_device("meta")
    try:
        persist_adapter_dir(captured, tmp_path / "meta-default-device")
    finally:
        torch.set_default_device("cpu")
    assert seen_step_devices == [torch.device("cpu")]


def test_persist_adapter_dir_competing_writers_preserve_winners_checkpoint(tmp_path: Path) -> None:
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    target = tmp_path / "shared-target"
    barrier = threading.Barrier(2)
    orig_mkdir = Path.mkdir

    def synchronized_mkdir(self: Path, *args, **kwargs):
        if self == target:
            barrier.wait(timeout=5)
        return orig_mkdir(self, *args, **kwargs)

    results: list[tuple[str, BaseException | None]] = []
    lock = threading.Lock()

    def run_writer(name: str) -> None:
        err: BaseException | None = None
        try:
            persist_adapter_dir(captured, target)
        except BaseException as exc:  # noqa: BLE001
            err = exc
        with lock:
            results.append((name, err))

    with patch.object(Path, "mkdir", synchronized_mkdir):
        threads = [threading.Thread(target=run_writer, args=(f"w-{i}",)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
            assert not t.is_alive()

    succeeded = [name for name, err in results if err is None]
    failed = [(name, err) for name, err in results if err is not None]
    assert len(succeeded) == 1
    assert len(failed) == 1
    assert isinstance(failed[0][1], RanksFailedError)
    assert isinstance(failed[0][1].__cause__, FileExistsError)

    loader = MutableFakeMembers()
    assert load_adapter_source(target, loader, 0, RUN, TARGETS, load_optimizer=True) == RUN
    assert loader.imported is not None and loader.imported.step == 5


def _multinode_separate_mounts_worker(
    rank: int, world_size: int, port: int, *, root: str, fail_save: bool
) -> None:
    init_gloo(rank, world_size, port=port)
    init_gloo_group()
    ckpt_group = dist.new_group(backend="gloo")
    captured = capture_adapter_dir(MutableFakeMembers(), 0, RUN)
    # Each rank sees an isolated node-local mount path for the same logical target.
    local_target = Path(root) / f"node-{rank}" / "ckpt"
    original_save = dcp.save
    if fail_save:
        def failing_save(*args, **kwargs):
            raise CheckpointException("save", {rank: (OSError("volume error"), None)})

        dcp.save = failing_save
    try:
        if fail_save:
            with pytest.raises(RanksFailedError, match="CheckpointException"):
                persist_adapter_dir(captured, local_target, group=ckpt_group, snapshot_id="snap-mn")
            assert not local_target.exists()
        else:
            persist_adapter_dir(captured, local_target, group=ckpt_group, snapshot_id="snap-mn")
            assert (local_target / "adapter_state").is_dir()
    finally:
        dcp.save = original_save
    dist.destroy_process_group()


def test_persist_adapter_dir_supports_multinode_separate_mounts(tmp_path: Path) -> None:
    ok_root = tmp_path / "ok"
    run_multiprocess(partial(_multinode_separate_mounts_worker, root=str(ok_root), fail_save=False))
    assert (ok_root / "node-0" / "ckpt" / PARAMETRIZATION_FILENAME).is_file()
    assert (ok_root / "node-1" / "ckpt" / "adapter_state").is_dir()

    fail_root = tmp_path / "fail"
    run_multiprocess(partial(_multinode_separate_mounts_worker, root=str(fail_root), fail_save=True))
    assert not (fail_root / "node-0" / "ckpt").exists()
    assert not (fail_root / "node-1" / "ckpt").exists()


def _gloo_error_no_cuda_worker(rank: int, world_size: int, port: int) -> None:
    init_gloo(rank, world_size, port=port)
    rpg.monkey_patch_torch_dist()
    ckpt_group = dist.new_group(backend="gloo")
    accelerator_calls: list[str] = []

    def fail_if_called(name: str):
        def _hook(*args, **kwargs):
            accelerator_calls.append(name)
            raise AssertionError(f"accelerator API {name} must not be called on Gloo collective errors")

        return _hook

    with (
        patch.object(torch.accelerator, "is_available", return_value=True),
        patch.object(torch.accelerator, "current_device_index", side_effect=fail_if_called("current_device_index")),
        patch.object(torch.accelerator, "get_memory_info", side_effect=fail_if_called("get_memory_info")),
        patch.object(torch.accelerator, "memory_allocated", side_effect=fail_if_called("memory_allocated")),
        patch.object(torch.accelerator, "memory_reserved", side_effect=fail_if_called("memory_reserved")),
    ):
        with pytest.raises(IndexError):
            dist.all_gather_object([], f"snap-{rank}", group=ckpt_group)
        assert accelerator_calls == []

    # Even on a non-CPU group, a failing print_memory diagnostic must never obscure the collective error.
    class FakeNcclGroup:
        def _get_backend_name(self) -> str:
            return "nccl"

    with (
        patch.object(torch.accelerator, "is_available", return_value=True),
        patch.object(rpg, "print_memory", side_effect=RuntimeError("cuda diagnostic broken")),
    ):
        with pytest.raises(KeyError, match="original-collective-error"):
            with rpg._wrap_low_level_call(group=FakeNcclGroup()):
                raise KeyError("original-collective-error")

    dist.destroy_process_group()


def test_gloo_collective_error_does_not_query_accelerator_memory() -> None:
    run_multiprocess(_gloo_error_no_cuda_worker, world_size=2)


class _FakePersistHandle(BaseWorkerHandle):
    def __init__(self, behavior) -> None:
        self._behavior = behavior
        self.killed = False

    async def wait_ready(self, *, timeout: float, allow_server_uuid_change: bool = False) -> None:
        return None

    async def probe_is_dead(self) -> bool:
        return self.killed

    async def persist_slot_checkpoint(self, **kwargs) -> str:
        return await self._behavior(**kwargs)

    async def kill_self(self) -> None:
        self.killed = True

    async def wait_dead(self, *, timeout: float) -> None:
        assert self.killed


def _make_fake_cell(handles: list[_FakePersistHandle]) -> TrainerCell:
    cell = TrainerCell.__new__(TrainerCell)
    cell.cell_id = "cell-0"
    cell.cell_index = 0
    cell._disposed = False
    cell._cancellabel_tasks = CancellableTasks()
    cell._state = StateAllocatedAlive(
        worker_handles=handles,
        indep_dp_info=IndepDPInfo.create_trivial(),
    )
    return cell


@pytest.mark.parametrize(
    ("expected_type", "make_error"),
    [
        (RanksFailedError, lambda: RanksFailedError("adapter checkpoint failed: rank 0: FileExistsError: already exists")),
        (RanksFailedError, lambda: RanksFailedError("adapter checkpoint failed: rank 0: KeyError: unknown checkpoint snapshot")),
        (SnapshotIdMismatchError, lambda: SnapshotIdMismatchError("ranks disagree on snapshot_id: ['s1', 's2']")),
        (
            RpcWorkerCallError,
            lambda: RpcWorkerCallError(
                "failed remotely", error_type=exception_type_name(RanksFailedError)
            ),
        ),
    ],
    ids=["existing_dir", "duplicate_persist_unknown_snapshot", "snapshot_mismatch", "rpc_ranks_failed"],
)
def test_trainer_cell_agreed_persist_errors_leave_cell_alive(expected_type, make_error) -> None:
    async def fail_agreed(**_kwargs) -> str:
        raise make_error()

    handles = [_FakePersistHandle(fail_agreed) for _ in range(2)]
    cell = _make_fake_cell(handles)

    with pytest.raises(expected_type):
        asyncio.run(
            cell.execute(
                "persist_slot_checkpoint",
                kill_on_failure=True,
                agreed_error_types=(RanksFailedError, SnapshotIdMismatchError),
                timeout=5.0,
                snapshot_id="snap-1",
                directory="/tmp/ckpt",
            )
        )

    assert cell.is_alive
    assert not cell.is_errored
    assert all(not h.killed for h in handles)


def test_trainer_cell_fatal_persist_errors_kill_cell_and_fail_fast() -> None:
    async def run() -> None:
        # 1. Worker death on rank 0 while rank 1 is hung fails fast instead of waiting for timeout.
        never = asyncio.Event()

        async def dead_rank(**_kwargs) -> str:
            raise WorkerUnreachableError("rank 0 died")

        async def hung_rank(**_kwargs) -> str:
            await never.wait()
            return "/tmp/ckpt"

        handles = [_FakePersistHandle(dead_rank), _FakePersistHandle(hung_rank)]
        cell = _make_fake_cell(handles)
        start = time.monotonic()
        with pytest.raises(WorkerUnreachableError, match="rank 0 died"):
            await cell.execute(
                "persist_slot_checkpoint",
                kill_on_failure=True,
                agreed_error_types=(RanksFailedError, SnapshotIdMismatchError),
                timeout=10.0,
                snapshot_id="snap-1",
                directory="/tmp/ckpt",
            )
        assert time.monotonic() - start < 2.0
        assert cell.is_errored
        assert all(h.killed for h in handles)

        # 2. Timeout (hung Gloo collective) kills the cell.
        handles = [_FakePersistHandle(hung_rank) for _ in range(2)]
        cell = _make_fake_cell(handles)
        with pytest.raises(TimeoutError):
            await cell.execute(
                "persist_slot_checkpoint",
                kill_on_failure=True,
                agreed_error_types=(RanksFailedError, SnapshotIdMismatchError),
                timeout=0.05,
                snapshot_id="snap-1",
                directory="/tmp/ckpt",
            )
        assert cell.is_errored
        assert all(h.killed for h in handles)

        # 3. Non-agreed RuntimeError (e.g., Gloo transport failure) kills the cell.
        async def gloo_boom(**_kwargs) -> str:
            raise RuntimeError("gloo socket closed")

        handles = [_FakePersistHandle(gloo_boom) for _ in range(2)]
        cell = _make_fake_cell(handles)
        with pytest.raises(RuntimeError, match="gloo socket closed"):
            await cell.execute(
                "persist_slot_checkpoint",
                kill_on_failure=True,
                agreed_error_types=(RanksFailedError, SnapshotIdMismatchError),
                timeout=5.0,
                snapshot_id="snap-1",
                directory="/tmp/ckpt",
            )
        assert cell.is_errored
        assert all(h.killed for h in handles)

        # 4. Disagreement (rank 0 raises agreed error, rank 1 succeeds) kills the cell.
        async def fail_agreed(**_kwargs) -> str:
            raise RanksFailedError("only rank 0 failed")

        async def ok_rank(**_kwargs) -> str:
            return "/tmp/ckpt"

        handles = [_FakePersistHandle(fail_agreed), _FakePersistHandle(ok_rank)]
        cell = _make_fake_cell(handles)
        with pytest.raises(RanksFailedError, match="only rank 0 failed"):
            await cell.execute(
                "persist_slot_checkpoint",
                kill_on_failure=True,
                agreed_error_types=(RanksFailedError, SnapshotIdMismatchError),
                timeout=5.0,
                snapshot_id="snap-1",
                directory="/tmp/ckpt",
            )
        assert cell.is_errored
        assert all(h.killed for h in handles)

    asyncio.run(run())
