"""Async host-snapshot capture and background DCP persist on a dedicated Gloo group."""

import threading
from functools import partial
from pathlib import Path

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
    AdapterState,
    LocalShardSpec,
    RanksFailedError,
    gloo_group,
    read_adapter_state_keys,
)
from miles.backends.training_utils.checkpoint.adapter.commit import (
    tenant_digest,
    write_adapter_dir,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import AdapterParametrization
from miles.backends.training_utils.checkpoint.adapter.source_error import AdapterSourceError
from miles.utils.distributed_utils import init_gloo_group
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets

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
