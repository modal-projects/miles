import threading
import traceback
from contextlib import ExitStack
from datetime import timedelta
from pathlib import Path

import torch.distributed as dist

from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.lora import checkpoint as lora_checkpoint
from miles.backends.megatron_utils.lora import model as lora_model
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import (
    CapturedAdapterDir,
    capture_adapter_dir,
    persist_adapter_dir,
    save_adapter_dir,
    save_external_export,
    save_sampler_export,
)
from miles.backends.training_utils.checkpoint.adapter.adapter_state import (
    agree_on_failure_context,
    agree_on_snapshot_id,
)
from miles.backends.training_utils.checkpoint.adapter.commit import UncommittedAdapterDir
from miles.backends.training_utils.data.rollout import get_rollout_data
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.object_store import StoreObjectRef
from miles.utils.tracking_utils.structured_log import with_logs
from miles.utils.workers.rpc.common.metadata import rpc


def _clear_exception_frames(exc: BaseException) -> None:
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if current.__traceback__ is not None:
            traceback.clear_frames(current.__traceback__)
        current = current.__cause__ or current.__context__


class MultiLoRATrainRayActor(MegatronTrainRayActor):
    def _init_training_state(self) -> None:
        self.slot_optimizers: dict[int, SlotOptimizer] = {}
        self._checkpoint_lock = threading.Lock()
        self._pending_checkpoints: dict[str, CapturedAdapterDir] = {}
        self._checkpoint_gloo_group = (
            dist.new_group(
                backend="gloo",
                timeout=timedelta(minutes=self.args.backend.distributed_timeout_minutes),
            )
            if dist.is_initialized()
            else None
        )
        self._init_weight_updater_and_publisher(update_weights=False, publish_snapshots=True)

    @with_logs
    def forward_backward(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store_read=self.output_store_read,
                train_parallel_config=get_parallel_state().train_parallel_config(supports_precomputed_schedule=True),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            result = lora_model.run_forward_backward(self.args, batch_id, self.model, self.adapter_slots, rollout_data)
        self.prof.step(rollout_id=batch_id)
        return result

    @with_logs
    def optim_step(self, adam_params_by_slot: dict[int, dict]) -> dict[int, dict]:
        self._heartbeat.bump()
        return lora_model.optim_step(self.slot_optimizers, adam_params_by_slot)

    @with_logs
    def forward_only(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        """Same loss pass as forward_backward, without the backward: the Tinker
        forward() contract returns the requested loss per datum."""
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store_read=self.output_store_read,
                train_parallel_config=get_parallel_state().train_parallel_config(supports_precomputed_schedule=True),
                token_space_processor=self.token_space_processor,
            )
            stack.enter_context(store_get_result)
            result = lora_model.run_forward_backward(
                self.args, batch_id, self.model, self.adapter_slots, rollout_data, forward_only=True
            )
        self.prof.step(rollout_id=batch_id)
        return result

    @with_logs
    def load_slot(
        self, slot: int, rank: int, alpha: float, source: dict | None = None, seed: int | None = None
    ) -> dict | None:
        """``source``: ``path``, ``load_optimizer`` and the source's ``parametrization_fields``; None starts the slot
        fresh. A source the slot cannot take is refused before the slot changes, as a user error."""
        if source is not None:
            parametrization = self.adapter_slots.parametrization(**source["parametrization_fields"])
            mismatch, checked = lora_checkpoint.check_load_source(
                self.model,
                slot,
                source["path"],
                parametrization,
                self.adapter_slots.targets,
                source["load_optimizer"],
                run_shapes=self.adapter_slots.global_shapes(rank),
                head_rows=self.adapter_slots.head_rows,
            )
            if mismatch is not None:
                return {"error": mismatch, "error_category": "user"}
            # load_state lands in the slot create_model claimed; it is claimed again at the source's alpha
            lora_model.unload_slot(self.adapter_slots, self.slot_optimizers.pop(slot))
        self.slot_optimizers[slot] = lora_model.load_slot(
            self.args, self.model, self.adapter_slots, slot, rank, alpha, seed=None if source is not None else seed
        )
        if source is not None:
            lora_checkpoint.load_slot(
                self.model,
                self._checkpoint_members(),
                self.slot_optimizers[slot],
                source["path"],
                parametrization,
                self.adapter_slots.targets,
                source["load_optimizer"],
                checked=checked,
            )
        return None

    @with_logs
    def save_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """Write the slot's adapter state under ``root``, uncommitted; the gateway commits it."""
        return save_adapter_dir(
            Path(root),
            name,
            self._checkpoint_members(),
            slot,
            self.adapter_slots.parametrization(**parametrization_fields),
            tenant_digest=tenant_digest,
        )

    @with_logs
    def capture_slot_checkpoint(
        self,
        slot: int,
        snapshot_id: str,
        parametrization_fields: dict,
        include_optimizer: bool = True,
    ) -> dict:
        """Capture the slot into detached host memory for background persistence."""
        self._heartbeat.bump()
        with agree_on_failure_context():
            with self._checkpoint_lock:
                if snapshot_id in self._pending_checkpoints:
                    raise ValueError(f"checkpoint snapshot already exists: {snapshot_id}")
            parametrization = self.adapter_slots.parametrization(**parametrization_fields)
        captured = capture_adapter_dir(
            self._checkpoint_members(),
            slot,
            parametrization,
            include_optimizer=include_optimizer,
        )
        with self._checkpoint_lock:
            self._pending_checkpoints[snapshot_id] = captured
        return {"snapshot_id": snapshot_id, "bytes": captured.total_bytes}

    @rpc(concurrency_group="checkpoint_io")
    @with_logs
    def persist_slot_checkpoint(self, snapshot_id: str, directory: str) -> str:
        """Persist a captured host snapshot to ``directory`` on the checkpoint_io lane."""
        group = self._checkpoint_gloo_group
        if dist.is_initialized():
            assert group is not None, "checkpoint Gloo group was not initialized"
        captured: CapturedAdapterDir | None = None
        try:
            agree_on_snapshot_id(snapshot_id, group=group)
            with self._checkpoint_lock:
                captured = self._pending_checkpoints.pop(snapshot_id, None)
            with agree_on_failure_context(group=group):
                if captured is None:
                    raise KeyError(f"unknown checkpoint snapshot: {snapshot_id}")
            written = persist_adapter_dir(captured, Path(directory), group=group)
            return str(written)
        except BaseException as exc:
            _clear_exception_frames(exc)
            raise
        finally:
            if captured is not None:
                captured.state_dict.clear()
                captured = None

    @rpc(concurrency_group="checkpoint_io")
    @with_logs
    def drop_slot_checkpoint(self, snapshot_id: str) -> None:
        """Drop a captured host snapshot that will not be persisted."""
        with self._checkpoint_lock:
            captured = self._pending_checkpoints.pop(snapshot_id, None)
        if captured is not None:
            captured.state_dict.clear()

    def _checkpoint_members(self) -> "lora_checkpoint.LayerWiseSlotMembers":
        return lora_checkpoint.LayerWiseSlotMembers(self.adapter_slots, self.slot_optimizers)

    @with_logs
    def export_slot(
        self, slot: int, root: str, name: str, tenant_digest: str, parametrization_fields: dict
    ) -> UncommittedAdapterDir:
        """Write the slot's sampler export under ``root``, uncommitted; the gateway commits it."""
        self._heartbeat.bump()
        parametrization = self.adapter_slots.parametrization(**parametrization_fields)
        assert parametrization.lora_rank == self.adapter_slots.lora_rank(
            slot
        ), "the gateway and the slot disagree on rank"
        return save_sampler_export(
            root=Path(root),
            name=name,
            members=self.adapter_slots,
            slot=slot,
            parametrization=parametrization,
            targets=self.adapter_slots.targets,
            tenant_digest=tenant_digest,
            lora_dropout=self.args.lora_dropout,
        )

    @with_logs
    def export_external_slot(
        self,
        slot: int,
        root: str,
        name: str,
        tenant_digest: str,
        parametrization_fields: dict,
        age_encryption_recipients: list[str],
    ) -> UncommittedAdapterDir:
        """Write the slot's official Tinker export under ``root``, uncommitted; the gateway commits it."""
        self._heartbeat.bump()
        parametrization = self.adapter_slots.parametrization(**parametrization_fields)
        assert parametrization.lora_rank == self.adapter_slots.lora_rank(
            slot
        ), "the gateway and the slot disagree on rank"
        return save_external_export(
            Path(root),
            name,
            self._checkpoint_members(),
            slot,
            parametrization,
            self.adapter_slots.targets,
            tenant_digest=tenant_digest,
            age_encryption_recipients=age_encryption_recipients,
            lora_dropout=self.args.lora_dropout,
        )

    @with_logs
    def unload_slot(self, slot: int) -> dict | None:
        slot_optimizer = self.slot_optimizers.pop(slot)
        lora_model.unload_slot(self.adapter_slots, slot_optimizer)
        return None
