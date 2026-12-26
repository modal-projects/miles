import os
from contextlib import ExitStack
from pathlib import Path

from miles.backends.megatron_utils.actor import MegatronTrainRayActor
from miles.backends.megatron_utils.lora import checkpoint as lora_checkpoint
from miles.backends.megatron_utils.lora import model as lora_model
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer
from miles.backends.training_utils.checkpoint.adapter.adapter_dir import (
    save_adapter_dir,
    save_external_export,
    save_sampler_export,
)
from miles.backends.training_utils.checkpoint.adapter.commit import UncommittedAdapterDir
from miles.backends.training_utils.data.rollout import get_rollout_data
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.function_registry import load_function
from miles.utils.lora.bpxz import BpxzShardEncoder
from miles.utils.object_store import StoreObjectRef
from miles.utils.tracking_utils.structured_log import with_logs
from miles.utils.workers.rpc.common.metadata import rpc


class MultiLoRATrainRayActor(MegatronTrainRayActor):
    def _init_training_state(self) -> None:
        self.slot_optimizers: dict[int, SlotOptimizer] = {}
        self._init_weight_updater_and_publisher(update_weights=False, publish_snapshots=True)
        self._post_write_hook = (
            load_function(self.args.custom_update_weight_post_write_path)
            if self.args.custom_update_weight_post_write_path
            else None
        )

    @with_logs
    def forward_backward(self, batch_id: int, rollout_data_ref: StoreObjectRef) -> dict:
        self._heartbeat.bump()
        with ExitStack() as stack:
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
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
                output_store=self.output_store,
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
    def load_slot(self, slot: int, rank: int, alpha: float, source: dict | None = None) -> dict | None:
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
        self.__dict__.setdefault("_bpxz_encoders", {}).pop(slot, None)
        self.__dict__.setdefault("_bpxz_sync_counts", {}).pop(slot, None)
        self.slot_optimizers[slot] = lora_model.load_slot(self.args, self.model, self.adapter_slots, slot, rank, alpha)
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

    def _checkpoint_members(self) -> "lora_checkpoint.LayerWiseSlotMembers":
        return lora_checkpoint.LayerWiseSlotMembers(self.adapter_slots, self.slot_optimizers)

    def _get_bpxz_encoder(self, slot: int) -> BpxzShardEncoder | None:
        codec = os.environ.get("MILES_DISK_LORA_CODEC", "bpxz").strip().lower()
        if codec == "raw":
            return None
        encoders = self.__dict__.setdefault("_bpxz_encoders", {})
        enc = encoders.get(slot)
        if enc is None:
            enc = BpxzShardEncoder(
                enabled=True,
                min_bytes=int(os.environ.get("MILES_DISK_LORA_MIN_BYTES", str(16 << 20))),
                keyframe_interval=max(1, int(os.environ.get("MILES_DISK_LORA_KEYFRAME_INTERVAL", "32"))),
            )
            encoders[slot] = enc
        return enc

    @with_logs
    def export_slot(
        self,
        slot: int,
        root: str,
        name: str,
        tenant_digest: str,
        parametrization_fields: dict,
        inflight: bool = False,
    ) -> UncommittedAdapterDir:
        """Write the slot's sampler export under ``root``, uncommitted; the gateway commits it."""
        self._heartbeat.bump()
        parametrization = self.adapter_slots.parametrization(**parametrization_fields)
        assert parametrization.lora_rank == self.adapter_slots.lora_rank(
            slot
        ), "the gateway and the slot disagree on rank"
        bpxz_encoder = self._get_bpxz_encoder(slot) if inflight else None
        force_keyframe = False
        if bpxz_encoder is not None:
            sync_counts = self.__dict__.setdefault("_bpxz_sync_counts", {})
            count = sync_counts.get(slot, 0)
            force_keyframe = (count % bpxz_encoder.keyframe_interval) == 0
            sync_counts[slot] = count + 1
        return save_sampler_export(
            root=Path(root),
            name=name,
            members=self.adapter_slots,
            slot=slot,
            parametrization=parametrization,
            targets=self.adapter_slots.targets,
            tenant_digest=tenant_digest,
            lora_dropout=self.args.lora_dropout,
            bpxz_encoder=bpxz_encoder,
            force_keyframe=force_keyframe,
        )

    @rpc(concurrency_group="commit_export")
    def commit_export(self, path: str) -> None:
        """The post-write hook on a sampler export, off the training group: a save waiting for it holds no trainer."""
        if self._post_write_hook is not None:
            fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
            self._post_write_hook(fn_args, path, [])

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
        self.__dict__.setdefault("_bpxz_encoders", {}).pop(slot, None)
        self.__dict__.setdefault("_bpxz_sync_counts", {}).pop(slot, None)
        slot_optimizer = self.slot_optimizers.pop(slot)
        lora_model.unload_slot(self.adapter_slots, slot_optimizer)
        return None
