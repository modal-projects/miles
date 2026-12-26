"""CUDA-only owner-local GPU delta publication with in-place SGLang activation.

Ordinary layers are consumed by their PP-local owners after TP reconstruction.
ETP1 routed experts are consumed by their exporter owners before the usual gather.
ETP>1 uses the direct exporter's gathered tensors, with one sender per PP stage.
Ready owner batches compress during export. Owner-wide finalization optionally
adds GPU Zstd, then packs the final payload for one D2H transfer.
"""

from __future__ import annotations

import dataclasses
import logging
import time
from contextlib import contextmanager

import torch.distributed as dist
from miles_gpu_delta.trainer import client as gpu_delta_client
from miles_gpu_delta.trainer import metrics as gpu_delta_metrics
from miles_gpu_delta.trainer import session as gpu_delta_session
from miles_gpu_delta.trainer.publisher import (
    GpuDeltaPublisher,
    _allocate_snapshot_slab,
    _canonical_nbytes,
    _CheckpointBase,
    _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE,
    _SAFETENSORS_DTYPE_BY_TORCH_DTYPE,
    _safetensors_dtype,
    announcement as _announcement,
)
from miles_gpu_delta.trainer.weights_export import GPU_DELTA_FORMAT, GpuDeltaWeightsWriter
from miles_gpu_delta.utils import encoder as gpu_delta_encoder  # noqa: F401
from miles_gpu_delta.utils import publication as gpu_delta_publication
from miles_gpu_delta.utils.admission import validate_gpu_delta_args

from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.protocols.utils.data_replica import get_data_replica_rank_and_size
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.backends.training_utils.weight_update.session import set_weight_version
from miles.utils import async_utils
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.function_registry import load_function
from miles.utils.test_utils.fault_injector.controller import reach_fault_hook
from miles.utils.test_utils.fault_injector.models import FaultHookName

logger = logging.getLogger(__name__)

__all__ = [
    "GpuDeltaPublisher",
    "UpdateWeightFromGpuDelta",
    "_CheckpointBase",
    "_PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE",
    "_SAFETENSORS_DTYPE_BY_TORCH_DTYPE",
    "_allocate_snapshot_slab",
    "_announcement",
    "_canonical_nbytes",
    "_safetensors_dtype",
]


class UpdateWeightFromGpuDelta(GpuDeltaPublisher, WeightTransferProtocol):
    """Miles ``WeightTransferProtocol`` adapter around ``GpuDeltaPublisher``."""

    use_weight_update_session = False
    # Each owner encodes the tensors it holds: experts stay on their ranks and the gathered tensors are divided among
    # their data replicas, so no rank gathers or encodes the whole model.
    required_placement = WeightUpdatePlacement(gather_pp=False, gather_ep=False, spread_across_replicas=True)
    # A receiver that fails mid-activation is marked errored and replaced; the others still commit.
    supports_partial_target = True
    # The receivers' base is the GPU tensors patched in place, which a new sender's stream does not know.
    supports_sender_failover = False
    engine_weights_formats = (GPU_DELTA_FORMAT,)

    @classmethod
    def validate_args(cls, args):
        validate_gpu_delta_args(args)

    def __init__(self, args):
        WeightTransferProtocol.__init__(self, args)
        configured_keep_hf_base = gpu_delta_publication.configured_keep_hf_base()
        args_dict = vars(args)
        wants_delta_exports = args_dict.get("save_engine_weights_format") == GPU_DELTA_FORMAT and bool(
            args_dict.get("save_engine_weights_interval")
        )
        keep_hf_base = wants_delta_exports if configured_keep_hf_base is None else configured_keep_hf_base
        if (
            configured_keep_hf_base is False
            and wants_delta_exports
            and (not dist.is_initialized() or dist.get_rank() == 0)
        ):
            logger.warning(
                "[gpu delta] GPU_DELTA_KEEP_HF_BASE=0 with --save-engine-weights-format %s re-reads --hf-checkpoint "
                "on every export; keep GPU_DELTA_KEEP_HF_BASE=auto or 1 if host RAM permits",
                GPU_DELTA_FORMAT,
            )
        GpuDeltaPublisher.__init__(
            self,
            hf_checkpoint=getattr(args, "hf_checkpoint", None),
            output_dir=getattr(args, "update_weight_disk_dir", None),
            process_group=None,
            buffer_size=None,
            keep_hf_base=keep_hf_base,
        )
        self._committed_incarnations = {}
        self._post_write_hook = None
        if args.custom_update_weight_post_write_path:
            self._post_write_hook = load_function(args.custom_update_weight_post_write_path)

    # ------------------------------------------------------------------
    # Delegate config + collective primitives to Miles's args & Gloo group
    # ------------------------------------------------------------------

    def _get_hf_checkpoint(self) -> str:
        return self.args.hf_checkpoint

    def _get_output_dir(self) -> str:
        return self.args.update_weight_disk_dir

    def _get_buffer_size(self) -> int:
        return self.args.update_weight_buffer_size

    def _rank(self) -> int:
        return dist.get_rank()

    def _world_size(self) -> int:
        return dist.get_world_size()

    def _gather_on_root(self, value):
        return _gather_on_root(value)

    def _gather_all(self, value):
        return _gather_all(value)

    def _on_root(self, action, broadcast_value: bool = True):
        return _on_root(action, broadcast_value=broadcast_value)

    def _should_send_during_capture(self) -> bool:
        return self.is_sender or self._owns_local_experts

    def _iter_capture_buckets(self, iter_buckets):
        return iter_buckets(materialize=self.is_sender)

    # ------------------------------------------------------------------
    # Miles engine lifecycle & coordination
    # ------------------------------------------------------------------

    def connect(
        self,
        rollout_engines,
        engine_gpu_counts,
        engine_gpu_offsets,
        engine_cell_ids,
        parallel_state,
        placement,
        selector,
    ):
        self.rollout_engines = rollout_engines
        self._engine_cell_ids = tuple(engine_cell_ids)
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        engine_ids = tuple(f"engine-{offset:05d}" for offset in engine_gpu_offsets)
        self.group_name = "miles-gpu-delta"
        self.initialize_export(parallel_state, placement)
        if getattr(self.args, "rollout_external_url", None) is not None:
            # An external rollout service drives its own engines: Miles only publishes.
            self._receivers = gpu_delta_session.EngineIdentities((), ())
            self._committed_incarnations = {}
            return
        descriptions = _on_root(lambda: self._describe(engine_ids))
        active = [i for i, description in enumerate(descriptions) if description is not None]
        self.rollout_engines = [self.rollout_engines[i] for i in active]
        self._engine_cell_ids = tuple(self._engine_cell_ids[i] for i in active)
        self._receivers = gpu_delta_session.engine_identities([descriptions[i] for i in active])
        incarnations = self._incarnations()
        self._committed_incarnations = {
            engine_id: incarnations[engine_id]
            for engine_id, i in zip(self._receivers.engine_ids, active, strict=True)
            if descriptions[i]["participants"][0]["version"] != 0
        }

    def initialize_export(self, parallel_state, placement):
        """Initialize producer ownership, the canonical plan and the recovery encoder before any receiver contact."""
        if placement.spread_across_replicas:
            # every rank takes the share of the gathered tensors the iterator gives it
            self.is_sender = True
        else:
            # The gathered tensors are identical across a data replica set whether or not the experts are gathered.
            replica_rank, _ = get_data_replica_rank_and_size(
                parallel_state, dataclasses.replace(placement, gather_ep=True)
            )
            self.is_sender = replica_rank == 0
        # a rank that does not send the gathered tensors still owns the experts only it holds
        self._owns_local_experts = not placement.gather_ep
        self.initialize()

    def _incarnations(self):
        return {
            engine_id: tuple(sorted(participants, key=lambda identity: identity["rank_id"]))
            for engine_id, participants in zip(self._receivers.engine_ids, self._receivers.participants, strict=True)
        }

    def _describe(self, engine_ids):
        futures = [
            self.cell_updaters_of_cell_id[cell_id].submit_client_call(
                "_make_request", **gpu_delta_client.info_request(engine_id)
            )
            for engine_id, cell_id in zip(engine_ids, self._engine_cell_ids, strict=True)
        ]
        descriptions = []
        for engine_id, cell_id, future in zip(engine_ids, self._engine_cell_ids, futures, strict=True):
            description = future.result()
            if description is not None:
                participants = [row["identity"] for row in description["participants"]]
                try:
                    point = gpu_delta_session.committed_endpoint(description, participants, self._plan_digest)
                    # A retained receiver can continue from the saved point; fresh engines take HF-relative recovery.
                    if point not in {(None, 0), (self._base_stream_id, self._publication_version)}:
                        raise RuntimeError(
                            f"GPU-delta receiver {engine_id} must be at the immutable HF base or committed point "
                            f"{(self._base_stream_id, self._publication_version)}, got {point}; replacement required"
                        )
                except RuntimeError as error:
                    self.cell_updaters_of_cell_id[cell_id].mark_errored(error)
                    description = None
            descriptions.append(description)
        return descriptions

    def begin_sync(self, weight_version, iter_buckets):
        if self._uncommitted:
            raise RuntimeError("Previous GPU delta did not commit; automatic replay is forbidden")
        self._reset_sync()
        # weight_version changes with every optimizer step, so it alone names the weights this update sends
        self._source_step = weight_version
        initial_sync = self._publication_version == 0
        if not self._baseline_captured:
            self._capture_baseline(iter_buckets)
            # A resumed trainer can differ from the immutable HF base. Publish
            # its actual bytes before generation, even for direct protocol callers.
            self._seen.clear()
        if initial_sync:
            self._declare_receiver_baseline()
        self._begin_publication_writer(weight_version)
        return True

    def _declare_receiver_baseline(self):
        # Fresh-launch receivers start on the immutable HF prior. Wait for every engine's
        # scheduler/tokenizer acknowledgement before rollout; an ambiguous
        # partial acknowledgement must not be automatically retried.
        self._uncommitted = True
        _on_root(lambda: set_weight_version(list(self.cell_updaters_of_cell_id.values()), 0), broadcast_value=False)
        self._uncommitted = False
        self._committed_incarnations = self._incarnations()

    def _active_engine_ids(self):
        return [
            engine_id
            for engine_id, cell_id in zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True)
            if not self.cell_updaters_of_cell_id[cell_id].is_errored
        ]

    def _commit_baseline(self, active=None):
        super()._commit_baseline()
        if active is None:
            active = _on_root(self._active_engine_ids)
        self._committed_incarnations = {
            engine_id: identity for engine_id, identity in self._incarnations().items() if engine_id in active
        }

    def _after_write(self, directory, readers=()):
        """Run the Miles post-write hook on every rank once a publication is complete, before any reader."""
        if self._post_write_hook is None:
            return
        with _collective_phase("publication visibility"):
            fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
            self._post_write_hook(fn_args, str(directory), list(readers))

    def _recovery_descriptor(self):
        if self._recovery_publication is None or self._recovery_publication["target_version"] != self._target_version:
            directory = self._stream_dir / f"recovery_v{self._target_version:06d}"
            descriptor = self._publish_recovery(directory, self._target_version)
            self._after_write(directory, self.rollout_engines)
            self._recovery_publication = descriptor
        return self._recovery_publication

    def engine_weights_writer(self, export_dir, format):
        assert format == GPU_DELTA_FORMAT, format
        return GpuDeltaWeightsWriter(self, export_dir)

    def publish_committed_weights(self, directory):
        """Write the committed weights into ``directory`` as one publication against the anchor."""
        if self._uncommitted:
            raise RuntimeError("Cannot export GPU-delta weights during incomplete activation")
        assert self._snapshot_step is not None, "no committed GPU-delta update to export"
        self._cache_recovery_payload(self._snapshot, self._snapshot_step, collective=True)
        descriptor = self._publish_recovery(directory, self._publication_version)
        _on_root(lambda: gpu_delta_publication.write_checkpoint_ready(directory, descriptor), broadcast_value=False)
        self._after_write(directory, ())

    def _activate_subset(self, publication, engine_ids, weight_version, pause_mode=None):
        selected = set(engine_ids)
        indices = [
            i
            for i, (engine_id, cell_id) in enumerate(
                zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True)
            )
            if engine_id in selected and not self.cell_updaters_of_cell_id[cell_id].is_errored
        ]
        identities = gpu_delta_session.EngineIdentities(
            tuple(self._receivers.participants[i] for i in indices),
            tuple(self._receivers.engine_ids[i] for i in indices),
        )
        return gpu_delta_session.activate_publication(
            [self.rollout_engines[i] for i in indices],
            identities,
            publication,
            weight_version=str(weight_version),
            fault_tolerant="weight_update" in self.args.ft_components,
            request_timeout=self.args.update_weight_engine_request_timeout,
            pause_mode=pause_mode,
        )

    def _record_activation_failures(self, result):
        if not result["failed_engines"]:
            return
        cells = dict(zip(self._receivers.engine_ids, self._engine_cell_ids, strict=True))
        for engine_id, message in result["failed_engines"].items():
            self.cell_updaters_of_cell_id[cells[engine_id]].mark_errored(RuntimeError(message))

    async def _update_restarted_engines(self, publication, engine_ids, weight_version):
        started = time.monotonic()
        result = await self._activate_subset(publication, engine_ids, weight_version)
        self._record_activation_failures(result)
        logger.info(
            "[gpu delta recovery] %s",
            gpu_delta_publication.canonical_json(
                {
                    "base_version": 0,
                    "target_version": self._target_version,
                    "engine_ids": result["succeeded_engine_ids"],
                    "resumed_receipts": result["resumed_receipts"],
                }
            ).decode(),
        )
        return {"perf/gpu_delta/recovery_load_s": time.monotonic() - started}

    def finalize(self, weight_version):
        publication = self._publish()
        self.publication = _announcement(publication, self.args.update_weight_disk_dir)
        incarnations = self._incarnations()
        ordinary, fresh = [], []
        for engine_id, identity in incarnations.items():
            if self._committed_incarnations.get(engine_id) == identity:
                ordinary.append(engine_id)
            else:
                fresh.append(engine_id)
        future = None
        if dist.get_rank() == 0:
            reach_fault_hook(FaultHookName.TRAINER_WEIGHT_UPDATE_BEFORE_SEND)
            future = async_utils.submit(
                self._activate_subset(
                    publication, ordinary, weight_version, pause_mode=self.args.pause_generation_mode
                )
            )
        error = None
        try:
            if fresh:
                self._cache_recovery_payload(self._next_snapshot, self._source_step)
        except Exception as caught:
            error = caught

        def settle():
            result = future.result()
            self._record_activation_failures(result)
            logger.info(
                "[gpu delta activation] %s",
                gpu_delta_publication.canonical_json(
                    {
                        "base_version": publication["base_version"],
                        "target_version": publication["target_version"],
                        "weight_version": weight_version,
                        "resumed_engine_ids": result["succeeded_engine_ids"],
                        "incarnations": incarnations,
                    }
                ).decode(),
            )
            metrics = gpu_delta_metrics.activation_metrics(result) if result["resumed_receipts"] else {}
            return metrics, self._active_engine_ids()

        joined = time.monotonic()
        activation, active = _on_root(settle)
        self._activation_join_s = time.monotonic() - joined
        if fresh:
            _collective_check(error, "base-relative compression")
            descriptor = self._recovery_descriptor()

            def recover():
                return (
                    async_utils.run(self._update_restarted_engines(descriptor, fresh, weight_version)),
                    self._active_engine_ids(),
                )

            recovery_metrics, active = _on_root(recover)
            activation.update(recovery_metrics)
        self._commit_activation(publication, activation, active)

    def _commit_activation(self, publication, activation, active=None):
        self._commit_baseline(active=active)
        counts = publication["summary_counts"]
        wire, changed, total = (counts[key] for key in ("wire_bytes", "changed_bytes", "canonical_bytes"))
        elapsed = time.monotonic() - self._started
        self.update_weight_metrics = {
            **publication["producer_summary_metrics"],
            **activation,
            **{f"perf/gpu_delta/payload_{key}": value for key, value in counts.items() if key != "wire_bytes"},
            "perf/update_weights_density": changed / max(total, 1),
            "perf/update_weights_wire_bytes": wire,
            "perf/update_weights_gpu_delta_s": elapsed,
            "perf/gpu_delta/recovery_owner_encode_s": self._recovery_encode_s,
            "perf/gpu_delta/activation_join_s": self._activation_join_s,
        }

    def after_engines_resumed(self):
        self.update_weight_metrics.update(
            {
                "perf/gpu_delta/trainer_logging_rank": dist.get_rank(),
                "perf/gpu_delta/trainer_logging_rank_blocked_s": time.monotonic() - self._started,
            }
        )


def _gather_on_root(value):
    gathered = [None] * dist.get_world_size() if dist.get_rank() == 0 else None
    dist.gather_object(value, gathered, dst=0, group=get_gloo_group())
    return gathered


def _gather_all(value):
    gathered = [None] * dist.get_world_size()
    dist.all_gather_object(gathered, value, group=get_gloo_group())
    return gathered


def _collective_check(error, phase):
    errors = _gather_all(None if error is None else f"{type(error).__name__}: {error}")
    for rank, message in enumerate(errors):
        if message is not None:
            raise RuntimeError(f"GPU-delta {phase} failed on rank {rank}: {message}") from error


@contextmanager
def _collective_phase(phase):
    """Report a rank-local failure to all peers before any rank advances."""
    error = None
    try:
        yield
    except Exception as caught:
        error = caught
    _collective_check(error, phase)


def _on_root(action, broadcast_value=True):
    result = [None]
    if dist.get_rank() == 0:
        try:
            value = action()
            result[0] = {"value": value if broadcast_value else None}
        except Exception as error:
            result[0] = {"error": f"{type(error).__name__}: {error}"}
    dist.broadcast_object_list(result, src=0, group=get_gloo_group())
    if "error" in result[0]:
        raise RuntimeError(result[0]["error"])
    return result[0]["value"]
