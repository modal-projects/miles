"""LoRA weight transfer through versioned adapter directories that engines read while serving."""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import threading
import time
from argparse import Namespace
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path

import safetensors.torch
import torch
import torch.distributed as dist

from miles.backends.sglang_utils.arguments import sglang_attention_dp_enabled
from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.parallel import ParallelState
from miles.backends.training_utils.weight_update.hf_weight_iterator import WeightUpdatePlacement
from miles.backends.training_utils.weight_update.protocol import WeightTransferProtocol
from miles.backends.training_utils.weight_update.rollout_cell_updater import create_rollout_cell_updaters
from miles.utils import async_utils
from miles.utils.args.custom_view import compute_custom_function_config
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.function_registry import load_function
from miles.utils.lora.utils import LORA_ADAPTER_NAME, build_lora_config

logger = logging.getLogger(__name__)


class UpdateWeightFromDiskLora(WeightTransferProtocol):
    """``--update-weight-transfer-mode disk-lora``: each version is the whole adapter, one PEFT directory."""

    required_placement = WeightUpdatePlacement(gather_pp=False)
    supports_lora = True
    use_weight_update_session = False

    def __init__(self, args: Namespace) -> None:
        super().__init__(args)
        self.group_name = "miles-disk-lora"
        self._lora_config = build_lora_config(args, target_modules=args.lora_adapter_targets)
        self._post_write_hook: Callable | None = None
        if args.custom_update_weight_post_write_path:
            self._post_write_hook = load_function(args.custom_update_weight_post_write_path)
        sglang_base = args.sglang.base_args
        self._pinned = sglang_attention_dp_enabled(
            attn_dp_size=sglang_base.get("attn_dp_size", 1),
        )
        self._run_tag: str | None = None
        self._stage_index = 0
        self._stage_ranks = 1
        self._stage_bytes: list[int] = [0]
        self._tensors: dict[str, torch.Tensor] = {}
        self._needs_cuda_sync = False
        self._prune_queue: queue.Queue[int] | None = None
        self._prune_thread: threading.Thread | None = None

    def connect(
        self,
        rollout_engines: Sequence[SGLangApiClient],
        engine_gpu_counts: Sequence[int] | None,
        engine_gpu_offsets: Sequence[int] | None,
        engine_cell_ids: Sequence[str],
        parallel_state: ParallelState,
        placement: WeightUpdatePlacement,
        selector: str,
    ) -> None:
        assert not placement.gather_pp, "disk-lora writes each pipeline stage's adapter tensors where they are"
        self.rollout_engines = rollout_engines
        self.cell_updaters_of_cell_id = create_rollout_cell_updaters(self.args, rollout_engines, engine_cell_ids)
        self.is_sender = True
        if self._run_tag is None:
            pp_ranks = [None] * dist.get_world_size()
            dist.all_gather_object(pp_ranks, parallel_state.pp.rank, group=get_gloo_group())
            stage = [rank for rank, pp_rank in enumerate(pp_ranks) if pp_rank == parallel_state.pp.rank]
            self._stage_index, self._stage_ranks = stage.index(dist.get_rank()), len(stage)
            tag = [time.strftime("%Y%m%d-%H%M%S")]
            dist.broadcast_object_list(tag, src=0, group=get_gloo_group())
            self._run_tag = tag[0]

    def begin_sync(
        self,
        weight_version: int,
        iter_buckets: Callable[..., Iterator[list[tuple[str, torch.Tensor]]]],
    ) -> bool:
        self._stage_bytes = [0] * self._stage_ranks
        self._tensors.clear()
        self._needs_cuda_sync = False
        return True

    def send_bucket(self, bucket: list[tuple[str, torch.Tensor]]) -> None:
        # Every rank in the PP stage sees the same tensor stream; greedily assign each
        # tensor to the least-loaded stage rank so per-rank safetensors files stay byte-balanced.
        for name, tensor in bucket:
            owner = min(range(self._stage_ranks), key=self._stage_bytes.__getitem__)
            self._stage_bytes[owner] += tensor.numel() * tensor.element_size()
            if owner == self._stage_index:
                _, hf_key = name.split(":", 1)
                self._tensors[hf_key] = self._stage_to_cpu(tensor)

    def _stage_to_cpu(self, tensor: torch.Tensor) -> torch.Tensor:
        if not tensor.is_cuda:
            return tensor.detach().clone()
        try:
            cpu_tensor = torch.empty(tensor.shape, dtype=tensor.dtype, pin_memory=True)
        except RuntimeError:
            cpu_tensor = torch.empty(tensor.shape, dtype=tensor.dtype)
        cpu_tensor.copy_(tensor.detach(), non_blocking=True)
        self._needs_cuda_sync = True
        return cpu_tensor

    def finalize(self, weight_version: int) -> None:
        if self._needs_cuda_sync:
            torch.cuda.current_stream().synchronize()
            self._needs_cuda_sync = False
        version_dir = os.path.join(self.args.update_weight_disk_dir, self._version_name(weight_version))
        tensors, self._tensors = self._tensors, {}
        os.makedirs(version_dir, exist_ok=True)
        # Serialize in memory and write once so network filesystems avoid per-tensor write calls.
        if tensors:
            path = Path(version_dir, f"adapter_model-{dist.get_rank():05d}.safetensors")
            path.write_bytes(safetensors.torch.save(tensors))
            os.chmod(path, 0o644)
        dist.barrier(group=get_gloo_group())
        if dist.get_rank() == 0:
            config = Path(version_dir, "adapter_config.json")
            config.write_text(json.dumps(self._lora_config, indent=2))
            os.chmod(config, 0o644)
            os.chmod(version_dir, 0o755)
        # Run on every rank so each node publishes its own files before engines read.
        if self._post_write_hook is not None:
            fn_args = compute_custom_function_config(self.args, self.args.custom_update_weight_post_write_path)
            self._post_write_hook(fn_args, version_dir, list(self.rollout_engines))
        dist.barrier(group=get_gloo_group())
        if self.args.rollout_external_url is not None:
            self.publication = {
                "kind": "lora",
                "lora_name": LORA_ADAPTER_NAME,
                "path": self._version_name(weight_version),
            }
        if dist.get_rank() != 0:
            return
        if self.args.rollout_external_url is None:
            self._update_engines(version_dir, weight_version)
        self._schedule_prune(weight_version)

    def _version_name(self, weight_version: int) -> str:
        return f"{LORA_ADAPTER_NAME}_{self._run_tag}_v{weight_version}"

    def _update_engines(self, version_dir: str, weight_version: int) -> None:
        async_utils.wait_futures(
            [
                updater.submit_client_call(
                    "update_lora_adapter",
                    lora_name=LORA_ADAPTER_NAME,
                    lora_path=version_dir,
                    weight_version=str(weight_version),
                    pause_mode=self.args.pause_generation_mode,
                    pinned=self._pinned,
                )
                for updater in self.cell_updaters_of_cell_id.values()
            ]
        )

    def _schedule_prune(self, weight_version: int) -> None:
        if self._prune_queue is None:
            self._prune_queue = queue.Queue()
            self._prune_thread = threading.Thread(
                target=self._prune_worker,
                name="disk-lora-prune",
                daemon=True,
            )
            self._prune_thread.start()
        self._prune_queue.put(weight_version)

    def _prune_worker(self) -> None:
        assert self._prune_queue is not None
        while True:
            latest_version = self._prune_queue.get()
            drained = 0
            try:
                while True:
                    latest_version = max(latest_version, self._prune_queue.get_nowait())
                    drained += 1
            except queue.Empty:
                pass
            try:
                self._prune_old_versions(latest_version)
            except Exception:
                logger.warning("Failed to prune old disk-lora versions", exc_info=True)
            finally:
                for _ in range(drained + 1):
                    self._prune_queue.task_done()

    def wait_for_prune(self) -> None:
        if self._prune_queue is not None:
            self._prune_queue.join()

    def _prune_old_versions(self, latest_version: int | None = None) -> None:
        prefix = f"{LORA_ADAPTER_NAME}_{self._run_tag}_v"
        root = self.args.update_weight_disk_dir
        versions = sorted(int(name.removeprefix(prefix)) for name in os.listdir(root) if name.startswith(prefix))
        if latest_version is not None:
            versions = [version for version in versions if version <= latest_version]
        for version in versions[: -self.args.disk_lora_keep_versions]:
            shutil.rmtree(os.path.join(root, f"{prefix}{version}"), ignore_errors=True)
