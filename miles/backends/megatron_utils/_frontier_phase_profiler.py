"""Zero-sync CUDA-event phase timers, 2-window microbatch-scoped Kineto profiler, and Multi-LoRA slot signal probe.

Env-gated so default Miles runs incur zero overhead:
- FRONTIER_PHASE_TIMERS=1: records CUDA events for fwd+bwd, finalize_grads, grad_norm,
  optim_step, and per-microbatch intervals; emits one JSON line at end of step.
- FRONTIER_SCOPED_KINETO=1: captures Window 1 (K synchronized middle microbatches with
  W warmup microbatches) and Window 2 (finalize_grads + grad_norm + optim_step) on the
  selected rollout step and ranks, writing raw JSON to local /tmp during the step and
  gzip-archiving to FRONTIER_KINETO_DIR after the step completes.
- FRONTIER_SIGNAL_PROBE_DIR=<dir>: captures real per-slot gradient CountSketches and exact
  L2 norms in Multi-LoRA (writing `multi_lora_slots_rank{r}.json.gz`) alongside Frontier's
  `FrontierSignalProbe` when `frontier.training.signal_probe` is importable.
"""

from __future__ import annotations

import array
import base64
import gzip
import hashlib
import json
import logging
import math
import os
import re
import resource
import shutil
import statistics
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_ACTIVE_TRACKER: FrontierStepPhaseTracker | None = None
_ACTIVE_SLOT_RECORDER: MultiLoRASlotSignalRecorder | None = None
_SKETCH_DIM = 4096
_INIT_ADAPTER_CACHE: dict[tuple[str, int], dict[str, torch.Tensor]] = {}
_EMITTED_MANIFEST_KEYS: set[tuple[int, str, str]] = set()

_HF_LAYER_PREFIX_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.*)$")
_MEGATRON_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.+)$")
_SLOT_ADAPTER_RE = re.compile(
    r"^(?P<block>.+?)\.(?P<adapter_attr>lora_[A-Za-z0-9_]+_adapter)(?:\.adapters\.(?P<slot>\d+))?\.(?P<param>[A-Za-z0-9_]+)_(?P<ab>[AB])$"
)
_EXPERT_BRANCH_TO_HF = {
    "w1": "gate_proj",
    "w3": "up_proj",
    "w2": "down_proj",
}
_GDN_PREFIX_TO_HF = {
    "q": "in_proj_q",
    "k": "in_proj_k",
    "v": "in_proj_v",
    "z": "in_proj_z",
    "b": "in_proj_b",
    "a": "in_proj_a",
    "o": "out_proj",
}
_ATTN_PREFIX_TO_HF = {
    "q": "q_proj",
    "k": "k_proj",
    "v": "v_proj",
    "o": "o_proj",
}
_MLP_PREFIX_TO_HF = {
    "gate": "gate_proj",
    "up": "up_proj",
    "down": "down_proj",
    "fc1": "gate_up_proj",
    "fc2": "down_proj",
}


def get_active_tracker() -> FrontierStepPhaseTracker | None:
    return _ACTIVE_TRACKER


def _parse_rank_filter(raw: str) -> set[int] | None:
    raw = raw.strip()
    if not raw:
        return None
    ranks: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            ranks.add(int(part))
    return ranks


def _current_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _host_rss_gib() -> float:
    # ru_maxrss is KiB on Linux.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def _gzip_move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    os.replace(tmp_gz, dst)
    src.unlink(missing_ok=True)


def _encode_float64_array(tensor: torch.Tensor) -> str:
    arr = array.array("d", tensor.detach().cpu().reshape(-1).tolist())
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _param_seed64(param_key: str) -> int:
    digest = hashlib.blake2b(param_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _count_sketch_add_(
    sketch: torch.Tensor,
    tensor: torch.Tensor,
    *,
    param_key: str,
    global_offset: int = 0,
) -> float:
    """Accumulate `tensor` into 1D float64 CountSketch `sketch` in O(n) and return exact ||t||_2^2.

    Matches `frontier.training.signal_probe.count_sketch_add_` bit-for-bit so polarization-identity
    cosine / SQNR comparisons work identically across runs and devices.
    """
    flat = tensor.detach().reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    dim = int(sketch.numel())
    mask = dim - 1
    assert dim > 0 and (dim & mask) == 0, "SKETCH_DIM must be a power of 2"

    seed = _param_seed64(param_key)
    norm_sq = 0.0
    chunk = 4 * 1024 * 1024
    c1 = 0x517CC1B727220A95
    c2 = 0x2545F4914F6CDD1D
    seed_i64 = (seed & 0x7FFFFFFFFFFFFFFF) ^ 0x13579BDF2468ACE0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        vals = flat[start:end].to(dtype=torch.float64)
        norm_sq += float(torch.dot(vals, vals).item())
        idx = torch.arange(global_offset + start, global_offset + end, device=vals.device, dtype=torch.int64)
        h = (idx ^ seed_i64) * c1
        h = h ^ (h >> 29)
        h = h * c2
        h = h ^ (h >> 32)
        buckets = h & mask
        signs = (((h >> 16) & 1).to(dtype=torch.float64) * 2.0) - 1.0
        sketch.scatter_add_(0, buckets, vals * signs)
    return norm_sq


def _classify_param_bucket(name: str) -> str:
    low = name.lower()
    if any(k in low for k in ("embedding", "word_embeddings", "output_layer", "lm_head")):
        return "embed_lm_head"
    if "router" in low or ".mlp.gate." in low or "|mlp.gate|" in low:
        return "moe_router"
    if "shared_expert" in low:
        return "shared_experts"
    if "experts" in low:
        return "routed_experts"
    if "linear_attn" in low or "gdn" in low or "kda" in low:
        return "gdn_proj"
    if any(
        k in low
        for k in (
            "self_attn",
            "self_attention",
            "linear_qkv",
            "linear_proj",
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
        )
    ):
        return "attn_qkv_out"
    if any(
        k in low
        for k in (
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
            "mlp.gate_up_proj",
            "mlp.linear_fc1",
            "mlp.linear_fc2",
        )
    ):
        return "dense_mlp"
    return "other"


def _read_parallel_coords() -> dict[str, int]:
    coords = {
        "dp_rank": 0,
        "edp_rank": 0,
        "tp_rank": 0,
        "tp_size": 1,
        "cp_rank": 0,
        "pp_rank": 0,
        "ep_rank": 0,
        "ep_size": 1,
        "etp_rank": 0,
    }
    try:
        from megatron.core import mpu

        coords["dp_rank"] = mpu.get_data_parallel_rank(with_context_parallel=False)
        coords["cp_rank"] = mpu.get_context_parallel_rank()
        coords["tp_rank"] = mpu.get_tensor_model_parallel_rank()
        coords["tp_size"] = mpu.get_tensor_model_parallel_world_size()
        coords["pp_rank"] = mpu.get_pipeline_model_parallel_rank()
        coords["ep_rank"] = mpu.get_expert_model_parallel_rank()
        coords["ep_size"] = mpu.get_expert_model_parallel_world_size()
        coords["edp_rank"] = mpu.get_expert_data_parallel_rank()
        coords["etp_rank"] = mpu.get_expert_tensor_parallel_rank()
    except Exception:  # noqa: BLE001
        pass
    return coords


def _parse_hf_block_prefix(hf_prefix: str) -> tuple[int | None, str]:
    """Parse an adapter's ``hf_prefix`` into ``(layer_idx, block_path)``."""
    cleaned = hf_prefix.rstrip(".")
    match = _HF_LAYER_PREFIX_RE.search(cleaned)
    if match:
        return int(match.group(1)), match.group(2).rstrip(".")
    return None, cleaned


def canonical_adapter_key(
    name: str,
    param: torch.nn.Parameter | None = None,
    slot_id: int = 0,
    *,
    expert_idx: int | None = None,
) -> str:
    """Map a Miles Native Multi-LoRA parameter name to an engine-agnostic canonical key.

    Format:
    - Dense / Attention / GDN / Shared Expert: ``slot{slot}|L{layer}|{hf_proj}|{lora_A|lora_B}``
    - Routed Expert shared-outer (2D): ``slot{slot}|L{layer}|mlp.experts.{proj}|shared_outer|{lora_A|lora_B}``
    - Routed Expert per-expert (2D slice): ``slot{slot}|L{layer}|mlp.experts.{proj}|E{e}|{lora_A|lora_B}``
    - Unembedding: ``slot{slot}|lm_head|{lora_A|lora_B}``
    """
    if name.startswith(f"slot{slot_id}|") and name.count("|") >= 2:
        return name

    # Check if the parameter already carries a global HF draw key (exact under PP > 1).
    draw = (
        getattr(param, "lora_draw", None) if param is not None else None
    )  # config-access-exempt: Native LoRA A parameters carry LoRADraw metadata
    draw_key = (
        getattr(draw, "key", None) if draw is not None else None
    )  # config-access-exempt: LoRADraw.key holds canonical HF projection path

    # Strip Megatron DDP / Float16Module wrappers (e.g. module.module.decoder...).
    stripped = name
    for prefix in ("module.",):
        while stripped.startswith(prefix):
            stripped = stripped[len(prefix) :]

    # Output head (lm_head).
    if "lora_lm_head_adapter" in stripped or stripped.endswith((".head_A", ".head_B")):
        factor = "lora_A" if stripped.endswith("_A") else "lora_B"
        return f"slot{slot_id}|lm_head|{factor}"

    layer_match = _MEGATRON_LAYER_RE.search(stripped)
    if layer_match:
        layer_idx = int(layer_match.group(1))
        rest = layer_match.group(2)
        if isinstance(draw_key, str):
            draw_layer, _ = _parse_hf_block_prefix(draw_key)
            if draw_layer is not None:
                layer_idx = draw_layer
        m = _SLOT_ADAPTER_RE.match(rest)
        if m:
            block = m.group("block")
            param_prefix = m.group("param")
            factor = f"lora_{m.group('ab')}"
            if block.endswith("mlp.experts"):
                proj = _EXPERT_BRANCH_TO_HF.get(param_prefix, param_prefix)
                if param is not None and param.ndim == 2:
                    return f"slot{slot_id}|L{layer_idx}|mlp.experts.{proj}|shared_outer|{factor}"
                if expert_idx is not None:
                    return f"slot{slot_id}|L{layer_idx}|mlp.experts.{proj}|E{expert_idx}|{factor}"
                return f"slot{slot_id}|L{layer_idx}|mlp.experts.{proj}|{factor}"
            if block.endswith("mlp.shared_experts") or block.endswith("mlp.shared_expert"):
                proj = _MLP_PREFIX_TO_HF.get(param_prefix, param_prefix)
                return f"slot{slot_id}|L{layer_idx}|mlp.shared_expert.{proj}|{factor}"
            if block == "mlp":
                proj = _MLP_PREFIX_TO_HF.get(param_prefix, param_prefix)
                return f"slot{slot_id}|L{layer_idx}|mlp.{proj}|{factor}"
            if block.endswith("linear_attn"):
                proj = _GDN_PREFIX_TO_HF.get(param_prefix, param_prefix)
                return f"slot{slot_id}|L{layer_idx}|linear_attn.{proj}|{factor}"
            if block.endswith("self_attention") or block.endswith("self_attn"):
                proj = _ATTN_PREFIX_TO_HF.get(param_prefix, param_prefix)
                return f"slot{slot_id}|L{layer_idx}|self_attn.{proj}|{factor}"

    # Fallback: preserve slot prefix for synthetic/toy test parameters.
    return f"slot{slot_id}|{name}"


@dataclass(frozen=True)
class CanonicalParamEntry:
    """Metadata mapping one local Miles LoRA parameter to its engine-agnostic canonical tensor key(s)."""

    slot: int
    param: torch.nn.Parameter
    megatron_name: str
    layer_idx: int | None
    hf_proj: str
    factor: str  # "lora_A" or "lora_B"
    is_expert: bool
    is_shared_outer: bool
    first_expert: int
    num_local_experts: int
    num_global_experts: int
    tp_shard_dim: int | None
    tp_rank: int
    tp_size: int
    ep_rank: int
    ep_size: int

    @property
    def slot0_schema_key(self) -> str:
        if self.layer_idx is None:
            return f"{self.hf_proj}|{self.factor}"
        if self.is_expert:
            if self.is_shared_outer:
                return f"L{self.layer_idx}|{self.hf_proj}|shared_outer|{self.factor}"
            return f"L{self.layer_idx}|{self.hf_proj}|E[0..{self.num_global_experts - 1}]|{self.factor}"
        return f"L{self.layer_idx}|{self.hf_proj}|{self.factor}"

    @property
    def global_shape(self) -> list[int]:
        if self.is_expert and not self.is_shared_outer:
            return [self.num_global_experts, *self.param.shape[1:]]
        shape = list(self.param.shape)
        if self.tp_shard_dim is not None and self.tp_size > 1:
            shape[self.tp_shard_dim] *= self.tp_size
        return shape

    def canonical_key(self, *, expert_idx: int | None = None) -> str:
        if self.layer_idx is None:
            return f"slot{self.slot}|{self.hf_proj}|{self.factor}"
        if self.is_expert:
            if self.is_shared_outer:
                return f"slot{self.slot}|L{self.layer_idx}|{self.hf_proj}|shared_outer|{self.factor}"
            assert expert_idx is not None
            return f"slot{self.slot}|L{self.layer_idx}|{self.hf_proj}|E{expert_idx}|{self.factor}"
        return f"slot{self.slot}|L{self.layer_idx}|{self.hf_proj}|{self.factor}"

    def iter_logical_slices(self, tensor: torch.Tensor) -> Iterator[tuple[str, torch.Tensor, int]]:
        """Yield ``(canonical_key, slice_tensor, global_offset)`` chunks for EP/TP-invariant CountSketch."""
        if self.is_expert and not self.is_shared_outer:
            for local_idx in range(self.num_local_experts):
                e = self.first_expert + local_idx
                yield self.canonical_key(expert_idx=e), tensor[local_idx], 0
            return
        key = self.canonical_key()
        if self.tp_shard_dim is None or self.tp_size <= 1:
            yield key, tensor, 0
            return
        if self.tp_shard_dim == 0:
            yield key, tensor, self.tp_rank * tensor.numel()
            return
        # Row-parallel A [r, in_local] sharded on dim 1: each row sits at row_i * in_full + tp_rank * in_local.
        in_local = tensor.shape[1]
        in_full = in_local * self.tp_size
        col_offset = self.tp_rank * in_local
        for row_idx in range(tensor.shape[0]):
            yield key, tensor[row_idx], row_idx * in_full + col_offset


def _iter_native_adapter_entries(
    adapter: torch.nn.Module,
    *,
    slot: int,
    param_names: dict[int, str],
    coords: dict[str, int],
) -> Iterator[CanonicalParamEntry]:
    from miles.backends.megatron_utils.lora.native.modules.lm_head import LoRAOutputHead
    from miles.backends.megatron_utils.lora.native.modules.moe import (
        LoRAGroupedFC1,
        LoRAGroupedFC2,
        LoRAPerExpertLinear,
    )
    from miles.backends.megatron_utils.lora.native.spec.base import ShardLayout

    tp_size = adapter.context.tp_size
    tp_rank = adapter.tp_rank
    ep_rank = coords["ep_rank"]
    ep_size = coords["ep_size"]

    if isinstance(adapter, LoRAOutputHead):
        for attr, factor, shard_dim in (("head_A", "lora_A", None), ("head_B", "lora_B", 0)):
            param = getattr(adapter, attr)  # config-access-exempt: LoRAOutputHead registers head_A/head_B
            yield CanonicalParamEntry(
                slot=slot,
                param=param,
                megatron_name=param_names.get(id(param), attr),
                layer_idx=None,
                hf_proj="lm_head",
                factor=factor,
                is_expert=False,
                is_shared_outer=False,
                first_expert=0,
                num_local_experts=0,
                num_global_experts=0,
                tp_shard_dim=shard_dim if tp_size > 1 else None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )
        return

    layer_idx, block = _parse_hf_block_prefix(adapter.hf_prefix)

    if isinstance(adapter, LoRAGroupedFC1):
        for leaf, a_param, b_param in adapter.factors():
            hf_proj = f"{block}.{leaf}" if block else leaf
            is_ep = ep_size > 1 and not getattr(
                a_param, "allreduce", True
            )  # config-access-exempt: Megatron DDP marks EP expert params allreduce=False
            eff_ep_size = ep_size if is_ep else 1
            eff_ep_rank = ep_rank if is_ep else 0
            num_local = int(b_param.shape[0])
            num_global = num_local * eff_ep_size
            first_expert = eff_ep_rank * num_local
            yield CanonicalParamEntry(
                slot=slot,
                param=a_param,
                megatron_name=param_names.get(id(a_param), f"{hf_proj}.lora_A"),
                layer_idx=layer_idx,
                hf_proj=hf_proj,
                factor="lora_A",
                is_expert=True,
                is_shared_outer=bool(adapter.shared_outer),
                first_expert=0 if adapter.shared_outer else first_expert,
                num_local_experts=0 if adapter.shared_outer else num_local,
                num_global_experts=0 if adapter.shared_outer else num_global,
                tp_shard_dim=None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=eff_ep_rank,
                ep_size=eff_ep_size,
            )
            yield CanonicalParamEntry(
                slot=slot,
                param=b_param,
                megatron_name=param_names.get(id(b_param), f"{hf_proj}.lora_B"),
                layer_idx=layer_idx,
                hf_proj=hf_proj,
                factor="lora_B",
                is_expert=True,
                is_shared_outer=False,
                first_expert=first_expert,
                num_local_experts=num_local,
                num_global_experts=num_global,
                tp_shard_dim=None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=eff_ep_rank,
                ep_size=eff_ep_size,
            )
        return

    if isinstance(adapter, LoRAGroupedFC2):
        hf_proj = f"{block}.{adapter.hf_leaf}" if block else adapter.hf_leaf
        a_param, b_param = adapter.w2_A, adapter.w2_B
        is_ep = ep_size > 1 and not getattr(
            a_param, "allreduce", True
        )  # config-access-exempt: Megatron DDP marks EP expert params allreduce=False
        eff_ep_size = ep_size if is_ep else 1
        eff_ep_rank = ep_rank if is_ep else 0
        num_local = int(a_param.shape[0])
        num_global = num_local * eff_ep_size
        first_expert = eff_ep_rank * num_local
        yield CanonicalParamEntry(
            slot=slot,
            param=a_param,
            megatron_name=param_names.get(id(a_param), f"{hf_proj}.lora_A"),
            layer_idx=layer_idx,
            hf_proj=hf_proj,
            factor="lora_A",
            is_expert=True,
            is_shared_outer=False,
            first_expert=first_expert,
            num_local_experts=num_local,
            num_global_experts=num_global,
            tp_shard_dim=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=eff_ep_rank,
            ep_size=eff_ep_size,
        )
        yield CanonicalParamEntry(
            slot=slot,
            param=b_param,
            megatron_name=param_names.get(id(b_param), f"{hf_proj}.lora_B"),
            layer_idx=layer_idx,
            hf_proj=hf_proj,
            factor="lora_B",
            is_expert=True,
            is_shared_outer=bool(adapter.shared_outer),
            first_expert=0 if adapter.shared_outer else first_expert,
            num_local_experts=0 if adapter.shared_outer else num_local,
            num_global_experts=0 if adapter.shared_outer else num_global,
            tp_shard_dim=None,
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=eff_ep_rank,
            ep_size=eff_ep_size,
        )
        return

    if isinstance(adapter, LoRAPerExpertLinear):
        hf_proj = f"{block}.{adapter.hf_leaf}" if block else adapter.hf_leaf
        a_param, b_param = adapter.lora_A, adapter.lora_B
        is_ep = ep_size > 1 and not getattr(
            a_param, "allreduce", True
        )  # config-access-exempt: Megatron DDP marks EP expert params allreduce=False
        eff_ep_size = ep_size if is_ep else 1
        eff_ep_rank = ep_rank if is_ep else 0
        num_local = int(a_param.shape[0])
        num_global = num_local * eff_ep_size
        first_expert = eff_ep_rank * num_local
        for param, factor in ((a_param, "lora_A"), (b_param, "lora_B")):
            yield CanonicalParamEntry(
                slot=slot,
                param=param,
                megatron_name=param_names.get(id(param), f"{hf_proj}.{factor}"),
                layer_idx=layer_idx,
                hf_proj=hf_proj,
                factor=factor,
                is_expert=True,
                is_shared_outer=False,
                first_expert=first_expert,
                num_local_experts=num_local,
                num_global_experts=num_global,
                tp_shard_dim=None,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=eff_ep_rank,
                ep_size=eff_ep_size,
            )
        return

    for projection in adapter.projection_specs:
        hf_proj = f"{block}.{projection.hf_leaf}" if block else projection.hf_leaf
        a_param = getattr(
            adapter, f"{projection.param_prefix}_A"
        )  # config-access-exempt: ProjectionSpec selects registered A parameter
        b_param = getattr(
            adapter, f"{projection.param_prefix}_B"
        )  # config-access-exempt: ProjectionSpec selects registered B parameter
        a_shard = 1 if (projection.layout == ShardLayout.ROW and tp_size > 1) else None
        b_shard = 0 if (projection.layout == ShardLayout.COLUMN and tp_size > 1) else None
        for param, factor, shard_dim in ((a_param, "lora_A", a_shard), (b_param, "lora_B", b_shard)):
            yield CanonicalParamEntry(
                slot=slot,
                param=param,
                megatron_name=param_names.get(id(param), f"{hf_proj}.{factor}"),
                layer_idx=layer_idx,
                hf_proj=hf_proj,
                factor=factor,
                is_expert=False,
                is_shared_outer=False,
                first_expert=0,
                num_local_experts=0,
                num_global_experts=0,
                tp_shard_dim=shard_dim,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=ep_rank,
                ep_size=ep_size,
            )


def collect_canonical_adapter_entries(
    model_chunks: Sequence[torch.nn.Module],
    *,
    slots: Sequence[int] | None = None,
    coords: dict[str, int] | None = None,
) -> list[CanonicalParamEntry]:
    """Enumerate all Native LoRA parameters in ``model_chunks`` with engine-agnostic canonical metadata."""
    from miles.backends.megatron_utils.lora.native.modules.linear import (
        iter_adapters,
        iter_multi_lora_adapters,
    )

    coords = coords if coords is not None else _read_parallel_coords()
    param_names: dict[int, str] = {}
    for chunk in model_chunks:
        for name, param in chunk.named_parameters():
            param_names[id(param)] = name

    multi_adapters = list(iter_multi_lora_adapters(model_chunks))
    entries: list[CanonicalParamEntry] = []
    if multi_adapters:
        slot_filter = set(slots) if slots is not None else None
        for multi_adapter in multi_adapters:
            for slot_id, adapter in enumerate(multi_adapter.adapters):
                if slot_filter is not None and slot_id not in slot_filter:
                    continue
                entries.extend(_iter_native_adapter_entries(adapter, slot=slot_id, param_names=param_names, coords=coords))
    else:
        if slots is not None and 0 not in slots:
            return []
        for adapter in iter_adapters(model_chunks):
            entries.extend(_iter_native_adapter_entries(adapter, slot=0, param_names=param_names, coords=coords))
    return entries


def _should_record_entry(entry: CanonicalParamEntry, coords: dict[str, int]) -> bool:
    """Return True iff this rank owns a non-duplicate logical slice of ``entry``."""
    if entry.is_expert:
        if entry.is_shared_outer:
            if getattr(
                entry.param, "shared", False
            ):  # config-access-exempt: Megatron DDP marks EP-replicated shared-outer factors with .shared
                return False
            return coords["edp_rank"] == 0 and coords["ep_rank"] == 0 and coords["etp_rank"] == 0
        return coords["edp_rank"] == 0 and coords["etp_rank"] == 0
    if coords["dp_rank"] != 0 or coords["cp_rank"] != 0:
        return False
    return entry.tp_shard_dim is not None or coords["tp_rank"] == 0


def _gather_full_tp_tensor(tensor: torch.Tensor, entry: CanonicalParamEntry) -> torch.Tensor:
    """Materialize the unsharded 2D tensor when ``entry`` is TP-sharded across ``tp_group``."""
    if entry.tp_shard_dim is None or entry.tp_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return tensor
    from megatron.core import mpu

    tp_group = mpu.get_tensor_model_parallel_group()
    gathered = [torch.empty_like(tensor) for _ in range(entry.tp_size)]
    dist.all_gather(gathered, tensor.contiguous(), group=tp_group)
    return torch.cat(gathered, dim=entry.tp_shard_dim)


def _tensor_fp32_sha256(tensor: torch.Tensor) -> str:
    arr = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _load_init_adapter_dict(path: Path) -> dict[str, torch.Tensor]:
    stat = path.stat()
    cache_key = (str(path), stat.st_mtime_ns)
    cached = _INIT_ADAPTER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    raw = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(raw, dict) and "tensors" in raw and isinstance(raw["tensors"], dict):
        tensors = raw["tensors"]
    elif isinstance(raw, dict):
        tensors = raw
    else:
        raise ValueError(f"[frontier-init-adapter] Expected dict[str, Tensor] in {path}, got {type(raw).__name__}")
    _INIT_ADAPTER_CACHE.clear()
    _INIT_ADAPTER_CACHE[cache_key] = tensors
    return tensors


def _parse_deterministic_init_spec(spec: str) -> tuple[int, float] | None:
    if not spec.startswith("deterministic:"):
        return None
    parts = spec.split(":")
    if len(parts) < 2 or not parts[1]:
        raise ValueError(f"[frontier-init-adapter] Invalid deterministic init spec: {spec!r}")
    seed = int(parts[1])
    b_scale = 0.0
    for part in parts[2:]:
        if not part:
            continue
        if part.startswith("b_scale="):
            b_scale = float(part.split("=", 1)[1])
        else:
            raise ValueError(f"[frontier-init-adapter] Unknown option {part!r} in deterministic init spec {spec!r}")
    return seed, b_scale


def _make_deterministic_canonical_tensor(
    canonical_key: str,
    shape: tuple[int, ...],
    *,
    factor: str,
    seed: int,
    b_scale: float,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    if factor == "lora_B" and b_scale == 0.0:
        return torch.zeros(shape, dtype=dtype, device=device)
    digest = hashlib.blake2b(f"{seed}|{canonical_key}".encode("utf-8"), digest_size=8).digest()
    key_seed = int.from_bytes(digest, "little", signed=False) & ((1 << 63) - 1)
    gen = torch.Generator(device="cpu").manual_seed(key_seed)
    scale = (1.0 if factor == "lora_A" else b_scale) / math.sqrt(max(1, int(shape[-1])))
    t = torch.empty(shape, dtype=torch.float32, device="cpu").uniform_(-scale, scale, generator=gen)
    return t.to(dtype=torch.bfloat16).to(dtype=dtype, device=device)


def load_canonical_init_adapter(
    model_chunks: Sequence[torch.nn.Module],
    path: str | Path,
    *,
    slots: Sequence[int] | None = None,
    coords: dict[str, int] | None = None,
) -> int:
    """Load canonical initial tensors into matching LoRA parameters.

    ``path`` may be either:
    - ``"deterministic:<seed>[:b_scale=<float>]"``: generates bit-identical BF16-quantized tensors
      from blake2b-seeded CPU RNG per canonical key (zero disk/network transfer, matches Loom bit-for-bit).
    - A ``.pt`` file path containing ``dict[canonical_key, Tensor]`` (or ``{"tensors": dict}``).

    Validates every required key and shape atomically before mutating any parameter. Raises
    ``KeyError`` / ``ValueError`` loudly if any trainable adapter parameter is missing or mismatched.
    """
    spec_str = str(path)
    det_spec = _parse_deterministic_init_spec(spec_str)
    entries = collect_canonical_adapter_entries(model_chunks, slots=slots, coords=coords)
    if not entries:
        raise RuntimeError(
            f"[frontier-init-adapter] No Native LoRA parameters found for slots={slots} while loading {spec_str}"
        )

    if det_spec is not None:
        seed, b_scale = det_spec
        loaded_count = 0
        with torch.no_grad():
            for entry in entries:
                param = entry.param
                if entry.is_expert and not entry.is_shared_outer:
                    slice_shape = tuple(param.shape[1:])
                    for local_idx in range(entry.num_local_experts):
                        e = entry.first_expert + local_idx
                        key = entry.canonical_key(expert_idx=e)
                        src = _make_deterministic_canonical_tensor(
                            key,
                            slice_shape,
                            factor=entry.factor,
                            seed=seed,
                            b_scale=b_scale,
                            dtype=param.dtype,
                            device=param.device,
                        )
                        param[local_idx].copy_(src)
                        loaded_count += 1
                else:
                    key = entry.canonical_key()
                    full_shape = tuple(entry.global_shape)
                    src = _make_deterministic_canonical_tensor(
                        key,
                        full_shape,
                        factor=entry.factor,
                        seed=seed,
                        b_scale=b_scale,
                        dtype=param.dtype,
                        device=param.device,
                    )
                    if entry.tp_shard_dim is not None and entry.tp_size > 1:
                        local_width = param.shape[entry.tp_shard_dim]
                        lo = entry.tp_rank * local_width
                        hi = lo + local_width
                        src = src[lo:hi, :] if entry.tp_shard_dim == 0 else src[:, lo:hi]
                    param.copy_(src)
                    loaded_count += 1
                main_param = getattr(
                    param, "main_param", None
                )  # config-access-exempt: Megatron optimizer optional fp32 master
                if main_param is not None and main_param.shape == param.shape:
                    main_param.data.copy_(param.data.to(dtype=main_param.dtype, device=main_param.device))
        _enforce_slot_rank_padding(model_chunks, slots=slots)
        logger.info(
            "[frontier-init-adapter] Initialized %d canonical tensor slices deterministically (seed=%d, b_scale=%g, slots=%s)",
            loaded_count,
            seed,
            b_scale,
            slots if slots is not None else "all",
        )
        return loaded_count

    init_path = Path(path)
    if not init_path.is_file():
        raise FileNotFoundError(f"[frontier-init-adapter] Init adapter file not found: {init_path}")
    tensors = _load_init_adapter_dict(init_path)

    plan: list[tuple[torch.Tensor, torch.Tensor, torch.nn.Parameter]] = []
    missing: list[str] = []
    mismatched: list[str] = []

    for entry in entries:
        param = entry.param
        if entry.is_expert and not entry.is_shared_outer:
            expected_2d = tuple(param.shape[1:])
            for local_idx in range(entry.num_local_experts):
                e = entry.first_expert + local_idx
                key = entry.canonical_key(expert_idx=e)
                src = tensors.get(key)
                if src is None:
                    missing.append(key)
                    continue
                if tuple(src.shape) != expected_2d:
                    mismatched.append(f"{key}: file {tuple(src.shape)} != expected {expected_2d}")
                    continue
                plan.append((param[local_idx], src, param))
            continue

        key = entry.canonical_key()
        src = tensors.get(key)
        if src is None:
            missing.append(key)
            continue
        expected_global = tuple(entry.global_shape)
        if tuple(src.shape) != expected_global:
            mismatched.append(f"{key}: file {tuple(src.shape)} != expected {expected_global}")
            continue
        if entry.tp_shard_dim is not None and entry.tp_size > 1:
            local_width = param.shape[entry.tp_shard_dim]
            lo = entry.tp_rank * local_width
            hi = lo + local_width
            src_slice = src[lo:hi, :] if entry.tp_shard_dim == 0 else src[:, lo:hi]
        else:
            src_slice = src
        plan.append((param, src_slice, param))

    if missing:
        raise KeyError(
            f"[frontier-init-adapter] {len(missing)} trainable adapter keys missing from {init_path}: "
            f"{missing[:8]}{' ...' if len(missing) > 8 else ''}"
        )
    if mismatched:
        raise ValueError(
            f"[frontier-init-adapter] {len(mismatched)} adapter shape mismatches in {init_path}: "
            f"{mismatched[:8]}{' ...' if len(mismatched) > 8 else ''}"
        )

    touched_params: list[torch.nn.Parameter] = []
    seen_param_ids: set[int] = set()
    with torch.no_grad():
        for dst, src, owner in plan:
            dst.copy_(src.to(dtype=dst.dtype, device=dst.device))
            if id(owner) not in seen_param_ids:
                seen_param_ids.add(id(owner))
                touched_params.append(owner)
        for owner in touched_params:
            main_param = getattr(
                owner, "main_param", None
            )  # config-access-exempt: Megatron optimizer optional fp32 master
            if main_param is not None and main_param.shape == owner.shape:
                main_param.data.copy_(owner.data.to(dtype=main_param.dtype, device=main_param.device))
    _enforce_slot_rank_padding(model_chunks, slots=slots)

    logger.info(
        "[frontier-init-adapter] Loaded %d canonical tensor slices for slots=%s from %s",
        len(plan),
        slots if slots is not None else "all",
        init_path,
    )
    return len(plan)


def _enforce_slot_rank_padding(model_chunks: Sequence[torch.nn.Module], *, slots: Sequence[int] | None) -> None:
    """Preserve zero padding past active ``lora_rank`` when a Multi-LoRA slot is claimed below max rank."""
    from miles.backends.megatron_utils.lora.native.modules.linear import iter_multi_lora_adapters

    slot_filter = set(slots) if slots is not None else None
    with torch.no_grad():
        for multi_adapter in iter_multi_lora_adapters(model_chunks):
            for slot_id, adapter in enumerate(multi_adapter.adapters):
                if slot_filter is not None and slot_id not in slot_filter:
                    continue
                rank = multi_adapter.lora_ranks_by_slot[slot_id]
                if rank >= multi_adapter.max_lora_rank:
                    continue
                for name, param in adapter.named_parameters():
                    if name.endswith("_A"):
                        param[..., rank:, :].zero_()
                    elif name.endswith("_B"):
                        param[..., rank:].zero_()


def dump_canonical_init_adapter(
    model_chunks: Sequence[torch.nn.Module],
    path: str | Path,
    *,
    slots: Sequence[int] | None = None,
    coords: dict[str, int] | None = None,
) -> Path:
    """Gather all canonical float32 CPU adapter tensors across EP/TP/PP onto rank 0 and save to ``path``."""
    coords = coords if coords is not None else _read_parallel_coords()
    entries = collect_canonical_adapter_entries(model_chunks, slots=slots, coords=coords)
    local_tensors: dict[str, torch.Tensor] = {}

    for entry in entries:
        if entry.is_expert:
            if entry.is_shared_outer:
                if not _should_record_entry(entry, coords):
                    continue
                local_tensors[entry.canonical_key()] = (
                    entry.param.detach().to(device="cpu", dtype=torch.float32).contiguous()
                )
            else:
                if not _should_record_entry(entry, coords):
                    continue
                cpu_3d = entry.param.detach().to(device="cpu", dtype=torch.float32).contiguous()
                for local_idx in range(entry.num_local_experts):
                    e = entry.first_expert + local_idx
                    local_tensors[entry.canonical_key(expert_idx=e)] = cpu_3d[local_idx].clone()
        else:
            if coords["dp_rank"] != 0 or coords["cp_rank"] != 0:
                continue
            full = _gather_full_tp_tensor(entry.param.detach(), entry)
            if coords["tp_rank"] == 0:
                local_tensors[entry.canonical_key()] = full.to(device="cpu", dtype=torch.float32).contiguous()

    dst = Path(path)
    if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
        rank = dist.get_rank()
        gathered: list[dict[str, torch.Tensor]] | None = [None] * dist.get_world_size() if rank == 0 else None  # type: ignore[list-item]
        dist.gather_object(local_tensors, gathered, dst=0)
        if rank == 0:
            merged: dict[str, torch.Tensor] = {}
            assert gathered is not None
            for part in gathered:
                merged.update(part)
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_suffix(dst.suffix + ".tmp")
            torch.save(dict(sorted(merged.items())), tmp)
            os.replace(tmp, dst)
        dist.barrier()
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        torch.save(dict(sorted(local_tensors.items())), tmp)
        os.replace(tmp, dst)
    return dst


def build_and_emit_canonical_adapter_manifest(
    model_chunks: Sequence[torch.nn.Module],
    out_path: str | Path | None = None,
    *,
    coords: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """Build canonical cross-engine adapter manifest + init tensor sha256; write on rank 0 if ``out_path`` given."""
    from miles.backends.megatron_utils.lora.native.modules.linear import (
        iter_adapters,
        iter_multi_lora_adapters,
    )

    coords = coords if coords is not None else _read_parallel_coords()
    entries = collect_canonical_adapter_entries(model_chunks, coords=coords)

    multi_adapters = list(iter_multi_lora_adapters(model_chunks))
    local_meta: dict[str, Any] | None = None
    if multi_adapters:
        first = multi_adapters[0]
        rank0 = int(first.lora_ranks_by_slot[0])
        alpha0 = float(first.lora_alphas_by_slot[0])
        if alpha0 <= 0.0:
            alpha0 = float(first.context.lora.alpha)
        local_meta = {
            "n_adapters": len(first.adapters),
            "lora_rank": rank0,
            "lora_alpha": alpha0,
        }
    else:
        singles = list(iter_adapters(model_chunks))
        if singles:
            first_single = singles[0]
            local_meta = {
                "n_adapters": 1,
                "lora_rank": int(first_single.context.lora.rank),
                "lora_alpha": float(first_single.context.lora.alpha),
            }

    local_model_dtype: str | None = None
    local_grad_dtype: str | None = None
    if entries:
        p0 = entries[0].param
        local_model_dtype = str(p0.dtype).replace("torch.", "")
        mg = getattr(p0, "main_grad", None)  # config-access-exempt: Megatron DDP optional grad buffer view
        if mg is not None:
            local_grad_dtype = str(mg.dtype).replace("torch.", "")

    # Deduplicated slot 0 schema entries (one per logical parameter across EP/TP/DP/CP; merged across PP).
    local_slot0_schema: dict[str, list[int]] = {}
    for entry in entries:
        if entry.slot != 0:
            continue
        if entry.is_expert:
            if coords["edp_rank"] == 0 and coords["ep_rank"] == 0 and coords["etp_rank"] == 0:
                local_slot0_schema[entry.slot0_schema_key] = entry.global_shape
        elif coords["dp_rank"] == 0 and coords["cp_rank"] == 0 and coords["tp_rank"] == 0:
            local_slot0_schema[entry.slot0_schema_key] = entry.global_shape

    # Deduplicated canonical init tensor hashes across ALL slots & global experts.
    local_init_hashes: dict[str, str] = {}
    for entry in entries:
        if entry.is_expert:
            if not _should_record_entry(entry, coords):
                continue
            if entry.is_shared_outer:
                local_init_hashes[entry.canonical_key()] = _tensor_fp32_sha256(entry.param)
            else:
                cpu_3d = entry.param.detach().to(device="cpu", dtype=torch.float32).contiguous()
                for local_idx in range(entry.num_local_experts):
                    e = entry.first_expert + local_idx
                    local_init_hashes[entry.canonical_key(expert_idx=e)] = hashlib.sha256(
                        cpu_3d[local_idx].numpy().tobytes()
                    ).hexdigest()
        else:
            if coords["dp_rank"] != 0 or coords["cp_rank"] != 0:
                continue
            full = _gather_full_tp_tensor(entry.param.detach(), entry)
            if coords["tp_rank"] == 0:
                local_init_hashes[entry.canonical_key()] = _tensor_fp32_sha256(full)

    rank_payload = {
        "meta": local_meta,
        "model_dtype": local_model_dtype,
        "grad_dtype": local_grad_dtype,
        "slot0_schema": local_slot0_schema,
        "init_hashes": local_init_hashes,
    }

    is_dist = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    rank = dist.get_rank() if is_dist else 0
    if is_dist:
        gathered: list[dict[str, Any]] | None = [None] * dist.get_world_size() if rank == 0 else None  # type: ignore[list-item]
        dist.gather_object(rank_payload, gathered, dst=0)
        if rank != 0:
            dist.barrier()
            return None
        assert gathered is not None
        payloads = gathered
    else:
        payloads = [rank_payload]

    merged_meta: dict[str, Any] | None = None
    model_dtype = "bfloat16"
    grad_dtype = "float32"
    merged_schema: dict[str, list[int]] = {}
    merged_hashes: dict[str, str] = {}

    for part in payloads:
        if merged_meta is None and part["meta"] is not None:
            merged_meta = part["meta"]
        if part["model_dtype"] is not None:
            model_dtype = part["model_dtype"]
        if part["grad_dtype"] is not None:
            grad_dtype = part["grad_dtype"]
        for k, shape in part["slot0_schema"].items():
            prev = merged_schema.get(k)
            if prev is not None and prev != shape:
                raise RuntimeError(f"[frontier-manifest] Conflicting shapes for {k}: {prev} vs {shape}")
            merged_schema[k] = shape
        for k, digest in part["init_hashes"].items():
            prev_digest = merged_hashes.get(k)
            if prev_digest is not None and prev_digest != digest:
                raise RuntimeError(
                    f"[frontier-manifest] Conflicting init hashes across replicas for {k}: {prev_digest} vs {digest}"
                )
            merged_hashes[k] = digest

    if merged_meta is None:
        if is_dist:
            dist.barrier()
        return None

    slot0_parameters = [{"key": k, "shape": merged_schema[k]} for k in sorted(merged_schema)]
    params_per_slot = int(sum(math.prod(item["shape"]) for item in slot0_parameters))
    n_adapters = int(merged_meta["n_adapters"])
    total_trainable = params_per_slot * n_adapters
    train_unembed = any(item["key"].startswith("lm_head|") for item in slot0_parameters)

    canonical_schema = {
        "n_adapters": n_adapters,
        "lora_rank": int(merged_meta["lora_rank"]),
        "lora_alpha": float(merged_meta["lora_alpha"]),
        "train_unembed": train_unembed,
        "total_trainable_params": total_trainable,
        "params_per_slot": params_per_slot,
        "slot0_parameters": slot0_parameters,
    }
    schema_bytes = json.dumps(canonical_schema, sort_keys=True, separators=(",", ":")).encode("utf-8")
    adapter_manifest_sha256 = hashlib.sha256(schema_bytes).hexdigest()[:16]

    init_adapter_sha256 = (
        hashlib.sha256(json.dumps(sorted(merged_hashes.items()), separators=(",", ":")).encode("utf-8")).hexdigest()[:16]
        if merged_hashes
        else None
    )

    manifest = {
        "engine_type": "miles-megatron",
        "model_dtype": model_dtype,
        "master_dtype": "float32",
        "grad_dtype": grad_dtype,
        "n_adapters": n_adapters,
        "lora_rank": canonical_schema["lora_rank"],
        "lora_alpha": canonical_schema["lora_alpha"],
        "train_unembed": train_unembed,
        "params_per_slot": params_per_slot,
        "total_trainable_params": total_trainable,
        "adapter_manifest_sha256": adapter_manifest_sha256,
        "init_adapter_sha256": init_adapter_sha256,
        "canonical_schema": canonical_schema,
    }

    if out_path is not None:
        dst = Path(out_path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
        os.replace(tmp, dst)
        logger.info(
            "[frontier-manifest] Wrote %s (params_per_slot=%d, total=%d, schema_sha=%s, init_sha=%s)",
            dst,
            params_per_slot,
            total_trainable,
            adapter_manifest_sha256[:16],
            init_adapter_sha256,
        )

    if is_dist:
        dist.barrier()
    return manifest


def _resolve_manifest_path() -> Path | None:
    explicit = os.environ.get("FRONTIER_ADAPTER_MANIFEST_PATH", "").strip()
    if explicit:
        return Path(explicit)
    probe_dir = os.environ.get("FRONTIER_SIGNAL_PROBE_DIR", "").strip()
    if probe_dir:
        return Path(probe_dir).parent / "adapter_manifest.json"
    return None


def maybe_load_frontier_init_adapter(
    model_chunks: Sequence[torch.nn.Module],
    *,
    slots: Sequence[int] | None = None,
) -> int:
    """Opt-in canonical initial adapter loader gated by ``FRONTIER_INIT_ADAPTER_PATH``."""
    raw_spec = os.environ.get("FRONTIER_INIT_ADAPTER_PATH", "").strip()
    if not raw_spec:
        return 0
    return load_canonical_init_adapter(model_chunks, raw_spec, slots=slots)


def maybe_emit_frontier_adapter_artifacts(
    model_chunks: Sequence[torch.nn.Module],
    *,
    force: bool = False,
) -> dict[str, Any] | None:
    """Emit canonical adapter manifest and/or dump init adapter once slots are initialized."""
    manifest_path = _resolve_manifest_path()
    dump_raw = os.environ.get("FRONTIER_DUMP_INIT_ADAPTER_PATH", "").strip()
    dump_path = Path(dump_raw) if dump_raw else None
    if manifest_path is None and dump_path is None:
        return None
    if not model_chunks:
        return None

    from miles.backends.megatron_utils.lora.native.modules.linear import iter_multi_lora_adapters

    if not force:
        first_multi = next(iter_multi_lora_adapters(model_chunks), None)
        if first_multi is not None and not all(alpha > 0.0 for alpha in first_multi.lora_alphas_by_slot):
            return None

    emit_key = (id(model_chunks[0]), str(manifest_path or ""), str(dump_path or ""))
    if emit_key in _EMITTED_MANIFEST_KEYS:
        return None
    _EMITTED_MANIFEST_KEYS.add(emit_key)

    # All slots are initialized now; drop any cached init-adapter CPU dict before training starts.
    _INIT_ADAPTER_CACHE.clear()

    if dump_path is not None:
        dump_canonical_init_adapter(model_chunks, dump_path)
    if manifest_path is not None:
        return build_and_emit_canonical_adapter_manifest(model_chunks, manifest_path)
    return None


def _resolve_param_grad(param: torch.nn.Parameter) -> torch.Tensor | None:
    grad = getattr(param, "main_grad", None)  # config-access-exempt: Megatron DDP optional grad buffer view
    if grad is not None and grad.numel() > 0:
        return grad
    if param.grad is not None and param.grad.numel() > 0:
        return param.grad
    main_param = getattr(param, "main_param", None)  # config-access-exempt: Megatron optimizer optional fp32 master
    if main_param is not None and main_param.grad is not None and main_param.grad.numel() > 0:
        return main_param.grad
    return None


class MultiLoRASlotSignalRecorder:
    """Captures real per-slot gradient CountSketches and per-step grad norms in Multi-LoRA."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._rank = _current_rank()
        self._dp_rank = 0
        self._edp_rank = 0
        self._tp_rank = 0
        self._tp_size = 1
        self._cp_rank = 0
        self._pp_rank = 0
        self._ep_rank = 0
        self._ep_size = 1
        self._etp_rank = 0
        cum_step_env = os.environ.get("FRONTIER_SIGNAL_PROBE_CUM_STEP", "").strip()
        self._cum_step_target: int | None = int(cum_step_env) if cum_step_env.isdigit() else None
        self._slot_grad_sketches: dict[str, dict[str, torch.Tensor]] = {}
        self._slot_grad_norm_sq: dict[str, dict[str, float]] = {}
        self._slot_grad_total_norm: dict[str, float] = {}
        self._step_slot_outcomes: dict[str, dict[str, dict[str, float]]] = {}
        self._dirty_sketch = False
        self._init_parallel_coords()

    def _init_parallel_coords(self) -> None:
        coords = _read_parallel_coords()
        self._dp_rank = coords["dp_rank"]
        self._cp_rank = coords["cp_rank"]
        self._tp_rank = coords["tp_rank"]
        self._tp_size = coords["tp_size"]
        self._pp_rank = coords["pp_rank"]
        self._ep_rank = coords["ep_rank"]
        self._ep_size = coords["ep_size"]
        self._edp_rank = coords["edp_rank"]
        self._etp_rank = coords["etp_rank"]

    def _coords(self) -> dict[str, int]:
        return {
            "dp_rank": self._dp_rank,
            "edp_rank": self._edp_rank,
            "tp_rank": self._tp_rank,
            "tp_size": self._tp_size,
            "cp_rank": self._cp_rank,
            "pp_rank": self._pp_rank,
            "ep_rank": self._ep_rank,
            "ep_size": self._ep_size,
            "etp_rank": self._etp_rank,
        }

    def _should_record_param(self, name: str, param: torch.nn.Parameter | None = None) -> bool:
        if param is not None and getattr(
            param, "shared", False
        ):  # config-access-exempt: Megatron DDP marks EP-replicated shared-outer factors with .shared
            return False
        if "experts" in name and "shared_expert" not in name:
            is_shared_outer = param is not None and param.ndim == 2
            if is_shared_outer:
                return self._edp_rank == 0 and self._ep_rank == 0 and self._etp_rank == 0
            return self._edp_rank == 0 and self._etp_rank == 0
        is_tp_sharded = param is not None and bool(
            getattr(param, "tensor_model_parallel", False)
        )  # config-access-exempt: Megatron marks TP-sharded params with tensor_model_parallel
        return self._dp_rank == 0 and self._cp_rank == 0 and (is_tp_sharded or self._tp_rank == 0)

    def capture_before_step(
        self,
        step_idx: int,
        model_chunks: Sequence[torch.nn.Module] | None,
        slots: Sequence[int],
        slot_optimizers: dict[int, Any],
    ) -> None:
        """Sketch each slot's unclipped gradients before `clip_and_step` / `zero_grads`."""
        del step_idx
        slots_to_sketch = [slot for slot in slots if str(slot) not in self._slot_grad_norm_sq]
        if not slots_to_sketch:
            return

        coords = self._coords()
        param_names: dict[int, str] = {}
        entries_by_param_id: dict[int, CanonicalParamEntry] = {}
        if model_chunks is not None:
            for chunk in model_chunks:
                for name, param in chunk.named_parameters():
                    param_names[id(param)] = name
            for entry in collect_canonical_adapter_entries(model_chunks, slots=slots_to_sketch, coords=coords):
                entries_by_param_id[id(entry.param)] = entry

        for slot in slots_to_sketch:
            opt = slot_optimizers[slot]
            slot_params = getattr(opt, "_slot_params", None)  # config-access-exempt: SlotOptimizer parameter list
            if not slot_params:
                continue
            sketches: dict[str, torch.Tensor] = {}
            norms: dict[str, float] = {}
            total_sq = 0.0
            for idx, param in enumerate(slot_params):
                grad = _resolve_param_grad(param)
                if grad is None:
                    continue
                entry = entries_by_param_id.get(id(param))
                if entry is not None:
                    if not _should_record_entry(entry, coords):
                        continue
                    for key, slice_tensor, global_offset in entry.iter_logical_slices(grad):
                        bucket = _classify_param_bucket(key)
                        if bucket not in sketches:
                            sketches[bucket] = torch.zeros(_SKETCH_DIM, dtype=torch.float64, device=grad.device)
                            norms[bucket] = 0.0
                        val_sq = _count_sketch_add_(
                            sketches[bucket], slice_tensor, param_key=key, global_offset=global_offset
                        )
                        norms[bucket] += val_sq
                        total_sq += val_sq
                    continue

                name = param_names.get(id(param), f"slot{slot}.param{idx}")
                if not self._should_record_param(name, param):
                    continue
                key = canonical_adapter_key(name, param, slot)
                bucket = _classify_param_bucket(key)
                if bucket not in sketches:
                    sketches[bucket] = torch.zeros(_SKETCH_DIM, dtype=torch.float64, device=grad.device)
                    norms[bucket] = 0.0
                val_sq = _count_sketch_add_(sketches[bucket], grad, param_key=key)
                norms[bucket] += val_sq
                total_sq += val_sq
            skey = str(slot)
            self._slot_grad_sketches[skey] = {k: v.cpu() for k, v in sketches.items()}
            self._slot_grad_norm_sq[skey] = norms
            self._slot_grad_total_norm[skey] = float(total_sq**0.5)
            self._dirty_sketch = True

    def record_after_step(self, step_idx: int, outcomes: dict[int, dict[str, float]]) -> None:
        self._step_slot_outcomes[str(step_idx)] = {str(slot): dict(outcomes[slot]) for slot in sorted(outcomes)}
        should_flush = (
            step_idx == 0
            or self._dirty_sketch
            or self._cum_step_target is None
            or step_idx == self._cum_step_target
        )
        if should_flush:
            self.flush()
            self._dirty_sketch = False

    def flush(self) -> None:
        payload = {
            "rank": self._rank,
            "dp_rank": self._dp_rank,
            "edp_rank": self._edp_rank,
            "tp_rank": self._tp_rank,
            "cp_rank": self._cp_rank,
            "pp_rank": self._pp_rank,
            "ep_rank": self._ep_rank,
            "sketch_key_format": "canonical_v1",
            "slot_grad_norm_sq_step0": self._slot_grad_norm_sq,
            "slot_grad_total_norm_step0": self._slot_grad_total_norm,
            "slot_grad_sketches_step0": {
                slot: {bucket: _encode_float64_array(vec) for bucket, vec in buckets.items()}
                for slot, buckets in self._slot_grad_sketches.items()
            },
            "step_slot_outcomes": self._step_slot_outcomes,
        }
        tmp = self.out_dir / f".multi_lora_slots_rank{self._rank}.json.gz.tmp"
        dst = self.out_dir / f"multi_lora_slots_rank{self._rank}.json.gz"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as f:
            json.dump(payload, f)
        os.replace(tmp, dst)


def get_multi_lora_slot_recorder() -> MultiLoRASlotSignalRecorder | None:
    global _ACTIVE_SLOT_RECORDER
    probe_dir = os.environ.get("FRONTIER_SIGNAL_PROBE_DIR", "").strip()
    if not probe_dir:
        return None
    if _ACTIVE_SLOT_RECORDER is None or str(_ACTIVE_SLOT_RECORDER.out_dir) != probe_dir:
        _ACTIVE_SLOT_RECORDER = MultiLoRASlotSignalRecorder(Path(probe_dir))
    return _ACTIVE_SLOT_RECORDER


def get_frontier_signal_probe():
    """Return `frontier.training.signal_probe.get_signal_probe()` when FRONTIER_SIGNAL_PROBE_DIR is set."""
    if not os.environ.get("FRONTIER_SIGNAL_PROBE_DIR", "").strip():
        return None
    try:
        from frontier.training.signal_probe import get_signal_probe
    except ImportError:
        return None
    return get_signal_probe()


class FrontierStepPhaseTracker:
    """Tracks CUDA-event sub-step phases and optional 2-window Kineto traces for one step."""

    def __init__(self, rollout_id: int, step_id: int, num_microbatches: int) -> None:
        self.rollout_id = rollout_id
        self.step_id = step_id
        self.num_microbatches = num_microbatches
        self.rank = _current_rank()

        self.phase_enabled = os.environ.get("FRONTIER_PHASE_TIMERS") == "1"
        self.kineto_enabled = False
        self.profile_optim = os.environ.get("FRONTIER_KINETO_PROFILE_OPTIM", "1") == "1"
        self.kineto_dir = Path(os.environ.get("FRONTIER_KINETO_DIR", "/tmp/frontier-kineto"))
        self._tmp_dir = Path(os.environ.get("FRONTIER_KINETO_TMP_DIR", "/tmp/frontier-kineto-raw"))

        if os.environ.get("FRONTIER_SCOPED_KINETO") == "1" and step_id == 0:
            target_step = int(os.environ.get("FRONTIER_KINETO_STEP", "-1"))
            rank_filter = _parse_rank_filter(os.environ.get("FRONTIER_KINETO_RANKS", ""))
            if rollout_id == target_step and (rank_filter is None or self.rank in rank_filter):
                self.kineto_enabled = True
                # Always record phase/microbatch events on profiled steps to compute inflation ratio.
                self.phase_enabled = True

        self.active = self.phase_enabled or self.kineto_enabled
        self._mb_count = 0
        self._mb_events: list[torch.cuda.Event] = []
        self._ev_start: torch.cuda.Event | None = None
        self._ev_finalize_start: torch.cuda.Event | None = None
        self._ev_finalize_end: torch.cuda.Event | None = None
        self._ev_fwd_bwd_end: torch.cuda.Event | None = None
        self._ev_grad_norm_start: torch.cuda.Event | None = None
        self._ev_grad_norm_end: torch.cuda.Event | None = None
        self._ev_optim_start: torch.cuda.Event | None = None
        self._ev_optim_end: torch.cuda.Event | None = None
        self._ev_step_end: torch.cuda.Event | None = None

        self._mb_prof: Any = None
        self._optim_prof: Any = None
        self._mb_trace_saved = False
        self._mb_raw_paths: list[Path] = []
        self._optim_raw_path: Path | None = None
        self._dump_overhead_s = 0.0
        self._wait_mbs = 0
        self._warmup_mbs = 0
        self._active_mbs = 0
        self._mb_start = 0
        self._mb_indices: list[int] = []

    def _record_event(self) -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _compute_window(self) -> tuple[int, int, int, int]:
        req_active = max(1, int(os.environ.get("FRONTIER_KINETO_ACTIVE_MBS", "2")))
        req_warmup = max(0, int(os.environ.get("FRONTIER_KINETO_WARMUP_MBS", "1")))
        explicit_start_raw = os.environ.get("FRONTIER_KINETO_MB_START", "").strip()

        total = max(1, self.num_microbatches)
        actual_active = min(req_active, total)
        if total >= actual_active + req_warmup:
            actual_warmup = req_warmup
            default_start = max(actual_warmup, (total - actual_active) // 2)
            if explicit_start_raw:
                mb_start = max(actual_warmup, min(int(explicit_start_raw), total - actual_active))
            else:
                mb_start = default_start
            wait_mbs = mb_start - actual_warmup
        elif total > actual_active:
            actual_warmup = total - actual_active
            wait_mbs = 0
            mb_start = actual_warmup
        else:
            actual_warmup = 0
            wait_mbs = 0
            mb_start = 0
        return wait_mbs, actual_warmup, actual_active, mb_start

    def _on_mb_trace_ready(self, prof: Any) -> None:
        t0 = time.perf_counter()
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        q_idx = len(self._mb_raw_paths)
        suffix = f"q{q_idx}_" if len(self._mb_indices) > 1 and self._is_stratified() else ""
        raw_path = self._tmp_dir / f"mb_window_{suffix}step{self.rollout_id}_rank{self.rank}.json"
        prof.export_chrome_trace(str(raw_path))
        self._mb_raw_paths.append(raw_path)
        self._mb_trace_saved = True
        self._dump_overhead_s += time.perf_counter() - t0

    def _is_stratified(self) -> bool:
        return (
            os.environ.get("FRONTIER_KINETO_STRATIFIED", "0") == "1"
            and not os.environ.get("FRONTIER_KINETO_MB_START", "").strip()
            and self.num_microbatches >= 6
        )

    def _build_mb_schedule(self) -> Any:
        total = max(1, self.num_microbatches)
        if self._is_stratified():
            targets = sorted(
                {
                    max(1, round(0.2 * (total - 1))),
                    round(0.5 * (total - 1)),
                    min(total - 2, round(0.8 * (total - 1))),
                }
            )
            self._mb_indices = targets
            self._mb_start = targets[0]
            self._active_mbs = len(targets)
            self._warmup_mbs = 1
            self._wait_mbs = max(0, targets[0] - 1)
            target_set = set(targets)
            warmup_set = {t - 1 for t in targets if t >= 1 and (t - 1) not in target_set}

            def _strat_schedule(step: int) -> torch.profiler.ProfilerAction:
                if step in target_set:
                    return torch.profiler.ProfilerAction.RECORD_AND_SAVE
                if step in warmup_set:
                    return torch.profiler.ProfilerAction.WARMUP
                return torch.profiler.ProfilerAction.NONE

            return _strat_schedule

        wait_mbs, warmup_mbs, active_mbs, mb_start = self._compute_window()
        self._wait_mbs = wait_mbs
        self._warmup_mbs = warmup_mbs
        self._active_mbs = active_mbs
        self._mb_start = mb_start
        self._mb_indices = list(range(mb_start, min(total, mb_start + active_mbs)))
        return torch.profiler.schedule(wait=wait_mbs, warmup=warmup_mbs, active=active_mbs, repeat=1)

    def start(self) -> None:
        global _ACTIVE_TRACKER
        if not self.active:
            return
        _ACTIVE_TRACKER = self
        if self.phase_enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self._ev_start = self._record_event()
        if self.kineto_enabled:
            schedule = self._build_mb_schedule()
            record_shapes = os.environ.get("FRONTIER_KINETO_RECORD_SHAPES", "1") == "1"
            with_stack = os.environ.get("FRONTIER_KINETO_WITH_STACK", "0") == "1"
            self._mb_prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=schedule,
                on_trace_ready=self._on_mb_trace_ready,
                record_shapes=record_shapes,
                with_stack=with_stack,
            )
            self._mb_prof.start()

    def on_forward_step(self, is_first_chunk: bool) -> None:
        if not self.active or not is_first_chunk:
            return
        idx = self._mb_count
        self._mb_count += 1
        if self.phase_enabled and torch.cuda.is_available():
            self._mb_events.append(self._record_event())
        if self._mb_prof is not None and idx > 0:
            self._mb_prof.step()

    def _start_optim_profiler(self) -> None:
        if self._optim_prof is None and self.kineto_enabled and self.profile_optim:
            record_shapes = os.environ.get("FRONTIER_KINETO_RECORD_SHAPES", "1") == "1"
            with_stack = os.environ.get("FRONTIER_KINETO_WITH_STACK", "0") == "1"
            self._optim_prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=record_shapes,
                with_stack=with_stack,
            )
            self._optim_prof.start()

    def on_finalize_grads_start(self) -> None:
        if not self.active:
            return
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_finalize_start = self._record_event()
        if self._mb_prof is not None:
            if not self._mb_trace_saved:
                self._mb_prof.step()
            self._mb_prof.stop()
            self._mb_prof = None
        self._start_optim_profiler()

    def on_finalize_grads_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_finalize_end = self._record_event()

    def on_fwd_bwd_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_fwd_bwd_end = self._record_event()
        if self._mb_prof is not None:
            if not self._mb_trace_saved:
                self._mb_prof.step()
            self._mb_prof.stop()
            self._mb_prof = None

    def on_grad_norm_start(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_grad_norm_start = self._record_event()

    def on_grad_norm_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_grad_norm_end = self._record_event()

    def on_optim_start(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_optim_start = self._record_event()
        self._start_optim_profiler()

    def on_optim_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_optim_end = self._record_event()
        if self._optim_prof is not None:
            t0 = time.perf_counter()
            self._optim_prof.stop()
            self._tmp_dir.mkdir(parents=True, exist_ok=True)
            raw_path = self._tmp_dir / f"optim_window_step{self.rollout_id}_rank{self.rank}.json"
            self._optim_prof.export_chrome_trace(str(raw_path))
            self._optim_raw_path = raw_path
            self._optim_prof = None
            self._dump_overhead_s += time.perf_counter() - t0

    def finish(self, *, should_log: bool, extra_payload: dict[str, Any] | None = None) -> None:
        global _ACTIVE_TRACKER
        if not self.active:
            return
        try:
            if self._mb_prof is not None:
                self._mb_prof.stop()
                self._mb_prof = None
            if self._optim_prof is not None:
                self._optim_prof.stop()
                self._optim_prof = None

            if not (self.phase_enabled and torch.cuda.is_available() and self._ev_start is not None):
                return

            self._ev_step_end = self._record_event()
            self._ev_step_end.synchronize()

            def _elapsed_s(a: torch.cuda.Event | None, b: torch.cuda.Event | None) -> float:
                if a is None or b is None:
                    return 0.0
                return max(0.0, a.elapsed_time(b) / 1000.0)

            fwd_bwd_end_ref = self._ev_finalize_start or self._ev_fwd_bwd_end or self._ev_step_end
            fwd_bwd_compute_s = _elapsed_s(self._ev_start, fwd_bwd_end_ref)
            finalize_grads_s = _elapsed_s(self._ev_finalize_start, self._ev_finalize_end)
            grad_norm_s = _elapsed_s(self._ev_grad_norm_start, self._ev_grad_norm_end)
            optim_step_s = _elapsed_s(self._ev_optim_start, self._ev_optim_end)
            total_s = _elapsed_s(self._ev_start, self._ev_step_end)
            other_s = max(0.0, total_s - (fwd_bwd_compute_s + finalize_grads_s + grad_norm_s + optim_step_s))

            mb_ms: list[float] = []
            if self._mb_events:
                for i in range(len(self._mb_events) - 1):
                    mb_ms.append(round(max(0.0, self._mb_events[i].elapsed_time(self._mb_events[i + 1])), 3))
                mb_ms.append(round(max(0.0, self._mb_events[-1].elapsed_time(fwd_bwd_end_ref)), 3))

            median_mb_ms = round(statistics.median(mb_ms), 3) if mb_ms else None
            profiled_mb_ms: list[float] = []
            if self.kineto_enabled and mb_ms:
                profiled_mb_ms = [mb_ms[i] for i in self._mb_indices if 0 <= i < len(mb_ms)]

            trace_files: dict[str, str] = {}
            for q_idx, raw_p in enumerate(self._mb_raw_paths):
                if raw_p.is_file():
                    t0 = time.perf_counter()
                    dst = self.kineto_dir / f"{raw_p.stem}.pt.trace.json.gz"
                    _gzip_move(raw_p, dst)
                    self._dump_overhead_s += time.perf_counter() - t0
                    key = "mb_window" if len(self._mb_raw_paths) == 1 else f"mb_window_q{q_idx}"
                    trace_files[key] = str(dst)
            if self._optim_raw_path is not None and self._optim_raw_path.is_file():
                t0 = time.perf_counter()
                dst = self.kineto_dir / f"optim_window_step{self.rollout_id}_rank{self.rank}.pt.trace.json.gz"
                _gzip_move(self._optim_raw_path, dst)
                self._dump_overhead_s += time.perf_counter() - t0
                trace_files["optim_window"] = str(dst)

            log_all_ranks = os.environ.get("FRONTIER_PHASE_ALL_RANKS", "1") == "1"
            if log_all_ranks or should_log or self.rank == 0 or self.kineto_enabled:
                payload = {
                    "rank": self.rank,
                    "rollout_id": self.rollout_id,
                    "step_id": self.step_id,
                    "num_microbatches": self.num_microbatches,
                    "total_s": round(total_s, 4),
                    "fwd_bwd_compute_s": round(fwd_bwd_compute_s, 4),
                    "finalize_grads_s": round(finalize_grads_s, 4),
                    "grad_norm_s": round(grad_norm_s, 4),
                    "optim_step_s": round(optim_step_s, 4),
                    "other_s": round(other_s, 4),
                    "median_mb_ms": median_mb_ms,
                    "mb_ms": mb_ms,
                    "hbm_allocated_peak_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                    "hbm_reserved_peak_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                    "host_rss_peak_gib": _host_rss_gib(),
                    "profiled": self.kineto_enabled,
                }
                if extra_payload:
                    payload.update(extra_payload)
                if self.kineto_enabled:
                    payload.update(
                        {
                            "kineto_wait_mbs": self._wait_mbs,
                            "kineto_warmup_mbs": self._warmup_mbs,
                            "kineto_active_mbs": self._active_mbs,
                            "kineto_mb_start": self._mb_start,
                            "kineto_mb_indices": self._mb_indices,
                            "profiled_mb_ms": profiled_mb_ms,
                            "kineto_dump_overhead_s": round(self._dump_overhead_s, 3),
                            "trace_files": trace_files,
                        }
                    )
                logger.info("FRONTIER_PHASE_TIMING %s", json.dumps(payload, sort_keys=True))
        finally:
            if _ACTIVE_TRACKER is self:
                _ACTIVE_TRACKER = None
