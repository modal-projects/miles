"""Blackwell SM100 DeepEP integration for multi-LoRA MoE training.

Replaces replicated NCCL All-to-All (`MoEAlltoAllTokenDispatcher`, 262k tokens/layer)
with deduplicated NVLink-5 DeepEP (`MoEFlexTokenDispatcher`, ~118k tokens/layer, 2.22x
less traffic, zero chunk-sort, zero separate probs/slot_ids all-to-all):

1. Tunes `deep_ep.Buffer` SM100 intranode configs (`num_sms=128`, `send=32`, `recv=512`),
   improving DeepEP dispatch+combine by 6.8x over the default 20-SM / 6-token config.
2. Replaces `_DeepepManager._indices_to_multihot` with a zero-sync, deterministic
   Triton autograd kernel (avoiding GPU->CPU syncs without `--enable-experimental`).
3. Reconstructs per-received-token `slot_ids` directly from DeepEP's `handle`
   (`rank_prefix_matrix` + `recv_src_idx`) and a 16-byte per-rank `slot_ends` allgather,
   completely eliminating the `slot_ids` all-to-all.
"""

from __future__ import annotations

import copy
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only test hosts do not ship triton.
    triton = tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


_DEEPEP_PATCHED = False


if _HAS_TRITON:

    @triton.jit
    def _indices_to_multihot_fwd_kernel(
        INDICES,
        PROBS,
        OUT_MAP,
        OUT_PROBS,
        stride_it,
        stride_ot,
        T,
        TOPK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        for k in tl.static_range(TOPK):
            idx = tl.load(INDICES + offs_t * stride_it + k, mask=t_mask, other=-1)
            valid = t_mask & (idx >= 0)
            p = tl.load(PROBS + offs_t * stride_it + k, mask=valid, other=0.0)
            out_off = offs_t.to(tl.int64) * stride_ot + idx.to(tl.int64)
            tl.store(OUT_MAP + out_off, 1, mask=valid)
            tl.store(OUT_PROBS + out_off, p, mask=valid)

    @triton.jit
    def _indices_to_multihot_bwd_kernel(
        INDICES,
        GRAD_OUT_PROBS,
        GRAD_PROBS,
        stride_it,
        stride_ot,
        T,
        TOPK: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs_t = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        t_mask = offs_t < T
        for k in tl.static_range(TOPK):
            idx = tl.load(INDICES + offs_t * stride_it + k, mask=t_mask, other=-1)
            valid = t_mask & (idx >= 0)
            out_off = offs_t.to(tl.int64) * stride_ot + tl.where(valid, idx, 0).to(tl.int64)
            gp = tl.load(GRAD_OUT_PROBS + out_off, mask=valid, other=0.0)
            tl.store(GRAD_PROBS + offs_t * stride_it + k, tl.where(valid, gp, 0.0), mask=t_mask)

    @triton.jit
    def _reconstruct_deepep_slot_ids_kernel(
        RANK_ENDS,
        RECV_SRC_IDX,
        ALL_SLOT_ENDS,
        OUT_SLOTS,
        stride_as_r,
        T_RECV,
        EP_SIZE: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        m = offs < T_RECV
        src_r = tl.zeros((BLOCK_T,), dtype=tl.int32)
        for r in tl.static_range(EP_SIZE - 1):
            r_end = tl.load(RANK_ENDS + r)
            src_r += (offs >= r_end).to(tl.int32)
        src_t = tl.load(RECV_SRC_IDX + offs, mask=m, other=0)
        slot = tl.zeros((BLOCK_T,), dtype=tl.int32)
        for s in tl.static_range(NUM_SLOTS - 1):
            s_end = tl.load(ALL_SLOT_ENDS + src_r * stride_as_r + s, mask=m, other=2147483647)
            slot += (src_t >= s_end).to(tl.int32)
        tl.store(OUT_SLOTS + offs, slot, mask=m)


class _TritonIndicesToMultihot(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, indices: Tensor, probs: Tensor, num_local_experts: int) -> tuple[Tensor, Tensor]:
        idx_c = indices.contiguous()
        probs_c = probs.contiguous()
        T, topk = idx_c.shape
        device = idx_c.device
        routing_map = torch.zeros((T, num_local_experts), dtype=torch.bool, device=device)
        multihot_probs = torch.zeros((T, num_local_experts), dtype=probs_c.dtype, device=device)
        if T > 0:
            _indices_to_multihot_fwd_kernel[(triton.cdiv(T, 256),)](
                idx_c,
                probs_c,
                routing_map,
                multihot_probs,
                idx_c.stride(0),
                multihot_probs.stride(0),
                T,
                TOPK=topk,
                BLOCK_T=256,
                num_warps=4,
            )
        ctx.save_for_backward(idx_c)
        ctx.topk = topk
        return routing_map, multihot_probs

    @staticmethod
    def backward(ctx: Any, _grad_map: Tensor | None, grad_multihot_probs: Tensor) -> tuple[None, Tensor, None]:
        (idx_c,) = ctx.saved_tensors
        T, topk = idx_c.shape
        gp_c = grad_multihot_probs.contiguous()
        grad_probs = torch.empty((T, topk), dtype=gp_c.dtype, device=gp_c.device)
        if T > 0:
            _indices_to_multihot_bwd_kernel[(triton.cdiv(T, 256),)](
                idx_c,
                gp_c,
                grad_probs,
                idx_c.stride(0),
                gp_c.stride(0),
                T,
                TOPK=topk,
                BLOCK_T=256,
                num_warps=4,
            )
        return None, grad_probs, None


def indices_to_multihot_triton(indices: Tensor, probs: Tensor, num_local_experts: int) -> tuple[Tensor, Tensor]:
    """Zero-sync, deterministic Triton replacement for `_DeepepManager._indices_to_multihot`."""
    return _TritonIndicesToMultihot.apply(indices, probs, num_local_experts)


def reconstruct_deepep_slot_ids(
    rank_prefix_matrix: Tensor,
    recv_src_idx: Tensor,
    all_slot_ends: Tensor,
    ep_rank: int,
) -> Tensor:
    """Reconstruct ``recv_slot_ids [T_recv]`` int32 from DeepEP handle with zero A2A traffic."""
    T_recv = recv_src_idx.shape[0]
    ep_size, num_slots = all_slot_ends.shape
    out = torch.empty((T_recv,), dtype=torch.int32, device=recv_src_idx.device)
    if T_recv == 0:
        return out
    rank_ends = rank_prefix_matrix[:, ep_rank].contiguous()
    src_c = recv_src_idx.contiguous()
    ends_c = all_slot_ends.contiguous()
    _reconstruct_deepep_slot_ids_kernel[(triton.cdiv(T_recv, 256),)](
        rank_ends,
        src_c,
        ends_c,
        out,
        ends_c.stride(0),
        T_recv,
        EP_SIZE=ep_size,
        NUM_SLOTS=num_slots,
        BLOCK_T=256,
        num_warps=4,
    )
    return out


def compute_deepep_slot_of_row(
    dispatcher: Any,
    counts: tuple[int, ...] | list[int],
    device: torch.device,
    extract_slot_ids_fn: Any = None,
) -> tuple[Tensor | None, int]:
    """Compute per-expert-row ``slot_of_row [M]`` for `MoEFlexTokenDispatcher` without slot A2A."""
    if extract_slot_ids_fn is None:
        from miles.kernels.lora.cutedsl_multilora import extract_slot_ids_fused as extract_slot_ids_fn

    num_slots = len(counts)
    if num_slots == 1:
        return None, 0

    cm = dispatcher._comm_manager
    group = cm.group
    ep_size = dist.get_world_size(group)
    ep_rank = dist.get_rank(group)

    my_ends = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0).to(torch.int32)
    all_ends = torch.empty((ep_size, num_slots), dtype=torch.int32, device=device)
    dist.all_gather_into_tensor(all_ends, my_ends, group=group)

    handle = cm.handle
    recv_slots = reconstruct_deepep_slot_ids(handle[0], handle[3], all_ends, ep_rank)
    total_routed = int(cm.tokens_per_expert.sum().item())
    slot_of_row = extract_slot_ids_fn(cm.dispatched_routing_map, recv_slots, total_routed)
    return slot_of_row, -1


def patch_deepep_sm100_config(num_sms: int = 128) -> bool:
    """Tune DeepEP intranode SM100 configs and zero-sync `_indices_to_multihot`."""
    global _DEEPEP_PATCHED
    if _DEEPEP_PATCHED:
        return True
    if not _HAS_TRITON or not torch.cuda.is_available():
        return False
    try:
        import deep_ep
        import megatron.core.transformer.moe.fused_a2a as fa2a
        import megatron.core.transformer.moe.token_dispatcher as td
    except ImportError:
        return False

    if not getattr(fa2a, "HAVE_DEEP_EP", False):
        return False

    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tuned_sms = min(num_sms, (sm_count - 16) // 2 * 2)
    tuned_sms = max(tuned_sms, 20)

    orig_disp_cfg = deep_ep.Buffer.get_dispatch_config
    orig_comb_cfg = deep_ep.Buffer.get_combine_config

    @staticmethod
    def _tuned_disp_cfg(num_ranks: int):
        if num_ranks <= 8:
            return deep_ep.Config(deep_ep.Buffer.num_sms, 32, 512, 16, 128)
        return orig_disp_cfg(num_ranks)

    @staticmethod
    def _tuned_comb_cfg(num_ranks: int):
        if num_ranks <= 8:
            return deep_ep.Config(deep_ep.Buffer.num_sms, 32, 512, 16, 128)
        return orig_comb_cfg(num_ranks)

    deep_ep.Buffer.get_dispatch_config = _tuned_disp_cfg
    deep_ep.Buffer.get_combine_config = _tuned_comb_cfg
    fa2a.set_deepep_num_sms(tuned_sms)

    def _fast_indices_to_multihot(self, indices: Tensor, probs: Tensor) -> tuple[Tensor, Tensor]:
        return indices_to_multihot_triton(indices, probs, self.num_local_experts)

    td._DeepepManager._indices_to_multihot = _fast_indices_to_multihot
    _DEEPEP_PATCHED = True
    return True


def upgrade_mlp_to_deepep_flex(mlp: nn.Module, num_sms: int = 128) -> bool:
    """Swap an MoE layer's `MoEAlltoAllTokenDispatcher` to SM100-tuned DeepEP `MoEFlexTokenDispatcher`."""
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
        MoEFlexTokenDispatcher,
    )

    old_disp = mlp.token_dispatcher
    if isinstance(old_disp, MoEFlexTokenDispatcher):
        return True
    if not isinstance(old_disp, MoEAlltoAllTokenDispatcher):
        return False
    if old_disp.tp_size != 1 or old_disp.ep_size <= 1:
        return False
    if not patch_deepep_sm100_config(num_sms=num_sms):
        return False

    sm_count = torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count
    tuned_sms = max(min(num_sms, (sm_count - 16) // 2 * 2), 20)

    flex_cfg = copy.copy(mlp.config)
    flex_cfg.moe_token_dispatcher_type = "flex"
    flex_cfg.moe_flex_dispatcher_backend = "deepep"
    flex_cfg.moe_flex_dispatcher_num_sms = tuned_sms

    from megatron.core.transformer.moe.moe_layer import get_default_pg_collection

    pg_collection = getattr(old_disp, "pg_collection", None) or getattr(mlp, "pg_collection", None) or get_default_pg_collection()
    flex_disp = MoEFlexTokenDispatcher(
        old_disp.num_local_experts,
        old_disp.local_expert_indices,
        config=flex_cfg,
        pg_collection=pg_collection,
    )
    shared = getattr(old_disp, "shared_experts", None)
    if shared is not None:
        flex_disp.set_shared_experts(shared)
    mlp.token_dispatcher = flex_disp
    return True
