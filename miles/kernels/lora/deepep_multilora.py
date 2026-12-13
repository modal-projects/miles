"""Blackwell SM100 DeepEP integration and fast dense routing for multi-LoRA MoE training.

Replaces replicated NCCL All-to-All (`MoEAlltoAllTokenDispatcher`) with deduplicated
NVLink-5 DeepEP (`MoEFlexTokenDispatcher`, 2.22x less traffic at EP=4, topk=8):

1. Tunes `deep_ep.Buffer` SM100 intranode configs (`num_sms=128`, `send=32`, `recv=512`).
2. Replaces `_DeepepManager._indices_to_multihot` with a zero-sync, deterministic
   Triton autograd kernel.
3. Replaces `torch.topk(..., k=8)` on 256 experts with a bit-exact batched Triton kernel
   (`fast_topk_2d`) and feeds dense `(topk_probs, topk_indices)` straight into
   `_DeepepManager.setup_metadata`, eliminating `[T, E]` scatter and the redundant 2nd topk.
4. Reconstructs per-received-token `slot_ids` from DeepEP's handle (`rank_prefix_matrix`
   + `recv_src_idx`) with per-microbatch cached `all_ends` and extracts expert-major
   `slot_of_row` via a zero-atomic 512-CTA chunked pass over compact `[T_recv, topk]` indices.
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
_ROUTE_EPOCH = 0
_ALL_ENDS_CACHE: dict[tuple[int, int], Tensor] = {}


def bump_deepep_route_epoch() -> None:
    """Invalidate cached per-microbatch `all_ends` when slot routing changes."""
    global _ROUTE_EPOCH
    _ROUTE_EPOCH += 1
    _ALL_ENDS_CACHE.clear()


if _HAS_TRITON:

    @triton.jit
    def _fused_topk_e256_batched_kernel(
        Scores,
        OutVals,
        OutIdx,
        T,
        BLOCK_T: tl.constexpr,
        E: tl.constexpr,
        K: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rows = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        cols = tl.arange(0, E)
        m = rows[:, None] < T
        cur = tl.load(Scores + rows[:, None] * E + cols[None, :], mask=m, other=float("-inf")).to(
            tl.float32
        )
        neg_inf = float("-inf")
        for k in tl.static_range(K):
            val, idx = tl.max(cur, axis=1, return_indices=True)
            tl.store(OutVals + rows * K + k, val, mask=rows < T)
            tl.store(OutIdx + rows * K + k, idx.to(tl.int64), mask=rows < T)
            cur = tl.where(cols[None, :] == idx[:, None], neg_inf, cur)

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

    @triton.jit
    def _slot_hist_from_indices_kernel(
        Indices,
        ChunkHist,
        T,
        stride_t,
        E_LOC: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
    ):
        ch = tl.program_id(0).to(tl.int64)
        chunk_sz = (T + NUM_CHUNKS - 1) // NUM_CHUNKS
        c0 = ch * chunk_sz
        c1 = tl.minimum(c0 + chunk_sz, T)
        hist_base = ChunkHist + ch * E_LOC
        rk = tl.arange(0, TOPK)
        for t in range(c0, c1):
            e = tl.load(Indices + t * stride_t + rk)
            valid = (e >= 0) & (e < E_LOC)
            old = tl.load(hist_base + e, mask=valid, other=0)
            tl.store(hist_base + e, old + 1, mask=valid)

    @triton.jit
    def _slot_scatter_from_indices_kernel(
        Indices,
        RecvSlots,
        ChunkStarts,
        OutSlots,
        T,
        stride_t,
        E_LOC: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
    ):
        ch = tl.program_id(0).to(tl.int64)
        chunk_sz = (T + NUM_CHUNKS - 1) // NUM_CHUNKS
        c0 = ch * chunk_sz
        c1 = tl.minimum(c0 + chunk_sz, T)
        cur_base = ChunkStarts + ch * E_LOC
        rk = tl.arange(0, TOPK)
        for t in range(c0, c1):
            slot_t = tl.load(RecvSlots + t)
            e = tl.load(Indices + t * stride_t + rk)
            valid = (e >= 0) & (e < E_LOC)
            pos = tl.load(cur_base + e, mask=valid, other=0)
            tl.store(OutSlots + pos, slot_t, mask=valid)
            tl.store(cur_base + e, pos + 1, mask=valid)


class _FastTopK2D(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
        scores_c = scores.contiguous()
        T, E = scores_c.shape
        out_vals = torch.empty((T, k), dtype=torch.float32, device=scores.device)
        out_idx = torch.empty((T, k), dtype=torch.int64, device=scores.device)
        if T > 0:
            _fused_topk_e256_batched_kernel[(triton.cdiv(T, 8),)](
                scores_c, out_vals, out_idx, T, BLOCK_T=8, E=E, K=k, num_warps=4
            )
        ctx.save_for_backward(out_idx)
        ctx.scores_shape = scores.shape
        ctx.scores_dtype = scores.dtype
        return out_vals.to(scores.dtype), out_idx

    @staticmethod
    def backward(ctx: Any, grad_vals: Tensor, _grad_idx: Any) -> tuple[Tensor, None]:
        (out_idx,) = ctx.saved_tensors
        grad_scores = torch.zeros(ctx.scores_shape, dtype=ctx.scores_dtype, device=grad_vals.device)
        grad_scores.scatter_(1, out_idx, grad_vals.to(ctx.scores_dtype))
        return grad_scores, None


def fast_topk_2d(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    """Bit-exact Triton TopK-8 on 256 experts with exact scatter backward."""
    if _HAS_TRITON and scores.is_cuda and scores.dim() == 2 and scores.shape[1] == 256 and k == 8:
        return _FastTopK2D.apply(scores, k)
    return torch.topk(scores, k=k, dim=1)


def patch_fast_topk_router() -> None:
    """Patch Megatron `topk_routing_with_score_function` to use bit-exact `fast_topk_2d`."""
    import megatron.core.transformer.moe.moe_utils as moe_utils
    import megatron.core.transformer.moe.router as router_mod

    if getattr(moe_utils, "_spindle_fast_topk_patched", False):
        return

    orig_topk_routing = moe_utils.topk_routing_with_score_function

    def fast_topk_routing_with_score_function(
        logits: Tensor,
        topk: int,
        use_pre_softmax: bool = False,
        num_groups: int | None = None,
        group_topk: int | None = None,
        scaling_factor: float | None = None,
        score_function: str = "softmax",
        expert_bias: Tensor | None = None,
        fused: bool = False,
        router_replay: Any = None,
        is_mtp: bool = False,
        dense_output: bool = False,
    ) -> tuple[Tensor, Tensor]:
        if (
            not fused
            and not group_topk
            and router_replay is None
            and logits.is_cuda
            and logits.dim() == 2
            and logits.shape[1] == 256
            and topk == 8
            and score_function in ("softmax", "sigmoid", "sqrtsoftplus")
        ):
            from miles.utils.replay_base import routing_replay_manager

            if is_mtp or not routing_replay_manager.enabled:
                if score_function == "softmax":
                    if use_pre_softmax:
                        scores = torch.softmax(logits, dim=-1, dtype=torch.float32)
                        probs, top_indices = fast_topk_2d(scores, topk)
                    else:
                        scores, top_indices = fast_topk_2d(logits, topk)
                        probs = torch.softmax(scores, dim=-1, dtype=torch.float32)
                else:
                    if score_function == "sigmoid":
                        scores = torch.sigmoid(logits.float())
                    else:
                        scores = torch.nn.functional.softplus(logits.float()).sqrt()
                    if expert_bias is not None:
                        _, top_indices = fast_topk_2d(scores + expert_bias.float(), topk)
                        scores = torch.gather(scores, dim=1, index=top_indices)
                    else:
                        scores, top_indices = fast_topk_2d(scores, topk)
                    probs = scores / (scores.sum(dim=-1, keepdim=True) + 1e-20) if topk > 1 else scores

                if scaling_factor:
                    probs = probs * scaling_factor
                probs = probs.type_as(logits)
                if dense_output:
                    return probs, top_indices

                num_tokens = logits.shape[0]
                if torch.are_deterministic_algorithms_enabled():
                    routing_probs = torch.zeros_like(logits)
                    rows = torch.arange(num_tokens, device=logits.device).unsqueeze(1)
                    routing_probs.index_put_((rows, top_indices), probs, accumulate=False)
                    routing_map = torch.zeros_like(logits, dtype=logits.dtype)
                    routing_map.index_put_(
                        (rows, top_indices),
                        torch.ones_like(probs, dtype=routing_map.dtype),
                        accumulate=False,
                    )
                    routing_map = routing_map.bool()
                else:
                    routing_probs = torch.zeros_like(logits).scatter(1, top_indices, probs)
                    routing_map = torch.zeros_like(logits).int().scatter(1, top_indices, 1).bool()
                return routing_probs, routing_map

        return orig_topk_routing(
            logits,
            topk,
            use_pre_softmax=use_pre_softmax,
            num_groups=num_groups,
            group_topk=group_topk,
            scaling_factor=scaling_factor,
            score_function=score_function,
            expert_bias=expert_bias,
            fused=fused,
            router_replay=router_replay,
            is_mtp=is_mtp,
            dense_output=dense_output,
        )

    moe_utils.topk_routing_with_score_function = fast_topk_routing_with_score_function
    router_mod.topk_routing_with_score_function = fast_topk_routing_with_score_function
    moe_utils._spindle_fast_topk_patched = True


def _dense_route_topk(router: Any, hidden_states: Tensor) -> tuple[Tensor, Tensor] | None:
    """Compute dense `(topk_probs [T, K], topk_indices [T, K])` directly through router gating."""
    if (
        getattr(router, "is_hash_layer", False)
        or getattr(router, "routing_type", None) == "sinkhorn"
        or router.config.moe_expert_capacity_factor is not None
        or (router.training and torch.is_grad_enabled() and router.is_aux_loss_enabled())
        or getattr(router, "input_jitter", None) is not None
    ):
        return None
    from megatron.core.transformer.moe.moe_utils import topk_routing_with_score_function

    logits = router.gating(hidden_states)
    logits = logits.view(-1, router.config.num_moe_experts)
    logits = router.apply_z_loss(logits, padding_mask=None)
    return topk_routing_with_score_function(
        logits,
        router.topk,
        use_pre_softmax=router.config.moe_router_pre_softmax,
        num_groups=router.config.moe_router_num_groups,
        group_topk=router.config.moe_router_group_topk,
        scaling_factor=router.config.moe_router_topk_scaling_factor,
        score_function=router.score_function,
        expert_bias=router.expert_bias,
        fused=router.config.moe_router_fusion,
        router_replay=router.router_replay,
        is_mtp=router.is_mtp_layer,
        dense_output=True,
    )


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


def extract_slot_ids_from_indices(
    dispatched_indices: Tensor,
    recv_slots: Tensor,
    num_local_experts: int,
    total_routed: int,
) -> Tensor:
    """Zero-sync, zero-atomic, token-ascending `slot_of_row` extractor from DeepEP indices."""
    T_recv, topk = dispatched_indices.shape
    device = recv_slots.device
    out = torch.empty((total_routed,), dtype=torch.int32, device=device)
    if total_routed == 0 or T_recv == 0:
        return out
    if (topk & (topk - 1)) != 0:
        raise ValueError(f"topk={topk} must be a power of 2")
    idx_c = dispatched_indices.contiguous()
    slots_c = recv_slots.contiguous()
    num_chunks = 512
    chunk_hist = torch.zeros((num_chunks, num_local_experts), dtype=torch.int32, device=device)
    _slot_hist_from_indices_kernel[(num_chunks,)](
        idx_c,
        chunk_hist,
        T_recv,
        idx_c.stride(0),
        E_LOC=num_local_experts,
        TOPK=topk,
        NUM_CHUNKS=num_chunks,
        num_warps=1,
    )
    hist_ec = chunk_hist.t().contiguous()
    flat_ends = torch.cumsum(hist_ec.view(-1), dim=0, dtype=torch.int32)
    flat_starts = flat_ends - hist_ec.view(-1)
    chunk_starts = flat_starts.view(num_local_experts, num_chunks).t().contiguous()
    _slot_scatter_from_indices_kernel[(num_chunks,)](
        idx_c,
        slots_c,
        chunk_starts,
        out,
        T_recv,
        idx_c.stride(0),
        E_LOC=num_local_experts,
        TOPK=topk,
        NUM_CHUNKS=num_chunks,
        num_warps=1,
    )
    return out


def compute_deepep_slot_of_row(
    dispatcher: Any,
    counts: tuple[int, ...] | list[int],
    device: torch.device,
    extract_slot_ids_fn: Any = None,
    total_routed: int | None = None,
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

    cache_key = (id(group), _ROUTE_EPOCH)
    all_ends = _ALL_ENDS_CACHE.get(cache_key)
    if all_ends is None or all_ends.device != device or all_ends.shape != (ep_size, num_slots):
        my_ends = torch.tensor(counts, dtype=torch.int32, device=device).cumsum(0).to(torch.int32)
        all_ends = torch.empty((ep_size, num_slots), dtype=torch.int32, device=device)
        dist.all_gather_into_tensor(all_ends, my_ends, group=group)
        if _ROUTE_EPOCH > 0:
            _ALL_ENDS_CACHE[cache_key] = all_ends

    handle = cm.handle
    recv_slots = reconstruct_deepep_slot_ids(handle[0], handle[3], all_ends, ep_rank)
    if total_routed is None:
        total_routed = int(cm.tokens_per_expert.sum().item())
    disp_idx = getattr(cm, "dispatched_indices", None)
    if (
        _HAS_TRITON
        and disp_idx is not None
        and disp_idx.dim() == 2
        and (disp_idx.shape[1] & (disp_idx.shape[1] - 1)) == 0
    ):
        slot_of_row = extract_slot_ids_from_indices(
            disp_idx, recv_slots, cm.num_local_experts, total_routed
        )
    else:
        slot_of_row = extract_slot_ids_fn(cm.dispatched_routing_map, recv_slots, total_routed)
    return slot_of_row, -1


def patch_deepep_sm100_config(num_sms: int = 128) -> bool:
    """Tune DeepEP intranode SM100 configs, zero-sync `_indices_to_multihot`, and dense routing."""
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
    tuned_sms = max(min(num_sms, (sm_count - 16) // 2 * 2), 20)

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

    def _fast_indices_to_multihot(self: Any, indices: Tensor, probs: Tensor) -> tuple[Tensor, Tensor]:
        return indices_to_multihot_triton(indices, probs, self.num_local_experts)

    td._DeepepManager._indices_to_multihot = _fast_indices_to_multihot

    orig_setup_meta = td._DeepepManager.setup_metadata
    orig_init_meta = td.MoEFlexTokenDispatcher._initialize_metadata

    def _fast_setup_metadata(self: Any, routing_map: Tensor, probs: Tensor):
        if (
            probs.dim() == 2
            and probs.shape[1] == self.router_topk
            and routing_map.dim() == 2
            and routing_map.shape[1] == self.router_topk
            and routing_map.dtype in (torch.int32, torch.int64)
            and self.capacity_factor is None
        ):
            self.token_probs = probs
            self.token_indices = routing_map
            return
        return orig_setup_meta(self, routing_map, probs)

    def _fast_init_metadata(self: Any, routing_map: Tensor, probs: Tensor):
        if (
            self.tp_size == 1
            and probs.dim() == 2
            and probs.shape[1] == self._comm_manager.router_topk
            and routing_map.dim() == 2
            and routing_map.shape[1] == self._comm_manager.router_topk
            and routing_map.dtype in (torch.int32, torch.int64)
        ):
            return routing_map, probs
        return orig_init_meta(self, routing_map, probs)

    td._DeepepManager.setup_metadata = _fast_setup_metadata
    td.MoEFlexTokenDispatcher._initialize_metadata = _fast_init_metadata
    _DEEPEP_PATCHED = True
    return True


def upgrade_mlp_to_deepep_flex(mlp: nn.Module, num_sms: int = 128, *, dense_topk: bool = True) -> bool:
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

    pg_collection = (
        getattr(old_disp, "pg_collection", None)
        or getattr(mlp, "pg_collection", None)
        or get_default_pg_collection()
    )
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

    if dense_topk:
        patch_fast_topk_router()
        orig_route = mlp.route

        def _fast_dense_route(
            hidden_states: Tensor,
            padding_mask: Tensor | None = None,
            input_ids: Tensor | None = None,
            packed_seq_params: Any = None,
        ):
            if padding_mask is None and not mlp.config.sequence_parallel:
                dense = _dense_route_topk(mlp.router, hidden_states)
                if dense is not None:
                    return dense
            return orig_route(hidden_states, padding_mask, input_ids, packed_seq_params)

        mlp.route = _fast_dense_route
    return True
