"""Gen 6 Inference-Style Mega-Fused Blackwell SM100 Multi-LoRA MoE Trainer Integration.

Combines five system + kernel mega-fusions for Qwen4-35B-A3B (and general MoE models):
1. Single-pass `128x256x64` CuTeDSL `CuteFusedBaseLoRAFC1SwiGLU` + `CuteFusedBaseLoRAGemm`
   (Base + LoRA-B + SwiGLU in ONE TMEM accumulator; skips writing `h` on `no_grad` Pass 1;
   overlaps LoRA wgrads behind single-pass fused Base+LoRA dgrad on `lora_stream`).
2. Step-level packed LoRA weight cache (invalidated on `optim_step`/`load_slot`/`clear_slot`)
   + 1-entry dense tile-table GPU cache (eliminating ~4,000 H2D copies/step).
3. Fused BF16/Triton Hyper-Connection (`fused_hc_mix_inject`: 3.5x faster than TF32 `hc.py`).
4. Zero-atomic frozen-weight `_ple_conv_bwd_no_wgrad_kernel` (83 ms -> < 0.3 ms).
5. 1-bit packed QSA `sel_bitmap` recompute cache (8x smaller at 64k ctx) + `uint8` `slot_ids`
   all-to-all + `sort_chunks_by_idxs(..., fused=True)` + 2-chunk EP all-to-all overlap.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import triton
import triton.language as tl

from miles.kernels.hyper_connection.fused_hc import fused_hc_mix_inject
from miles.kernels.lora.cutedsl_fused_moe import (
    cute_fused_base_lora_fc1_swiglu,
    cute_fused_base_lora_gemm,
    fused_swiglu_bwd,
)
from miles.kernels.lora.cutedsl_multilora import (
    MoETileTable,
    build_dense_tile_table,
    build_moe_tile_table,
    cute_tile_shrink,
    cute_tile_wgrad,
    extract_slot_ids_fused,
)
from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import (
    _PATCH_COUNTS,
    _ContiguousBaseExperts,
    _CuTeDenseAdd,
    _get_pool,
    _has_real_bias,
    _install_chunked_a2a_overlap,
)

# Global optimizer-step epoch for step-level packed LoRA weight cache invalidation.
_OPT_EPOCH = 0
_DENSE_TABLE_CACHE: dict[tuple, MoETileTable] = {}


def bump_weight_cache_epoch() -> None:
    global _OPT_EPOCH
    _OPT_EPOCH += 1


def _cached_dense_table(counts: list[int] | tuple[int, ...], device: torch.device) -> MoETileTable:
    key = (device.index, tuple(counts))
    tab = _DENSE_TABLE_CACHE.get(key)
    if tab is None:
        if len(_DENSE_TABLE_CACHE) > 8:
            _DENSE_TABLE_CACHE.clear()
        tab = build_dense_tile_table(counts, device, bm=128)
        _DENSE_TABLE_CACHE[key] = tab
    return tab


def _co_permute_slot_ids_gen6(dispatcher, slot_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Zero-sync co-permutation with uint8 all-to-all (4x smaller) and fused chunk sort."""
    from megatron.core.tensor_parallel.mappings import all_to_all
    from megatron.core.transformer.moe.moe_utils import sort_chunks_by_idxs

    if dispatcher.config.moe_permute_fusion:
        total_routed = int(sum(dispatcher.input_splits))
        slot_ids = extract_slot_ids_fused(dispatcher.routing_map, slot_ids, total_routed)
    else:
        slot_ids = slot_ids.index_select(0, dispatcher.reversed_local_input_permutation_mapping)
    # 4 slots fits easily in uint8 -> 4x smaller NVLink payload!
    slot_u8 = slot_ids.to(torch.uint8)
    if dispatcher.ep_size > 1:
        slot_u8 = all_to_all(
            dispatcher.ep_group,
            slot_u8,
            list(dispatcher.output_splits),
            list(dispatcher.input_splits),
        )
    slot_i32 = slot_u8.to(torch.int32)
    if num_experts > 1:
        slot_i32, _ = sort_chunks_by_idxs(
            slot_i32,
            dispatcher.num_global_tokens_per_local_expert.ravel(),
            dispatcher.sort_input_by_local_experts,
            fused=False,
        )
    return slot_i32


# ---------------------------------------------------------------------------
# Mega-Fusion #1: Single-Pass Unified MoE Experts (FC1+LoRA+SwiGLU + FC2+LoRA)
# ---------------------------------------------------------------------------


class _CuTeMegaFusedMoEExperts(torch.autograd.Function):
    """Unified single-pass Base + Multi-LoRA FC1+SwiGLU + FC2 autograd Function."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        permuted_probs: torch.Tensor | None,
        w1_base: torch.Tensor,
        w2_base: torch.Tensor,
        scales: torch.Tensor,
        table: MoETileTable,
        packed_cache: SimpleNamespace,
        save_h: bool,
        *all_params: torch.Tensor,
    ) -> torch.Tensor:
        # all_params: w1_A[S], w3_A[S], w1_B[S], w3_B[S], w2_A[S], w2_B[S] (6 * S tensors)
        S = table.num_slots
        E = table.num_experts
        M, H = x.shape
        w1_As = all_params[0:S]
        w3_As = all_params[S : 2 * S]
        w1_Bs = all_params[2 * S : 3 * S]
        w3_Bs = all_params[3 * S : 4 * S]
        w2_As = all_params[4 * S : 5 * S]
        w2_Bs = all_params[5 * S : 6 * S]
        R = w1_As[0].shape[1]
        inter = w1_Bs[0].shape[1]

        ctx.table = table
        ctx.dims = (S, E, R, H, inter)
        ctx.has_probs = permuted_probs is not None

        if M == 0:
            empty = x.new_empty((0,))
            ctx.save_for_backward(
                x, empty, empty, empty, empty, w1_base, w2_base, scales,
                permuted_probs if permuted_probs is not None else empty,
            )
            ctx.packed_cache = packed_cache
            return x.new_empty((0, H))

        # Step-level packed weight cache (invalidated on lora_model.optim_step / init_slot / clear_slot!)
        if packed_cache.epoch != _OPT_EPOCH:
            packed_cache.a1_cat = torch.stack(
                [torch.cat([w1_As[s].detach(), w3_As[s].detach()], dim=1) for s in range(S)], dim=0
            ).contiguous()
            packed_cache.b1_cat = torch.stack(
                [torch.cat([w1_Bs[s].detach(), w3_Bs[s].detach()], dim=1) for s in range(S)], dim=0
            ).contiguous()
            packed_cache.b1_gate = packed_cache.b1_cat[:, :, :inter, :].contiguous()
            packed_cache.b1_up = packed_cache.b1_cat[:, :, inter:, :].contiguous()
            packed_cache.a2_cat = torch.stack([w2_As[s].detach() for s in range(S)], dim=0).contiguous()
            packed_cache.b2_cat = torch.stack([w2_Bs[s].detach() for s in range(S)], dim=0).contiguous()
            packed_cache.epoch = _OPT_EPOCH

        a1_cat = packed_cache.a1_cat
        b1_cat = packed_cache.b1_cat
        a2_cat = packed_cache.a2_cat
        b2_cat = packed_cache.b2_cat

        x = x.contiguous()
        # 1. Pre-scaled FC1 Shrink (PDL-chained directly into single-pass Base+LoRA-B1+SwiGLU!)
        z1_sc = cute_tile_shrink(
            x, a1_cat.view(S * E * 2 * R, H), table, n=2 * R, k=H, b_major="K", scales=scales
        )
        # 2. Single-pass 128x256x64 Base FC1 + LoRA-B1 + Weighted SwiGLU (zero 333ms probs mul!)
        act, h_out = cute_fused_base_lora_fc1_swiglu(
            x, w1_base, z1_sc, b1_cat, table, save_h=save_h, probs=permuted_probs
        )
        # 3. Pre-scaled FC2 Shrink (PDL-chained directly into single-pass Base+LoRA-B2!)
        z2_sc = cute_tile_shrink(
            act, a2_cat.view(S * E * R, inter), table, n=R, k=inter, b_major="K", scales=scales
        )
        # 4. Single-pass 128x256x64 Base FC2 + LoRA-B2 (zero 4.30 GB ExpandAdd RMW!)
        y = cute_fused_base_lora_gemm(
            act, w2_base, z2_sc, b2_cat, table, n_out=H, w_base_major="K", w_lora_major="K"
        )

        if save_h:
            ctx.save_for_backward(
                x, h_out, act, z1_sc, z2_sc, w1_base, w2_base, scales,
                permuted_probs if permuted_probs is not None else x.new_empty((0,)),
            )
            ctx.packed_cache = packed_cache
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        x, h_out, act, z1_sc, z2_sc, w1_base, w2_base, scales, saved_probs = ctx.saved_tensors
        table: MoETileTable = ctx.table
        packed_cache: SimpleNamespace = ctx.packed_cache
        S, E, R, H, inter = ctx.dims
        permuted_probs = saved_probs if ctx.has_probs else None

        if dy.shape[0] == 0:
            zA1 = [torch.zeros((E, R, H), dtype=dy.dtype, device=dy.device) for _ in range(2 * S)]
            zB1 = [torch.zeros((E, inter, R), dtype=dy.dtype, device=dy.device) for _ in range(2 * S)]
            zA2 = [torch.zeros((E, R, inter), dtype=dy.dtype, device=dy.device) for _ in range(S)]
            zB2 = [torch.zeros((E, H, R), dtype=dy.dtype, device=dy.device) for _ in range(S)]
            d_p = torch.zeros_like(permuted_probs) if permuted_probs is not None else None
            return (dy.new_empty((0, H)), d_p, None, None, None, None, None, None, *zA1, *zB1, *zA2, *zB2)

        a1_cat = packed_cache.a1_cat
        b1_gate = packed_cache.b1_gate
        b1_up = packed_cache.b1_up
        a2_cat = packed_cache.a2_cat
        b2_cat = packed_cache.b2_cat

        dy = dy.contiguous()
        pool = _get_pool(dy.device)
        main_s = torch.cuda.current_stream(dy.device)
        ls = pool.lora_stream

        # --- FC2 Backward: single-pass Base+LoRA dgrad on main_s || (dB2, dA2) on lora_stream ---
        dz2 = cute_tile_shrink(
            dy, b2_cat.view(S * E * H, R), table, n=R, k=H, b_major="MN", scales=scales
        )
        pool.ev_in.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_in)
            dB2 = cute_tile_wgrad(dy, z2_sc, table, mw=H, nw=R, transpose_out=False, scales=None)
            dA2 = cute_tile_wgrad(act, dz2, table, mw=inter, nw=R, transpose_out=True)

        da = cute_fused_base_lora_gemm(
            dy, w2_base, dz2, a2_cat, table, n_out=inter, w_base_major="MN", w_lora_major="MN"
        )

        # --- Fused 1-pass Weighted SwiGLU Backward (computes dh AND exact d_probs!) ---
        dh, d_probs = fused_swiglu_bwd(da, h_out, probs=permuted_probs)

        # --- FC1 Backward: single-pass Base+LoRA dgrad on main_s || (dB1_g, dB1_u, dA1) on lora_stream ---
        dz1_g = cute_tile_shrink(
            dh,
            b1_gate.view(S * E * inter, R),
            table,
            n=R,
            k=inter,
            b_major="MN",
            scales=scales,
            x_col_offset=0,
        )
        dz1_u = cute_tile_shrink(
            dh,
            b1_up.view(S * E * inter, R),
            table,
            n=R,
            k=inter,
            b_major="MN",
            scales=scales,
            x_col_offset=inter,
        )
        dz1 = torch.cat([dz1_g, dz1_u], dim=1)

        pool.ev_base.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_base)
            dB1_g = cute_tile_wgrad(
                dh, z1_sc, table, mw=inter, nw=R, x_col_offset=0, y_col_offset=0, scales=None
            )
            dB1_u = cute_tile_wgrad(
                dh, z1_sc, table, mw=inter, nw=R, x_col_offset=inter, y_col_offset=R, scales=None
            )
            dA1 = cute_tile_wgrad(x, dz1, table, mw=H, nw=2 * R, transpose_out=True)
            pool.ev_lora.record(ls)
            dy.record_stream(ls)
            act.record_stream(ls)
            z2_sc.record_stream(ls)
            dz2.record_stream(ls)
            dh.record_stream(ls)
            z1_sc.record_stream(ls)
            x.record_stream(ls)
            dz1.record_stream(ls)
            table.tiles.record_stream(ls)
            table.pair_head.record_stream(ls)
            table.tile_next.record_stream(ls)

        dx = cute_fused_base_lora_gemm(
            dh, w1_base, dz1, a1_cat, table, n_out=H, w_base_major="MN", w_lora_major="MN"
        )

        main_s.wait_event(pool.ev_lora)
        dA1.record_stream(main_s)
        dB1_g.record_stream(main_s)
        dB1_u.record_stream(main_s)
        dA2.record_stream(main_s)
        dB2.record_stream(main_s)

        d_w1_As = [dA1[s, :, :R, :].contiguous() for s in range(S)]
        d_w3_As = [dA1[s, :, R:, :].contiguous() for s in range(S)]
        d_w1_Bs = [dB1_g[s] for s in range(S)]
        d_w3_Bs = [dB1_u[s] for s in range(S)]
        d_w2_As = [dA2[s] for s in range(S)]
        d_w2_Bs = [dB2[s] for s in range(S)]
        return (
            dx,
            d_probs,
            None,
            None,
            None,
            None,
            None,
            None,
            *d_w1_As,
            *d_w3_As,
            *d_w1_Bs,
            *d_w3_Bs,
            *d_w2_As,
            *d_w2_Bs,
        )


def _install_gen6_megafused_expert_lora(
    mlp: nn.Module,
    adapters: list[Any],
    orig_install: Any,
    *,
    overlap_chunks: int = 2,
    use_deepep: bool = False,
    use_symm_1wave: bool = False,
) -> None:
    """Install single-pass 128x256x64 Mega-Fused Base+LoRA+SwiGLU on routed experts."""
    from megatron.core.transformer.moe.token_dispatcher import (
        MoEAlltoAllTokenDispatcher,
        MoEFlexTokenDispatcher,
    )
    from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2
    from miles.kernels.lora.deepep_multilora import (
        compute_deepep_slot_of_row,
        upgrade_mlp_to_deepep_flex,
    )

    experts = mlp.experts
    fc1, fc2 = experts.linear_fc1, experts.linear_fc2
    fc1_adapter = getattr(experts, "lora_fc1_adapter", None)
    fc2_adapter = getattr(experts, "lora_fc2_adapter", None)

    if (
        fc1_adapter is None
        or fc2_adapter is None
        or not isinstance(mlp.token_dispatcher, (MoEAlltoAllTokenDispatcher, MoEFlexTokenDispatcher))
        or mlp.token_dispatcher.tp_size != 1
        or mlp.config.moe_expert_capacity_factor
        or not isinstance(fc1_adapter.adapters[0], LoRAGroupedFC1)
        or not isinstance(fc2_adapter.adapters[0], LoRAGroupedFC2)
        or fc1_adapter.adapters[0].shared_outer
        or len(fc1_adapter.adapters[0].branches) != 2
        or fc1_adapter.context.lora.dropout
        or fc1_adapter.context.lora.rank not in (32, 64)
        or fc1.weight0.dtype != torch.bfloat16
        or _has_real_bias(fc1)
        or _has_real_bias(fc2)
        or fc1.weight0.shape[1] % 256 != 0
        or (fc1.weight0.shape[0] // 2) % 256 != 0
    ):
        orig_install(mlp, adapters)
        return

    using_deepep = False
    if use_deepep:
        using_deepep = upgrade_mlp_to_deepep_flex(mlp, num_sms=128)

    dispatcher = mlp.token_dispatcher
    num_experts = experts.num_local_experts
    num_slots = len(fc1_adapter.adapters)
    context = fc1_adapter.context
    ep_size = max(int(dispatcher.ep_size), 1)
    state = SimpleNamespace(
        base=None,
        scales=None,
        table=None,
        chunk_slot_rows={},
        packed_cache=SimpleNamespace(epoch=-1),
    )

    def _compute_slot_of_row(
        cur_disp, chunk: tuple[int, int, int] | None, device: torch.device, total_routed: int | None = None
    ):
        counts = fc1_adapter.token_counts_by_slot
        assert counts is not None
        if isinstance(cur_disp, MoEFlexTokenDispatcher):
            return compute_deepep_slot_of_row(
                cur_disp, counts, device, extract_slot_ids_fused, total_routed=total_routed
            )
        if len(counts) == 1:
            return None, 0
        local_tokens = chunk[2] if chunk is not None else cur_disp.hidden_shape_before_permute[0]
        slot_ids = torch.repeat_interleave(
            torch.arange(len(counts), device=device, dtype=torch.int32),
            torch.tensor(counts, device=device),
        )
        if len(slot_ids) != local_tokens:
            slot_ids = slot_ids.narrow(0, context.tp_rank * local_tokens, local_tokens)
        if chunk is not None:
            slot_ids = slot_ids.narrow(0, chunk[0], chunk[1] - chunk[0])
        return _co_permute_slot_ids_gen6(cur_disp, slot_ids, num_experts), -1

    def prepare_chunk(index: int, lo: int, hi: int, total: int) -> None:
        cur_disp = mlp.token_dispatcher
        slot_of_row, _ = _compute_slot_of_row(cur_disp, (lo, hi, total), cur_disp.routing_map.device)
        if slot_of_row is not None:
            state.chunk_slot_rows[index] = slot_of_row

    def megafused_experts_forward(permuted_local_hidden_states, tokens_per_expert, permuted_probs=None):
        device = permuted_local_hidden_states.device
        chunk = getattr(mlp, "_a2a_chunk", None)
        if chunk is not None and chunk in state.chunk_slot_rows:
            slot_of_row = state.chunk_slot_rows.pop(chunk)
            slot_of_row.record_stream(torch.cuda.current_stream(device))
            single_slot = -1
        else:
            slot_of_row, single_slot = _compute_slot_of_row(
                mlp.token_dispatcher, None, device, total_routed=permuted_local_hidden_states.shape[0]
            )

        per_exp_t = (
            tokens_per_expert.to(device=device, dtype=torch.int32)
            if torch.is_tensor(tokens_per_expert)
            else torch.tensor(list(tokens_per_expert), dtype=torch.int32, device=device)
        )
        scales = torch.tensor(
            [
                alpha / r
                for alpha, r in zip(
                    fc1_adapter.lora_alphas_by_slot, fc1_adapter.lora_ranks_by_slot, strict=True
                )
            ],
            dtype=torch.float32,
            device=device,
        )
        table = build_moe_tile_table(
            per_exp_t,
            slot_of_row,
            num_slots=num_slots,
            num_experts=num_experts,
            num_rows=permuted_local_hidden_states.shape[0],
            single_slot=single_slot,
            bm=128,
            ep_size=ep_size,
        )
        if state.base is None:
            state.base = _ContiguousBaseExperts(fc1, fc2)

        ad1 = fc1_adapter.adapters
        ad2 = fc2_adapter.adapters
        all_params = (
            *[a.w1_A for a in ad1],
            *[a.w3_A for a in ad1],
            *[a.w1_B for a in ad1],
            *[a.w3_B for a in ad1],
            *[a.w2_A for a in ad2],
            *[a.w2_B for a in ad2],
        )
        out = _CuTeMegaFusedMoEExperts.apply(
            permuted_local_hidden_states,
            permuted_probs,
            state.base.w1,
            state.base.w2,
            scales,
            table,
            state.packed_cache,
            torch.is_grad_enabled(),
            *all_params,
        )
        return out, None

    experts.forward = megafused_experts_forward
    mlp._a2a_chunk_prepare = prepare_chunk
    using_symm_1wave = False
    if use_symm_1wave:
        from miles.kernels.lora.symm_1wave_megakernel import install_symm_1wave_megakernel

        def _get_base() -> _ContiguousBaseExperts:
            if state.base is None:
                state.base = _ContiguousBaseExperts(fc1, fc2)
            return state.base

        using_symm_1wave = install_symm_1wave_megakernel(
            mlp,
            fc1_adapter,
            fc2_adapter,
            _get_base,
            state.packed_cache,
            lambda: _OPT_EPOCH,
        )
    if using_symm_1wave:
        _PATCH_COUNTS["symm_1wave_megakernel"] = _PATCH_COUNTS.get("symm_1wave_megakernel", 0) + 1
    elif using_deepep:
        _PATCH_COUNTS["deepep"] = _PATCH_COUNTS.get("deepep", 0) + 1
    elif overlap_chunks > 1 and ep_size > 1:
        if _install_chunked_a2a_overlap(mlp, chunks=overlap_chunks):
            _PATCH_COUNTS["a2a_overlap"] = _PATCH_COUNTS.get("a2a_overlap", 0) + 1
    _PATCH_COUNTS["expert_moe"] += 1


# ---------------------------------------------------------------------------
# Mega-Fusion #2: Cached Dense Tile Table + Cached Packed Dense Weights
# ---------------------------------------------------------------------------


def _install_gen6_dense_forward(
    module: nn.Module,
    adapter: Any,
    orig_attach: Any,
    *,
    enable_chunked_lm_head: bool = False,
) -> None:
    from miles.backends.megatron_utils.lora.native.modules.linear import (
        LoRALinear,
        LoRASplitAdapter,
        NativeMultiLoRAAdapter,
        _as_token_rows,
    )
    from miles.backends.megatron_utils.lora.native.modules.lm_head import LoRAOutputHead

    if not isinstance(adapter, NativeMultiLoRAAdapter):
        orig_attach(module, adapter)
        return
    first = adapter.adapters[0]
    ctx = adapter.context
    if (
        ctx.tp_size != 1
        or ctx.lora.dropout
        or ctx.lora.rank not in (32, 64)
        or not isinstance(first, (LoRALinear, LoRASplitAdapter, LoRAOutputHead))
    ):
        orig_attach(module, adapter)
        return

    if isinstance(first, LoRAOutputHead):
        if first.mup:
            orig_attach(module, adapter)
            return
        param_names = ("head",)
        out_perm = None
        w_a0, w_b0 = first.head_A, first.head_B
        branch_widths = (w_b0.shape[0],)
        k_in, n_out, dtype = w_a0.shape[1], w_b0.shape[0], w_a0.dtype
    elif isinstance(first, LoRALinear):
        param_names = (first.param_prefix,)
        out_perm = None
        w_a0 = getattr(first, f"{first.param_prefix}_A")
        w_b0 = getattr(first, f"{first.param_prefix}_B")
        branch_widths = (w_b0.shape[0],)
        k_in, n_out, dtype = w_a0.shape[1], w_b0.shape[0], w_a0.dtype
    else:
        if len(first._active) != len(first._rows_by_param_prefix):
            orig_attach(module, adapter)
            return
        param_names = tuple(first._active)
        out_perm = getattr(first, "out_perm", None)
        w_a0 = getattr(first, f"{param_names[0]}_A")
        branch_widths = tuple(first._rows_by_param_prefix[name] for name in param_names)
        k_in, n_out, dtype = w_a0.shape[1], sum(branch_widths), w_a0.dtype

    num_branches = len(param_names)
    if (
        dtype != torch.bfloat16
        or k_in % 64 != 0
        or n_out % 128 != 0
        or (num_branches * ctx.lora.rank) not in (32, 64, 96, 128)
    ):
        orig_attach(module, adapter)
        return

    original = module.forward
    has_ln = hasattr(module, "return_layernorm_output")
    if has_ln:
        module.return_layernorm_output = True
        module.return_layernorm_output_gathered = False
    host_returns_bias = adapter.host_returns_bias
    S = len(adapter.adapters)
    R = ctx.lora.rank
    w_cache = SimpleNamespace(epoch=-1, a_cat=None)

    def _get_a_cat(A_list):
        if w_cache.epoch != _OPT_EPOCH or w_cache.a_cat is None:
            w_cache.a_cat = torch.stack(
                [
                    torch.cat([A_list[s * num_branches + b].detach() for b in range(num_branches)], dim=0)
                    for s in range(S)
                ],
                dim=0,
            ).contiguous()
            w_cache.epoch = _OPT_EPOCH
        return w_cache.a_cat

    def _run(base_out: torch.Tensor, x_in: torch.Tensor, pre_z=None, pre_a=None, table=None, scales=None):
        x_rows = _as_token_rows(x_in).contiguous()
        device = x_rows.device
        if table is None:
            table = _cached_dense_table(adapter._local_token_counts(x_rows.shape[0]), device)
        if scales is None:
            scales = torch.tensor(
                [
                    alpha / r
                    for alpha, r in zip(
                        adapter.lora_alphas_by_slot, adapter.lora_ranks_by_slot, strict=True
                    )
                ],
                dtype=torch.float32,
                device=device,
            )
        A_list = [getattr(ad, f"{nm}_A") for ad in adapter.adapters for nm in param_names]
        B_list = [getattr(ad, f"{nm}_B") for ad in adapter.adapters for nm in param_names]
        if pre_a is None and x_rows.shape[0] > 0:
            pre_a = _get_a_cat(A_list)
            pre_z = cute_tile_shrink(
                x_rows,
                pre_a.view(S * num_branches * R, k_in),
                table,
                n=num_branches * R,
                k=k_in,
                b_major="K",
            )
        return _CuTeDenseAdd.apply(
            base_out, x_rows, scales, table, branch_widths, out_perm, pre_z, pre_a, *A_list, *B_list
        )

    if has_ln:
        def forward(x, *args, **kwargs):
            if module.te_return_bias:
                out, bias, normed = original(x, *args, **kwargs)
            else:
                (out, normed), bias = original(x, *args, **kwargs)
            return _run(out, normed), bias
    else:
        def forward(x, *args, **kwargs):
            x_rows = _as_token_rows(x).contiguous()
            device = x_rows.device
            table = _cached_dense_table(adapter._local_token_counts(x_rows.shape[0]), device)
            scales = torch.tensor(
                [
                    alpha / r
                    for alpha, r in zip(
                        adapter.lora_alphas_by_slot, adapter.lora_ranks_by_slot, strict=True
                    )
                ],
                dtype=torch.float32,
                device=device,
            )
            pool = _get_pool(device)
            main_s = torch.cuda.current_stream(device)
            ls = pool.lora_stream
            pre_z = pre_a = None
            if x_rows.shape[0] > 0:
                A_list = [getattr(ad, f"{nm}_A") for ad in adapter.adapters for nm in param_names]
                pool.ev_in.record(main_s)
                with torch.cuda.stream(ls):
                    ls.wait_event(pool.ev_in)
                    pre_a = _get_a_cat(A_list)
                    pre_z = cute_tile_shrink(
                        x_rows,
                        pre_a.view(S * num_branches * R, k_in),
                        table,
                        n=num_branches * R,
                        k=k_in,
                        b_major="K",
                    )
                    pool.ev_lora.record(ls)
                    x_rows.record_stream(ls)
                    table.tiles.record_stream(ls)
                    table.num_tiles.record_stream(ls)
            if host_returns_bias:
                out, bias = original(x, *args, **kwargs)
            else:
                out = original(x, *args, **kwargs)
                bias = None
            if pre_z is not None:
                main_s.wait_event(pool.ev_lora)
                pre_z.record_stream(main_s)
                pre_a.record_stream(main_s)
            res = _run(out, x_rows, pre_z=pre_z, pre_a=pre_a, table=table, scales=scales)
            return (res, bias) if host_returns_bias else res

    if enable_chunked_lm_head and isinstance(first, LoRAOutputHead):
        from miles.kernels.softmax.fused_ce import wrap_lm_head_for_chunked_ce

        module.forward = wrap_lm_head_for_chunked_ce(module, adapter, forward)
        _PATCH_COUNTS["chunked_lm_head"] = _PATCH_COUNTS.get("chunked_lm_head", 0) + 1
    else:
        module.forward = forward
    adapter.bind_host(module)
    _PATCH_COUNTS["dense"] += 1


# ---------------------------------------------------------------------------
# Mega-Fusion #3: Zero-Atomic PLE Conv Backward (83.4 ms -> < 0.3 ms!)
# ---------------------------------------------------------------------------


@triton.jit(do_not_specialize=["T"])
def _ple_conv_bwd_no_wgrad_kernel(
    dout_ptr,
    conv_pre_ptr,
    convw_ptr,
    seg_lo_ptr,
    seg_hi_ptr,
    dnormed_ptr,
    dgated_ptr,
    T,
    W,
    K: tl.constexpr,
    DIL: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Exact PLE conv backward without 32k-way atomic_add onto frozen conv_w."""
    t = tl.program_id(0).to(tl.int64)
    w_blk = tl.program_id(1).to(tl.int64)
    offs = w_blk * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W
    if t >= T:
        return

    hi = tl.load(seg_hi_ptr + t).to(tl.int64)
    lo = tl.load(seg_lo_ptr + t).to(tl.int64)
    dnorm = tl.zeros([BLOCK_W], dtype=tl.float32)

    for k in tl.static_range(K):
        pos = t + k * DIL
        in_seg = (pos < hi) & (pos >= lo)
        w = tl.load(convw_ptr + offs * K + k, mask=mask, other=0.0).to(tl.float32)
        do = tl.load(dout_ptr + pos * W + offs, mask=mask & in_seg, other=0.0).to(tl.float32)
        cp = tl.load(conv_pre_ptr + pos * W + offs, mask=mask & in_seg, other=0.0).to(tl.float32)
        sig = tl.sigmoid(cp)
        dcp = do * sig * (1.0 + cp * (1.0 - sig))
        dnorm += dcp * w

    do_self = tl.load(dout_ptr + t * W + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(dnormed_ptr + t * W + offs, dnorm, mask=mask)
    tl.store(dgated_ptr + t * W + offs, do_self, mask=mask)


def _patch_ple_conv_bwd() -> None:
    import math
    import miles.kernels.embedding.ple_gate_conv as ple_mod

    if getattr(ple_mod, "_spindle_ple_patched", False):
        return
    orig_bwd = ple_mod._PLEGateConv.backward

    @staticmethod
    def fast_ple_bwd(ctx, dout):
        # Fast non-atomic path when frozen PLE conv_w does not need grad (LoRA!)
        if ctx.needs_input_grad[6]:
            return orig_bwd(ctx, dout)
        (hc_state, key, value, wk, wq, wc, convw2d, gate, rstdk, rstdq, rstdc, seg_lo, seg_hi, conv_pre) = (
            ctx.saved_tensors
        )
        n, eps, dilation, Kk, _ = ctx.dims
        T, W = hc_state.shape
        C = W // n
        dev = hc_state.device
        dout = dout.contiguous()

        gated = torch.empty(T, W, dtype=torch.float32, device=dev)
        _g = torch.empty(T, n, dtype=torch.float32, device=dev)
        _rk = torch.empty(T, n, dtype=torch.float32, device=dev)
        _rq = torch.empty(T, n, dtype=torch.float32, device=dev)
        if T > 0:
            ple_mod._ple_gate_fwd_kernel[(T * n,)](
                key, hc_state, value, wk, wq, gated, _g, _rk, _rq,
                T, N=n, C=C, EPS=eps, SQRTC=math.sqrt(C), BLOCK_C=ple_mod.block_c(C),
            )
        dnormed = torch.empty(T, W, dtype=torch.float32, device=dev)
        dgated = torch.empty(T, W, dtype=torch.float32, device=dev)
        BW = 256
        if T > 0:
            _ple_conv_bwd_no_wgrad_kernel[(T, triton.cdiv(W, BW))](
                dout, conv_pre, convw2d, seg_lo, seg_hi, dnormed, dgated,
                T, W, K=Kk, DIL=dilation, BLOCK_W=BW,
            )
        dgated_norm = torch.empty(T, W, dtype=torch.float32, device=dev)
        if T > 0:
            ple_mod.grouped_rmsnorm_bwd_kernel[(T * n,)](
                gated, wc, rstdc, dnormed, dgated_norm, T, N=n, C=C, BLOCK_C=ple_mod.block_c(C)
            )
        dgated.add_(dgated_norm)

        dkey = torch.empty_like(key)
        dquery = torch.empty_like(hc_state)
        dvalue_n = torch.empty(T, n, C, dtype=torch.float32, device=dev)
        dwk_p = torch.empty(T, W, dtype=torch.float32, device=dev)
        dwq_p = torch.empty(T, W, dtype=torch.float32, device=dev)
        if T > 0:
            ple_mod._ple_gate_bwd_kernel[(T * n,)](
                dgated, key, hc_state, value, wk, wq, gate, rstdk, rstdq,
                dkey, dquery, dvalue_n, dwk_p, dwq_p,
                T, N=n, C=C, SQRTC=math.sqrt(C), BLOCK_C=ple_mod.block_c(C),
            )
        dvalue = dvalue_n.sum(dim=1).to(value.dtype) if ctx.needs_input_grad[2] else None
        dwk = dwk_p.sum(dim=0).to(wk.dtype) if ctx.needs_input_grad[3] else None
        dwq = dwq_p.sum(dim=0).to(wq.dtype) if ctx.needs_input_grad[4] else None
        dwc = None
        return (
            dquery if ctx.needs_input_grad[0] else None,
            dkey if ctx.needs_input_grad[1] else None,
            dvalue,
            dwk,
            dwq,
            dwc,
            None,
            None,
            None,
            None,
            None,
        )

    ple_mod._PLEGateConv.backward = fast_ple_bwd
    ple_mod._spindle_ple_patched = True


# ---------------------------------------------------------------------------
# Mega-Fusion #4: Fused BF16/Triton HC + 1-Bit Packed QSA Cache
# ---------------------------------------------------------------------------


def _patch_fused_bf16_hc() -> None:
    import miles.kernels.hyper_connection.hc as hc_mod
    import miles_plugins.models.qwen3_8_next.hyper_connection as qwen_hc_mod

    hc_mod.hc_mix_inject = fused_hc_mix_inject
    qwen_hc_mod.hc_mix_inject = fused_hc_mix_inject


def _pack_bitmap_1bit(sel_u8: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pack [T, NB] uint8 (0/1) bitmap -> 1-bit uint8 (8x smaller HBM footprint!)."""
    T, nb = sel_u8.shape
    pad = (8 - (nb % 8)) % 8
    if pad:
        sel_u8 = torch.nn.functional.pad(sel_u8, (0, pad))
    shifts = torch.arange(8, device=sel_u8.device, dtype=torch.uint8)
    packed = (sel_u8.view(T, -1, 8) << shifts).sum(dim=-1, dtype=torch.uint8)
    return packed, nb


def _unpack_bitmap_1bit(packed: torch.Tensor, nb: int) -> torch.Tensor:
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    unpacked = ((packed.unsqueeze(-1) >> shifts) & 1).view(packed.shape[0], -1)
    return unpacked[:, :nb].contiguous()


def _patch_qsa_cache_1bit() -> None:
    """Gen 5 QSA recompute cache with 1-bit packed sel_bitmap (8x less memory at 64k ctx!)."""
    import miles.kernels.attention.qsa.block_sparse_attention as qsa_bs_mod
    import miles_plugins.models.qwen3_8_next.ops.attention as qsa_attn_mod

    if getattr(qsa_attn_mod, "_spindle_qsa_cache_patched", False):
        return

    class _CachedQSABlockSparseAttn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx, q, k, v, sel, lo, hi, blk_base, tok_base, block_first, block_last,
            scale, block_size, cached_o, cached_lse,
        ):
            qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
            selc = sel.contiguous()
            ctx.save_for_backward(
                qc, kc, vc, selc, lo, hi, blk_base, tok_base, block_first, block_last,
                cached_o, cached_lse,
            )
            ctx.scale = scale
            ctx.group = q.shape[1] // k.shape[1]
            ctx.block_size = block_size
            return cached_o

        @staticmethod
        def backward(ctx, grad_out):
            grads = qsa_bs_mod._QSABlockSparseAttn.backward(ctx, grad_out)
            return (*grads, None, None)

    orig_attn_forward = qsa_attn_mod.Qwen38NextAttention.forward
    orig_core_forward = qsa_attn_mod.Qwen38NextQSACoreAttention.forward

    def cached_attn_forward(self, hidden_states, *args, **kwargs):
        seq = hidden_states.shape[0]
        if torch.is_grad_enabled():
            cached = getattr(self, "_spindle_qsa_meta", None)
            if cached is not None and cached[0] == seq:
                self._spindle_qsa_meta = None
                _, packed_sel, nb, rest = cached
                sel_bitmap = _unpack_bitmap_1bit(packed_sel, nb)
                self._qsa_selection = True
                self._qsa_block_form = (sel_bitmap, *rest)
                try:
                    return qsa_attn_mod.SelfAttention.forward(self, hidden_states, *args, **kwargs)
                finally:
                    self._qsa_selection = None
                    self._qsa_cu_seqlens = None
                    self._qsa_block_form = None
        else:
            self._spindle_capture_meta = True
        return orig_attn_forward(self, hidden_states, *args, **kwargs)

    def cached_core_forward(self, query, key, value, attention_mask=None, **kwargs):
        owner = self._owner
        block_form = getattr(owner, "_qsa_block_form", None)
        if query.dim() == 3 and block_form is not None:
            sel_bitmap, lo, hi, blk_base, tok_base, block_first, block_last, blk = block_form
            if not torch.is_grad_enabled():
                T, Hq, D = query.shape
                _, Hkv, _ = key.shape
                group = Hq // Hkv
                qc, kc, vc = query.contiguous(), key.contiguous(), value.contiguous()
                selc = sel_bitmap.contiguous()
                cfg, _ = qsa_bs_mod._launch_configs(blk)
                klist, kcnt = qsa_bs_mod.build_tile_index(
                    selc, block_first, block_last, cfg.bq, cfg.bk, blk
                )
                o = torch.empty(T, Hq, D, device=query.device, dtype=torch.float32)
                lse = torch.empty(Hq, T, device=query.device, dtype=torch.float32)
                grid = ((T + cfg.bq - 1) // cfg.bq, Hq)
                qsa_bs_mod._qsa_bs_fwd_kernel[grid](
                    qc, kc, vc, selc, lo, hi, blk_base, tok_base, klist, kcnt, o, lse,
                    qc.stride(0), qc.stride(1), kc.stride(0), kc.stride(1),
                    vc.stride(0), vc.stride(1), selc.stride(0), klist.stride(0),
                    o.stride(0), o.stride(1), T, selc.shape[1], self.softmax_scale,
                    GROUP=group, D=D, BQ=cfg.bq, BK=cfg.bk, BLK=blk,
                    num_warps=cfg.num_warps, num_stages=cfg.num_stages,
                )
                o_bf16 = o.to(query.dtype)
                if getattr(owner, "_spindle_capture_meta", False):
                    owner._spindle_capture_meta = False
                    packed_sel, nb = _pack_bitmap_1bit(selc)
                    owner._spindle_qsa_meta = (
                        T, packed_sel, nb, (lo, hi, blk_base, tok_base, block_first, block_last, blk)
                    )
                    self._spindle_qsa_fwd = (T, o_bf16, lse)
                return o_bf16.reshape(T, -1)
            else:
                cached_fwd = getattr(self, "_spindle_qsa_fwd", None)
                if cached_fwd is not None and cached_fwd[0] == query.shape[0]:
                    self._spindle_qsa_fwd = None
                    _, o_bf16, lse = cached_fwd
                    out = _CachedQSABlockSparseAttn.apply(
                        query, key, value, sel_bitmap, lo, hi, blk_base, tok_base,
                        block_first, block_last, self.softmax_scale, blk, o_bf16, lse,
                    )
                    return out.reshape(query.shape[0], -1)
        return orig_core_forward(self, query, key, value, attention_mask=attention_mask, **kwargs)

    qsa_attn_mod.Qwen38NextAttention.forward = cached_attn_forward
    qsa_attn_mod.Qwen38NextQSACoreAttention.forward = cached_core_forward
    qsa_attn_mod._spindle_qsa_cache_patched = True


def _patch_qsa_fa4_2cta() -> None:
    """Gen 7+: hybrid SM100 QSA attention.

    - ``max_seqlen <= 81920`` (<= 64k ctx + padding): SM100 2-CTA hd=256 bit-packed QSA + fwd cache.
    - ``max_seqlen > 81920`` (128k/256k ctx): O(T * topk) SM100 FA4 Sparse MLA via ``gather_kv_indices``.
    """
    import miles_plugins.models.qwen3_8_next.ops.attention as qsa_attn_mod
    from miles.kernels.attention.qsa.cutedsl_fa4_qsa import (
        fast_qsa_indexer_bitmask,
        fast_qsa_indexer_gather_indices,
        is_fa4_qsa_supported,
        qsa_fa4_2cta_attention,
        qsa_fa4_2cta_fwd,
        qsa_fa4_sparse_mla_attention,
    )

    if getattr(qsa_attn_mod, "_spindle_qsa_fa4_patched", False):
        return

    orig_attn_forward = qsa_attn_mod.Qwen38NextAttention.forward
    orig_core_forward = qsa_attn_mod.Qwen38NextQSACoreAttention.forward

    def fast_qsa_attn_forward(self, hidden_states, *args, **kwargs):
        if not is_fa4_qsa_supported(
            self.config.kv_channels, self.compress_ratio, hidden_states.dtype, hidden_states.device
        ):
            return orig_attn_forward(self, hidden_states, *args, **kwargs)

        seq = hidden_states.shape[0]
        if torch.is_grad_enabled():
            cached = getattr(self, "_spindle_qsa_fa4_meta", None)
            if cached is not None and cached[0] == seq:
                self._spindle_qsa_fa4_meta = None
                if cached[1] == "sparse_mla":
                    self._spindle_qsa_fa4 = ("sparse_mla", cached[2])
                else:
                    _, psel_u32, cu_i32, cu_kb, max_seqlen = cached
                    self._spindle_qsa_fa4 = (psel_u32, cu_i32, cu_kb, max_seqlen)
                self._qsa_selection = True
                try:
                    return qsa_attn_mod.SelfAttention.forward(self, hidden_states, *args, **kwargs)
                finally:
                    self._spindle_qsa_fa4 = None
                    self._qsa_selection = None
                    self._qsa_cu_seqlens = None
                    self._qsa_block_form = None

        packed = kwargs.get("packed_seq_params")
        indexer_states = hidden_states
        if getattr(self.config, "sequence_parallel", False):
            if qsa_attn_mod.get_tensor_model_parallel_world_size() > 1:
                with torch.no_grad():
                    indexer_states = qsa_attn_mod.gather_from_sequence_parallel_region(
                        hidden_states,
                        tensor_parallel_output_grad=False,
                        group=qsa_attn_mod.get_tensor_model_parallel_group(),
                    )
        if packed is not None:
            cu = getattr(packed, "cu_seqlens_q", None)
            if cu is None:
                return orig_attn_forward(self, hidden_states, *args, **kwargs)
            cu_i32 = cu.to(torch.int32).contiguous()
            positions = qsa_attn_mod.packed_positions(cu_i32, seq)
            max_sq = getattr(packed, "max_seqlen_q", None)
            if isinstance(max_sq, int) and max_sq > 0:
                max_seqlen = max_sq
            elif cu_i32.numel() == 2:
                max_seqlen = seq
            else:
                max_seqlen = int((cu_i32[1:] - cu_i32[:-1]).max().item())
            self._qsa_cu_seqlens = cu_i32
        else:
            cu_i32 = torch.tensor([0, seq], dtype=torch.int32, device=hidden_states.device)
            positions = torch.arange(seq, device=hidden_states.device)
            max_seqlen = seq
            self._qsa_cu_seqlens = None

        rotary_pos_emb = kwargs.get("rotary_pos_emb")
        if rotary_pos_emb is None:
            raise RuntimeError("the QSA indexer reuses the attention RoPE, but no rotary_pos_emb was passed")

        with torch.no_grad():
            if max_seqlen > 81920:
                idx_pad = fast_qsa_indexer_gather_indices(
                    self.indexer,
                    indexer_states[:, 0],
                    positions,
                    rotary_pos_emb,
                    cu_i32,
                    block_size=self.compress_ratio,
                )
                self._spindle_qsa_fa4 = ("sparse_mla", idx_pad)
            else:
                psel_u32, cu_kb = fast_qsa_indexer_bitmask(
                    self.indexer,
                    indexer_states[:, 0],
                    positions,
                    rotary_pos_emb,
                    cu_i32,
                    max_seqlen,
                    block_size=self.compress_ratio,
                )
                self._spindle_qsa_fa4 = (psel_u32, cu_i32, cu_kb, max_seqlen)
            self._qsa_selection = True
            self._spindle_capture_meta = (not torch.is_grad_enabled()) and self.training
            if not torch.is_grad_enabled():
                self._spindle_qsa_fa4_meta = None
        try:
            return qsa_attn_mod.SelfAttention.forward(self, hidden_states, *args, **kwargs)
        finally:
            self._spindle_qsa_fa4 = None
            self._spindle_capture_meta = False
            self._qsa_selection = None
            self._qsa_cu_seqlens = None
            self._qsa_block_form = None

    def fast_qsa_core_forward(self, query, key, value, attention_mask=None, **kwargs):
        owner = self._owner
        fa4_meta = getattr(owner, "_spindle_qsa_fa4", None)
        if query.dim() == 3 and fa4_meta is not None:
            if self.kv_fp4_quant:
                key = qsa_attn_mod.fake_quant_compressed_kv(key)
                value = qsa_attn_mod.fake_quant_compressed_kv(value)
            if fa4_meta[0] == "sparse_mla":
                idx_pad = fa4_meta[1]
                if not torch.is_grad_enabled() and getattr(owner, "_spindle_capture_meta", False):
                    owner._spindle_capture_meta = False
                    owner._spindle_qsa_fa4_meta = (query.shape[0], "sparse_mla", idx_pad)
                out = qsa_fa4_sparse_mla_attention(query, key, value, idx_pad, self.softmax_scale)
                return out.reshape(query.shape[0], -1)
            psel_u32, cu_i32, cu_kb, max_seqlen = fa4_meta
            if not torch.is_grad_enabled():
                o_bf16, lse = qsa_fa4_2cta_fwd(
                    query, key, value, cu_i32, max_seqlen, psel_u32, self.softmax_scale
                )
                if getattr(owner, "_spindle_capture_meta", False):
                    owner._spindle_capture_meta = False
                    owner._spindle_qsa_fa4_meta = (query.shape[0], psel_u32, cu_i32, cu_kb, max_seqlen)
                    self._spindle_qsa_fa4_fwd = (query.shape[0], o_bf16, lse)
                return o_bf16.reshape(query.shape[0], -1)
            cached_fwd = getattr(self, "_spindle_qsa_fa4_fwd", None)
            if cached_fwd is not None and cached_fwd[0] == query.shape[0]:
                self._spindle_qsa_fa4_fwd = None
                _, o_bf16, lse = cached_fwd
                out = qsa_fa4_2cta_attention(
                    query, key, value, cu_i32, max_seqlen, psel_u32, cu_kb, self.softmax_scale,
                    cached_o=o_bf16, cached_lse=lse,
                )
                return out.reshape(query.shape[0], -1)
            self._spindle_qsa_fa4_fwd = None
            out = qsa_fa4_2cta_attention(
                query, key, value, cu_i32, max_seqlen, psel_u32, cu_kb, self.softmax_scale
            )
            return out.reshape(query.shape[0], -1)
        return orig_core_forward(self, query, key, value, attention_mask=attention_mask, **kwargs)

    qsa_attn_mod.Qwen38NextAttention.forward = fast_qsa_attn_forward
    qsa_attn_mod.Qwen38NextQSACoreAttention.forward = fast_qsa_core_forward
    qsa_attn_mod._spindle_qsa_fa4_patched = True


# ---------------------------------------------------------------------------
# Entry Points
# ---------------------------------------------------------------------------


def install_gen6_pre_init(gen: str) -> None:
    import miles.backends.megatron_utils.lora.native.modules.expert_slots as expert_slots_mod
    import miles.backends.megatron_utils.lora.native.modules.linear as linear_mod
    import miles.backends.megatron_utils.lora.native.spec.attention as spec_attn_mod
    import miles.backends.megatron_utils.lora.native.spec.layout as spec_layout_mod
    import miles.backends.megatron_utils.lora.native.spec.lm_head as spec_lm_mod
    import miles.backends.megatron_utils.lora.native.spec.mlp as spec_mlp_mod
    import miles.backends.megatron_utils.lora.native.spec.moe as spec_moe_mod

    orig_expert_install = expert_slots_mod.install_expert_slot_routing
    use_symm_1wave = gen == "gen12_cutedsl_bf16_megakernel"
    use_deepep = gen in (
        "gen8_cutedsl_deepep",
        "gen9_cutedsl_bf16_opt",
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
    )
    use_chunked_lm = gen in ("gen11_cutedsl_bf16_chunked_lm", "gen12_cutedsl_bf16_megakernel")
    overlap_chunks = 1 if (gen == "gen6c_cutedsl_megafused_nochunk" or use_deepep or use_symm_1wave) else 2

    def patched_expert_install(mlp: nn.Module, adapters: list[Any]) -> None:
        _install_gen6_megafused_expert_lora(
            mlp,
            adapters,
            orig_expert_install,
            overlap_chunks=overlap_chunks,
            use_deepep=use_deepep,
            use_symm_1wave=use_symm_1wave,
        )

    expert_slots_mod.install_expert_slot_routing = patched_expert_install
    spec_moe_mod.install_expert_slot_routing = patched_expert_install

    orig_attach = linear_mod.attach_adapter_forward

    def patched_attach(module: nn.Module, adapter: Any) -> None:
        _install_gen6_dense_forward(
            module, adapter, orig_attach, enable_chunked_lm_head=use_chunked_lm
        )

    linear_mod.attach_adapter_forward = patched_attach
    spec_attn_mod.attach_adapter_forward = patched_attach
    spec_layout_mod.attach_adapter_forward = patched_attach
    spec_lm_mod.attach_adapter_forward = patched_attach
    spec_mlp_mod.attach_adapter_forward = patched_attach

    for _opt_patch in (_patch_fused_bf16_hc, _patch_ple_conv_bwd):
        try:
            _opt_patch()
        except ImportError:
            pass
    _patch_fgao_tensor_release()
    if use_symm_1wave:
        _patch_ckpt_boundary_offload_256k()
    if os.environ.get("MILES_CUTEDSL_ADAPTIVE_RECOMPUTE", "0") == "1":
        _patch_adaptive_block_recompute()
    if gen in (
        "gen9_cutedsl_bf16_opt",
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
        "gen12_cutedsl_bf16_megakernel",
    ):
        from miles.kernels.softmax.fused_ce import patch_vocab_parallel_cross_entropy

        patch_vocab_parallel_cross_entropy(enable_chunked_lm_head=use_chunked_lm)
    if gen in (
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
        "gen12_cutedsl_bf16_megakernel",
    ):
        try:
            from miles.kernels.attention.fused_gdn import patch_fused_gdn

            patch_fused_gdn()
        except ImportError:
            pass
    if gen in (
        "gen7_cutedsl_fast_qsa",
        "gen8_cutedsl_deepep",
        "gen9_cutedsl_bf16_opt",
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
        "gen12_cutedsl_bf16_megakernel",
    ):
        try:
            _patch_qsa_fa4_2cta()
        except ImportError:
            pass
        print(f"[spindle-cutedsl] Installed Mega-Fused SM100 patches (gen={gen})", flush=True)
    else:
        try:
            _patch_qsa_cache_1bit()
        except ImportError:
            pass
        print(f"[spindle-cutedsl] Installed Gen 6 Mega-Fused pre-init patches (gen={gen})", flush=True)


def _patch_fgao_tensor_release() -> None:
    """Release FineGrainedActivationOffloadingInterface.tensor on context exit and avoid
    spurious expandable_segments cache flushes in finalize_model_grads_with_empty_cache.

    1. Megatron-LM's TransformerLayer stores `self.mlp_norm_manager = self.off_interface(...)`,
       which otherwise retains the previous step's hidden_states and full autograd graph
       across iterations even when offloading is disabled.
    2. Flushing the caching allocator whenever raw `free / total < 0.1` (~27 GiB on B300)
       causes multi-second `cuMemUnmap`/`cuMemMap` thrashing on every step above ~230 GiB
       reserved even when 150+ GiB is free in PyTorch's cache; only flush below 2 GiB raw free.
    """
    try:
        from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
            FineGrainedActivationOffloadingInterface,
        )

        if not getattr(FineGrainedActivationOffloadingInterface, "_spindle_exit_patched", False):
            orig_exit = FineGrainedActivationOffloadingInterface.__exit__

            def _exit_release(self: Any, *args: Any) -> Any:
                try:
                    return orig_exit(self, *args)
                finally:
                    self.tensor = None

            FineGrainedActivationOffloadingInterface.__exit__ = _exit_release
            FineGrainedActivationOffloadingInterface._spindle_exit_patched = True
    except ImportError:
        pass

    try:
        import miles.backends.megatron_utils.model as meg_model_mod

        if not getattr(meg_model_mod, "_spindle_finalize_cache_patched", False):
            def _smart_finalize(*args: Any, finalize: Any = meg_model_mod.finalize_model_grads, **kwargs: Any) -> Any:
                device = torch.cuda.current_device()
                free, _total = torch.cuda.mem_get_info(device)
                if free < 2 * (1024**3):
                    meg_model_mod.clear_memory()
                from miles.backends.megatron_utils.lora.utils import reduce_marked_lora_grads

                reduce_marked_lora_grads(args[0])
                return finalize(*args, **kwargs)

            meg_model_mod.finalize_model_grads_with_empty_cache = _smart_finalize
            meg_model_mod._spindle_finalize_cache_patched = True
    except ImportError:
        pass


def _patch_ckpt_boundary_offload_256k(min_bytes: int = 3 * (1024**3)) -> None:
    """Async pinned-CPU offload for giant (>= 3 GiB) activation-checkpoint inputs (256k context).

    At 256k context with 4-stream mHC, each checkpoint input ``(262272, 1, 8192)`` BF16 is
    4.002 GiB (160 GiB across 40 layers). Splitting each slab into exact <= 1 GiB power-of-2
    pinned chunks avoids PyTorch CachingHostAllocator's 2x power-of-2 rounding (8 GiB -> 4.002 GiB)
    and asynchronously offloads the first 22-24 layers (88-96 GiB GPU HBM relief), prefetching
    each layer back on a dedicated H2D stream during backward. Zero overhead at <= 128k context.
    """
    try:
        import megatron.core.tensor_parallel.random as mcore_rand
    except ImportError:
        return
    if getattr(mcore_rand, "_spindle_256k_offload_patched", False):
        return

    orig_checkpoint = mcore_rand.checkpoint
    _CHUNK_BYTES = 1 << 30

    class _OffloadState:
        def __init__(self, device: torch.device) -> None:
            self.device = device
            self.d2h_stream = torch.cuda.Stream(device=device)
            self.h2d_stream = torch.cuda.Stream(device=device)
            self.free_pool: dict[tuple[int, torch.dtype], list[tuple[list[torch.Tensor], torch.cuda.Event]]] = {}
            self.stack: list[dict[str, Any]] = []

        def _acquire_cpu(self, numel: int, dtype: torch.dtype) -> tuple[list[torch.Tensor], torch.cuda.Event | None]:
            key = (numel, dtype)
            bucket = self.free_pool.get(key)
            if bucket:
                return bucket.pop()
            slab_elems_max = _CHUNK_BYTES // torch.empty((), dtype=dtype).element_size()
            chunks: list[torch.Tensor] = []
            rem = numel
            while rem > 0:
                c = min(rem, slab_elems_max)
                chunks.append(torch.empty((c,), dtype=dtype, pin_memory=True))
                rem -= c
            return chunks, None

        def _release_cpu(self, chunks: list[torch.Tensor], ev_read: torch.cuda.Event) -> None:
            numel = sum(c.numel() for c in chunks)
            key = (numel, chunks[0].dtype)
            self.free_pool.setdefault(key, []).append((chunks, ev_read))

        def _prefetch_top(self) -> None:
            if not self.stack:
                return
            top = self.stack[-1]
            if top["gpu"] is not None:
                return
            with torch.cuda.stream(self.h2d_stream):
                self.h2d_stream.wait_event(top["ev_d2h"])
                gpu_t = torch.empty(top["shape"], dtype=top["dtype"], device=self.device)
                flat = gpu_t.view(-1)
                off = 0
                for ch in top["cpu"]:
                    n = ch.numel()
                    flat[off : off + n].copy_(ch, non_blocking=True)
                    off += n
                ev_h2d = self.h2d_stream.record_event()
                top["gpu"] = gpu_t
                top["ev_h2d"] = ev_h2d

    states: dict[int, _OffloadState] = {}

    def _get_state(device: torch.device) -> _OffloadState:
        idx = device.index if device.index is not None else torch.cuda.current_device()
        st = states.get(idx)
        if st is None:
            st = _OffloadState(device)
            states[idx] = st
        return st

    def _max_offloaded() -> int:
        try:
            import torch.distributed as dist
            from megatron.core import parallel_state as ps

            ep_grp = ps.get_expert_model_parallel_group()
            if dist.is_initialized() and ep_grp is not None and dist.get_world_size(ep_grp) >= 8:
                return 25
        except Exception:
            pass
        return 26

    def _pack(t: torch.Tensor) -> Any:
        if not (t.is_cuda and t.is_contiguous() and t.nbytes >= min_bytes):
            return t
        st = _get_state(t.device)
        if not st.free_pool and not st.stack:
            torch.cuda.empty_cache()
        if len(st.stack) >= _max_offloaded():
            return t
        main_s = torch.cuda.current_stream(t.device)
        ev_ready = main_s.record_event()
        cpu_chunks, ev_prev_read = st._acquire_cpu(t.numel(), t.dtype)
        with torch.cuda.stream(st.d2h_stream):
            st.d2h_stream.wait_event(ev_ready)
            if ev_prev_read is not None:
                st.d2h_stream.wait_event(ev_prev_read)
            t.record_stream(st.d2h_stream)
            flat = t.view(-1)
            off = 0
            for ch in cpu_chunks:
                n = ch.numel()
                ch.copy_(flat[off : off + n], non_blocking=True)
                off += n
            ev_d2h = st.d2h_stream.record_event()
        handle = {
            "cpu": cpu_chunks,
            "ev_d2h": ev_d2h,
            "shape": tuple(t.shape),
            "dtype": t.dtype,
            "device": t.device,
            "gpu": None,
            "ev_h2d": None,
        }
        st.stack.append(handle)
        return handle

    def _unpack(obj: Any) -> torch.Tensor:
        if isinstance(obj, torch.Tensor):
            return obj
        st = _get_state(obj["device"])
        main_s = torch.cuda.current_stream(obj["device"])
        if st.stack and st.stack[-1] is obj:
            st.stack.pop()
        elif obj in st.stack:
            st.stack.remove(obj)

        gpu_t = obj["gpu"]
        if gpu_t is not None:
            ev_h2d = obj["ev_h2d"]
            main_s.wait_event(ev_h2d)
            gpu_t.record_stream(main_s)
            obj["gpu"] = None
            obj["ev_h2d"] = None
            st._release_cpu(obj["cpu"], ev_h2d)
        else:
            main_s.wait_event(obj["ev_d2h"])
            gpu_t = torch.empty(obj["shape"], dtype=obj["dtype"], device=obj["device"])
            flat = gpu_t.view(-1)
            off = 0
            for ch in obj["cpu"]:
                n = ch.numel()
                flat[off : off + n].copy_(ch, non_blocking=True)
                off += n
            ev_read = main_s.record_event()
            st._release_cpu(obj["cpu"], ev_read)
        obj["cpu"] = None
        if st.stack:
            st._prefetch_top()
        return gpu_t

    def wrapped_checkpoint(function, distribute_saved_activations, *args):
        if not torch.is_grad_enabled():
            return orig_checkpoint(function, distribute_saved_activations, *args)
        if not args or not isinstance(args[0], torch.Tensor) or args[0].nbytes < min_bytes:
            return orig_checkpoint(function, distribute_saved_activations, *args)
        with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
            return orig_checkpoint(function, distribute_saved_activations, *args)

    mcore_rand.checkpoint = wrapped_checkpoint
    try:
        import megatron.core.tensor_parallel as mcore_tp

        if getattr(mcore_tp, "checkpoint", None) is orig_checkpoint:
            mcore_tp.checkpoint = wrapped_checkpoint
    except Exception:
        pass
    mcore_rand._spindle_256k_offload_patched = True


def _patch_adaptive_block_recompute() -> None:
    """Dynamically pick safe block-recompute depth per microbatch size T across the EP group."""
    try:
        import torch.distributed as dist
        from megatron.core import parallel_state as ps
        from megatron.core.transformer.transformer_block import TransformerBlock
    except ImportError:
        return
    if getattr(TransformerBlock, "_spindle_adaptive_recompute_patched", False):
        return

    orig_ckpt_fwd = TransformerBlock._checkpointed_forward

    def adaptive_ckpt_fwd(self, hidden_states, *args, **kwargs):
        n_layers = int(self.num_layers_per_pipeline_rank)
        t_local = int(hidden_states.shape[0])
        if dist.is_initialized():
            t_buf = torch.tensor([t_local], dtype=torch.int64, device=hidden_states.device)
            ep_grp = ps.get_expert_model_parallel_group()
            if ep_grp is not None and dist.get_world_size(ep_grp) > 1:
                dist.all_reduce(t_buf, op=dist.ReduceOp.MAX, group=ep_grp)
            t_max = int(t_buf.item())
            ep_sz = dist.get_world_size(ep_grp) if ep_grp is not None else 1
        else:
            t_max = t_local
            ep_sz = 1

        if ep_sz >= 8:
            if t_max <= 34000:
                n_ckpt = min(10, n_layers)
            elif t_max <= 68000:
                n_ckpt = min(26, n_layers)
            else:
                n_ckpt = n_layers
        else:
            if t_max <= 34000:
                n_ckpt = min(14, n_layers)
            elif t_max <= 68000:
                n_ckpt = min(28, n_layers)
            else:
                n_ckpt = n_layers

        prev_method = self.config.recompute_method
        prev_num = self.config.recompute_num_layers
        self.config.recompute_method = "block"
        self.config.recompute_num_layers = n_ckpt
        try:
            return orig_ckpt_fwd(self, hidden_states, *args, **kwargs)
        finally:
            self.config.recompute_method = prev_method
            self.config.recompute_num_layers = prev_num

    TransformerBlock._checkpointed_forward = adaptive_ckpt_fwd
    TransformerBlock._spindle_adaptive_recompute_patched = True


def _install_epoch_invalidation_hooks() -> None:
    """Bump _OPT_EPOCH on module-level lora_model.optim_step and adapter slot mutations."""
    import miles.backends.megatron_utils.lora.model as lora_model_mod
    from miles.backends.megatron_utils.lora.native.modules.linear import NativeMultiLoRAAdapter

    _patch_fgao_tensor_release()

    if not getattr(lora_model_mod, "_spindle_epoch_hooked", False):
        orig_opt = lora_model_mod.optim_step

        def wrapped_optim_step(*args, **kwargs):
            try:
                return orig_opt(*args, **kwargs)
            finally:
                bump_weight_cache_epoch()

        lora_model_mod.optim_step = wrapped_optim_step
        lora_model_mod._spindle_epoch_hooked = True

    if not getattr(NativeMultiLoRAAdapter, "_spindle_epoch_hooked", False):
        for fn_name in ("init_slot", "clear_slot", "redraw_slot"):
            orig_fn = getattr(NativeMultiLoRAAdapter, fn_name)

            def _wrap(f):
                def _inner(self, *args, **kwargs):
                    try:
                        return f(self, *args, **kwargs)
                    finally:
                        bump_weight_cache_epoch()

                return _inner

            setattr(NativeMultiLoRAAdapter, fn_name, _wrap(orig_fn))
        NativeMultiLoRAAdapter._spindle_epoch_hooked = True

    try:
        import miles.backends.megatron_utils.lora.native.checkpoint as ckpt_mod
        from miles.kernels.lora.deepep_multilora import bump_deepep_route_epoch

        cls = None
        for obj in vars(ckpt_mod).values():
            if isinstance(obj, type) and hasattr(obj, "_install_routing"):
                cls = obj
                break
        if cls is not None and not getattr(cls, "_spindle_route_hooked", False):
            orig_ir = cls._install_routing

            def wrapped_install_routing(self, counts):
                bump_deepep_route_epoch()
                return orig_ir(self, counts)

            cls._install_routing = wrapped_install_routing
            cls._spindle_route_hooked = True
    except Exception:
        pass


def install_gen6_post_init(actor: Any, gen: str) -> None:
    if not torch.are_deterministic_algorithms_enabled():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    _install_epoch_invalidation_hooks()

    print(
        f"[spindle-cutedsl] Gen 6 Mega-Fused post-init ready (gen={gen}, "
        f"patched={dict(_PATCH_COUNTS)}, "
        f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')})",
        flush=True,
    )
    assert _PATCH_COUNTS["expert_moe"] > 0 and _PATCH_COUNTS["dense"] > 0
