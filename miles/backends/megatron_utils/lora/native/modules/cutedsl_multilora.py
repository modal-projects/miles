"""Miles Multi-LoRA MoE & Dense Trainer Integration for Blackwell CuTeDSL SM100 Kernels.

Opt-in generations (selected via MILES_CUTEDSL_MULTILORA_GEN):
- gen1_cutedsl_moe:       CuTeDSL SM100 routed-expert MoE multi-LoRA (tcgen05 + TMA + PDL
                          + GPU zero-copy tile table + TMA-pipelined in-place epilogue
                          + multi-CUDA-stream overlap behind base grouped GEMM).
- gen2_cutedsl_full:      gen1 + CuTeDSL SM100 dense/QKV/shared-expert/lm_head multi-LoRA
                          with multi-CUDA-stream overlap and fused QKV B-row pre-permutation.
- gen3_cutedsl_hc_tf32:   gen2 + TF32 tensor cores for FP32 hyper-connection GEMMs.
- gen4_cutedsl_system:    gen3 + 2-chunk MoE EP all-to-all overlap (shared comm stream)
                          + zero-sync Triton slot-id extractor for moe_permute_fusion.
- gen5_cutedsl_qsa_cache: gen4 + bit-exact QSA forward/indexer recompute cache.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.kernels.lora.cutedsl_multilora import (
    MoETileTable,
    build_dense_tile_table,
    build_moe_tile_table,
    cute_tile_expand_add_,
    cute_tile_shrink,
    cute_tile_wgrad,
    extract_slot_ids_fused,
)

_MEGAFUSED_GENERATIONS = frozenset(
    {
        "gen6_cutedsl_megafused",
        "gen7_cutedsl_fast_qsa",
        "gen8_cutedsl_deepep",
        "gen9_cutedsl_bf16_opt",
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
        "gen12_cutedsl_bf16_megakernel",
    }
)

SUPPORTED_GENERATIONS = frozenset(
    {
        "gen1_cutedsl_moe",
        "gen2_cutedsl_full",
        "gen3_cutedsl_hc_tf32",
        "gen4_cutedsl_system",
        "gen5_cutedsl_qsa_cache",
        *_MEGAFUSED_GENERATIONS,
    }
)


def active_generation() -> str | None:
    gen = os.environ.get("MILES_CUTEDSL_MULTILORA_GEN") or os.environ.get("SPINDLE_MULTILORA_KERNEL_GEN")
    if not gen or gen in ("off", "gen0_stock"):
        return None
    if gen not in SUPPORTED_GENERATIONS:
        raise ValueError(f"Unknown multi-LoRA CuTeDSL generation: {gen!r}")
    return gen


# ---------------------------------------------------------------------------
# Per-device Multi-CUDA-Stream State (base GEMM on main_stream || LoRA on lora_stream)
# ---------------------------------------------------------------------------


class _LoRAStreamPool:
    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.lora_stream = torch.cuda.Stream(device=device)
        self.ev_in = torch.cuda.Event()
        self.ev_base = torch.cuda.Event()
        self.ev_lora = torch.cuda.Event()


_STREAM_POOLS: dict[int, _LoRAStreamPool] = {}
_COMM_STREAMS: dict[int, torch.cuda.Stream] = {}
_PATCH_COUNTS: dict[str, int] = {"expert_moe": 0, "dense": 0}


def _get_comm_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    s = _COMM_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _COMM_STREAMS[idx] = s
    return s


def _get_pool(device: torch.device) -> _LoRAStreamPool:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    pool = _STREAM_POOLS.get(idx)
    if pool is None:
        pool = _LoRAStreamPool(device)
        _STREAM_POOLS[idx] = pool
    return pool


# ---------------------------------------------------------------------------
# Contiguous Base Expert Weight Adoption (zero extra memory, lazy after ckpt load)
# ---------------------------------------------------------------------------


class _ContiguousBaseExperts:
    """Packs frozen TEGroupedLinear weight0..weight{E-1} into contiguous [E, N, K] buffers."""

    def __init__(self, fc1: nn.Module, fc2: nn.Module) -> None:
        num_experts = int(fc1.num_gemms)
        w1_list = [getattr(fc1, f"weight{e}") for e in range(num_experts)]
        w2_list = [getattr(fc2, f"weight{e}") for e in range(num_experts)]
        assert not any(p.requires_grad for p in (*w1_list, *w2_list)), (
            "CuTeDSL expert LoRA requires frozen base expert weights"
        )
        self.E = num_experts
        self.two_I, self.H = w1_list[0].shape
        self.I = self.two_I // 2
        dtype, device = w1_list[0].dtype, w1_list[0].device

        self.w1 = torch.empty((num_experts, self.two_I, self.H), dtype=dtype, device=device)
        self.w2 = torch.empty((num_experts, self.H, self.I), dtype=dtype, device=device)
        with torch.no_grad():
            for e in range(num_experts):
                self.w1[e].copy_(w1_list[e])
                self.w2[e].copy_(w2_list[e])
                w1_list[e].data = self.w1[e]
                w2_list[e].data = self.w2[e]


# ---------------------------------------------------------------------------
# Unified Base + CuTeDSL Multi-LoRA Autograd Functions for Routed Experts
# ---------------------------------------------------------------------------


class _CuTeMultiLoRAFC1(torch.autograd.Function):
    """Unified routed-expert FC1 (fused gate+up): Base grouped_mm || CuTeDSL SM100 Multi-LoRA."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w1_base: torch.Tensor,
        offs: torch.Tensor,
        scales: torch.Tensor,
        table: MoETileTable,
        *slot_params: torch.Tensor,
    ) -> torch.Tensor:
        S = table.num_slots
        E = table.num_experts
        M, H = x.shape
        w1_As = slot_params[0:S]
        w3_As = slot_params[S : 2 * S]
        w1_Bs = slot_params[2 * S : 3 * S]
        w3_Bs = slot_params[3 * S : 4 * S]
        R = w1_As[0].shape[1]
        inter = w1_Bs[0].shape[1]

        ctx.table = table
        ctx.dims = (S, E, R, H, inter)

        if M == 0:
            ctx.save_for_backward(x, x.new_empty((0, 2 * R)), x.new_empty((0,)), x.new_empty((0,)), w1_base, offs, scales)
            return x.new_empty((0, 2 * inter))

        x = x.contiguous()
        pool = _get_pool(x.device)
        main_s = torch.cuda.current_stream(x.device)
        ls = pool.lora_stream

        # Overlap weight packing + CuTeDSL Shrink on lora_stream with Base FC1 on main_stream
        pool.ev_in.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_in)
            a1_cat = torch.stack(
                [torch.cat([w1_As[s].detach(), w3_As[s].detach()], dim=1) for s in range(S)],
                dim=0,
            ).contiguous()
            b1_cat = torch.stack(
                [torch.cat([w1_Bs[s].detach(), w3_Bs[s].detach()], dim=1) for s in range(S)],
                dim=0,
            ).contiguous()
            z1 = cute_tile_shrink(
                x, a1_cat.view(S * E * 2 * R, H), table, n=2 * R, k=H, b_major="K"
            )

        h = F.grouped_mm(x, w1_base.transpose(1, 2), offs=offs)
        pool.ev_base.record(main_s)

        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_base)
            # PDL-chained after Shrink; accumulates directly IN-PLACE into h at ~5.9 TB/s!
            cute_tile_expand_add_(
                z1,
                b1_cat.view(S * E * 2 * inter, R),
                h,
                table,
                k=R,
                w_major="K",
                split_gate_up=True,
                scales=scales,
            )
            pool.ev_lora.record(ls)
            x.record_stream(ls)
            h.record_stream(ls)
            scales.record_stream(ls)
            table.tiles.record_stream(ls)
            table.num_tiles.record_stream(ls)
            for p in slot_params:
                p.record_stream(ls)

        main_s.wait_event(pool.ev_lora)
        z1.record_stream(main_s)
        a1_cat.record_stream(main_s)
        b1_cat.record_stream(main_s)

        ctx.save_for_backward(x, z1, a1_cat, b1_cat, w1_base, offs, scales)
        return h

    @staticmethod
    def backward(ctx, dh: torch.Tensor):
        x, z1, a1_cat, b1_cat, w1_base, offs, scales = ctx.saved_tensors
        table: MoETileTable = ctx.table
        S, E, R, H, inter = ctx.dims

        if dh.shape[0] == 0:
            zero_A = [torch.zeros((E, R, H), dtype=dh.dtype, device=dh.device) for _ in range(2 * S)]
            zero_B = [torch.zeros((E, inter, R), dtype=dh.dtype, device=dh.device) for _ in range(2 * S)]
            return (dh.new_empty((0, H)), None, None, None, None, *zero_A, *zero_B)

        dh = dh.contiguous()
        pool = _get_pool(dh.device)
        main_s = torch.cuda.current_stream(dh.device)
        ls = pool.lora_stream

        # Overlap LoRA (dz + dB_gate + dB_up + dA1) on lora_stream with Base dgrad on main_stream
        pool.ev_in.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_in)
            b1_gate = b1_cat[:, :, :inter, :].contiguous()
            b1_up = b1_cat[:, :, inter:, :].contiguous()
            dz_g = cute_tile_shrink(
                dh,
                b1_gate.view(S * E * inter, R),
                table,
                n=R,
                k=inter,
                b_major="MN",
                scales=scales,
                x_col_offset=0,
            )
            dz_u = cute_tile_shrink(
                dh,
                b1_up.view(S * E * inter, R),
                table,
                n=R,
                k=inter,
                b_major="MN",
                scales=scales,
                x_col_offset=inter,
            )
            dz = torch.cat([dz_g, dz_u], dim=1)
            dB_gate = cute_tile_wgrad(
                dh,
                z1,
                table,
                mw=inter,
                nw=R,
                x_col_offset=0,
                y_col_offset=0,
                transpose_out=False,
                scales=scales,
            )
            dB_up = cute_tile_wgrad(
                dh,
                z1,
                table,
                mw=inter,
                nw=R,
                x_col_offset=inter,
                y_col_offset=R,
                transpose_out=False,
                scales=scales,
            )
            dA1 = cute_tile_wgrad(x, dz, table, mw=H, nw=2 * R, transpose_out=True)

        dx = F.grouped_mm(dh, w1_base, offs=offs)
        pool.ev_base.record(main_s)

        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_base)
            # In-place accumulate dx += dz @ A1 (zero 2.15 GB dx_lora allocation!)
            cute_tile_expand_add_(
                dz,
                a1_cat.view(S * E * 2 * R, H),
                dx,
                table,
                k=2 * R,
                w_major="MN",
                split_gate_up=False,
                scales=None,
            )
            pool.ev_lora.record(ls)
            dh.record_stream(ls)
            x.record_stream(ls)
            z1.record_stream(ls)
            a1_cat.record_stream(ls)
            b1_cat.record_stream(ls)
            dx.record_stream(ls)
            scales.record_stream(ls)
            table.tiles.record_stream(ls)
            table.num_tiles.record_stream(ls)
            table.pair_head.record_stream(ls)
            table.tile_next.record_stream(ls)

        main_s.wait_event(pool.ev_lora)
        dA1.record_stream(main_s)
        dB_gate.record_stream(main_s)
        dB_up.record_stream(main_s)

        d_w1_As = [dA1[s, :, :R, :].contiguous() for s in range(S)]
        d_w3_As = [dA1[s, :, R:, :].contiguous() for s in range(S)]
        d_w1_Bs = [dB_gate[s].contiguous() for s in range(S)]
        d_w3_Bs = [dB_up[s].contiguous() for s in range(S)]
        return (dx, None, None, None, None, *d_w1_As, *d_w3_As, *d_w1_Bs, *d_w3_Bs)


class _CuTeMultiLoRAFC2(torch.autograd.Function):
    """Unified routed-expert FC2 (down): Base grouped_mm || CuTeDSL SM100 Multi-LoRA."""

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        w2_base: torch.Tensor,
        offs: torch.Tensor,
        scales: torch.Tensor,
        table: MoETileTable,
        *slot_params: torch.Tensor,
    ) -> torch.Tensor:
        S = table.num_slots
        E = table.num_experts
        M, inter = a.shape
        w2_As = slot_params[0:S]
        w2_Bs = slot_params[S : 2 * S]
        R = w2_As[0].shape[1]
        H = w2_Bs[0].shape[1]

        ctx.table = table
        ctx.dims = (S, E, R, H, inter)

        if M == 0:
            ctx.save_for_backward(a, a.new_empty((0, R)), a.new_empty((0,)), a.new_empty((0,)), w2_base, offs, scales)
            return a.new_empty((0, H))

        a = a.contiguous()
        pool = _get_pool(a.device)
        main_s = torch.cuda.current_stream(a.device)
        ls = pool.lora_stream

        pool.ev_in.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_in)
            a2_cat = torch.stack([w2_As[s].detach() for s in range(S)], dim=0).contiguous()
            b2_cat = torch.stack([w2_Bs[s].detach() for s in range(S)], dim=0).contiguous()
            z2 = cute_tile_shrink(a, a2_cat.view(S * E * R, inter), table, n=R, k=inter, b_major="K")

        y = F.grouped_mm(a, w2_base.transpose(1, 2), offs=offs)
        pool.ev_base.record(main_s)

        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_base)
            cute_tile_expand_add_(
                z2,
                b2_cat.view(S * E * H, R),
                y,
                table,
                k=R,
                w_major="K",
                split_gate_up=False,
                scales=scales,
            )
            pool.ev_lora.record(ls)
            a.record_stream(ls)
            y.record_stream(ls)
            scales.record_stream(ls)
            table.tiles.record_stream(ls)
            table.num_tiles.record_stream(ls)
            for p in slot_params:
                p.record_stream(ls)

        main_s.wait_event(pool.ev_lora)
        z2.record_stream(main_s)
        a2_cat.record_stream(main_s)
        b2_cat.record_stream(main_s)

        ctx.save_for_backward(a, z2, a2_cat, b2_cat, w2_base, offs, scales)
        return y

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        a, z2, a2_cat, b2_cat, w2_base, offs, scales = ctx.saved_tensors
        table: MoETileTable = ctx.table
        S, E, R, H, inter = ctx.dims

        if dy.shape[0] == 0:
            zero_A = [torch.zeros((E, R, inter), dtype=dy.dtype, device=dy.device) for _ in range(S)]
            zero_B = [torch.zeros((E, H, R), dtype=dy.dtype, device=dy.device) for _ in range(S)]
            return (dy.new_empty((0, inter)), None, None, None, None, *zero_A, *zero_B)

        dy = dy.contiguous()
        pool = _get_pool(dy.device)
        main_s = torch.cuda.current_stream(dy.device)
        ls = pool.lora_stream

        pool.ev_in.record(main_s)
        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_in)
            dz2 = cute_tile_shrink(
                dy, b2_cat.view(S * E * H, R), table, n=R, k=H, b_major="MN", scales=scales
            )
            dB2 = cute_tile_wgrad(
                dy, z2, table, mw=H, nw=R, transpose_out=False, scales=scales
            )
            dA2 = cute_tile_wgrad(a, dz2, table, mw=inter, nw=R, transpose_out=True)

        da = F.grouped_mm(dy, w2_base, offs=offs)
        pool.ev_base.record(main_s)

        with torch.cuda.stream(ls):
            ls.wait_event(pool.ev_base)
            cute_tile_expand_add_(
                dz2,
                a2_cat.view(S * E * R, inter),
                da,
                table,
                k=R,
                w_major="MN",
                split_gate_up=False,
                scales=None,
            )
            pool.ev_lora.record(ls)
            dy.record_stream(ls)
            a.record_stream(ls)
            z2.record_stream(ls)
            a2_cat.record_stream(ls)
            b2_cat.record_stream(ls)
            da.record_stream(ls)
            scales.record_stream(ls)
            table.tiles.record_stream(ls)
            table.num_tiles.record_stream(ls)
            table.pair_head.record_stream(ls)
            table.tile_next.record_stream(ls)

        main_s.wait_event(pool.ev_lora)
        dA2.record_stream(main_s)
        dB2.record_stream(main_s)

        d_w2_As = [dA2[s].contiguous() for s in range(S)]
        d_w2_Bs = [dB2[s].contiguous() for s in range(S)]
        return (da, None, None, None, None, *d_w2_As, *d_w2_Bs)


# ---------------------------------------------------------------------------
# Routed-Expert Installer (replaces install_expert_slot_routing)
# ---------------------------------------------------------------------------


def _install_chunked_a2a_overlap(mlp: nn.Module, chunks: int = 2) -> bool:
    """Overlap EP all-to-all dispatch/combine with CuTeDSL SM100 routed expert compute."""
    import copy
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher

    if (
        chunks <= 1
        or not isinstance(mlp.token_dispatcher, MoEAlltoAllTokenDispatcher)
        or not hasattr(mlp, "routed_experts_compute")
        or not hasattr(mlp, "shared_experts_compute")
        or not hasattr(mlp, "route")
        or not hasattr(mlp, "dispatch")
        or not hasattr(mlp, "combine")
        or mlp.config.moe_shared_expert_overlap
        or mlp.config.overlap_moe_expert_parallel_comm
        or mlp.config.moe_expert_capacity_factor
        or getattr(mlp, "moe_layer_recompute", False)
    ):
        return False

    dispatchers = [copy.copy(mlp.token_dispatcher) for _ in range(chunks)]
    original_forward = mlp.forward
    mlp._a2a_chunk = None

    def _chunk_bounds(tokens: int) -> list[tuple[int, int]]:
        step, extra = divmod(tokens, chunks)
        bounds, lo = [], 0
        for index in range(chunks):
            hi = lo + step + (1 if index < extra else 0)
            bounds.append((lo, hi))
            lo = hi
        return bounds

    def _rec(tensors, stream: torch.cuda.Stream) -> None:
        for t in tensors:
            if t is not None:
                t.record_stream(stream)

    def forward(
        hidden_states,
        intermediate_tensors=None,
        padding_mask=None,
        input_ids=None,
        packed_seq_params=None,
    ):
        tokens = hidden_states.numel() // hidden_states.shape[-1]
        if intermediate_tensors is not None or padding_mask is not None or tokens < chunks:
            return original_forward(
                hidden_states,
                intermediate_tensors=intermediate_tensors,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
            )
        shape = hidden_states.shape
        flat = hidden_states.reshape(-1, shape[-1])
        total = flat.shape[0]
        bounds = _chunk_bounds(total)
        compute = torch.cuda.current_stream(flat.device)
        comm = _get_comm_stream(flat.device)
        prepare = getattr(mlp, "_a2a_chunk_prepare", None)
        host_dispatcher = mlp.token_dispatcher

        probs, routing_map = mlp.route(hidden_states, None, input_ids, packed_seq_params)
        try:
            permuted = []
            for disp, (lo, hi) in zip(dispatchers, bounds, strict=True):
                permuted.append(disp.dispatch_preprocess(flat[lo:hi], routing_map[lo:hi], probs[lo:hi]))

            dispatched, dispatched_events = [], []
            comm.wait_stream(compute)
            for index, (disp, inputs) in enumerate(zip(dispatchers, permuted, strict=True)):
                mlp.token_dispatcher = disp
                with torch.cuda.stream(comm):
                    _rec(inputs, comm)
                    dispatched.append(mlp.dispatch(*inputs))
                    if prepare is not None:
                        prepare(index, *bounds[index], total)
                dispatched_events.append(comm.record_event())
            mlp.token_dispatcher = host_dispatcher

            shared_output = mlp.shared_experts_compute(hidden_states)

            combined, combined_events = [], []
            for index, disp in enumerate(dispatchers):
                mlp.token_dispatcher = disp
                mlp._a2a_chunk = index
                compute.wait_event(dispatched_events[index])
                _rec(dispatched[index], compute)
                output, _ = mlp.routed_experts_compute(*dispatched[index])
                comm.wait_stream(compute)
                with torch.cuda.stream(comm):
                    _rec((output,), comm)
                    combined.append(mlp.combine(output))
                combined_events.append(comm.record_event())

            outputs = []
            for index, disp in enumerate(dispatchers):
                compute.wait_event(combined_events[index])
                _rec((combined[index],), compute)
                outputs.append(disp.combine_postprocess(combined[index]))
        finally:
            mlp.token_dispatcher = host_dispatcher
            mlp._a2a_chunk = None

        output = torch.cat(outputs, dim=0).reshape(shape)
        if shared_output is not None:
            output = output + shared_output
        return output, None

    mlp.forward = forward
    return True


def _has_real_bias(mod: nn.Module) -> bool:
    b = getattr(mod, "bias0", None)
    return b is not None and torch.is_tensor(b) and b.numel() > 0


def _co_permute_slot_ids_fast(dispatcher, slot_ids: torch.Tensor, num_experts: int) -> torch.Tensor:
    """Co-permute per-token slot_ids with Megatron's all-to-all dispatcher (zero CPU sync)."""
    from megatron.core.tensor_parallel.mappings import all_to_all
    from megatron.core.transformer.moe.moe_utils import sort_chunks_by_idxs

    if dispatcher.config.moe_permute_fusion:
        total_routed = int(sum(dispatcher.input_splits))
        slot_ids = extract_slot_ids_fused(dispatcher.routing_map, slot_ids, total_routed)
    else:
        token_of_row = dispatcher.reversed_local_input_permutation_mapping
        slot_ids = slot_ids.index_select(0, token_of_row)
    if dispatcher.ep_size > 1:
        slot_ids = all_to_all(
            dispatcher.ep_group,
            slot_ids,
            list(dispatcher.output_splits),
            list(dispatcher.input_splits),
        )
    if num_experts > 1:
        slot_ids, _ = sort_chunks_by_idxs(
            slot_ids,
            dispatcher.num_global_tokens_per_local_expert.ravel(),
            dispatcher.sort_input_by_local_experts,
            fused=False,
        )
    return slot_ids


def _install_cutedsl_expert_lora(
    mlp: nn.Module, adapters: list[Any], orig_install: Any, *, overlap_chunks: int = 1
) -> None:
    """Replace stock serial per-expert multi-LoRA with CuTeDSL SM100 + multi-stream overlap."""
    from megatron.core.transformer.moe.token_dispatcher import MoEAlltoAllTokenDispatcher
    from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2

    experts = mlp.experts
    fc1, fc2 = experts.linear_fc1, experts.linear_fc2
    fc1_adapter = getattr(experts, "lora_fc1_adapter", None)
    fc2_adapter = getattr(experts, "lora_fc2_adapter", None)

    skip_reason = None
    if fc1_adapter is None or fc2_adapter is None:
        skip_reason = "missing fc1/fc2 adapter"
    elif not isinstance(mlp.token_dispatcher, MoEAlltoAllTokenDispatcher):
        skip_reason = f"dispatcher={type(mlp.token_dispatcher).__name__}"
    elif mlp.token_dispatcher.tp_size != 1:
        skip_reason = f"tp_size={mlp.token_dispatcher.tp_size}"
    elif mlp.config.moe_expert_capacity_factor:
        skip_reason = "capacity_factor set"
    elif not isinstance(fc1_adapter.adapters[0], LoRAGroupedFC1) or not isinstance(
        fc2_adapter.adapters[0], LoRAGroupedFC2
    ):
        skip_reason = f"adapter types=({type(fc1_adapter.adapters[0]).__name__}, {type(fc2_adapter.adapters[0]).__name__})"
    elif fc1_adapter.adapters[0].shared_outer:
        skip_reason = "shared_outer=True"
    elif len(fc1_adapter.adapters[0].branches) != 2:
        skip_reason = f"branches={fc1_adapter.adapters[0].branches}"
    elif fc1_adapter.context.lora.dropout:
        skip_reason = "dropout>0"
    elif fc1_adapter.context.lora.rank not in (32, 64):
        skip_reason = f"rank={fc1_adapter.context.lora.rank}"
    elif fc1.weight0.dtype != torch.bfloat16:
        skip_reason = f"dtype={fc1.weight0.dtype}"
    elif _has_real_bias(fc1) or _has_real_bias(fc2):
        skip_reason = "non-empty bias0"
    elif fc1.weight0.shape[1] % 128 != 0 or (fc1.weight0.shape[0] // 2) % 128 != 0:
        skip_reason = f"unaligned shape={tuple(fc1.weight0.shape)}"

    if skip_reason is not None:
        if _PATCH_COUNTS.get("expert_skip_logged", 0) < 2:
            print(f"[spindle-cutedsl] Skipping expert MoE layer: {skip_reason}", flush=True)
            _PATCH_COUNTS["expert_skip_logged"] = _PATCH_COUNTS.get("expert_skip_logged", 0) + 1
        orig_install(mlp, adapters)
        return

    dispatcher = mlp.token_dispatcher
    num_experts = experts.num_local_experts
    num_slots = len(fc1_adapter.adapters)
    context = fc1_adapter.context
    ep_size = max(int(dispatcher.ep_size), 1)
    state = SimpleNamespace(base=None, offs=None, scales=None, table=None, chunk_slot_rows={})

    def _compute_slot_of_row(cur_disp, chunk: tuple[int, int, int] | None, device: torch.device):
        counts = fc1_adapter.token_counts_by_slot
        assert counts is not None, "call AdapterSlots.route_tokens before the MoE forward"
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
        return _co_permute_slot_ids_fast(cur_disp, slot_ids, num_experts), -1

    def prepare_chunk(index: int, lo: int, hi: int, total: int) -> None:
        cur_disp = mlp.token_dispatcher
        slot_of_row, _ = _compute_slot_of_row(cur_disp, (lo, hi, total), cur_disp.routing_map.device)
        if slot_of_row is not None:
            state.chunk_slot_rows[index] = slot_of_row

    def route(_experts, inputs):
        hidden, per_expert = inputs[:2]
        device = hidden.device
        chunk = getattr(mlp, "_a2a_chunk", None)
        if chunk is not None and chunk in state.chunk_slot_rows:
            slot_of_row = state.chunk_slot_rows.pop(chunk)
            slot_of_row.record_stream(torch.cuda.current_stream(device))
            single_slot = -1
        else:
            slot_of_row, single_slot = _compute_slot_of_row(mlp.token_dispatcher, None, device)

        per_exp_t = (
            per_expert.to(device=device, dtype=torch.int32)
            if torch.is_tensor(per_expert)
            else torch.tensor(list(per_expert), dtype=torch.int32, device=device)
        )
        state.offs = per_exp_t.cumsum(0, dtype=torch.int32)
        state.scales = torch.tensor(
            [
                alpha / r
                for alpha, r in zip(
                    fc1_adapter.lora_alphas_by_slot, fc1_adapter.lora_ranks_by_slot, strict=True
                )
            ],
            dtype=torch.float32,
            device=device,
        )
        state.table = build_moe_tile_table(
            per_exp_t,
            slot_of_row,
            num_slots=num_slots,
            num_experts=num_experts,
            num_rows=hidden.shape[0],
            single_slot=single_slot,
            bm=128,
            ep_size=ep_size,
        )

    def fc1_forward(x, *_args, **_kwargs):
        if state.base is None:
            state.base = _ContiguousBaseExperts(fc1, fc2)
        ad = fc1_adapter.adapters
        params = (
            *[a.w1_A for a in ad],
            *[a.w3_A for a in ad],
            *[a.w1_B for a in ad],
            *[a.w3_B for a in ad],
        )
        out = _CuTeMultiLoRAFC1.apply(x, state.base.w1, state.offs, state.scales, state.table, *params)
        return out, None

    def fc2_forward(x, *_args, **_kwargs):
        ad = fc2_adapter.adapters
        params = (*[a.w2_A for a in ad], *[a.w2_B for a in ad])
        out = _CuTeMultiLoRAFC2.apply(x, state.base.w2, state.offs, state.scales, state.table, *params)
        return out, None

    fc1.forward = fc1_forward
    fc2.forward = fc2_forward
    experts.register_forward_pre_hook(route)
    mlp._a2a_chunk_prepare = prepare_chunk
    if overlap_chunks > 1 and ep_size > 1:
        if _install_chunked_a2a_overlap(mlp, chunks=overlap_chunks):
            _PATCH_COUNTS["a2a_overlap"] = _PATCH_COUNTS.get("a2a_overlap", 0) + 1
    _PATCH_COUNTS["expert_moe"] += 1


# ---------------------------------------------------------------------------
# Dense / Attention / Shared-Expert / lm_head CuTeDSL Multi-LoRA (gen2)
# ---------------------------------------------------------------------------


class _CuTeDenseAdd(torch.autograd.Function):
    """Fused multi-slot dense LoRA adding directly IN-PLACE into base `out` via CuTeDSL SM100.

    Supports single-branch (LoRALinear / lm_head) and fused multi-branch (LoRASplitFC1 /
    LoRASplitQKV with optional column out_perm applied to tiny B instead of 1+ GB delta!).
    """

    @staticmethod
    def forward(
        ctx,
        base_out: torch.Tensor,
        x_rows: torch.Tensor,
        scales: torch.Tensor,
        table: MoETileTable,
        branch_widths: tuple[int, ...],
        out_perm: torch.Tensor | None,
        precomputed_z: torch.Tensor | None,
        precomputed_a: torch.Tensor | None,
        *slot_ab: torch.Tensor,
    ) -> torch.Tensor:
        # slot_ab layout: [A_0, ..., A_{S-1}, B_0, ..., B_{S-1}]
        # where each A_s is [num_branches * R, K] (or single [R, K]) and B_s is [N_out, R] (single)
        # or split branches handled via branch_widths.
        S = table.num_slots
        M, K = x_rows.shape
        out_2d = base_out.reshape(-1, base_out.shape[-1])
        N_out = out_2d.shape[1]
        num_branches = len(branch_widths)
        # slot_ab has S * num_branches A tensors followed by S * num_branches B tensors
        n_a = S * num_branches
        A_list = slot_ab[:n_a]
        B_list = slot_ab[n_a:]
        R = A_list[0].shape[0]

        ctx.table = table
        ctx.branch_widths = branch_widths
        ctx.out_perm = out_perm
        ctx.dims = (S, num_branches, R, K, N_out)
        ctx.out_shape = base_out.shape

        if M == 0:
            ctx.save_for_backward(x_rows, x_rows.new_empty((0, num_branches * R)), x_rows.new_empty((0,)), x_rows.new_empty((0,)), scales)
            return base_out

        # Pack A [S, num_branches * R, K] (reusing overlapped precomputed_z/a if available!)
        if precomputed_z is not None and precomputed_a is not None:
            z = precomputed_z
            a_cat = precomputed_a
        else:
            a_cat = torch.stack(
                [
                    torch.cat([A_list[s * num_branches + b].detach() for b in range(num_branches)], dim=0)
                    for s in range(S)
                ],
                dim=0,
            ).contiguous()
            z = cute_tile_shrink(
                x_rows, a_cat.view(S * num_branches * R, K), table, n=num_branches * R, k=K, b_major="K"
            )

        # Expand + scale + IN-PLACE add into out_2d!
        if num_branches == 1:
            b_cat = torch.stack([B_list[s].detach() for s in range(S)], dim=0).contiguous()
            cute_tile_expand_add_(
                z,
                b_cat.view(S * N_out, R),
                out_2d.detach(),
                table,
                k=R,
                w_major="K",
                split_gate_up=False,
                scales=scales,
            )
            ctx.save_for_backward(x_rows, z, a_cat, b_cat, scales)
        elif num_branches == 2 and out_perm is None and branch_widths[0] == branch_widths[1]:
            # Shared-expert FC1 (gate + up): ONE single split_gate_up ExpandAdd launch!
            b_cat = torch.stack(
                [
                    torch.cat([B_list[s * 2 + 0].detach(), B_list[s * 2 + 1].detach()], dim=0)
                    for s in range(S)
                ],
                dim=0,
            ).contiguous()
            cute_tile_expand_add_(
                z,
                b_cat.view(S * N_out, R),
                out_2d.detach(),
                table,
                k=R,
                w_major="K",
                split_gate_up=True,
                scales=scales,
            )
            ctx.save_for_backward(x_rows, z, a_cat, b_cat, scales)
        else:
            # QKV / general split adapter with out_perm:
            # Pack block-diagonal B [S, N_out, num_branches * R] (tiny ~1.5 MB!) and apply
            # out_perm directly to B's rows so ExpandAdd writes IN-PLACE into out_2d with ZERO
            # 1.34 GB delta allocation and ZERO 1.34 GB index_select!!
            # Since num_branches <= 3 -> num_branches * R = 96; split into K=64 + K=32 (or pad to 64).
            # Even cleaner: for QKV (3 branches, R=32), pack B_full [S, N_out, 3*R], permute rows
            # by out_perm -> [S, N_out, 96], then run 2 in-place ExpandAdds (K=64 for [0:64] + K=32 for [64:96])!
            b_full = x_rows.new_zeros((S, N_out, num_branches * R))
            col = 0
            for b_idx, w_b in enumerate(branch_widths):
                for s in range(S):
                    b_full[s, col : col + w_b, b_idx * R : (b_idx + 1) * R].copy_(
                        B_list[s * num_branches + b_idx].detach()
                    )
                col += w_b
            if out_perm is not None:
                b_full = b_full.index_select(1, out_perm).contiguous()
            # Apply in-place ExpandAdd in chunks of K <= 64 (zero intermediate [M, N_out] buffer!)
            tot_r = num_branches * R
            r_off = 0
            while r_off < tot_r:
                k_step = 64 if (tot_r - r_off) >= 64 else 32
                z_sl = z[:, r_off : r_off + k_step].contiguous()
                b_sl = b_full[:, :, r_off : r_off + k_step].contiguous()
                cute_tile_expand_add_(
                    z_sl,
                    b_sl.view(S * N_out, k_step),
                    out_2d.detach(),
                    table,
                    k=k_step,
                    w_major="K",
                    split_gate_up=False,
                    scales=scales,
                )
                r_off += k_step
            ctx.save_for_backward(x_rows, z, a_cat, b_full, scales)

        return out_2d.view(base_out.shape)

    @staticmethod
    def backward(ctx, d_out: torch.Tensor):
        x_rows, z, a_cat, b_saved, scales = ctx.saved_tensors
        table: MoETileTable = ctx.table
        branch_widths: tuple[int, ...] = ctx.branch_widths
        out_perm: torch.Tensor | None = ctx.out_perm
        S, num_branches, R, K, N_out = ctx.dims
        M = d_out.reshape(-1, N_out).shape[0]

        if M == 0:
            zeros_a = [
                torch.zeros((R, K), dtype=d_out.dtype, device=d_out.device)
                for _ in range(S * num_branches)
            ]
            zeros_b = [
                torch.zeros((w, R), dtype=d_out.dtype, device=d_out.device)
                for _ in range(S)
                for w in branch_widths
            ]
            return (d_out, x_rows.new_empty((0, K)), None, None, None, None, None, None, *zeros_a, *zeros_b)

        dout_2d = d_out.reshape(-1, N_out).contiguous()

        if num_branches == 1:
            dz = cute_tile_shrink(
                dout_2d, b_saved.view(S * N_out, R), table, n=R, k=N_out, b_major="MN", scales=scales
            )
            dB = cute_tile_wgrad(dout_2d, z, table, mw=N_out, nw=R, transpose_out=False, scales=scales)
            dA = cute_tile_wgrad(x_rows, dz, table, mw=K, nw=R, transpose_out=True)
            dx = torch.zeros_like(x_rows)
            cute_tile_expand_add_(dz, a_cat.view(S * R, K), dx, table, k=R, w_major="MN", scales=None)
            dA_list = [dA[s, 0].contiguous() for s in range(S)]
            dB_list = [dB[s, 0].contiguous() for s in range(S)]
        elif num_branches == 2 and out_perm is None and branch_widths[0] == branch_widths[1]:
            inter = branch_widths[0]
            b_g = b_saved[:, :inter, :].contiguous()
            b_u = b_saved[:, inter:, :].contiguous()
            dz_g = cute_tile_shrink(
                dout_2d, b_g.view(S * inter, R), table, n=R, k=inter, b_major="MN", scales=scales, x_col_offset=0
            )
            dz_u = cute_tile_shrink(
                dout_2d, b_u.view(S * inter, R), table, n=R, k=inter, b_major="MN", scales=scales, x_col_offset=inter
            )
            dz = torch.cat([dz_g, dz_u], dim=1)
            dB_g = cute_tile_wgrad(
                dout_2d, z, table, mw=inter, nw=R, x_col_offset=0, y_col_offset=0, scales=scales
            )
            dB_u = cute_tile_wgrad(
                dout_2d, z, table, mw=inter, nw=R, x_col_offset=inter, y_col_offset=R, scales=scales
            )
            dA = cute_tile_wgrad(x_rows, dz, table, mw=K, nw=2 * R, transpose_out=True)
            dx = torch.zeros_like(x_rows)
            cute_tile_expand_add_(dz, a_cat.view(S * 2 * R, K), dx, table, k=2 * R, w_major="MN", scales=None)
            dA_list = []
            dB_list = []
            for s in range(S):
                dA_list.extend([dA[s, 0, :R, :].contiguous(), dA[s, 0, R:, :].contiguous()])
                dB_list.extend([dB_g[s, 0].contiguous(), dB_u[s, 0].contiguous()])
        else:
            # General QKV / multi-branch backward using pre-permuted b_saved [S, N_out, tot_r]
            tot_r = num_branches * R
            dz = cute_tile_shrink(
                dout_2d, b_saved.view(S * N_out, tot_r), table, n=tot_r, k=N_out, b_major="MN", scales=scales
            )
            # Compute dA and dx across R-chunks of <= 64
            dA_chunks = []
            dx = torch.zeros_like(x_rows)
            r_off = 0
            while r_off < tot_r:
                k_step = 64 if (tot_r - r_off) >= 64 else 32
                dz_sl = dz[:, r_off : r_off + k_step].contiguous()
                a_sl = a_cat[:, r_off : r_off + k_step, :].contiguous()
                dA_chunks.append(
                    cute_tile_wgrad(x_rows, dz_sl, table, mw=K, nw=k_step, transpose_out=True)
                )
                cute_tile_expand_add_(
                    dz_sl, a_sl.view(S * k_step, K), dx, table, k=k_step, w_major="MN", scales=None
                )
                r_off += k_step
            dA_full = torch.cat(dA_chunks, dim=2)  # [S, 1, tot_r, K]

            # dB_perm [S, N_out, tot_r] -> inverse permute tiny B grad!
            inv_perm = None
            if out_perm is not None:
                inv_perm = torch.empty_like(out_perm)
                inv_perm.scatter_(0, out_perm, torch.arange(N_out, device=out_perm.device))
            dB_list = []
            dB_full_chunks = []
            r_off = 0
            while r_off < tot_r:
                k_step = 64 if (tot_r - r_off) >= 64 else 32
                dB_full_chunks.append(
                    cute_tile_wgrad(
                        dout_2d, z, table, mw=N_out, nw=k_step, y_col_offset=r_off, scales=scales
                    )
                )
                r_off += k_step
            dB_full = torch.cat(dB_full_chunks, dim=3).squeeze(1)  # [S, N_out, tot_r]
            if inv_perm is not None:
                dB_full = dB_full.index_select(1, inv_perm)

            dA_list = []
            for s in range(S):
                col = 0
                for b_idx, w_b in enumerate(branch_widths):
                    dA_list.append(dA_full[s, 0, b_idx * R : (b_idx + 1) * R, :].contiguous())
                    dB_list.append(
                        dB_full[s, col : col + w_b, b_idx * R : (b_idx + 1) * R].contiguous()
                    )
                    col += w_b

        return (d_out, dx, None, None, None, None, None, None, *dA_list, *dB_list)


def _install_cutedsl_dense_forward(
    module: nn.Module, adapter: Any, orig_attach: Any
) -> None:
    """Wrap dense/QKV/shared-expert/lm_head NativeMultiLoRAAdapter with CuTeDSL SM100 + overlap."""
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
    # Only accelerate TP=1, no-dropout, BF16, rank in (32, 64), aligned dense modules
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
        w_a0 = first.head_A
        w_b0 = first.head_B
        branch_widths = (w_b0.shape[0],)
        k_in = w_a0.shape[1]
        n_out = w_b0.shape[0]
        dtype = w_a0.dtype
    elif isinstance(first, LoRALinear):
        param_names = (first.param_prefix,)
        out_perm = None
        w_a0 = getattr(first, f"{first.param_prefix}_A")
        w_b0 = getattr(first, f"{first.param_prefix}_B")
        branch_widths = (w_b0.shape[0],)
        k_in = w_a0.shape[1]
        n_out = w_b0.shape[0]
        dtype = w_a0.dtype
    else:
        # LoRASplitAdapter (LoRASplitQKV, LoRASplitFC1): require all slots active
        if len(first._active) != len(first._rows_by_param_prefix):
            orig_attach(module, adapter)
            return
        param_names = tuple(first._active)
        out_perm = getattr(first, "out_perm", None)
        w_a0 = getattr(first, f"{param_names[0]}_A")
        branch_widths = tuple(first._rows_by_param_prefix[name] for name in param_names)
        k_in = w_a0.shape[1]
        n_out = sum(branch_widths)
        dtype = w_a0.dtype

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

    def _run_cutedsl(base_out: torch.Tensor, x_in: torch.Tensor, pre_z=None, pre_a=None, table=None, scales=None):
        x_rows = _as_token_rows(x_in).contiguous()
        device = x_rows.device
        if table is None:
            counts = adapter._local_token_counts(x_rows.shape[0])
            table = build_dense_tile_table(counts, device, bm=128)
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
        return _CuTeDenseAdd.apply(
            base_out, x_rows, scales, table, branch_widths, out_perm, pre_z, pre_a, *A_list, *B_list
        )

    if has_ln:
        # TE LayerNormLinear produces `normed` inside `original`, so Shrink runs right after
        # (still gets zero-copy CuTeDSL Shrink + in-place ExpandAdd + fused QKV B-perm!).
        def forward(x, *args, **kwargs):
            if module.te_return_bias:
                out, bias, normed = original(x, *args, **kwargs)
            else:
                (out, normed), bias = original(x, *args, **kwargs)
            return _run_cutedsl(out, normed), bias
    else:
        # Plain linear (o_proj, shared_experts fc1/fc2, lm_head): OVERLAP Shrink on lora_stream
        # concurrently with `original(x)` on main_stream!!
        def forward(x, *args, **kwargs):
            x_rows = _as_token_rows(x).contiguous()
            device = x_rows.device
            counts = adapter._local_token_counts(x_rows.shape[0])
            table = build_dense_tile_table(counts, device, bm=128)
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

            pre_z = None
            pre_a = None
            if x_rows.shape[0] > 0:
                A_list = [getattr(ad, f"{nm}_A") for ad in adapter.adapters for nm in param_names]
                pool.ev_in.record(main_s)
                with torch.cuda.stream(ls):
                    ls.wait_event(pool.ev_in)
                    pre_a = torch.stack(
                        [
                            torch.cat(
                                [A_list[s * num_branches + b].detach() for b in range(num_branches)],
                                dim=0,
                            )
                            for s in range(S)
                        ],
                        dim=0,
                    ).contiguous()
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
                    for p in A_list:
                        p.record_stream(ls)

            if host_returns_bias:
                out, bias = original(x, *args, **kwargs)
            else:
                out = original(x, *args, **kwargs)
                bias = None

            if pre_z is not None:
                main_s.wait_event(pool.ev_lora)
                pre_z.record_stream(main_s)
                pre_a.record_stream(main_s)

            res = _run_cutedsl(out, x_rows, pre_z=pre_z, pre_a=pre_a, table=table, scales=scales)
            return (res, bias) if host_returns_bias else res

    module.forward = forward
    adapter.bind_host(module)
    _PATCH_COUNTS["dense"] += 1


# ---------------------------------------------------------------------------
# Entry Point Called From actor_v020.py Before Model Build
# ---------------------------------------------------------------------------


def _patch_hc_tf32_and_frozen_skip() -> None:
    """Enable TF32 tensor cores (matching DeepSeek-V4) and skip frozen wgrads in hc.py."""
    import miles.kernels.hyper_connection.hc as hc_mod

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if getattr(hc_mod, "_spindle_hc_patched", False):
        return

    @staticmethod
    def _fast_hc_backward(ctx, dmixed, dh_post):
        x2d, weight, w_down, w_up, w_inject, rstd = ctx.saved_tensors
        n, eps = ctx.n, ctx.eps
        T, W = x2d.shape
        C = W // n
        normed, _ = hc_mod.grouped_rmsnorm_fwd(x2d, weight, n, eps)
        gate, z1 = hc_mod._gate_chain_fwd(normed, w_down, w_up, n)
        s1 = F.silu(z1)

        dmixed = dmixed.float()
        dgate = torch.empty(T, W, dtype=torch.float32, device=x2d.device)
        dnormed = torch.empty(T, W, dtype=torch.float32, device=x2d.device)
        if T > 0:
            hc_mod._gate_mul_mean_bwd_kernel[(T,)](
                dmixed, gate, normed, dgate, dnormed, T, N=n, C=C, BLOCK_C=hc_mod.block_c(C)
            )

        dz2 = dgate * gate * (1.0 - gate)
        dw_up = (dz2.t() @ s1).to(w_up.dtype) if ctx.needs_input_grad[3] else None
        ds1 = dz2 @ w_up.float()
        sig_z1 = torch.sigmoid(z1)
        dz1 = (ds1 * sig_z1 * (1.0 + z1 * (1.0 - sig_z1))) / n
        dw_down = (dz1.t() @ normed).to(w_down.dtype) if ctx.needs_input_grad[2] else None
        dnormed.addmm_(dz1, w_down.float())

        dw_inject = None
        if w_inject is not None and dh_post is not None and dh_post.numel() > 0:
            u = F.linear(normed, w_inject.float()) / n
            sig_u = torch.sigmoid(u)
            du = (dh_post.float() * 2.0 * sig_u * (1.0 - sig_u)) / n
            if ctx.needs_input_grad[4]:
                dw_inject = (du.t() @ normed).to(w_inject.dtype)
            dnormed.addmm_(du, w_inject.float())

        dweight = None
        if ctx.needs_input_grad[1]:
            x_hat = (x2d.float().view(T, n, C) * rstd.unsqueeze(-1)).view(T, W)
            dweight = (dnormed * x_hat).sum(dim=0).to(weight.dtype)

        dx = torch.empty_like(x2d)
        if T > 0:
            hc_mod.grouped_rmsnorm_bwd_kernel[(T * n,)](
                x2d, weight, rstd, dnormed, dx, T, N=n, C=C, BLOCK_C=hc_mod.block_c(C)
            )
        return (dx, dweight, dw_down, dw_up, dw_inject, None, None)

    hc_mod._HCMixInject.backward = _fast_hc_backward
    hc_mod._spindle_hc_patched = True


def _patch_qsa_recompute_cache() -> None:
    """Cache forward-only QSA indexer block_form and (o, lse) across full-recompute passes.

    Under recompute_granularity='full', Pass 1 runs under torch.no_grad() and Pass 2
    recomputes under torch.is_grad_enabled(). Caching the forward-only indexer bitmap +
    (o_bf16, lse_fp32) on each of the 10 QSA layers costs ~16 GB total (fits 64k & 128k on
    B300) and eliminates 100% of redundant QSA indexer + _qsa_bs_fwd_kernel recomputation.
    """
    import miles.kernels.attention.qsa.block_sparse_attention as qsa_bs_mod
    import miles_plugins.models.qwen3_8_next.ops.attention as qsa_attn_mod

    if getattr(qsa_attn_mod, "_spindle_qsa_cache_patched", False):
        return

    class _CachedQSABlockSparseAttn(torch.autograd.Function):
        @staticmethod
        def forward(
            ctx,
            q,
            k,
            v,
            sel,
            lo,
            hi,
            blk_base,
            tok_base,
            block_first,
            block_last,
            scale,
            block_size,
            cached_o,
            cached_lse,
        ):
            qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
            selc = sel.contiguous()
            ctx.save_for_backward(
                qc,
                kc,
                vc,
                selc,
                lo,
                hi,
                blk_base,
                tok_base,
                block_first,
                block_last,
                cached_o,
                cached_lse,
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
                _, self._qsa_selection, self._qsa_block_form = cached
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
                    qc,
                    kc,
                    vc,
                    selc,
                    lo,
                    hi,
                    blk_base,
                    tok_base,
                    klist,
                    kcnt,
                    o,
                    lse,
                    qc.stride(0),
                    qc.stride(1),
                    kc.stride(0),
                    kc.stride(1),
                    vc.stride(0),
                    vc.stride(1),
                    selc.stride(0),
                    klist.stride(0),
                    o.stride(0),
                    o.stride(1),
                    T,
                    selc.shape[1],
                    self.softmax_scale,
                    GROUP=group,
                    D=D,
                    BQ=cfg.bq,
                    BK=cfg.bk,
                    BLK=blk,
                    num_warps=cfg.num_warps,
                    num_stages=cfg.num_stages,
                )
                o_bf16 = o.to(query.dtype)
                if getattr(owner, "_spindle_capture_meta", False):
                    owner._spindle_capture_meta = False
                    owner._spindle_qsa_meta = (T, True, block_form)
                    self._spindle_qsa_fwd = (T, o_bf16, lse)
                return o_bf16.reshape(T, -1)
            else:
                cached_fwd = getattr(self, "_spindle_qsa_fwd", None)
                if cached_fwd is not None and cached_fwd[0] == query.shape[0]:
                    self._spindle_qsa_fwd = None
                    _, o_bf16, lse = cached_fwd
                    out = _CachedQSABlockSparseAttn.apply(
                        query,
                        key,
                        value,
                        sel_bitmap,
                        lo,
                        hi,
                        blk_base,
                        tok_base,
                        block_first,
                        block_last,
                        self.softmax_scale,
                        blk,
                        o_bf16,
                        lse,
                    )
                    return out.reshape(query.shape[0], -1)
        return orig_core_forward(self, query, key, value, attention_mask=attention_mask, **kwargs)

    qsa_attn_mod.Qwen38NextAttention.forward = cached_attn_forward
    qsa_attn_mod.Qwen38NextQSACoreAttention.forward = cached_core_forward
    qsa_attn_mod._spindle_qsa_cache_patched = True


def install_miles_patches(gen: str) -> None:
    """Install monkeypatches on Miles native multi-LoRA attachment hooks for `gen`."""
    if gen in _MEGAFUSED_GENERATIONS:
        from miles.backends.megatron_utils.lora.native.modules.gen6_megafused import (
            install_gen6_pre_init,
        )

        install_gen6_pre_init(gen)
        return
    import miles.backends.megatron_utils.lora.native.modules.expert_slots as expert_slots_mod
    import miles.backends.megatron_utils.lora.native.spec.moe as spec_moe_mod

    orig_expert_install = expert_slots_mod.install_expert_slot_routing

    overlap_chunks = 2 if gen in ("gen4_cutedsl_system", "gen5_cutedsl_qsa_cache") else 1

    def patched_expert_install(mlp: nn.Module, adapters: list[Any]) -> None:
        _install_cutedsl_expert_lora(
            mlp, adapters, orig_expert_install, overlap_chunks=overlap_chunks
        )

    expert_slots_mod.install_expert_slot_routing = patched_expert_install
    spec_moe_mod.install_expert_slot_routing = patched_expert_install

    if gen in (
        "gen2_cutedsl_full",
        "gen3_cutedsl_hc_tf32",
        "gen4_cutedsl_system",
        "gen5_cutedsl_qsa_cache",
    ):
        import miles.backends.megatron_utils.lora.native.modules.linear as linear_mod
        import miles.backends.megatron_utils.lora.native.spec.attention as spec_attn_mod
        import miles.backends.megatron_utils.lora.native.spec.layout as spec_layout_mod
        import miles.backends.megatron_utils.lora.native.spec.lm_head as spec_lm_mod

        orig_attach = linear_mod.attach_adapter_forward

        def patched_attach(module: nn.Module, adapter: Any) -> None:
            _install_cutedsl_dense_forward(module, adapter, orig_attach)

        linear_mod.attach_adapter_forward = patched_attach
        spec_attn_mod.attach_adapter_forward = patched_attach
        spec_layout_mod.attach_adapter_forward = patched_attach
        spec_lm_mod.attach_adapter_forward = patched_attach

    if gen in ("gen3_cutedsl_hc_tf32", "gen4_cutedsl_system", "gen5_cutedsl_qsa_cache"):
        _patch_hc_tf32_and_frozen_skip()

    if gen == "gen5_cutedsl_qsa_cache":
        _patch_qsa_recompute_cache()

    print(f"[spindle-cutedsl] Installed pre-init patches for generation={gen}", flush=True)


def install_post_init(actor: Any, gen: str) -> None:
    """Post-init hook after Megatron/Miles initialize() (re-assert TF32 if enabled)."""
    if gen in _MEGAFUSED_GENERATIONS:
        from miles.backends.megatron_utils.lora.native.modules.gen6_megafused import (
            install_gen6_post_init,
        )

        install_gen6_post_init(actor, gen)
        return
    if gen in ("gen3_cutedsl_hc_tf32", "gen4_cutedsl_system", "gen5_cutedsl_qsa_cache"):
        # Megatron's initialize_megatron(deterministic_mode=True) can reset allow_tf32;
        # re-assert TF32 after init just like DeepSeek-V4 does on attention construction.
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(
        f"[spindle-cutedsl] Post-init ready (gen={gen}, "
        f"patched={dict(_PATCH_COUNTS)}, "
        f"allow_tf32={torch.backends.cuda.matmul.allow_tf32}, "
        f"CUDA_DEVICE_MAX_CONNECTIONS={os.environ.get('CUDA_DEVICE_MAX_CONNECTIONS')})",
        flush=True,
    )
    assert _PATCH_COUNTS["expert_moe"] > 0, (
        f"Expected CuTeDSL expert MoE patches to install for {gen}, got {_PATCH_COUNTS}"
    )
    if gen in (
        "gen2_cutedsl_full",
        "gen3_cutedsl_hc_tf32",
        "gen4_cutedsl_system",
        "gen5_cutedsl_qsa_cache",
    ):
        assert _PATCH_COUNTS["dense"] > 0, (
            f"Expected CuTeDSL dense patches to install for {gen}, got {_PATCH_COUNTS}"
        )
