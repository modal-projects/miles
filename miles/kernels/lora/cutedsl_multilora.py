"""Blackwell SM100/SM103 CuTeDSL Multi-LoRA MoE & Dense Trainer Kernels.

Designed for the high-batch-size, compute-bound multi-LoRA MoE training regime
(e.g. Qwen4-35B-A3B, DeepSeek-V4.1-Flash, GLM-5.3-Flash at 64k-128k tok/GPU):

1. Zero-copy GPU tile table (`build_moe_tile_table`, Triton, ~15 us, zero D2H sync):
   Exploits contiguous (expert, src_rank, slot) runs from Megatron's all-to-all
   dispatcher to emit unaligned 128-row work tiles + deterministic per-(slot, expert)
   linked lists for wgrad without argsort or 2+ GB activation copies.

2. `CuteTileGroupedShrink` (CuTeDSL SM100 tcgen05 + TMA + PDL):
   Computes Z[r:r+L, 0:N] = (scale_s *) X[r:r+L, 0:K] @ W[s, e, 0:N, 0:K]^T
   with arbitrary unaligned row_start via TMA domain_offset, 4-stage SMEM pipeline,
   double-buffered TMEM, K-major or MN-major B operand, and PDL chaining.
   Covers FC1 fused [w1_A; w3_A] shrink, FC2 shrink, backward dz, and dense shrink.

3. `CuteTileGroupedExpandAdd` (CuTeDSL SM100 tcgen05 + TMA + PDL + in-place epilogue):
   Computes Out[r:r+L, :] += scale_s * Z[r:r+L, 0:K] @ W[s, e, :, 0:K]^T
   in-place into Megatron's base GEMM output (or base dgrad dx) with single-load Z
   reuse across all 128-wide N tiles, fused gate/up split for FC1, coalesced SMEM-staged
   read-modify-write epilogue, and PDL chaining. Zero delta tensor allocation.

4. `CuteTileGroupedWgrad` (CuTeDSL SM100 tcgen05 MNxMN + TMA + PDL):
   Computes dW[s, e] = scale_s * sum_{t in list(s,e)} X_t^T @ Y_t
   directly from row-major X and Y via native SM100 MN-major tcgen05 MMA (no transpose),
   exact partial-tail masking, zero atomics (100% deterministic), optional transposed
   output (for dA), and optional deterministic split-M for low-group-count shapes.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import torch

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass._mlir import ir
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, tcgen05
    import triton
    import triton.language as tl

    _HAS_CUTEDSL = True
except ImportError:  # CPU-only test hosts do not ship nvidia-cutlass-dsl or triton.
    _HAS_CUTEDSL = False
    cutlass = SimpleNamespace(Float32=Any, Int32=Any, Int64=Any, BFloat16=Any)  # type: ignore[assignment]
    cute = SimpleNamespace(  # type: ignore[assignment]
        Tensor=Any,
        TiledMma=Any,
        CopyAtom=Any,
        ComposedLayout=Any,
        jit=lambda fn: fn,
        kernel=lambda fn: fn,
    )
    triton = SimpleNamespace(jit=lambda fn: fn)  # type: ignore[assignment]
    utils = sm100_utils = ir = llvm = cpasync = tcgen05 = tl = None  # type: ignore[assignment]

# ---------------------------------------------------------------------------
# PTX helpers (exact SM100/SM103 idioms matching sglang/srt/lora/backend/blackwell)
# ---------------------------------------------------------------------------


def _asm(ret, args, text: str, cons: str):
    return llvm.inline_asm(
        ret, args, text, cons, has_side_effects=True, is_align_stack=False, asm_dialect=0
    )


def _pure(ret, args, text: str, cons: str):
    return llvm.inline_asm(
        ret, args, text, cons, has_side_effects=False, is_align_stack=False, asm_dialect=0
    )


def named_barrier(bar_id: int, threads: int) -> None:
    _asm(None, [], f"bar.sync {bar_id}, {threads};", "~{memory}")


def pack_bf16x2(lo: cutlass.Float32, hi: cutlass.Float32) -> cutlass.Int32:
    return cutlass.Int32(
        _pure(
            ir.IntegerType.get_signless(32),
            [hi.ir_value(), lo.ir_value()],
            "cvt.rn.bf16x2.f32 $0,$1,$2;",
            "=r,f,f",
        )
    )


def unpack_bf16x2(word: cutlass.Int32) -> tuple[cutlass.Float32, cutlass.Float32]:
    f32 = ir.F32Type.get()
    lo = cutlass.Float32(_pure(f32, [(word << 16).ir_value()], "mov.b32 $0,$1;", "=f,r"))
    hi = cutlass.Float32(_pure(f32, [(word & -65536).ir_value()], "mov.b32 $0,$1;", "=f,r"))
    return lo, hi


def st_global_v4_b32(addr, w) -> None:
    _asm(
        None,
        [addr.ir_value()] + [v.ir_value() for v in w],
        "st.global.v4.b32 [$0],{$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
    )


def st_shared_v4_b32(addr, w) -> None:
    _asm(
        None,
        [addr.ir_value()] + [v.ir_value() for v in w],
        "st.shared.v4.b32 [$0],{$1,$2,$3,$4};",
        "r,r,r,r,r,~{memory}",
    )


def ld_shared_v4_b32(addr):
    i32 = ir.IntegerType.get_signless(32)
    rr = llvm.inline_asm(
        llvm.StructType.get_literal([i32] * 4),
        [addr.ir_value()],
        "ld.shared.v4.b32 {$0,$1,$2,$3},[$4];",
        "=r,=r,=r,=r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=0,
    )
    return [cutlass.Int32(llvm.extractvalue(i32, rr, [j])) for j in range(4)]


def _current_cuda_stream():
    from cuda.bindings import driver as cuda_drv

    return cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)


def _sm_count() -> int:
    return int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)


# ---------------------------------------------------------------------------
# Kernel 0: GPU-only Zero-Copy Tile Table Builder (Triton, ~15 us, 0 D2H sync)
# ---------------------------------------------------------------------------


@dataclass
class MoETileTable:
    tiles: torch.Tensor  # [max_tiles, 4] int32: (row_start, row_len, expert_id, slot_id)
    num_tiles: torch.Tensor  # [1] int32
    pair_head: torch.Tensor  # [S * E] int32 (head tile idx per (slot, expert), -1 if empty)
    tile_next: torch.Tensor  # [max_tiles] int32 (next tile idx in same (slot, expert), -1 end)
    num_slots: int
    num_experts: int
    num_rows: int
    bm: int = 128


@triton.jit
def _extract_slot_ids_by_expert_kernel(
    routing_map_ptr,  # [T, E] bool/uint8
    slot_ids_ptr,  # [T] int32
    expert_offs_ptr,  # [E + 1] int32
    out_ptr,  # [total_routed] int32
    T,
    stride_t,
    stride_e,
    BLOCK_T: tl.constexpr,
):
    """Zero-sync GPU replacement for `slot_ids[routing_map.T.nonzero()[:, 1]]`."""
    e = tl.program_id(0)
    write_pos = tl.load(expert_offs_ptr + e)
    end_pos = tl.load(expert_offs_ptr + e + 1)
    if end_pos <= write_pos:
        return
    offs = tl.arange(0, BLOCK_T)
    t = 0
    while t < T:
        idx = t + offs
        in_bounds = idx < T
        rm = tl.load(routing_map_ptr + idx * stride_t + e * stride_e, mask=in_bounds, other=0)
        sel = (rm != 0) & in_bounds
        cnt = tl.sum(sel.to(tl.int32), axis=0)
        if cnt > 0:
            pos_in_blk = tl.cumsum(sel.to(tl.int32), axis=0) - 1
            s_vals = tl.load(slot_ids_ptr + idx, mask=sel, other=0)
            tl.store(out_ptr + write_pos + pos_in_blk, s_vals, mask=sel)
            write_pos += cnt
        t += BLOCK_T


def extract_slot_ids_fused(routing_map: torch.Tensor, slot_ids: torch.Tensor, total_routed: int) -> torch.Tensor:
    """Zero-sync GPU extraction of slot_ids in expert-major, token-ascending order."""
    assert _HAS_CUTEDSL, "extract_slot_ids_fused requires triton on CUDA"
    T, E = routing_map.shape
    rm_u8 = routing_map.to(torch.uint8)
    counts = rm_u8.sum(dim=0, dtype=torch.int32)
    offs = torch.empty(E + 1, dtype=torch.int32, device=slot_ids.device)
    offs[0] = 0
    torch.cumsum(counts, dim=0, out=offs[1:])
    out = torch.empty(total_routed, dtype=torch.int32, device=slot_ids.device)
    if total_routed > 0 and T > 0:
        _extract_slot_ids_by_expert_kernel[(E,)](
            rm_u8,
            slot_ids,
            offs,
            out,
            T,
            rm_u8.stride(0),
            rm_u8.stride(1),
            BLOCK_T=256,
            num_warps=4,
        )
    return out


@triton.jit
def _build_tiles_single_slot_kernel(
    expert_offs_ptr,
    tiles_ptr,
    num_tiles_ptr,
    pair_head_ptr,
    tile_next_ptr,
    slot_id: tl.constexpr,
    num_experts: tl.constexpr,
    BM: tl.constexpr,
    MAX_TILES,
):
    e = tl.program_id(0)
    r0 = tl.load(expert_offs_ptr + e)
    r1 = tl.load(expert_offs_ptr + e + 1)
    n = r1 - r0
    if n <= 0:
        return
    nt = (n + BM - 1) // BM
    base = tl.atomic_add(num_tiles_ptr, nt)
    pair_idx = slot_id * num_experts + e
    tl.store(pair_head_ptr + pair_idx, base)
    for i in range(0, nt):
        tid = base + i
        if tid < MAX_TILES:
            rs = r0 + i * BM
            rl = tl.minimum(BM, r1 - rs)
            off = tid * 4
            tl.store(tiles_ptr + off + 0, rs)
            tl.store(tiles_ptr + off + 1, rl)
            tl.store(tiles_ptr + off + 2, e)
            tl.store(tiles_ptr + off + 3, slot_id)
            nxt = tid + 1 if (i + 1 < nt) else -1
            tl.store(tile_next_ptr + tid, nxt)


@triton.jit
def _build_tiles_multi_slot_kernel(
    expert_offs_ptr,
    slot_of_row_ptr,
    tiles_ptr,
    num_tiles_ptr,
    pair_head_ptr,
    pair_tail_ptr,
    tile_next_ptr,
    num_experts: tl.constexpr,
    BM: tl.constexpr,
    MAX_TILES,
):
    """One CTA per local expert scans slot_of_row[r0:r1] into contiguous <=BM tiles.

    Deterministic per-(slot, expert) FIFO linked list with zero atomic contention on
    pair_head/pair_tail (since CTA e exclusively owns all (s, e) pairs).
    """
    e = tl.program_id(0)
    r0 = tl.load(expert_offs_ptr + e)
    r1 = tl.load(expert_offs_ptr + e + 1)
    if r1 <= r0:
        return

    cur_start = r0
    cur_slot = tl.load(slot_of_row_ptr + r0)
    pos = r0 + 1

    # Walk in vectorized 512-element chunks to skip over long same-slot runs in O(n/512).
    offs_vec = tl.arange(0, 512)
    while pos < r1:
        idx = pos + offs_vec
        mask = idx < r1
        vals = tl.load(slot_of_row_ptr + idx, mask=mask, other=cur_slot)
        diff = (vals != cur_slot) & mask
        has_diff = tl.sum(diff.to(tl.int32), axis=0) > 0
        if not has_diff:
            pos = tl.minimum(pos + 512, r1)
        else:
            big = tl.where(diff, offs_vec, 512)
            first_diff = tl.min(big, axis=0)
            run_end = pos + first_diff
            run_len = run_end - cur_start
            nt = (run_len + BM - 1) // BM
            base = tl.atomic_add(num_tiles_ptr, nt)
            pair_idx = cur_slot * num_experts + e
            prev_tail = tl.load(pair_tail_ptr + pair_idx)
            if prev_tail < 0:
                tl.store(pair_head_ptr + pair_idx, base)
            else:
                tl.store(tile_next_ptr + prev_tail, base)
            tl.store(pair_tail_ptr + pair_idx, base + nt - 1)
            for i in range(0, nt):
                tid = base + i
                if tid < MAX_TILES:
                    rs = cur_start + i * BM
                    rl = tl.minimum(BM, run_end - rs)
                    off = tid * 4
                    tl.store(tiles_ptr + off + 0, rs)
                    tl.store(tiles_ptr + off + 1, rl)
                    tl.store(tiles_ptr + off + 2, e)
                    tl.store(tiles_ptr + off + 3, cur_slot)
                    nxt = tid + 1 if (i + 1 < nt) else -1
                    tl.store(tile_next_ptr + tid, nxt)
            cur_start = run_end
            cur_slot = tl.load(slot_of_row_ptr + run_end)
            pos = run_end + 1

    # Flush final run [cur_start, r1)
    run_len = r1 - cur_start
    if run_len > 0:
        nt = (run_len + BM - 1) // BM
        base = tl.atomic_add(num_tiles_ptr, nt)
        pair_idx = cur_slot * num_experts + e
        prev_tail = tl.load(pair_tail_ptr + pair_idx)
        if prev_tail < 0:
            tl.store(pair_head_ptr + pair_idx, base)
        else:
            tl.store(tile_next_ptr + prev_tail, base)
        tl.store(pair_tail_ptr + pair_idx, base + nt - 1)
        for i in range(0, nt):
            tid = base + i
            if tid < MAX_TILES:
                rs = cur_start + i * BM
                rl = tl.minimum(BM, r1 - rs)
                off = tid * 4
                tl.store(tiles_ptr + off + 0, rs)
                tl.store(tiles_ptr + off + 1, rl)
                tl.store(tiles_ptr + off + 2, e)
                tl.store(tiles_ptr + off + 3, cur_slot)
                nxt = tid + 1 if (i + 1 < nt) else -1
                tl.store(tile_next_ptr + tid, nxt)


def build_moe_tile_table(
    per_expert: torch.Tensor,
    slot_of_row: torch.Tensor | None,
    *,
    num_slots: int,
    num_experts: int,
    num_rows: int,
    single_slot: int = -1,
    bm: int = 128,
    ep_size: int = 4,
) -> MoETileTable:
    """Build GPU-only zero-copy tile table for routed experts (zero D2H sync)."""
    device = per_expert.device if torch.is_tensor(per_expert) else slot_of_row.device
    if not torch.is_tensor(per_expert):
        counts_t = torch.tensor(list(per_expert), dtype=torch.int32, device=device)
    else:
        counts_t = per_expert.to(device=device, dtype=torch.int32)
    expert_offs = torch.empty(num_experts + 1, dtype=torch.int32, device=device)
    expert_offs[0] = 0
    torch.cumsum(counts_t, dim=0, out=expert_offs[1:])

    # Upper bound on contiguous run tiles: M // BM + E * EP * S + safety margin.
    # For non-monotonic edge cases in unit tests, cap safely at max(num_rows, ...).
    max_runs = num_experts * max(ep_size * num_slots, 4) * 2
    max_tiles = max(num_rows // bm + max_runs + 64, 256)
    if num_rows <= 65536:
        max_tiles = max(max_tiles, num_rows + 64)

    tiles = torch.empty((max_tiles, 4), dtype=torch.int32, device=device)
    num_tiles = torch.zeros((1,), dtype=torch.int32, device=device)
    pair_head = torch.full((num_slots * num_experts,), -1, dtype=torch.int32, device=device)
    tile_next = torch.full((max_tiles,), -1, dtype=torch.int32, device=device)

    if num_rows == 0:
        return MoETileTable(tiles, num_tiles, pair_head, tile_next, num_slots, num_experts, 0, bm)

    if single_slot >= 0:
        _build_tiles_single_slot_kernel[(num_experts,)](
            expert_offs,
            tiles,
            num_tiles,
            pair_head,
            tile_next,
            slot_id=single_slot,
            num_experts=num_experts,
            BM=bm,
            MAX_TILES=max_tiles,
            num_warps=1,
        )
    else:
        assert slot_of_row is not None
        pair_tail = torch.full((num_slots * num_experts,), -1, dtype=torch.int32, device=device)
        _build_tiles_multi_slot_kernel[(num_experts,)](
            expert_offs,
            slot_of_row,
            tiles,
            num_tiles,
            pair_head,
            pair_tail,
            tile_next,
            num_experts=num_experts,
            BM=bm,
            MAX_TILES=max_tiles,
            num_warps=4,
        )

    return MoETileTable(
        tiles=tiles,
        num_tiles=num_tiles,
        pair_head=pair_head,
        tile_next=tile_next,
        num_slots=num_slots,
        num_experts=num_experts,
        num_rows=num_rows,
        bm=bm,
    )


def build_dense_tile_table(
    counts_by_slot: tuple[int, ...] | list[int],
    device: torch.device,
    bm: int = 128,
) -> MoETileTable:
    """Build tile table for E=1 dense/attention/shared-expert layers from slot token counts."""
    num_slots = len(counts_by_slot)
    rows: list[list[int]] = []
    pair_head_list = [-1] * num_slots
    tile_next_list: list[int] = []
    offset = 0
    for s, cnt in enumerate(counts_by_slot):
        if cnt <= 0:
            continue
        first_tid = len(rows)
        pair_head_list[s] = first_tid
        rem = cnt
        cur = offset
        while rem > 0:
            rl = min(bm, rem)
            rows.append([cur, rl, 0, s])
            cur += rl
            rem -= rl
            tile_next_list.append(len(rows) if rem > 0 else -1)
        offset += cnt
    n_tiles = len(rows)
    if n_tiles == 0:
        tiles = torch.zeros((1, 4), dtype=torch.int32, device=device)
        tile_next = torch.full((1,), -1, dtype=torch.int32, device=device)
    else:
        tiles = torch.tensor(rows, dtype=torch.int32, device=device)
        tile_next = torch.tensor(tile_next_list, dtype=torch.int32, device=device)
    num_tiles = torch.tensor([n_tiles], dtype=torch.int32, device=device)
    pair_head = torch.tensor(pair_head_list, dtype=torch.int32, device=device)
    return MoETileTable(
        tiles=tiles,
        num_tiles=num_tiles,
        pair_head=pair_head,
        tile_next=tile_next,
        num_slots=num_slots,
        num_experts=1,
        num_rows=offset,
        bm=bm,
    )


# ---------------------------------------------------------------------------
# Kernel 1: CuTeDSL SM100 Persistent TileGroupedShrink (tcgen05 + TMA + PDL)
# ---------------------------------------------------------------------------


class CuteTileGroupedShrink:
    """SM100 persistent grouped shrink: Z[r:r+L, 0:N] = (scale_s *) X[r:r+L, 0:K] @ W[s, e]^T.

    - `b_major == "K"`: W is [S*E*N, K] contiguous (forward shrink: A weights).
    - `b_major == "MN"`: W is [S*E*K, N] contiguous (backward dz: B weights, zero transpose!).
    - Supports arbitrary unaligned `row_start` and `row_len` via TMA 2D domain_offset.
    - Warp-specialized: warp 0 = TMA producer, warp 1 = tcgen05 MMA consumer,
      warps 2..5 (128 threads) = SMEM-staged coalesced BF16 epilogue.
    - Double-buffered TMEM accumulator (2 * BN columns) overlaps epilogue with next tile MMA.
    - PDL (`use_pdl=True`): `griddepcontrol_wait()` before reading inputs,
      `griddepcontrol_launch_dependents()` when producer finishes last tile.
    """

    def __init__(
        self,
        *,
        k: int,
        n: int,
        num_experts: int,
        num_slots: int,
        b_major: str = "K",
        apply_scale: bool = False,
        x_stride0: int | None = None,
        x_col_offset: int = 0,
        stages: int = 4,
        sms: int = 148,
    ) -> None:
        assert k % 64 == 0, f"K={k} must be a multiple of 64"
        assert n in (32, 64, 96, 128), f"N={n} must be in (32, 64, 96, 128)"
        assert b_major in ("K", "MN")
        self.K = k
        self.N = n
        self.BM = 128
        self.BN = 64 if n % 64 == 0 else 32
        self.n_subtiles = n // self.BN
        self.BK = 64
        self.k_tiles = k // self.BK
        self.E = num_experts
        self.S_slots = num_slots
        self.b_major = b_major
        self.apply_scale = apply_scale
        self.x_stride0 = x_stride0 if x_stride0 is not None else k
        self.x_col_offset = x_col_offset
        self.stages = stages
        self.sms = sms
        self.tiler = (self.BM, self.BN, self.BK)
        # Double-buffered TMEM accumulators: 2 * BN FP32 columns
        self.tmem_cols = max(32, 1 << (2 * self.BN - 1).bit_length())

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,  # [M, x_stride0] BF16 (dynamic M)
        w: cute.Tensor,  # [S*E*N, K] (b_major="K") or [S*E*K, N] (b_major="MN") BF16
        z: cute.Tensor,  # [M, N] BF16 (dynamic M)
        tiles: cute.Tensor,  # [max_tiles, 4] int32
        num_tiles: cute.Tensor,  # [1] int32
        scales: cute.Tensor,  # [S] fp32
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        a_maj = tcgen05.OperandMajorMode.K
        b_maj = (
            tcgen05.OperandMajorMode.K if self.b_major == "K" else tcgen05.OperandMajorMode.MN
        )
        one4 = (1, 1, 1, 1)
        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma = sm100_utils.make_trivial_tiled_mma(
            bf, bf, a_maj, b_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler[:2]
        )
        sA_l = sm100_utils.make_smem_layout_a(mma, self.tiler, bf, S)
        sB_l = sm100_utils.make_smem_layout_b(mma, self.tiler, bf, S)

        # Build 3D view of X: (M, K, 1) with stride (x_stride0, 1, ...) shifted by x_col_offset.
        m_dyn = cute.size(x, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        x_ptr = x.iterator + self.x_col_offset
        x3 = cute.make_tensor(
            x_ptr,
            cute.make_layout((m_dyn, self.K, 1), stride=(self.x_stride0, 1, m_dyn64 * self.x_stride0)),
        )

        # Build 3D view of W matching (N_all, K, 1):
        # - b_major == "K": W is [S*E*N, K] row-major -> stride (K, 1)
        # - b_major == "MN": W is [S*E, K, N] -> logical (N, K, S*E) with stride (1, N, K*N)
        if cutlass.const_expr(self.b_major == "K"):
            n_all = self.S_slots * self.E * self.N
            w3 = cute.make_tensor(
                w.iterator,
                cute.make_layout((n_all, self.K, 1), stride=(self.K, 1, n_all * self.K)),
            )
        else:
            se = self.S_slots * self.E
            w3 = cute.make_tensor(
                w.iterator,
                cute.make_layout((self.N, self.K, se), stride=(1, self.N, self.K * self.N)),
            )

        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id)
        tma_a, ta = cute.nvgpu.make_tiled_tma_atom_A(op_a, x3, sl(sA_l), self.tiler, mma, one4)
        tma_b, tb = cute.nvgpu.make_tiled_tma_atom_B(op_b, w3, sl(sB_l), self.tiler, mma, one4)

        self.a_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.b_bytes = cute.size_in_bytes(bf, sl(sB_l))
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)

        # Coalesced epilogue staging: [128, BN] BF16 (padded stride BN + 8 to avoid bank conflicts)
        epi_stride = self.BN + 8

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_total], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_total], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[bf, self.BM * epi_stride], 1024]

        self.storage = Storage
        self.epi_stride = epi_stride
        self.kernel(
            mma, tma_a, ta, tma_b, tb, z, tiles, num_tiles, scales, sA_l, sB_l
        ).launch(
            grid=(self.sms, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            smem=Storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        ta: cute.Tensor,
        tma_b: cute.CopyAtom,
        tb: cute.Tensor,
        z: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        scales: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
    ):
        S = self.stages
        bf = cutlass.BFloat16
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        et = tidx - 128

        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage)
        sA = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sA_l.inner, dtype=bf), sA_l.outer
        )
        sB = cute.make_tensor(
            cute.recast_ptr(st.sB.data_ptr(), swizzle_=sB_l.inner, dtype=bf), sB_l.outer
        )
        sEpi = st.sEpi.get_tensor(
            cute.make_layout((self.BM, self.BN), stride=(self.epi_stride, 1))
        )
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1)
                    cute.arch.mbarrier_init(empty + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc_fake = mma.make_fragment_C(mma.partition_shape_C(self.tiler[:2]))
        tAcc0 = cute.make_tensor(acc_ptr, acc_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + self.BN, acc_fake.layout)

        # PDL: wait for upstream producer (tile table / prior kernel) before reading tiles/X
        cute.arch.griddepcontrol_wait()
        total_tiles = num_tiles[0]
        total_items = total_tiles * self.n_subtiles
        one = cute.make_layout(1)
        thr = mma.get_slice(0)

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            step = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_subtiles
                nb = item % self.n_subtiles
                row_start = tiles[tid, 0]
                e = tiles[tid, 2]
                sl_id = tiles[tid, 3]
                pair = sl_id * self.E + e

                ta_off = cute.domain_offset((row_start, 0, 0), ta)
                gA = cute.local_tile(
                    ta_off, cute.slice_(self.tiler, (None, 0, None)), (0, None, 0)
                )
                if cutlass.const_expr(self.b_major == "K"):
                    b_tile_n = pair * self.n_subtiles + nb
                    gB = cute.local_tile(
                        tb, cute.slice_(self.tiler, (0, None, None)), (b_tile_n, None, 0)
                    )
                else:
                    gB = cute.local_tile(
                        tb, cute.slice_(self.tiler, (0, None, None)), (nb, None, pair)
                    )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_a,
                    0,
                    one,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr.partition_A(gA), 0, 3),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_b,
                    0,
                    one,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr.partition_B(gB), 0, 3),
                )
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    s = step % S
                    phase = (step // S) % 2
                    if step >= S:
                        cute.arch.mbarrier_wait(empty + s, phase ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full + s, self.a_bytes + self.b_bytes
                        )
                    cute.copy(tma_a, tAgA[(None, kt)], tAsA[(None, s)], tma_bar_ptr=full + s)
                    cute.copy(tma_b, tBgB[(None, kt)], tBsB[(None, s)], tma_bar_ptr=full + s)
                    step = step + 1
                item = item + self.sms
            with cute.arch.elect_one():
                cute.arch.griddepcontrol_launch_dependents()

        elif warp == 1:
            tCrA = mma.make_fragment_A(sA)
            tCrB = mma.make_fragment_B(sB)
            step = cutlass.Int32(0)
            acc_idx = cutlass.Int32(0)
            item = bid
            while item < total_items:
                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2
                if acc_idx >= 2:
                    cute.arch.mbarrier_wait(acc_empty + ab, acc_phase ^ 1)
                for kt in cutlass.range(self.k_tiles, unroll=1):
                    s = step % S
                    phase = (step // S) % 2
                    cute.arch.mbarrier_wait(full + s, phase)
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        mma.set(tcgen05.Field.ACCUMULATE, (kt != 0) | (kb != 0))
                        if ab == 0:
                            cute.gemm(
                                mma,
                                tAcc0,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc0,
                            )
                        else:
                            cute.gemm(
                                mma,
                                tAcc1,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc1,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + s)
                    step = step + 1
                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + ab)
                acc_idx = acc_idx + 1
                item = item + self.sms

        elif warp >= 4:
            # Warps 4..7 (128-thread SM100-aligned warpgroup): TMEM -> SMEM -> coalesced BF16 stores
            epi_shape = (128, self.BN)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (128, self.BN, 64),
                utils.LayoutEnum.ROW_MAJOR,
                cutlass.Float32,
                cutlass.Float32,
                epi_shape,
                False,
            )
            acc0_epi = cute.flat_divide(tAcc0[((None, None), 0, 0)], epi_shape)
            acc1_epi = cute.flat_divide(tAcc1[((None, None), 0, 0)], epi_shape)
            t2r = tcgen05.make_tmem_copy(t2r_atom, acc0_epi[(None, None, 0, 0)])
            thr_t2r = t2r.get_slice(et)
            src0 = thr_t2r.partition_S(acc0_epi)
            src1 = thr_t2r.partition_S(acc1_epi)
            coords = thr_t2r.partition_D(
                cute.flat_divide(cute.make_identity_tensor((128, self.BN)), epi_shape)
            )
            r = cute.make_rmem_tensor(coords[(None, None, None, 0, 0)].shape, cutlass.Float32)

            # Coalesced store geometry: each thread writes 8 BF16s (16 B = v4.b32) per pass.
            # BN=32 -> 4 threads/row, 32 rows/pass, 4 passes.
            # BN=64 -> 8 threads/row, 16 rows/pass, 8 passes.
            t_per_row = self.BN // 8
            rows_per_pass = 128 // t_per_row
            n_passes = self.BM // rows_per_pass
            row_in_pass = et // t_per_row
            col_vec = (et % t_per_row) * 8

            z_base = z.iterator.toint()
            epi_base_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())

            acc_idx = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_subtiles
                nb = item % self.n_subtiles
                row_start = tiles[tid, 0]
                row_len = tiles[tid, 1]
                sl_id = tiles[tid, 3]
                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2
                cute.arch.mbarrier_wait(acc_full + ab, acc_phase)

                if ab == 0:
                    cute.copy(t2r, src0[(None, None, None, 0, 0)], r)
                else:
                    cute.copy(t2r, src1[(None, None, None, 0, 0)], r)
                cute.arch.fence_view_async_tmem_load()

                # Release TMEM buffer as soon as all 128 epilogue threads finish reading it
                named_barrier(1, 128)
                if et == 0:
                    cute.arch.mbarrier_arrive(acc_empty + ab)

                scale_f = scales[sl_id] if cutlass.const_expr(self.apply_scale) else cutlass.Float32(1.0)
                cd = coords[(None, None, None, 0, 0)]
                for i in cutlass.range_constexpr(cute.size(r)):
                    m_c, n_c = cd[i]
                    val = r[i] * scale_f if cutlass.const_expr(self.apply_scale) else r[i]
                    sEpi[m_c, n_c] = cutlass.BFloat16(val)
                named_barrier(2, 128)

                n_off = nb * self.BN + col_vec
                for p in cutlass.range_constexpr(n_passes):
                    rr = p * rows_per_pass + row_in_pass
                    if rr < row_len:
                        s_addr = epi_base_u32 + (rr * self.epi_stride + col_vec) * 2
                        w4 = ld_shared_v4_b32(s_addr)
                        g_addr = z_base + (cutlass.Int64(row_start + rr) * self.N + n_off) * 2
                        st_global_v4_b32(g_addr, w4)
                named_barrier(3, 128)

                acc_idx = acc_idx + 1
                item = item + self.sms

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


# ---------------------------------------------------------------------------
# Kernel 2: CuTeDSL SM100 Persistent TileGroupedExpandAdd (tcgen05 + TMA + PDL)
# ---------------------------------------------------------------------------


class CuteTileGroupedExpandAdd:
    """SM100 persistent grouped expand + scale + IN-PLACE TMA-pipelined epilogue accumulate:

        Out[r:r+L, :] += scale_s * Z[r:r+L, 0:K] @ W[s, e, :, 0:K]^T

    Key high-batch Blackwell optimizations:
    - Loads Z[128, K] ONCE per row tile into SMEM, then sweeps all 128-wide N blocks of
      W[s, e] without re-reading Z from HBM!
    - `split_gate_up=True` (FC1 forward): loads Z[128, 2R=64] once; N-tiles in [0, N//2)
      multiply Z[:, 0:32] @ B_gate^T and N-tiles in [N//2, N) multiply Z[:, 32:64] @ B_up^T,
      fusing gate & up into ONE kernel with ZERO intermediate delta or cat!
    - `w_major="MN"` (backward dx += dz @ A): reads A [S*E, K, N] directly without transpose!
    - **TMA G2S + TMA S2G pipelined `sOut` epilogue** (3 stages x 32 KB K_SW128):
      Warp 0 prefetches `Out[128, 128]` via TMA while Warp 1 runs `tcgen05` MMA; Warps 4..7
      accumulate `sOut += scale * tAcc` in SMEM with zero HBM latency and fire asynchronous
      TMA S2G stores (for full 128-row tiles, >98% of work) or exact predicated global stores
      (for partial tail tiles, <2% of work).
    - PDL (`use_pdl=True`) chains directly after Shrink / dz with zero launch bubble.
    """

    def __init__(
        self,
        *,
        k: int,
        n_out: int,
        num_experts: int,
        num_slots: int,
        w_major: str = "K",
        split_gate_up: bool = False,
        apply_scale: bool = True,
        stages: int = 3,
        sms: int = 148,
    ) -> None:
        assert k in (32, 64), f"Expand K={k} must be 32 or 64"
        assert n_out % 128 == 0, f"N_out={n_out} must be a multiple of 128"
        assert w_major in ("K", "MN")
        if split_gate_up:
            assert k == 32 and n_out % 256 == 0 and w_major == "K"
        self.K = k
        self.N_out = n_out
        self.n_tiles = n_out // 128
        self.half_n_tiles = self.n_tiles // 2
        self.BM = 128
        self.BN = 128
        self.BK = k
        self.E = num_experts
        self.S_slots = num_slots
        self.w_major = w_major
        self.split_gate_up = split_gate_up
        self.apply_scale = apply_scale
        self.stages = stages
        self.sms = sms
        self.tiler = (self.BM, self.BN, self.BK)
        # Double-buffered TMEM: 2 * 128 = 256 FP32 columns
        self.tmem_cols = 256

    @cute.jit
    def __call__(
        self,
        z: cute.Tensor,  # [M, 2*K if split_gate_up else K] BF16 (dynamic M)
        w: cute.Tensor,  # [S*E*N_out, K] (K-major) or [S*E*K, N_out] (MN-major) BF16
        out: cute.Tensor,  # [M, N_out] BF16 IN-PLACE (dynamic M)
        tiles: cute.Tensor,  # [max_tiles, 4] int32
        num_tiles: cute.Tensor,  # [1] int32
        scales: cute.Tensor,  # [S] fp32
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        a_maj = tcgen05.OperandMajorMode.K
        b_maj = (
            tcgen05.OperandMajorMode.K if self.w_major == "K" else tcgen05.OperandMajorMode.MN
        )
        one4 = (1, 1, 1, 1)
        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma = sm100_utils.make_trivial_tiled_mma(
            bf, bf, a_maj, b_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler[:2]
        )
        n_z_slots = 4 if self.split_gate_up else 2
        sA_l = sm100_utils.make_smem_layout_a(mma, self.tiler, bf, n_z_slots)
        sB_l = sm100_utils.make_smem_layout_b(mma, self.tiler, bf, S)

        m_dyn = cute.size(z, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        z_stride = 2 * self.K if self.split_gate_up else self.K
        z3 = cute.make_tensor(
            z.iterator,
            cute.make_layout((m_dyn, z_stride, 1), stride=(z_stride, 1, m_dyn64 * z_stride)),
        )

        if cutlass.const_expr(self.w_major == "K"):
            n_all = self.S_slots * self.E * self.N_out
            w3 = cute.make_tensor(
                w.iterator,
                cute.make_layout((n_all, self.K, 1), stride=(self.K, 1, n_all * self.K)),
            )
        else:
            se = self.S_slots * self.E
            w3 = cute.make_tensor(
                w.iterator,
                cute.make_layout(
                    (self.N_out, self.K, se), stride=(1, self.N_out, self.K * self.N_out)
                ),
            )

        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id)
        tma_a, ta = cute.nvgpu.make_tiled_tma_atom_A(op_a, z3, sl(sA_l), self.tiler, mma, one4)
        tma_b, tb = cute.nvgpu.make_tiled_tma_atom_B(op_b, w3, sl(sB_l), self.tiler, mma, one4)

        # TMA G2S + TMA S2G for Out[M, N_out] in (128, 128) K_SW128 boxes (32 KB per stage)
        out2d = cute.make_tensor(
            out.iterator, cute.make_layout((m_dyn, self.N_out), stride=(self.N_out, 1))
        )
        sO_1_l = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf),
            (128, 128),
            (0, 1),
        )
        tma_og, tog = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), out2d, sO_1_l, (128, 128)
        )
        tma_os, tos = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out2d, sO_1_l, (128, 128)
        )

        self.z_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.w_bytes = cute.size_in_bytes(bf, sl(sB_l))
        self.o_bytes = 128 * 128 * 2  # 32 KB per sOut stage
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)
        o_total = S * self.o_bytes

        @cute.struct
        class Storage:
            z_full: cute.struct.MemRange[cutlass.Int64, 2]
            z_empty: cute.struct.MemRange[cutlass.Int64, 2]
            w_full: cute.struct.MemRange[cutlass.Int64, S]
            w_empty: cute.struct.MemRange[cutlass.Int64, S]
            o_full: cute.struct.MemRange[cutlass.Int64, S]
            o_empty: cute.struct.MemRange[cutlass.Int64, S]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_total], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_total], 1024]
            sO: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, o_total], 1024]

        self.storage = Storage
        self.kernel(
            mma, tma_a, ta, tma_b, tb, tma_og, tog, tma_os, tos,
            out, tiles, num_tiles, scales, sA_l, sB_l, sO_1_l
        ).launch(
            grid=(self.sms, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            smem=Storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        ta: cute.Tensor,
        tma_b: cute.CopyAtom,
        tb: cute.Tensor,
        tma_og: cute.CopyAtom,
        tog: cute.Tensor,
        tma_os: cute.CopyAtom,
        tos: cute.Tensor,
        out: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        scales: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
        sO_1_l: cute.ComposedLayout,
    ):
        S = self.stages
        bf = cutlass.BFloat16
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        et = tidx - 128

        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage)
        sA = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sA_l.inner, dtype=bf), sA_l.outer
        )
        sB = cute.make_tensor(
            cute.recast_ptr(st.sB.data_ptr(), swizzle_=sB_l.inner, dtype=bf), sB_l.outer
        )
        z_full = st.z_full.data_ptr()
        z_empty = st.z_empty.data_ptr()
        w_full = st.w_full.data_ptr()
        w_empty = st.w_empty.data_ptr()
        o_full = st.o_full.data_ptr()
        o_empty = st.o_empty.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(z_full + i, 1)
                    cute.arch.mbarrier_init(z_empty + i, 1)
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(w_full + i, 1)
                    cute.arch.mbarrier_init(w_empty + i, 1)
                    cute.arch.mbarrier_init(o_full + i, 1)
                    cute.arch.mbarrier_init(o_empty + i, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc_fake = mma.make_fragment_C(mma.partition_shape_C(self.tiler[:2]))
        tAcc0 = cute.make_tensor(acc_ptr, acc_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + self.BN, acc_fake.layout)

        # PDL wait for Shrink / dz to finish producing Z
        cute.arch.griddepcontrol_wait()
        total_tiles = num_tiles[0]
        one = cute.make_layout(1)
        thr = mma.get_slice(0)
        sO_base_u32 = cutlass.Int32(st.sO.data_ptr().toint())

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
                cpasync.prefetch_descriptor(tma_og)
                cpasync.prefetch_descriptor(tma_os)
            z_step = cutlass.Int32(0)
            w_step = cutlass.Int32(0)
            tid = bid
            while tid < total_tiles:
                row_start = tiles[tid, 0]
                e = tiles[tid, 2]
                sl_id = tiles[tid, 3]
                pair = sl_id * self.E + e

                zb = z_step % 2
                z_phase = (z_step // 2) % 2
                if z_step >= 2:
                    cute.arch.mbarrier_wait(z_empty + zb, z_phase ^ 1)

                ta_off = cute.domain_offset((row_start, 0, 0), ta)
                gA = cute.local_tile(
                    ta_off, cute.slice_(self.tiler, (None, 0, None)), (0, None, 0)
                )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_a,
                    0,
                    one,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr.partition_A(gA), 0, 3),
                )
                if cutlass.const_expr(self.split_gate_up):
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(z_full + zb, 2 * self.z_bytes)
                    cute.copy(
                        tma_a, tAgA[(None, 0)], tAsA[(None, zb * 2 + 0)], tma_bar_ptr=z_full + zb
                    )
                    cute.copy(
                        tma_a, tAgA[(None, 1)], tAsA[(None, zb * 2 + 1)], tma_bar_ptr=z_full + zb
                    )
                else:
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(z_full + zb, self.z_bytes)
                    cute.copy(tma_a, tAgA[(None, 0)], tAsA[(None, zb)], tma_bar_ptr=z_full + zb)

                tog_off = cute.domain_offset((row_start, 0), tog)

                # Stream all N-tiles of W[s, e] AND prefetch Out[r_0:r_0+128, nb*128:+128] via TMA!
                for nb in cutlass.range(self.n_tiles, unroll=1):
                    ws = w_step % S
                    w_phase = (w_step // S) % 2
                    if w_step >= S:
                        cute.arch.mbarrier_wait(w_empty + ws, w_phase ^ 1)
                        cute.arch.mbarrier_wait(o_empty + ws, w_phase ^ 1)

                    if cutlass.const_expr(self.w_major == "K"):
                        b_tile_n = pair * self.n_tiles + nb
                        gB = cute.local_tile(
                            tb, cute.slice_(self.tiler, (0, None, None)), (b_tile_n, None, 0)
                        )
                    else:
                        gB = cute.local_tile(
                            tb, cute.slice_(self.tiler, (0, None, None)), (nb, None, pair)
                        )
                    tBsB, tBgB = cpasync.tma_partition(
                        tma_b,
                        0,
                        one,
                        cute.group_modes(sB, 0, 3),
                        cute.group_modes(thr.partition_B(gB), 0, 3),
                    )
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(w_full + ws, self.w_bytes)
                        cute.arch.mbarrier_arrive_and_expect_tx(o_full + ws, self.o_bytes)
                    cute.copy(tma_b, tBgB[(None, 0)], tBsB[(None, ws)], tma_bar_ptr=w_full + ws)

                    # TMA G2S prefetch of Out tile into sO[ws] (overlapped with MMA!)
                    sO_st = cute.make_tensor(
                        cute.recast_ptr(
                            st.sO.data_ptr() + ws * self.o_bytes,
                            swizzle_=sO_1_l.inner,
                            dtype=bf,
                        ),
                        sO_1_l.outer,
                    )
                    gO = cute.local_tile(tog_off, (128, 128), (0, nb))
                    tOsO, tOgO = cpasync.tma_partition(
                        tma_og,
                        0,
                        one,
                        cute.group_modes(sO_st, 0, 2),
                        cute.group_modes(gO, 0, 2),
                    )
                    cute.copy(tma_og, tOgO, tOsO, tma_bar_ptr=o_full + ws)
                    w_step = w_step + 1

                z_step = z_step + 1
                tid = tid + self.sms
            with cute.arch.elect_one():
                cute.arch.griddepcontrol_launch_dependents()

        elif warp == 1:
            tCrA = mma.make_fragment_A(sA)
            tCrB = mma.make_fragment_B(sB)
            z_step = cutlass.Int32(0)
            w_step = cutlass.Int32(0)
            acc_idx = cutlass.Int32(0)
            tid = bid
            while tid < total_tiles:
                zb = z_step % 2
                z_phase = (z_step // 2) % 2
                cute.arch.mbarrier_wait(z_full + zb, z_phase)

                for nb in cutlass.range(self.n_tiles, unroll=1):
                    ws = w_step % S
                    w_phase = (w_step // S) % 2
                    cute.arch.mbarrier_wait(w_full + ws, w_phase)

                    ab = acc_idx % 2
                    acc_phase = (acc_idx // 2) % 2
                    if acc_idx >= 2:
                        cute.arch.mbarrier_wait(acc_empty + ab, acc_phase ^ 1)

                    a_slot = (
                        zb * 2 + cutlass.Int32(nb >= self.half_n_tiles)
                        if cutlass.const_expr(self.split_gate_up)
                        else zb
                    )
                    for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                        mma.set(tcgen05.Field.ACCUMULATE, kb != 0)
                        if ab == 0:
                            cute.gemm(
                                mma,
                                tAcc0,
                                tCrA[(None, None, kb, a_slot)],
                                tCrB[(None, None, kb, ws)],
                                tAcc0,
                            )
                        else:
                            cute.gemm(
                                mma,
                                tAcc1,
                                tCrA[(None, None, kb, a_slot)],
                                tCrB[(None, None, kb, ws)],
                                tAcc1,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(w_empty + ws)
                        tcgen05.commit(acc_full + ab)
                    w_step = w_step + 1
                    acc_idx = acc_idx + 1

                with cute.arch.elect_one():
                    tcgen05.commit(z_empty + zb)
                z_step = z_step + 1
                tid = tid + self.sms

        elif warp >= 4:
            # Warps 4..7 (128-thread aligned warpgroup):
            # Each thread et owns row m = et across all 128 cols (4 chunks of 32)!
            # In-place FMA directly on TMA-prefetched K_SW128 sO[ws], followed by async TMA S2G!
            epi_shape = (128, 32)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (128, self.BN, self.BK),
                utils.LayoutEnum.ROW_MAJOR,
                cutlass.Float32,
                cutlass.Float32,
                epi_shape,
                False,
            )
            acc0_epi = cute.flat_divide(tAcc0[((None, None), 0, 0)], epi_shape)
            acc1_epi = cute.flat_divide(tAcc1[((None, None), 0, 0)], epi_shape)
            t2r = tcgen05.make_tmem_copy(t2r_atom, acc0_epi[(None, None, 0, 0)])
            thr_t2r = t2r.get_slice(et)
            src0 = thr_t2r.partition_S(acc0_epi)
            src1 = thr_t2r.partition_S(acc1_epi)
            coords = thr_t2r.partition_D(
                cute.flat_divide(cute.make_identity_tensor((128, self.BN)), epi_shape)
            )
            r = cute.make_rmem_tensor(coords[(None, None, None, 0, 0)].shape, cutlass.Float32)

            # For partial tail tiles (< 2%): coalesced 16B stores (16 threads/row, 8 rows/pass, 16 passes)
            p_row_in = et // 16
            p_col_vec = (et % 16) * 8
            p_half = p_col_vec // 64
            p_cc = (p_col_vec % 64) // 8
            out_base = out.iterator.toint()

            acc_idx = cutlass.Int32(0)
            last_tma_ws = cutlass.Int32(-1)
            tid = bid
            while tid < total_tiles:
                row_start = tiles[tid, 0]
                row_len = tiles[tid, 1]
                sl_id = tiles[tid, 3]
                scale_f = (
                    scales[sl_id]
                    if cutlass.const_expr(self.apply_scale)
                    else cutlass.Float32(1.0)
                )
                tos_off = cute.domain_offset((row_start, 0), tos)

                for nb in cutlass.range(self.n_tiles, unroll=1):
                    ws = acc_idx % S
                    w_phase = (acc_idx // S) % 2
                    ab = acc_idx % 2
                    acc_phase = (acc_idx // 2) % 2

                    cute.arch.mbarrier_wait(acc_full + ab, acc_phase)
                    cute.arch.mbarrier_wait(o_full + ws, w_phase)

                    stage_u32 = sO_base_u32 + ws * self.o_bytes
                    # Stagger chunk order across row groups to minimize SMEM bank conflicts
                    for ch in cutlass.range_constexpr(4):
                        if ab == 0:
                            cute.copy(t2r, src0[(None, None, None, 0, ch)], r)
                        else:
                            cute.copy(t2r, src1[(None, None, None, 0, ch)], r)
                        cute.arch.fence_view_async_tmem_load()

                        half_off = (ch // 2) * 16384
                        cc_base = (ch % 2) * 4
                        row_off = half_off + et * 128
                        sw_xor = et % 8
                        # Process 4 x 16B (32 BF16s) for row et in K_SW128 layout
                        for q in cutlass.range_constexpr(4):
                            cc = cc_base + q
                            s_addr = stage_u32 + row_off + ((cc ^ sw_xor) << 4)
                            cur4 = ld_shared_v4_b32(s_addr)
                            out4 = []
                            for j in cutlass.range_constexpr(4):
                                lo, hi = unpack_bf16x2(cur4[j])
                                lo = lo + scale_f * r[q * 8 + j * 2 + 0]
                                hi = hi + scale_f * r[q * 8 + j * 2 + 1]
                                out4.append(pack_bf16x2(lo, hi))
                            st_shared_v4_b32(s_addr, out4)

                    # Release TMEM accumulator immediately (all 4 chunks loaded!)
                    named_barrier(1, 128)
                    if et == 0:
                        cute.arch.mbarrier_arrive(acc_empty + ab)

                    # Retire previous async TMA S2G buffer (if any) so warp 0 can reuse it
                    if last_tma_ws >= 0:
                        if et == 0:
                            _asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}")
                            cute.arch.mbarrier_arrive(o_empty + last_tma_ws)
                        last_tma_ws = cutlass.Int32(-1)

                    if row_len == 128:
                        # Fast path (>98% of tiles): 1 async TMA S2G store (32 KB)
                        _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}")
                        named_barrier(2, 128)
                        if et == 0:
                            sO_st = cute.make_tensor(
                                cute.recast_ptr(
                                    st.sO.data_ptr() + ws * self.o_bytes,
                                    swizzle_=sO_1_l.inner,
                                    dtype=bf,
                                ),
                                sO_1_l.outer,
                            )
                            gO = cute.local_tile(tos_off, (128, 128), (0, nb))
                            tOsO, tOgO = cpasync.tma_partition(
                                tma_os,
                                0,
                                one,
                                cute.group_modes(sO_st, 0, 2),
                                cute.group_modes(gO, 0, 2),
                            )
                            cute.copy(tma_os, tOsO, tOgO)
                            _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}")
                        last_tma_ws = ws
                    else:
                        # Rare partial tail tile (<2%): exact coalesced stores for rr < row_len
                        n_col = nb * 128 + p_col_vec
                        for p in cutlass.range_constexpr(16):
                            rr = p * 8 + p_row_in
                            if rr < row_len:
                                s_addr = (
                                    stage_u32
                                    + p_half * 16384
                                    + rr * 128
                                    + ((p_cc ^ (rr % 8)) << 4)
                                )
                                w4 = ld_shared_v4_b32(s_addr)
                                g_addr = (
                                    out_base
                                    + (cutlass.Int64(row_start + rr) * self.N_out + n_col) * 2
                                )
                                st_global_v4_b32(g_addr, w4)
                        named_barrier(2, 128)
                        if et == 0:
                            cute.arch.mbarrier_arrive(o_empty + ws)

                    acc_idx = acc_idx + 1

                tid = tid + self.sms

            # Drain final in-flight TMA S2G store before exiting CTA
            if last_tma_ws >= 0:
                if et == 0:
                    _asm(None, [], "cp.async.bulk.wait_group 0;", "~{memory}")
                named_barrier(2, 128)

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


# ---------------------------------------------------------------------------
# Kernel 3: CuTeDSL SM100 Deterministic TileGroupedWgrad (tcgen05 MNxMN + TMA + PDL)
# ---------------------------------------------------------------------------


class CuteTileGroupedWgrad:
    """SM100 deterministic grouped wgrad:

        dW[s, e] = scale_s * sum_{t in list(s, e)} X[r_t:r_t+L_t, :]^T @ Y[r_t:r_t+L_t, :]

    - Native SM100 MN-major x MN-major tcgen05 MMA (ZERO software transpose of X or Y!).
    - Walks the deterministic per-(slot, expert) linked list `(pair_head, tile_next)`:
      100% deterministic, zero atomic contention across (s, e) output tiles!
    - Full 64-row chunks load via TMA at peak bandwidth; partial tail chunks (< 64 rows)
      zero-fill unused rows in sB (at most 1 chunk per run, < 2% of work) for bit-exactness.
    - `transpose_out=False`: writes dB [S, E, Mw, Nw] (e.g. [4, 64, 512, 32]).
    - `transpose_out=True`:  writes dA [S, E, Nw, Mw] (e.g. [4, 64, 64, 2048]) via coalesced
      SMEM transpose.
    - `split_m > 1`: splits each (s, e)'s tile list deterministically across `split_m`
      strided partitions into an FP32 partial buffer `[split_m, S, E, ...]`, saturating
      all 148 SMs even for E=1 dense layers or single-slot small-Mw shapes.
    """

    def __init__(
        self,
        *,
        mw: int,
        nw: int,
        num_experts: int,
        num_slots: int,
        x_stride0: int | None = None,
        x_col_offset: int = 0,
        y_stride0: int | None = None,
        y_col_offset: int = 0,
        transpose_out: bool = False,
        apply_scale: bool = False,
        split_m: int = 1,
        stages: int = 4,
        sms: int = 148,
    ) -> None:
        assert mw % 128 == 0, f"Mw={mw} must be multiple of 128"
        assert nw in (32, 64), f"Nw={nw} must be 32 or 64"
        assert split_m >= 1
        self.Mw = mw
        self.Nw = nw
        self.m_tiles = mw // 128
        self.BM = 128
        self.BN = nw
        self.BK = 64
        self.E = num_experts
        self.S_slots = num_slots
        self.x_stride0 = x_stride0 if x_stride0 is not None else mw
        self.x_col_offset = x_col_offset
        self.y_stride0 = y_stride0 if y_stride0 is not None else nw
        self.y_col_offset = y_col_offset
        self.transpose_out = transpose_out
        self.apply_scale = apply_scale
        self.split_m = split_m
        self.stages = stages
        self.sms = sms
        self.tiler = (self.BM, self.BN, self.BK)
        self.tmem_cols = max(32, 1 << (2 * self.BN - 1).bit_length())

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,  # [M, x_stride0] BF16 (dynamic M)
        y: cute.Tensor,  # [M, y_stride0] BF16 (dynamic M)
        dw: cute.Tensor,  # [split_m, S*E, Nw, Mw] (transpose) or [split_m, S*E, Mw, Nw]
        tiles: cute.Tensor,  # [max_tiles, 4] int32
        pair_head: cute.Tensor,  # [S * E] int32
        tile_next: cute.Tensor,  # [max_tiles] int32
        scales: cute.Tensor,  # [S] fp32
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        mn = tcgen05.OperandMajorMode.MN
        one4 = (1, 1, 1, 1)
        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma = sm100_utils.make_trivial_tiled_mma(
            bf, bf, mn, mn, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler[:2]
        )
        sA_l = sm100_utils.make_smem_layout_a(mma, self.tiler, bf, S)
        sB_l = sm100_utils.make_smem_layout_b(mma, self.tiler, bf, S)

        # MN-major 3D views of row-major X[M, Mw] and Y[M, Nw]:
        # logical (Mw, M, 1) with stride (1, x_stride0, ...) -> ZERO copy!
        m_dyn = cute.size(x, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        x3 = cute.make_tensor(
            x.iterator + self.x_col_offset,
            cute.make_layout((self.Mw, m_dyn, 1), stride=(1, self.x_stride0, m_dyn64 * self.x_stride0)),
        )
        y3 = cute.make_tensor(
            y.iterator + self.y_col_offset,
            cute.make_layout((self.Nw, m_dyn, 1), stride=(1, self.y_stride0, m_dyn64 * self.y_stride0)),
        )

        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma.thr_id)
        tma_a, ta = cute.nvgpu.make_tiled_tma_atom_A(op_a, x3, sl(sA_l), self.tiler, mma, one4)
        tma_b, tb = cute.nvgpu.make_tiled_tma_atom_B(op_b, y3, sl(sB_l), self.tiler, mma, one4)

        self.a_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.b_bytes = cute.size_in_bytes(bf, sl(sB_l))
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)

        # Staging for coalesced write (BF16 if split_m==1 else FP32):
        # transpose_out: [BN, 128] (stride 136); non-transpose: [128, BN] (stride BN + 8)
        out_dtype = cutlass.BFloat16 if self.split_m == 1 else cutlass.Float32
        epi_rows = self.BN if self.transpose_out else self.BM
        epi_cols = self.BM if self.transpose_out else self.BN
        epi_stride = epi_cols + 8

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tail_bar: cute.struct.MemRange[cutlass.Int64, 1]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_total], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_total], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[out_dtype, epi_rows * epi_stride], 1024]

        self.storage = Storage
        self.epi_rows = epi_rows
        self.epi_cols = epi_cols
        self.epi_stride = epi_stride
        self.out_is_fp32 = self.split_m > 1

        total_work = self.S_slots * self.E * self.m_tiles * self.split_m
        grid_x = min(self.sms, total_work)
        self.grid_x = grid_x

        self.kernel(
            mma, tma_a, ta, tma_b, tb, y, dw, tiles, pair_head, tile_next, scales, sA_l, sB_l
        ).launch(
            grid=(grid_x, 1, 1),
            block=(256, 1, 1),
            cluster=(1, 1, 1),
            smem=Storage.size_in_bytes(),
            stream=stream,
            use_pdl=True,
        )

    @cute.kernel
    def kernel(
        self,
        mma: cute.TiledMma,
        tma_a: cute.CopyAtom,
        ta: cute.Tensor,
        tma_b: cute.CopyAtom,
        tb: cute.Tensor,
        y: cute.Tensor,
        dw: cute.Tensor,
        tiles: cute.Tensor,
        pair_head: cute.Tensor,
        tile_next: cute.Tensor,
        scales: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
    ):
        S = self.stages
        bf = cutlass.BFloat16
        tidx, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        et = tidx - 128

        smem = utils.SmemAllocator()
        st = smem.allocate(self.storage)
        sA = cute.make_tensor(
            cute.recast_ptr(st.sA.data_ptr(), swizzle_=sA_l.inner, dtype=bf), sA_l.outer
        )
        sB = cute.make_tensor(
            cute.recast_ptr(st.sB.data_ptr(), swizzle_=sB_l.inner, dtype=bf), sB_l.outer
        )
        sEpi = st.sEpi.get_tensor(
            cute.make_layout((self.epi_rows, self.epi_cols), stride=(self.epi_stride, 1))
        )
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()
        tail_bar = st.tail_bar.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1)
                    cute.arch.mbarrier_init(empty + i, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
                cute.arch.mbarrier_init(tail_bar, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc_fake = mma.make_fragment_C(mma.partition_shape_C(self.tiler[:2]))
        tAcc0 = cute.make_tensor(acc_ptr, acc_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + self.BN, acc_fake.layout)

        cute.arch.griddepcontrol_wait()

        total_items = self.S_slots * self.E * self.m_tiles * self.split_m
        one = cute.make_layout(1)
        thr = mma.get_slice(0)
        # Flat view of sB stage for tail-row zeroing (MN-major: (BN, 64) per stage)
        sB_stage_bytes = self.b_bytes

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_a)
                cpasync.prefetch_descriptor(tma_b)
            step = cutlass.Int32(0)
            tail_phase = cutlass.Int32(0)
            item = bid
            while item < total_items:
                sp = item % self.split_m
                rem0 = item // self.split_m
                mt = rem0 % self.m_tiles
                pair = rem0 // self.m_tiles

                tid = pair_head[pair]
                # Advance to this split_m partition's first tile
                if cutlass.const_expr(self.split_m > 1):
                    idx_in_list = cutlass.Int32(0)
                    while (tid >= 0) & (idx_in_list < sp):
                        tid = tile_next[tid]
                        idx_in_list = idx_in_list + 1

                while tid >= 0:
                    row_start = tiles[tid, 0]
                    row_len = tiles[tid, 1]
                    n_chunks = (row_len + 63) // 64
                    for kc in cutlass.range(n_chunks, unroll=1):
                        r_off = row_start + kc * 64
                        valid_rows = cutlass.min(cutlass.Int32(64), row_len - kc * 64)
                        s = step % S
                        phase = (step // S) % 2
                        if step >= S:
                            cute.arch.mbarrier_wait(empty + s, phase ^ 1)

                        ta_off = cute.domain_offset((0, r_off, 0), ta)
                        gA = cute.local_tile(
                            ta_off, cute.slice_(self.tiler, (None, 0, None)), (mt, None, 0)
                        )
                        tb_off = cute.domain_offset((0, r_off, 0), tb)
                        gB = cute.local_tile(
                            tb_off, cute.slice_(self.tiler, (0, None, None)), (0, None, 0)
                        )
                        tAsA, tAgA = cpasync.tma_partition(
                            tma_a,
                            0,
                            one,
                            cute.group_modes(sA, 0, 3),
                            cute.group_modes(thr.partition_A(gA), 0, 3),
                        )
                        tBsB, tBgB = cpasync.tma_partition(
                            tma_b,
                            0,
                            one,
                            cute.group_modes(sB, 0, 3),
                            cute.group_modes(thr.partition_B(gB), 0, 3),
                        )

                        if valid_rows == 64:
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    full + s, self.a_bytes + self.b_bytes
                                )
                            cute.copy(
                                tma_a, tAgA[(None, 0)], tAsA[(None, s)], tma_bar_ptr=full + s
                            )
                            cute.copy(
                                tma_b, tBgB[(None, 0)], tBsB[(None, s)], tma_bar_ptr=full + s
                            )
                        else:
                            # Load both sA and sB via TMA, then zero unused tail rows in SMEM.
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive_and_expect_tx(
                                    tail_bar, self.a_bytes + self.b_bytes
                                )
                            cute.copy(
                                tma_a, tAgA[(None, 0)], tAsA[(None, s)], tma_bar_ptr=tail_bar
                            )
                            cute.copy(
                                tma_b, tBgB[(None, 0)], tBsB[(None, s)], tma_bar_ptr=tail_bar
                            )
                            cute.arch.mbarrier_wait(tail_bar, tail_phase)
                            tail_phase = tail_phase ^ 1
                            lane = tidx
                            sB_stage = cute.make_tensor(
                                cute.recast_ptr(
                                    st.sB.data_ptr() + s * sB_stage_bytes,
                                    swizzle_=sB_l.inner,
                                    dtype=bf,
                                ),
                                cute.make_layout((self.BN, 64), stride=(1, self.BN)),
                            )
                            for kk in cutlass.range(valid_rows, 64, unroll=1):
                                sB_stage[lane, kk] = cutlass.BFloat16(0.0)
                                if cutlass.const_expr(self.BN == 64):
                                    sB_stage[lane + 32, kk] = cutlass.BFloat16(0.0)
                            _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}")
                            cute.arch.sync_warp()
                            with cute.arch.elect_one():
                                cute.arch.mbarrier_arrive(full + s)
                        step = step + 1

                    # Advance by split_m in linked list
                    tid = tile_next[tid]
                    if cutlass.const_expr(self.split_m > 1):
                        hop = cutlass.Int32(1)
                        while (tid >= 0) & (hop < self.split_m):
                            tid = tile_next[tid]
                            hop = hop + 1

                item = item + self.grid_x
            with cute.arch.elect_one():
                cute.arch.griddepcontrol_launch_dependents()

        elif warp == 1:
            tCrA = mma.make_fragment_A(sA)
            tCrB = mma.make_fragment_B(sB)
            step = cutlass.Int32(0)
            acc_idx = cutlass.Int32(0)
            item = bid
            while item < total_items:
                sp = item % self.split_m
                rem0 = item // self.split_m
                pair = rem0 // self.m_tiles

                tid = pair_head[pair]
                if cutlass.const_expr(self.split_m > 1):
                    idx_in_list = cutlass.Int32(0)
                    while (tid >= 0) & (idx_in_list < sp):
                        tid = tile_next[tid]
                        idx_in_list = idx_in_list + 1

                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2
                if acc_idx >= 2:
                    cute.arch.mbarrier_wait(acc_empty + ab, acc_phase ^ 1)

                first_chunk = cutlass.Int32(1)
                while tid >= 0:
                    row_len = tiles[tid, 1]
                    n_chunks = (row_len + 63) // 64
                    for _kc in cutlass.range(n_chunks, unroll=1):
                        s = step % S
                        phase = (step // S) % 2
                        cute.arch.mbarrier_wait(full + s, phase)
                        for kb in cutlass.range_constexpr(cute.size(tCrA, mode=[2])):
                            mma.set(tcgen05.Field.ACCUMULATE, (first_chunk == 0) | (kb != 0))
                            if ab == 0:
                                cute.gemm(
                                    mma,
                                    tAcc0,
                                    tCrA[(None, None, kb, s)],
                                    tCrB[(None, None, kb, s)],
                                    tAcc0,
                                )
                            else:
                                cute.gemm(
                                    mma,
                                    tAcc1,
                                    tCrA[(None, None, kb, s)],
                                    tCrB[(None, None, kb, s)],
                                    tAcc1,
                                )
                        first_chunk = cutlass.Int32(0)
                        with cute.arch.elect_one():
                            tcgen05.commit(empty + s)
                        step = step + 1

                    tid = tile_next[tid]
                    if cutlass.const_expr(self.split_m > 1):
                        hop = cutlass.Int32(1)
                        while (tid >= 0) & (hop < self.split_m):
                            tid = tile_next[tid]
                            hop = hop + 1

                with cute.arch.elect_one():
                    tcgen05.commit(acc_full + ab)
                acc_idx = acc_idx + 1
                item = item + self.grid_x

        elif warp >= 4:
            epi_shape = (128, self.BN)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (128, self.BN, 64),
                utils.LayoutEnum.ROW_MAJOR,
                cutlass.Float32,
                cutlass.Float32,
                epi_shape,
                False,
            )
            acc0_epi = cute.flat_divide(tAcc0[((None, None), 0, 0)], epi_shape)
            acc1_epi = cute.flat_divide(tAcc1[((None, None), 0, 0)], epi_shape)
            t2r = tcgen05.make_tmem_copy(t2r_atom, acc0_epi[(None, None, 0, 0)])
            thr_t2r = t2r.get_slice(et)
            src0 = thr_t2r.partition_S(acc0_epi)
            src1 = thr_t2r.partition_S(acc1_epi)
            coords = thr_t2r.partition_D(
                cute.flat_divide(cute.make_identity_tensor((128, self.BN)), epi_shape)
            )
            r = cute.make_rmem_tensor(coords[(None, None, None, 0, 0)].shape, cutlass.Float32)

            acc_idx = cutlass.Int32(0)
            item = bid
            while item < total_items:
                sp = item % self.split_m
                rem0 = item // self.split_m
                mt = rem0 % self.m_tiles
                pair = rem0 // self.m_tiles
                sl_id = pair // self.E

                # Check if this partition had any tiles (otherwise output is 0!)
                tid = pair_head[pair]
                if cutlass.const_expr(self.split_m > 1):
                    idx_in_list = cutlass.Int32(0)
                    while (tid >= 0) & (idx_in_list < sp):
                        tid = tile_next[tid]
                        idx_in_list = idx_in_list + 1
                has_work = tid >= 0

                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2
                cute.arch.mbarrier_wait(acc_full + ab, acc_phase)

                if has_work:
                    if ab == 0:
                        cute.copy(t2r, src0[(None, None, None, 0, 0)], r)
                    else:
                        cute.copy(t2r, src1[(None, None, None, 0, 0)], r)
                    cute.arch.fence_view_async_tmem_load()

                named_barrier(1, 128)
                if et == 0:
                    cute.arch.mbarrier_arrive(acc_empty + ab)

                scale_f = (
                    scales[sl_id]
                    if cutlass.const_expr(self.apply_scale)
                    else cutlass.Float32(1.0)
                )
                cd = coords[(None, None, None, 0, 0)]
                for i in cutlass.range_constexpr(cute.size(r)):
                    m_c, n_c = cd[i]
                    val = cutlass.Float32(0.0)
                    if has_work:
                        val = r[i] * scale_f if cutlass.const_expr(self.apply_scale) else r[i]
                    if cutlass.const_expr(self.transpose_out):
                        if cutlass.const_expr(self.out_is_fp32):
                            sEpi[n_c, m_c] = val
                        else:
                            sEpi[n_c, m_c] = cutlass.BFloat16(val)
                    else:
                        if cutlass.const_expr(self.out_is_fp32):
                            sEpi[m_c, n_c] = val
                        else:
                            sEpi[m_c, n_c] = cutlass.BFloat16(val)
                named_barrier(2, 128)

                # Coalesced store from sEpi[epi_rows, epi_cols] into dw[sp, pair, ...]
                se = self.S_slots * self.E
                dw_base = dw.iterator.toint()
                epi_base_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())

                if cutlass.const_expr(not self.out_is_fp32):
                    # BF16 output: 8 BF16s (16 B) per thread per pass
                    t_per_row = self.epi_cols // 8
                    rows_per_pass = 128 // t_per_row
                    n_passes = self.epi_rows // rows_per_pass
                    r_in = et // t_per_row
                    c_vec = (et % t_per_row) * 8
                    for p in cutlass.range_constexpr(n_passes):
                        rr = p * rows_per_pass + r_in
                        s_addr = epi_base_u32 + (rr * self.epi_stride + c_vec) * 2
                        w4 = ld_shared_v4_b32(s_addr)
                        if cutlass.const_expr(self.transpose_out):
                            # dw[0, pair, rr, mt*128 + c_vec]
                            g_idx = (
                                cutlass.Int64(pair) * (self.Nw * self.Mw)
                                + cutlass.Int64(rr) * self.Mw
                                + (mt * 128 + c_vec)
                            )
                        else:
                            # dw[0, pair, mt*128 + rr, c_vec]
                            g_idx = (
                                cutlass.Int64(pair) * (self.Mw * self.Nw)
                                + cutlass.Int64(mt * 128 + rr) * self.Nw
                                + c_vec
                            )
                        st_global_v4_b32(dw_base + g_idx * 2, w4)
                else:
                    # FP32 split_m partial output: 4 FP32s (16 B) per thread per pass
                    t_per_row = self.epi_cols // 4
                    rows_per_pass = 128 // t_per_row
                    n_passes = self.epi_rows // rows_per_pass
                    r_in = et // t_per_row
                    c_vec = (et % t_per_row) * 4
                    for p in cutlass.range_constexpr(n_passes):
                        rr = p * rows_per_pass + r_in
                        s_addr = epi_base_u32 + (rr * self.epi_stride + c_vec) * 4
                        w4 = ld_shared_v4_b32(s_addr)
                        if cutlass.const_expr(self.transpose_out):
                            g_idx = (
                                (cutlass.Int64(sp) * se + pair) * (self.Nw * self.Mw)
                                + cutlass.Int64(rr) * self.Mw
                                + (mt * 128 + c_vec)
                            )
                        else:
                            g_idx = (
                                (cutlass.Int64(sp) * se + pair) * (self.Mw * self.Nw)
                                + cutlass.Int64(mt * 128 + rr) * self.Nw
                                + c_vec
                            )
                        st_global_v4_b32(dw_base + g_idx * 4, w4)
                named_barrier(3, 128)

                acc_idx = acc_idx + 1
                item = item + self.grid_x

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


# ---------------------------------------------------------------------------
# Compilation Cache & Python Entrypoints (zero recompilation across dynamic M!)
# ---------------------------------------------------------------------------

_SHRINK_CACHE: dict[tuple, object] = {}
_EXPAND_CACHE: dict[tuple, object] = {}
_WGRAD_CACHE: dict[tuple, object] = {}


def _dl(t: torch.Tensor, *, dynamic_dim0: bool = False):
    from cutlass.cute.runtime import from_dlpack

    ct = from_dlpack(t.detach(), assumed_align=16)
    if dynamic_dim0:
        ct = ct.mark_layout_dynamic(leading_dim=t.ndim - 1)
    return ct


def cute_tile_shrink(
    x: torch.Tensor,
    w: torch.Tensor,
    table: MoETileTable,
    *,
    n: int,
    k: int,
    b_major: str = "K",
    scales: torch.Tensor | None = None,
    x_col_offset: int = 0,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run CuTeDSL SM100 persistent shrink: Z[M, N] = (scale *) X[:, off:off+K] @ W^T."""
    m = x.shape[0]
    if out is None:
        out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    if m == 0:
        return out
    apply_scale = scales is not None
    if scales is None:
        scales = torch.ones((table.num_slots,), dtype=torch.float32, device=x.device)
    x_stride0 = x.stride(0)
    key = (
        k,
        n,
        table.num_experts,
        table.num_slots,
        b_major,
        apply_scale,
        x_stride0,
        x_col_offset,
    )
    fn = _SHRINK_CACHE.get(key)
    stream = _current_cuda_stream()
    if fn is None:
        op = CuteTileGroupedShrink(
            k=k,
            n=n,
            num_experts=table.num_experts,
            num_slots=table.num_slots,
            b_major=b_major,
            apply_scale=apply_scale,
            x_stride0=x_stride0,
            x_col_offset=x_col_offset,
            sms=_sm_count(),
        )
        fn = cute.compile(
            op,
            _dl(x, dynamic_dim0=True),
            _dl(w),
            _dl(out, dynamic_dim0=True),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.num_tiles),
            _dl(scales),
            stream,
        )
        _SHRINK_CACHE[key] = fn
    fn(
        _dl(x, dynamic_dim0=True),
        _dl(w),
        _dl(out, dynamic_dim0=True),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.num_tiles),
        _dl(scales),
        stream,
    )
    return out


def cute_tile_expand_add_(
    z: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    table: MoETileTable,
    *,
    k: int,
    w_major: str = "K",
    split_gate_up: bool = False,
    scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run CuTeDSL SM100 persistent expand + scale + IN-PLACE add into `out`."""
    m, n_out = out.shape
    if m == 0:
        return out
    apply_scale = scales is not None
    if scales is None:
        scales = torch.ones((table.num_slots,), dtype=torch.float32, device=out.device)
    key = (k, n_out, table.num_experts, table.num_slots, w_major, split_gate_up, apply_scale)
    fn = _EXPAND_CACHE.get(key)
    stream = _current_cuda_stream()
    if fn is None:
        op = CuteTileGroupedExpandAdd(
            k=k,
            n_out=n_out,
            num_experts=table.num_experts,
            num_slots=table.num_slots,
            w_major=w_major,
            split_gate_up=split_gate_up,
            apply_scale=apply_scale,
            sms=_sm_count(),
        )
        fn = cute.compile(
            op,
            _dl(z, dynamic_dim0=True),
            _dl(w),
            _dl(out, dynamic_dim0=True),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.num_tiles),
            _dl(scales),
            stream,
        )
        _EXPAND_CACHE[key] = fn
    fn(
        _dl(z, dynamic_dim0=True),
        _dl(w),
        _dl(out, dynamic_dim0=True),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.num_tiles),
        _dl(scales),
        stream,
    )
    return out


def cute_tile_wgrad(
    x: torch.Tensor,
    y: torch.Tensor,
    table: MoETileTable,
    *,
    mw: int,
    nw: int,
    x_col_offset: int = 0,
    y_col_offset: int = 0,
    transpose_out: bool = False,
    scales: torch.Tensor | None = None,
    split_m: int = 0,
) -> torch.Tensor:
    """Run CuTeDSL SM100 deterministic MNxMN wgrad: dW[S, E, ...]."""
    se = table.num_slots * table.num_experts
    m_tiles = mw // 128
    if split_m <= 0:
        # Saturate all 148 SMs when se * m_tiles is small (e.g. dense E=1 or small Mw).
        base_work = se * m_tiles
        sms = _sm_count()
        if base_work < sms:
            split_m = min(16, max(1, (2 * sms + base_work - 1) // base_work))
        else:
            split_m = 1

    out_shape = (
        (split_m, se, nw, mw) if transpose_out else (split_m, se, mw, nw)
    )
    if x.shape[0] == 0:
        final_shape = (
            (table.num_slots, table.num_experts, nw, mw)
            if transpose_out
            else (table.num_slots, table.num_experts, mw, nw)
        )
        return torch.zeros(final_shape, dtype=x.dtype, device=x.device)

    out_dtype = x.dtype if split_m == 1 else torch.float32
    dw = torch.empty(out_shape, dtype=out_dtype, device=x.device)
    apply_scale = scales is not None
    if scales is None:
        scales = torch.ones((table.num_slots,), dtype=torch.float32, device=x.device)

    x_stride0 = x.stride(0)
    y_stride0 = y.stride(0)
    key = (
        mw,
        nw,
        table.num_experts,
        table.num_slots,
        x_stride0,
        x_col_offset,
        y_stride0,
        y_col_offset,
        transpose_out,
        apply_scale,
        split_m,
    )
    fn = _WGRAD_CACHE.get(key)
    stream = _current_cuda_stream()
    if fn is None:
        op = CuteTileGroupedWgrad(
            mw=mw,
            nw=nw,
            num_experts=table.num_experts,
            num_slots=table.num_slots,
            x_stride0=x_stride0,
            x_col_offset=x_col_offset,
            y_stride0=y_stride0,
            y_col_offset=y_col_offset,
            transpose_out=transpose_out,
            apply_scale=apply_scale,
            split_m=split_m,
            sms=_sm_count(),
        )
        fn = cute.compile(
            op,
            _dl(x, dynamic_dim0=True),
            _dl(y, dynamic_dim0=True),
            _dl(dw),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.pair_head),
            _dl(table.tile_next, dynamic_dim0=True),
            _dl(scales),
            stream,
        )
        _WGRAD_CACHE[key] = fn
    fn(
        _dl(x, dynamic_dim0=True),
        _dl(y, dynamic_dim0=True),
        _dl(dw),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.pair_head),
        _dl(table.tile_next, dynamic_dim0=True),
        _dl(scales),
        stream,
    )
    if split_m > 1:
        dw_reduced = dw.sum(dim=0).to(x.dtype)
    else:
        dw_reduced = dw.squeeze(0)
    if transpose_out:
        return dw_reduced.view(table.num_slots, table.num_experts, nw, mw)
    return dw_reduced.view(table.num_slots, table.num_experts, mw, nw)
