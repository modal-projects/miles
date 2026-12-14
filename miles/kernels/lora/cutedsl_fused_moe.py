"""Blackwell SM100/SM103 Single-Pass Mega-Fused Base + Multi-LoRA MoE Trainer Kernels (BN=256).

Uses full-width SM100 `128 x 256 x 64` tcgen05 tiles (512 TMEM columns, 2x X-reuse per SMEM
load) to achieve peak Blackwell Tensor Core throughput while fusing Base + LoRA-B + SwiGLU
into ONE single HBM pass (porting `sglang/srt/lora/backend/blackwell/texperts.py` to training):

1. `CuteFusedBaseLoRAFC1SwiGLU`:
   `128 x 256 x 64` paired tile (128 gate rows + 128 up rows loaded directly from standard
   `[E, 2I, H]` W1_base via two `(128, 64)` K_SW128 TMA boxes — zero weight reordering!).
   Appends LoRA-B1 (`128 x 128 x R` on TMEM cols 0..127 gate & cols 128..255 up) directly into
   the SAME TMEM accumulator, computes `silu(gate) * up` in registers, and writes `act` (plus
   optional `h` when `save_h=True`) via async TMA S2G.

2. `CuteFusedBaseLoRAGemm`:
   `128 x 256 x 64` single-pass `Out = X @ W_base[e]^T + Z @ W_lora[s, e]^T` in ONE TMEM
   accumulator for FC2 forward (`K`, `K`), FC1 backward dgrad (`MN`, `MN`), and FC2 backward
   dgrad (`MN`, `MN`) — zero ExpandAdd HBM read-modify-write passes!
"""

from types import SimpleNamespace
from typing import Any

import torch

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass._mlir import ir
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
    utils = sm100_utils = ir = cpasync = tcgen05 = tl = None  # type: ignore[assignment]

from miles.kernels.lora.cutedsl_multilora import (
    MoETileTable,
    _asm,
    _current_cuda_stream,
    _dl,
    _pure,
    _sm_count,
    ld_shared_v4_b32,
    named_barrier,
    pack_bf16x2,
    st_global_v4_b32,
    st_shared_v4_b32,
)


def _ex2_approx_f32(x: cutlass.Float32) -> cutlass.Float32:
    return cutlass.Float32(
        _pure(ir.F32Type.get(), [x.ir_value()], "ex2.approx.ftz.f32 $0,$1;", "=f,f")
    )


def _rcp_approx_f32(x: cutlass.Float32) -> cutlass.Float32:
    return cutlass.Float32(
        _pure(ir.F32Type.get(), [x.ir_value()], "rcp.approx.ftz.f32 $0,$1;", "=f,f")
    )


def _silu_f32(x: cutlass.Float32) -> cutlass.Float32:
    neg_log2e = cutlass.Float32(-1.4426950408889634)
    e = _ex2_approx_f32(x * neg_log2e)
    return x * _rcp_approx_f32(cutlass.Float32(1.0) + e)


def _min_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
    return cutlass.Float32(
        _pure(ir.F32Type.get(), [a.ir_value(), b.ir_value()], "min.f32 $0,$1,$2;", "=f,f,f")
    )


def _max_f32(a: cutlass.Float32, b: cutlass.Float32) -> cutlass.Float32:
    return cutlass.Float32(
        _pure(ir.F32Type.get(), [a.ir_value(), b.ir_value()], "max.f32 $0,$1,$2;", "=f,f,f")
    )


# ---------------------------------------------------------------------------
# Kernel A: Single-Pass 128x256x64 Fused Base FC1 + LoRA-B1 + SwiGLU
# ---------------------------------------------------------------------------


class CuteFusedBaseLoRAFC1SwiGLU:
    """Single-pass 128x256x64 routed-expert FC1 + LoRA-B1 + SwiGLU.

    Each tile computes 128 gate cols (TMEM 0..127) + 128 up cols (TMEM 128..255), cutting
    X HBM reads in half vs BN=128 and hitting full Blackwell tcgen05 throughput.
    """

    def __init__(
        self,
        *,
        k_base: int,
        inter: int,
        r_lora: int,
        num_experts: int,
        num_slots: int,
        save_h: bool = True,
        apply_probs: bool = False,
        clamp_limit: float = 0.0,
        stages: int = 3,
        sms: int = 148,
    ) -> None:
        assert k_base % 64 == 0
        assert inter % 128 == 0
        assert r_lora in (32, 64)
        self.K_base = k_base
        self.I = inter
        self.R = r_lora
        self.E = num_experts
        self.S_slots = num_slots
        self.save_h = save_h
        self.apply_probs = apply_probs
        self.clamp_limit = float(clamp_limit)
        self.stages = stages
        self.sms = sms
        self.k_tiles = k_base // 64
        self.n_tiles = inter // 128  # 128 gate + 128 up paired = 256 cols per tile!
        self.tiler_base = (128, 256, 64)
        self.tiler_lora = (128, 128, r_lora)
        # Double-buffered 128x256 TMEM accumulators = exact 512 TMEM columns on B300!
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,  # [M, H] BF16 (dynamic M)
        w1_base: cute.Tensor,  # [E * 2I, H] BF16 (standard [gate; up])
        z1: cute.Tensor,  # [M, 2R] BF16 pre-scaled by scale_s (dynamic M)
        b1: cute.Tensor,  # [S * E * 2I, R] BF16
        act: cute.Tensor,  # [M, I] BF16 output (dynamic M)
        h_out: cute.Tensor,  # [M, 2I] BF16 output (written only if save_h=True)
        probs: cute.Tensor,  # [M] FP32/BF16 router probs (applied if apply_probs=True)
        tiles: cute.Tensor,  # [max_tiles, 4] int32
        num_tiles: cute.Tensor,  # [1] int32
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        k_maj = tcgen05.OperandMajorMode.K
        one4 = (1, 1, 1, 1)

        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma256 = sm100_utils.make_trivial_tiled_mma(
            bf, bf, k_maj, k_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 256)
        )
        mma128 = sm100_utils.make_trivial_tiled_mma(
            bf, bf, k_maj, k_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 128)
        )

        sA_l = sm100_utils.make_smem_layout_a(mma256, self.tiler_base, bf, S)
        sB_l = sm100_utils.make_smem_layout_b(mma256, self.tiler_base, bf, S)
        # Single-buffered LoRA (2 halves: gate + up) -> loaded after Base K-tiles start!
        sZL_l = sm100_utils.make_smem_layout_a(mma128, self.tiler_lora, bf, 2)
        sBL_l = sm100_utils.make_smem_layout_b(mma128, self.tiler_lora, bf, 2)

        m_dyn = cute.size(x, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        x3 = cute.make_tensor(
            x.iterator,
            cute.make_layout((m_dyn, self.K_base, 1), stride=(self.K_base, 1, m_dyn64 * self.K_base)),
        )
        z3 = cute.make_tensor(
            z1.iterator,
            cute.make_layout((m_dyn, 2 * self.R, 1), stride=(2 * self.R, 1, m_dyn64 * (2 * self.R))),
        )

        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma256.thr_id)
        op_al = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma128.thr_id)
        op_bl = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma128.thr_id)

        tma_x, tx = cute.nvgpu.make_tiled_tma_atom_A(op_a, x3, sl(sA_l), self.tiler_base, mma256, one4)
        tma_z, tz = cute.nvgpu.make_tiled_tma_atom_A(op_al, z3, sl(sZL_l), self.tiler_lora, mma128, one4)

        # W1_base [E * 2I, H]: two (128, 64) K_SW128 halves per stage (16 KB gate + 16 KB up = 32 KB)
        w_rows = self.E * 2 * self.I
        w2d = cute.make_tensor(
            w1_base.iterator, cute.make_layout((w_rows, self.K_base), stride=(self.K_base, 1))
        )
        half_l = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf),
            (128, 64),
            (0, 1),
        )
        tma_wh, twh = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), w2d, half_l, (128, 64)
        )

        b_rows = self.S_slots * self.E * 2 * self.I
        b3 = cute.make_tensor(
            b1.iterator, cute.make_layout((b_rows, self.R, 1), stride=(self.R, 1, b_rows * self.R))
        )
        tma_bl, tbl = cute.nvgpu.make_tiled_tma_atom_B(op_bl, b3, sl(sBL_l), self.tiler_lora, mma128, one4)

        # Epilogue TMA S2G in (128, 64) K_SW128 boxes (16 KB each):
        # 2 half-passes (cols 0..63 then 64..127) reuse 16 KB (act) or 48 KB (act+h_g+h_u)!
        sBox_l = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf),
            (128, 64),
            (0, 1),
        )
        act2d = cute.make_tensor(act.iterator, cute.make_layout((m_dyn, self.I), stride=(self.I, 1)))
        tma_act, tact = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), act2d, sBox_l, (128, 64)
        )
        h2d = cute.make_tensor(
            h_out.iterator, cute.make_layout((m_dyn, 2 * self.I), stride=(2 * self.I, 1))
        )
        tma_h, th = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), h2d, sBox_l, (128, 64)
        )

        self.x_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.w_stage_bytes = cute.size_in_bytes(bf, sl(sB_l))
        self.wh_bytes = 128 * 64 * 2  # 16 KB per half (32 KB per stage)
        self.zl_bytes = cute.size_in_bytes(bf, sl(sZL_l))
        self.bl_bytes = cute.size_in_bytes(bf, sl(sBL_l))
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)
        zl_total = cute.size_in_bytes(bf, sZL_l)
        bl_total = cute.size_in_bytes(bf, sBL_l)
        epi_box_bytes = 128 * 64 * 2  # 16 KB
        epi_boxes = 3 if self.save_h else 1

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            l_full: cutlass.Int64
            l_empty: cutlass.Int64
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_total], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_total], 1024]
            sZL: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, zl_total], 1024]
            sBL: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, bl_total], 1024]
            sEpi: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, epi_boxes * epi_box_bytes], 1024]

        self.storage = Storage
        self.epi_box_bytes = epi_box_bytes
        self.kernel(
            mma256,
            mma128,
            tma_x,
            tx,
            tma_wh,
            twh,
            tma_z,
            tz,
            tma_bl,
            tbl,
            tma_act,
            tact,
            tma_h,
            th,
            act,
            h_out,
            probs,
            tiles,
            num_tiles,
            sA_l,
            sB_l,
            sZL_l,
            sBL_l,
            half_l,
            sBox_l,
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
        mma256: cute.TiledMma,
        mma128: cute.TiledMma,
        tma_x: cute.CopyAtom,
        tx: cute.Tensor,
        tma_wh: cute.CopyAtom,
        twh: cute.Tensor,
        tma_z: cute.CopyAtom,
        tz: cute.Tensor,
        tma_bl: cute.CopyAtom,
        tbl: cute.Tensor,
        tma_act: cute.CopyAtom,
        tact: cute.Tensor,
        tma_h: cute.CopyAtom,
        th: cute.Tensor,
        act: cute.Tensor,
        h_out: cute.Tensor,
        probs: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
        sZL_l: cute.ComposedLayout,
        sBL_l: cute.ComposedLayout,
        half_l: cute.ComposedLayout,
        sBox_l: cute.ComposedLayout,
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
        sZL = cute.make_tensor(
            cute.recast_ptr(st.sZL.data_ptr(), swizzle_=sZL_l.inner, dtype=bf), sZL_l.outer
        )
        sBL = cute.make_tensor(
            cute.recast_ptr(st.sBL.data_ptr(), swizzle_=sBL_l.inner, dtype=bf), sBL_l.outer
        )
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        l_full = st.l_full
        l_empty = st.l_empty
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1)
                    cute.arch.mbarrier_init(empty + i, 1)
                cute.arch.mbarrier_init(l_full, 1)
                cute.arch.mbarrier_init(l_empty, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc256_fake = mma256.make_fragment_C(mma256.partition_shape_C((128, 256)))
        acc128_fake = mma128.make_fragment_C(mma128.partition_shape_C((128, 128)))
        tAcc0 = cute.make_tensor(acc_ptr, acc256_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + 256, acc256_fake.layout)
        tAcc0_g = cute.make_tensor(acc_ptr + 0, acc128_fake.layout)
        tAcc0_u = cute.make_tensor(acc_ptr + 128, acc128_fake.layout)
        tAcc1_g = cute.make_tensor(acc_ptr + 256, acc128_fake.layout)
        tAcc1_u = cute.make_tensor(acc_ptr + 384, acc128_fake.layout)

        cute.arch.griddepcontrol_wait()
        total_tiles = num_tiles[0]
        total_items = total_tiles * self.n_tiles
        one = cute.make_layout(1)
        thr256 = mma256.get_slice(0)
        thr128 = mma128.get_slice(0)

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_wh)
                cpasync.prefetch_descriptor(tma_z)
                cpasync.prefetch_descriptor(tma_bl)
                cpasync.prefetch_descriptor(tma_act)
                if cutlass.const_expr(self.save_h):
                    cpasync.prefetch_descriptor(tma_h)

            step = cutlass.Int32(0)
            l_step = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                e = tiles[tid, 2]
                sl_id = tiles[tid, 3]
                pair = sl_id * self.E + e

                # Stream all Base FC1 K-tiles first (overlaps cleanly with LoRA load at tail!)
                tx_off = cute.domain_offset((row_start, 0, 0), tx)
                gA = cute.local_tile(
                    tx_off, cute.slice_(self.tiler_base, (None, 0, None)), (0, None, 0)
                )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_x,
                    0,
                    one,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr256.partition_A(gA), 0, 3),
                )
                wg_tile_row = e * 2 * self.n_tiles + nb
                wu_tile_row = e * 2 * self.n_tiles + self.n_tiles + nb
                gWg = cute.local_tile(twh, (128, 64), (wg_tile_row, None))
                gWu = cute.local_tile(twh, (128, 64), (wu_tile_row, None))

                for kt in cutlass.range(self.k_tiles, unroll=1):
                    s = step % S
                    phase = (step // S) % 2
                    if step >= S:
                        cute.arch.mbarrier_wait(empty + s, phase ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full + s, self.x_bytes + 2 * self.wh_bytes
                        )
                    cute.copy(tma_x, tAgA[(None, kt)], tAsA[(None, s)], tma_bar_ptr=full + s)

                    sBg_h = cute.make_tensor(
                        cute.recast_ptr(
                            st.sB.data_ptr() + s * self.w_stage_bytes,
                            swizzle_=half_l.inner,
                            dtype=bf,
                        ),
                        half_l.outer,
                    )
                    sBu_h = cute.make_tensor(
                        cute.recast_ptr(
                            st.sB.data_ptr() + s * self.w_stage_bytes + self.wh_bytes,
                            swizzle_=half_l.inner,
                            dtype=bf,
                        ),
                        half_l.outer,
                    )
                    tSg, tGg = cpasync.tma_partition(
                        tma_wh, 0, one, cute.group_modes(sBg_h, 0, 2), cute.group_modes(gWg, 0, 2)
                    )
                    tSu, tGu = cpasync.tma_partition(
                        tma_wh, 0, one, cute.group_modes(sBu_h, 0, 2), cute.group_modes(gWu, 0, 2)
                    )
                    cute.copy(tma_wh, tGg[(None, kt)], tSg, tma_bar_ptr=full + s)
                    cute.copy(tma_wh, tGu[(None, kt)], tSu, tma_bar_ptr=full + s)
                    step = step + 1

                # Load LoRA-B1 (single-buffered, overlapped behind the last S base K-tiles!)
                if l_step >= 1:
                    cute.arch.mbarrier_wait(l_empty, (l_step - 1) % 2)
                tz_off = cute.domain_offset((row_start, 0, 0), tz)
                gZ = cute.local_tile(
                    tz_off, cute.slice_(self.tiler_lora, (None, 0, None)), (0, None, 0)
                )
                tZsZ, tZgZ = cpasync.tma_partition(
                    tma_z,
                    0,
                    one,
                    cute.group_modes(sZL, 0, 3),
                    cute.group_modes(thr128.partition_A(gZ), 0, 3),
                )
                bg_tile = pair * 2 * self.n_tiles + nb
                bu_tile = pair * 2 * self.n_tiles + self.n_tiles + nb
                gBg = cute.local_tile(
                    tbl, cute.slice_(self.tiler_lora, (0, None, None)), (bg_tile, None, 0)
                )
                gBu = cute.local_tile(
                    tbl, cute.slice_(self.tiler_lora, (0, None, None)), (bu_tile, None, 0)
                )
                tBsBL, tBgBg = cpasync.tma_partition(
                    tma_bl,
                    0,
                    one,
                    cute.group_modes(sBL, 0, 3),
                    cute.group_modes(thr128.partition_B(gBg), 0, 3),
                )
                _, tBgBu = cpasync.tma_partition(
                    tma_bl,
                    0,
                    one,
                    cute.group_modes(sBL, 0, 3),
                    cute.group_modes(thr128.partition_B(gBu), 0, 3),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(
                        l_full, 2 * self.zl_bytes + 2 * self.bl_bytes
                    )
                cute.copy(tma_z, tZgZ[(None, 0)], tZsZ[(None, 0)], tma_bar_ptr=l_full)
                cute.copy(tma_z, tZgZ[(None, 1)], tZsZ[(None, 1)], tma_bar_ptr=l_full)
                cute.copy(tma_bl, tBgBg[(None, 0)], tBsBL[(None, 0)], tma_bar_ptr=l_full)
                cute.copy(tma_bl, tBgBu[(None, 0)], tBsBL[(None, 1)], tma_bar_ptr=l_full)

                l_step = l_step + 1
                item = item + self.sms
            with cute.arch.elect_one():
                cute.arch.griddepcontrol_launch_dependents()

        elif warp == 1:
            tCrA = mma256.make_fragment_A(sA)
            tCrB = mma256.make_fragment_B(sB)
            tCrZL = mma128.make_fragment_A(sZL)
            tCrBL = mma128.make_fragment_B(sBL)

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
                        mma256.set(tcgen05.Field.ACCUMULATE, (kt != 0) | (kb != 0))
                        if ab == 0:
                            cute.gemm(
                                mma256,
                                tAcc0,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc0,
                            )
                        else:
                            cute.gemm(
                                mma256,
                                tAcc1,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc1,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + s)
                    step = step + 1

                # Append LoRA-B1 (128 gate cols + 128 up cols) directly into SAME TMEM!
                cute.arch.mbarrier_wait(l_full, acc_idx % 2)
                for kb in cutlass.range_constexpr(cute.size(tCrZL, mode=[2])):
                    mma128.set(tcgen05.Field.ACCUMULATE, True)
                    if ab == 0:
                        cute.gemm(
                            mma128,
                            tAcc0_g,
                            tCrZL[(None, None, kb, 0)],
                            tCrBL[(None, None, kb, 0)],
                            tAcc0_g,
                        )
                        cute.gemm(
                            mma128,
                            tAcc0_u,
                            tCrZL[(None, None, kb, 1)],
                            tCrBL[(None, None, kb, 1)],
                            tAcc0_u,
                        )
                    else:
                        cute.gemm(
                            mma128,
                            tAcc1_g,
                            tCrZL[(None, None, kb, 0)],
                            tCrBL[(None, None, kb, 0)],
                            tAcc1_g,
                        )
                        cute.gemm(
                            mma128,
                            tAcc1_u,
                            tCrZL[(None, None, kb, 1)],
                            tCrBL[(None, None, kb, 1)],
                            tAcc1_u,
                        )
                with cute.arch.elect_one():
                    tcgen05.commit(l_empty)
                    tcgen05.commit(acc_full + ab)
                acc_idx = acc_idx + 1
                item = item + self.sms

        elif warp >= 4:
            # 2 epilogue sub-passes of 64 cols each (gate cols 0..63/64..127 paired with up 128..191/192..255)
            epi_shape = (128, 64)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (128, 256, 64),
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
            r_g = cute.make_rmem_tensor(
                thr_t2r.partition_D(
                    cute.flat_divide(cute.make_identity_tensor((128, 256)), epi_shape)
                )[(None, None, None, 0, 0)].shape,
                cutlass.Float32,
            )
            r_u = cute.make_rmem_tensor(r_g.shape, cutlass.Float32)

            sEpi_base_u32 = cutlass.Int32(st.sEpi.data_ptr().toint())
            act_base = act.iterator.toint()
            h_base = h_out.iterator.toint()
            p_row_in = et // 8
            p_cc = et % 8
            p_col_vec = p_cc * 8
            sw_xor = et % 8
            hg_box_off = self.epi_box_bytes
            hu_box_off = 2 * self.epi_box_bytes

            acc_idx = cutlass.Int32(0)
            in_flight_tma = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                row_len = tiles[tid, 1]
                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2

                cute.arch.mbarrier_wait(acc_full + ab, acc_phase)

                p_row = cutlass.Float32(1.0)
                if cutlass.const_expr(self.apply_probs):
                    if et < row_len:
                        p_row = cutlass.Float32(probs[row_start + et])

                for half_c in cutlass.range_constexpr(2):
                    if in_flight_tma >= 1:
                        if et == 0:
                            _asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}")
                        named_barrier(1, 128)

                    if ab == 0:
                        cute.copy(t2r, src0[(None, None, None, 0, half_c)], r_g)
                        cute.copy(t2r, src0[(None, None, None, 0, 2 + half_c)], r_u)
                    else:
                        cute.copy(t2r, src1[(None, None, None, 0, half_c)], r_g)
                        cute.copy(t2r, src1[(None, None, None, 0, 2 + half_c)], r_u)
                    cute.arch.fence_view_async_tmem_load()

                    # Release TMEM immediately after 2nd half load!
                    if cutlass.const_expr(half_c == 1):
                        named_barrier(2, 128)
                        if et == 0:
                            cute.arch.mbarrier_arrive(acc_empty + ab)

                    for cc in cutlass.range_constexpr(8):
                        sw_off = et * 128 + ((cc ^ sw_xor) << 4)
                        act4 = []
                        hg4 = []
                        hu4 = []
                        for j in cutlass.range_constexpr(4):
                            g0 = r_g[cc * 8 + j * 2 + 0]
                            g1 = r_g[cc * 8 + j * 2 + 1]
                            u0 = r_u[cc * 8 + j * 2 + 0]
                            u1 = r_u[cc * 8 + j * 2 + 1]
                            if cutlass.const_expr(self.clamp_limit > 0.0):
                                lim_hi = cutlass.Float32(self.clamp_limit)
                                lim_lo = cutlass.Float32(-self.clamp_limit)
                                g0_c = _min_f32(g0, lim_hi)
                                g1_c = _min_f32(g1, lim_hi)
                                u0_c = _max_f32(_min_f32(u0, lim_hi), lim_lo)
                                u1_c = _max_f32(_min_f32(u1, lim_hi), lim_lo)
                                a0 = _silu_f32(g0_c) * u0_c
                                a1 = _silu_f32(g1_c) * u1_c
                            else:
                                a0 = _silu_f32(g0) * u0
                                a1 = _silu_f32(g1) * u1
                            if cutlass.const_expr(self.apply_probs):
                                a0 = a0 * p_row
                                a1 = a1 * p_row
                            act4.append(pack_bf16x2(a0, a1))
                            if cutlass.const_expr(self.save_h):
                                hg4.append(pack_bf16x2(g0, g1))
                                hu4.append(pack_bf16x2(u0, u1))
                        st_shared_v4_b32(sEpi_base_u32 + sw_off, act4)
                        if cutlass.const_expr(self.save_h):
                            st_shared_v4_b32(sEpi_base_u32 + hg_box_off + sw_off, hg4)
                            st_shared_v4_b32(sEpi_base_u32 + hu_box_off + sw_off, hu4)

                    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}")
                    named_barrier(3, 128)

                    box_col = nb * 2 + half_c
                    if row_len == 128:
                        if et == 0:
                            tact_off = cute.domain_offset((row_start, 0), tact)
                            gAct = cute.local_tile(tact_off, (128, 64), (0, box_col))
                            sAct_t = cute.make_tensor(
                                cute.recast_ptr(st.sEpi.data_ptr(), swizzle_=sBox_l.inner, dtype=bf),
                                sBox_l.outer,
                            )
                            sP, gP = cpasync.tma_partition(
                                tma_act, 0, one, cute.group_modes(sAct_t, 0, 2), cute.group_modes(gAct, 0, 2)
                            )
                            cute.copy(tma_act, sP, gP)
                            if cutlass.const_expr(self.save_h):
                                th_off = cute.domain_offset((row_start, 0), th)
                                gHg = cute.local_tile(th_off, (128, 64), (0, box_col))
                                gHu = cute.local_tile(th_off, (128, 64), (0, self.n_tiles * 2 + box_col))
                                sHg_t = cute.make_tensor(
                                    cute.recast_ptr(
                                        st.sEpi.data_ptr() + hg_box_off,
                                        swizzle_=sBox_l.inner,
                                        dtype=bf,
                                    ),
                                    sBox_l.outer,
                                )
                                sHu_t = cute.make_tensor(
                                    cute.recast_ptr(
                                        st.sEpi.data_ptr() + hu_box_off,
                                        swizzle_=sBox_l.inner,
                                        dtype=bf,
                                    ),
                                    sBox_l.outer,
                                )
                                sPg, gPg = cpasync.tma_partition(
                                    tma_h, 0, one, cute.group_modes(sHg_t, 0, 2), cute.group_modes(gHg, 0, 2)
                                )
                                sPu, gPu = cpasync.tma_partition(
                                    tma_h, 0, one, cute.group_modes(sHu_t, 0, 2), cute.group_modes(gHu, 0, 2)
                                )
                                cute.copy(tma_h, sPg, gPg)
                                cute.copy(tma_h, sPu, gPu)
                            _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}")
                        in_flight_tma = in_flight_tma + 1
                    else:
                        col_g = box_col * 64 + p_col_vec
                        for p in cutlass.range_constexpr(8):
                            rr = p * 16 + p_row_in
                            if rr < row_len:
                                sw_off = rr * 128 + ((p_cc ^ (rr % 8)) << 4)
                                w4 = ld_shared_v4_b32(sEpi_base_u32 + sw_off)
                                st_global_v4_b32(
                                    act_base + (cutlass.Int64(row_start + rr) * self.I + col_g) * 2,
                                    w4,
                                )
                                if cutlass.const_expr(self.save_h):
                                    wg4 = ld_shared_v4_b32(sEpi_base_u32 + hg_box_off + sw_off)
                                    wu4 = ld_shared_v4_b32(sEpi_base_u32 + hu_box_off + sw_off)
                                    st_global_v4_b32(
                                        h_base
                                        + (cutlass.Int64(row_start + rr) * (2 * self.I) + col_g) * 2,
                                        wg4,
                                    )
                                    st_global_v4_b32(
                                        h_base
                                        + (
                                            cutlass.Int64(row_start + rr) * (2 * self.I)
                                            + self.I
                                            + col_g
                                        )
                                        * 2,
                                        wu4,
                                    )
                        named_barrier(3, 128)

                acc_idx = acc_idx + 1
                item = item + self.sms

            if in_flight_tma > 0:
                if et == 0:
                    _asm(None, [], "cp.async.bulk.wait_group 0;", "~{memory}")
                named_barrier(3, 128)

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


# ---------------------------------------------------------------------------
# Kernel B: Single-Pass 128x256x64 Fused Base + LoRA Grouped GEMM
# ---------------------------------------------------------------------------


class CuteFusedBaseLoRAGemm:
    """Single-pass 128x256x64 `Out = X @ W_base[e]^T + Z @ W_lora[s, e]^T` in ONE TMEM pass."""

    def __init__(
        self,
        *,
        k_base: int,
        k_lora: int,
        n_out: int,
        num_experts: int,
        num_slots: int,
        w_base_major: str = "K",
        w_lora_major: str = "K",
        stages: int = 3,
        sms: int = 148,
    ) -> None:
        assert k_base % 64 == 0
        assert k_lora in (32, 64)
        assert n_out % 256 == 0
        assert w_base_major in ("K", "MN") and w_lora_major in ("K", "MN")
        self.K_base = k_base
        self.K_lora = k_lora
        self.N_out = n_out
        self.E = num_experts
        self.S_slots = num_slots
        self.w_base_major = w_base_major
        self.w_lora_major = w_lora_major
        self.stages = stages
        self.sms = sms
        self.k_tiles = k_base // 64
        self.n_tiles = n_out // 256
        self.tiler_base = (128, 256, 64)
        self.tiler_lora = (128, 256, k_lora)
        self.tmem_cols = 512

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        w_base: cute.Tensor,
        z: cute.Tensor,
        w_lora: cute.Tensor,
        out: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        stream,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        k_maj = tcgen05.OperandMajorMode.K
        wb_maj = k_maj if self.w_base_major == "K" else tcgen05.OperandMajorMode.MN
        wl_maj = k_maj if self.w_lora_major == "K" else tcgen05.OperandMajorMode.MN
        one4 = (1, 1, 1, 1)

        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma_base = sm100_utils.make_trivial_tiled_mma(
            bf, bf, k_maj, wb_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 256)
        )
        mma_lora = sm100_utils.make_trivial_tiled_mma(
            bf, bf, k_maj, wl_maj, cutlass.Float32, tcgen05.CtaGroup.ONE, (128, 256)
        )

        sA_l = sm100_utils.make_smem_layout_a(mma_base, self.tiler_base, bf, S)
        sB_l = sm100_utils.make_smem_layout_b(mma_base, self.tiler_base, bf, S)
        # Single-buffered LoRA (fits 224 KB SMEM even at K_lora=64 with S=3!)
        sZL_l = sm100_utils.make_smem_layout_a(mma_lora, self.tiler_lora, bf, 1)
        sWL_l = sm100_utils.make_smem_layout_b(mma_lora, self.tiler_lora, bf, 1)

        m_dyn = cute.size(x, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        x3 = cute.make_tensor(
            x.iterator,
            cute.make_layout((m_dyn, self.K_base, 1), stride=(self.K_base, 1, m_dyn64 * self.K_base)),
        )
        z3 = cute.make_tensor(
            z.iterator,
            cute.make_layout((m_dyn, self.K_lora, 1), stride=(self.K_lora, 1, m_dyn64 * self.K_lora)),
        )

        if cutlass.const_expr(self.w_base_major == "K"):
            en = self.E * self.N_out
            wb3 = cute.make_tensor(
                w_base.iterator,
                cute.make_layout((en, self.K_base, 1), stride=(self.K_base, 1, en * self.K_base)),
            )
        else:
            wb3 = cute.make_tensor(
                w_base.iterator,
                cute.make_layout(
                    (self.N_out, self.K_base, self.E),
                    stride=(1, self.N_out, self.K_base * self.N_out),
                ),
            )

        if cutlass.const_expr(self.w_lora_major == "K"):
            sen = self.S_slots * self.E * self.N_out
            wl3 = cute.make_tensor(
                w_lora.iterator,
                cute.make_layout((sen, self.K_lora, 1), stride=(self.K_lora, 1, sen * self.K_lora)),
            )
        else:
            se = self.S_slots * self.E
            wl3 = cute.make_tensor(
                w_lora.iterator,
                cute.make_layout(
                    (self.N_out, self.K_lora, se),
                    stride=(1, self.N_out, self.K_lora * self.N_out),
                ),
            )

        op_a = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma_base.thr_id)
        op_b = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma_base.thr_id)
        op_al = sm100_utils.cluster_shape_to_tma_atom_A((1, 1), mma_lora.thr_id)
        op_bl = sm100_utils.cluster_shape_to_tma_atom_B((1, 1), mma_lora.thr_id)

        tma_x, tx = cute.nvgpu.make_tiled_tma_atom_A(op_a, x3, sl(sA_l), self.tiler_base, mma_base, one4)
        tma_wb, twb = cute.nvgpu.make_tiled_tma_atom_B(op_b, wb3, sl(sB_l), self.tiler_base, mma_base, one4)
        tma_z, tz = cute.nvgpu.make_tiled_tma_atom_A(op_al, z3, sl(sZL_l), self.tiler_lora, mma_lora, one4)
        tma_wl, twl = cute.nvgpu.make_tiled_tma_atom_B(op_bl, wl3, sl(sWL_l), self.tiler_lora, mma_lora, one4)

        # Single-buffered (128, 128) K_SW128 output staging (32 KB, 2 TMA S2G stores per 256-col tile!)
        sO_l = cute.tile_to_shape(
            tcgen05.make_smem_layout_atom(tcgen05.SmemLayoutAtomKind.K_SW128, bf),
            (128, 128),
            (0, 1),
        )
        out2d = cute.make_tensor(
            out.iterator, cute.make_layout((m_dyn, self.N_out), stride=(self.N_out, 1))
        )
        tma_os, tos = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), out2d, sO_l, (128, 128)
        )

        self.x_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.wb_bytes = cute.size_in_bytes(bf, sl(sB_l))
        self.zl_bytes = cute.size_in_bytes(bf, sl(sZL_l))
        self.wl_bytes = cute.size_in_bytes(bf, sl(sWL_l))
        self.o_bytes = 128 * 128 * 2  # 32 KB
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)
        zl_total = cute.size_in_bytes(bf, sZL_l)
        wl_total = cute.size_in_bytes(bf, sWL_l)

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            l_full: cutlass.Int64
            l_empty: cutlass.Int64
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sA: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, a_total], 1024]
            sB: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, b_total], 1024]
            sZL: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, zl_total], 1024]
            sWL: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, wl_total], 1024]
            sO: cute.struct.Align[cute.struct.MemRange[cutlass.Int8, self.o_bytes], 1024]

        self.storage = Storage
        self.kernel(
            mma_base,
            mma_lora,
            tma_x,
            tx,
            tma_wb,
            twb,
            tma_z,
            tz,
            tma_wl,
            twl,
            tma_os,
            tos,
            out,
            tiles,
            num_tiles,
            sA_l,
            sB_l,
            sZL_l,
            sWL_l,
            sO_l,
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
        mma_base: cute.TiledMma,
        mma_lora: cute.TiledMma,
        tma_x: cute.CopyAtom,
        tx: cute.Tensor,
        tma_wb: cute.CopyAtom,
        twb: cute.Tensor,
        tma_z: cute.CopyAtom,
        tz: cute.Tensor,
        tma_wl: cute.CopyAtom,
        twl: cute.Tensor,
        tma_os: cute.CopyAtom,
        tos: cute.Tensor,
        out: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
        sZL_l: cute.ComposedLayout,
        sWL_l: cute.ComposedLayout,
        sO_l: cute.ComposedLayout,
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
        sZL = cute.make_tensor(
            cute.recast_ptr(st.sZL.data_ptr(), swizzle_=sZL_l.inner, dtype=bf), sZL_l.outer
        )
        sWL = cute.make_tensor(
            cute.recast_ptr(st.sWL.data_ptr(), swizzle_=sWL_l.inner, dtype=bf), sWL_l.outer
        )
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        l_full = st.l_full
        l_empty = st.l_empty
        acc_full = st.acc_full.data_ptr()
        acc_empty = st.acc_empty.data_ptr()

        if warp == 0:
            with cute.arch.elect_one():
                for i in cutlass.range_constexpr(S):
                    cute.arch.mbarrier_init(full + i, 1)
                    cute.arch.mbarrier_init(empty + i, 1)
                cute.arch.mbarrier_init(l_full, 1)
                cute.arch.mbarrier_init(l_empty, 1)
                for i in cutlass.range_constexpr(2):
                    cute.arch.mbarrier_init(acc_full + i, 1)
                    cute.arch.mbarrier_init(acc_empty + i, 1)
        cute.arch.mbarrier_init_fence()
        if warp == 1:
            cute.arch.alloc_tmem(self.tmem_cols, st.tmem_holder)
        cute.arch.barrier()

        acc_ptr = cute.arch.retrieve_tmem_ptr(cutlass.Float32, 16, st.tmem_holder)
        acc_fake = mma_base.make_fragment_C(mma_base.partition_shape_C((128, 256)))
        tAcc0 = cute.make_tensor(acc_ptr, acc_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + 256, acc_fake.layout)

        cute.arch.griddepcontrol_wait()
        total_tiles = num_tiles[0]
        total_items = total_tiles * self.n_tiles
        one = cute.make_layout(1)
        thr_b = mma_base.get_slice(0)
        thr_l = mma_lora.get_slice(0)

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_wb)
                cpasync.prefetch_descriptor(tma_z)
                cpasync.prefetch_descriptor(tma_wl)
                cpasync.prefetch_descriptor(tma_os)

            step = cutlass.Int32(0)
            l_step = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                e = tiles[tid, 2]
                sl_id = tiles[tid, 3]
                pair = sl_id * self.E + e

                tx_off = cute.domain_offset((row_start, 0, 0), tx)
                gA = cute.local_tile(
                    tx_off, cute.slice_(self.tiler_base, (None, 0, None)), (0, None, 0)
                )
                if cutlass.const_expr(self.w_base_major == "K"):
                    gB = cute.local_tile(
                        twb,
                        cute.slice_(self.tiler_base, (0, None, None)),
                        (e * self.n_tiles + nb, None, 0),
                    )
                else:
                    gB = cute.local_tile(
                        twb, cute.slice_(self.tiler_base, (0, None, None)), (nb, None, e)
                    )
                tAsA, tAgA = cpasync.tma_partition(
                    tma_x,
                    0,
                    one,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_b.partition_A(gA), 0, 3),
                )
                tBsB, tBgB = cpasync.tma_partition(
                    tma_wb,
                    0,
                    one,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr_b.partition_B(gB), 0, 3),
                )

                for kt in cutlass.range(self.k_tiles, unroll=1):
                    s = step % S
                    phase = (step // S) % 2
                    if step >= S:
                        cute.arch.mbarrier_wait(empty + s, phase ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(
                            full + s, self.x_bytes + self.wb_bytes
                        )
                    cute.copy(tma_x, tAgA[(None, kt)], tAsA[(None, s)], tma_bar_ptr=full + s)
                    cute.copy(tma_wb, tBgB[(None, kt)], tBsB[(None, s)], tma_bar_ptr=full + s)
                    step = step + 1

                if l_step >= 1:
                    cute.arch.mbarrier_wait(l_empty, (l_step - 1) % 2)
                tz_off = cute.domain_offset((row_start, 0, 0), tz)
                gZ = cute.local_tile(
                    tz_off, cute.slice_(self.tiler_lora, (None, 0, None)), (0, None, 0)
                )
                if cutlass.const_expr(self.w_lora_major == "K"):
                    gWL = cute.local_tile(
                        twl,
                        cute.slice_(self.tiler_lora, (0, None, None)),
                        (pair * self.n_tiles + nb, None, 0),
                    )
                else:
                    gWL = cute.local_tile(
                        twl, cute.slice_(self.tiler_lora, (0, None, None)), (nb, None, pair)
                    )
                tZsZ, tZgZ = cpasync.tma_partition(
                    tma_z,
                    0,
                    one,
                    cute.group_modes(sZL, 0, 3),
                    cute.group_modes(thr_l.partition_A(gZ), 0, 3),
                )
                tWsWL, tWgWL = cpasync.tma_partition(
                    tma_wl,
                    0,
                    one,
                    cute.group_modes(sWL, 0, 3),
                    cute.group_modes(thr_l.partition_B(gWL), 0, 3),
                )
                with cute.arch.elect_one():
                    cute.arch.mbarrier_arrive_and_expect_tx(l_full, self.zl_bytes + self.wl_bytes)
                cute.copy(tma_z, tZgZ[(None, 0)], tZsZ[(None, 0)], tma_bar_ptr=l_full)
                cute.copy(tma_wl, tWgWL[(None, 0)], tWsWL[(None, 0)], tma_bar_ptr=l_full)

                l_step = l_step + 1
                item = item + self.sms
            with cute.arch.elect_one():
                cute.arch.griddepcontrol_launch_dependents()

        elif warp == 1:
            tCrA = mma_base.make_fragment_A(sA)
            tCrB = mma_base.make_fragment_B(sB)
            tCrZL = mma_lora.make_fragment_A(sZL)
            tCrWL = mma_lora.make_fragment_B(sWL)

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
                        mma_base.set(tcgen05.Field.ACCUMULATE, (kt != 0) | (kb != 0))
                        if ab == 0:
                            cute.gemm(
                                mma_base,
                                tAcc0,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc0,
                            )
                        else:
                            cute.gemm(
                                mma_base,
                                tAcc1,
                                tCrA[(None, None, kb, s)],
                                tCrB[(None, None, kb, s)],
                                tAcc1,
                            )
                    with cute.arch.elect_one():
                        tcgen05.commit(empty + s)
                    step = step + 1

                cute.arch.mbarrier_wait(l_full, acc_idx % 2)
                for kb in cutlass.range_constexpr(cute.size(tCrZL, mode=[2])):
                    mma_lora.set(tcgen05.Field.ACCUMULATE, True)
                    if ab == 0:
                        cute.gemm(
                            mma_lora,
                            tAcc0,
                            tCrZL[(None, None, kb, 0)],
                            tCrWL[(None, None, kb, 0)],
                            tAcc0,
                        )
                    else:
                        cute.gemm(
                            mma_lora,
                            tAcc1,
                            tCrZL[(None, None, kb, 0)],
                            tCrWL[(None, None, kb, 0)],
                            tAcc1,
                        )
                with cute.arch.elect_one():
                    tcgen05.commit(l_empty)
                    tcgen05.commit(acc_full + ab)
                acc_idx = acc_idx + 1
                item = item + self.sms

        elif warp >= 4:
            # 2 half-passes of 128 cols each (4 x 32-col TMEM loads per 128-col TMA S2G!)
            epi_shape = (128, 32)
            t2r_atom = sm100_utils.get_tmem_load_op(
                (128, 256, 64),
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
            r = cute.make_rmem_tensor(
                thr_t2r.partition_D(
                    cute.flat_divide(cute.make_identity_tensor((128, 256)), epi_shape)
                )[(None, None, None, 0, 0)].shape,
                cutlass.Float32,
            )

            sO_base_u32 = cutlass.Int32(st.sO.data_ptr().toint())
            out_base = out.iterator.toint()
            p_row_in = et // 16
            p_col_vec = (et % 16) * 8
            p_half = p_col_vec // 64
            p_cc = (p_col_vec % 64) // 8
            sw_xor = et % 8

            acc_idx = cutlass.Int32(0)
            in_flight_tma = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                row_len = tiles[tid, 1]
                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2

                cute.arch.mbarrier_wait(acc_full + ab, acc_phase)

                for half_n in cutlass.range_constexpr(2):
                    if in_flight_tma >= 1:
                        if et == 0:
                            _asm(None, [], "cp.async.bulk.wait_group.read 0;", "~{memory}")
                        named_barrier(1, 128)

                    for ch in cutlass.range_constexpr(4):
                        c_idx = half_n * 4 + ch
                        if ab == 0:
                            cute.copy(t2r, src0[(None, None, None, 0, c_idx)], r)
                        else:
                            cute.copy(t2r, src1[(None, None, None, 0, c_idx)], r)
                        cute.arch.fence_view_async_tmem_load()
                        half_off = (ch // 2) * 16384
                        cc_base = (ch % 2) * 4
                        row_off = half_off + et * 128
                        for q in cutlass.range_constexpr(4):
                            cc = cc_base + q
                            s_addr = sO_base_u32 + row_off + ((cc ^ sw_xor) << 4)
                            out4 = [
                                pack_bf16x2(r[q * 8 + j * 2 + 0], r[q * 8 + j * 2 + 1])
                                for j in range(4)
                            ]
                            st_shared_v4_b32(s_addr, out4)

                    if cutlass.const_expr(half_n == 1):
                        named_barrier(2, 128)
                        if et == 0:
                            cute.arch.mbarrier_arrive(acc_empty + ab)

                    _asm(None, [], "fence.proxy.async.shared::cta;", "~{memory}")
                    named_barrier(3, 128)

                    box_n = nb * 2 + half_n
                    if row_len == 128:
                        if et == 0:
                            tos_off = cute.domain_offset((row_start, 0), tos)
                            gO = cute.local_tile(tos_off, (128, 128), (0, box_n))
                            sO_st = cute.make_tensor(
                                cute.recast_ptr(st.sO.data_ptr(), swizzle_=sO_l.inner, dtype=bf),
                                sO_l.outer,
                            )
                            sP, gP = cpasync.tma_partition(
                                tma_os, 0, one, cute.group_modes(sO_st, 0, 2), cute.group_modes(gO, 0, 2)
                            )
                            cute.copy(tma_os, sP, gP)
                            _asm(None, [], "cp.async.bulk.commit_group;", "~{memory}")
                        in_flight_tma = in_flight_tma + 1
                    else:
                        n_col = box_n * 128 + p_col_vec
                        for p in cutlass.range_constexpr(16):
                            rr = p * 8 + p_row_in
                            if rr < row_len:
                                s_addr = (
                                    sO_base_u32
                                    + p_half * 16384
                                    + rr * 128
                                    + ((p_cc ^ (rr % 8)) << 4)
                                )
                                w4 = ld_shared_v4_b32(s_addr)
                                st_global_v4_b32(
                                    out_base
                                    + (cutlass.Int64(row_start + rr) * self.N_out + n_col) * 2,
                                    w4,
                                )
                        named_barrier(3, 128)

                acc_idx = acc_idx + 1
                item = item + self.sms

            if in_flight_tma > 0:
                if et == 0:
                    _asm(None, [], "cp.async.bulk.wait_group 0;", "~{memory}")
                named_barrier(3, 128)

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


# ---------------------------------------------------------------------------
# Compilation Caches & Python Entrypoints
# ---------------------------------------------------------------------------

_FUSED_FC1_CACHE: dict[tuple, object] = {}
_FUSED_GEMM_CACHE: dict[tuple, object] = {}


def cute_fused_base_lora_fc1_swiglu(
    x: torch.Tensor,
    w1_base: torch.Tensor,
    z1_scaled: torch.Tensor,
    b1_cat: torch.Tensor,
    table: MoETileTable,
    *,
    save_h: bool = True,
    probs: torch.Tensor | None = None,
    clamp_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    m, k_base = x.shape
    inter = w1_base.shape[1] // 2
    r_lora = b1_cat.shape[-1]
    act = torch.empty((m, inter), dtype=x.dtype, device=x.device)
    h_out = (
        torch.empty((m, 2 * inter), dtype=x.dtype, device=x.device)
        if save_h
        else torch.empty((1, 2 * inter), dtype=x.dtype, device=x.device)
    )
    if m == 0:
        return act, (torch.empty((0, 2 * inter), dtype=x.dtype, device=x.device) if save_h else None)

    apply_probs = probs is not None
    probs_f32 = (
        probs.reshape(-1).to(torch.float32).contiguous()
        if apply_probs
        else torch.ones((1,), dtype=torch.float32, device=x.device)
    )
    clamp_f = float(clamp_limit or 0.0)
    key = (k_base, inter, r_lora, table.num_experts, table.num_slots, save_h, apply_probs, clamp_f)
    fn = _FUSED_FC1_CACHE.get(key)
    stream = _current_cuda_stream()
    w1_flat = w1_base.view(table.num_experts * 2 * inter, k_base)
    b1_flat = b1_cat.view(table.num_slots * table.num_experts * 2 * inter, r_lora)
    if fn is None:
        op = CuteFusedBaseLoRAFC1SwiGLU(
            k_base=k_base,
            inter=inter,
            r_lora=r_lora,
            num_experts=table.num_experts,
            num_slots=table.num_slots,
            save_h=save_h,
            apply_probs=apply_probs,
            clamp_limit=clamp_f,
            sms=_sm_count(),
        )
        fn = cute.compile(
            op,
            _dl(x, dynamic_dim0=True),
            _dl(w1_flat),
            _dl(z1_scaled, dynamic_dim0=True),
            _dl(b1_flat),
            _dl(act, dynamic_dim0=True),
            _dl(h_out, dynamic_dim0=True),
            _dl(probs_f32, dynamic_dim0=True),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.num_tiles),
            stream,
        )
        _FUSED_FC1_CACHE[key] = fn
    fn(
        _dl(x, dynamic_dim0=True),
        _dl(w1_flat),
        _dl(z1_scaled, dynamic_dim0=True),
        _dl(b1_flat),
        _dl(act, dynamic_dim0=True),
        _dl(h_out, dynamic_dim0=True),
        _dl(probs_f32, dynamic_dim0=True),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.num_tiles),
        stream,
    )
    return act, (h_out if save_h else None)


def cute_fused_base_lora_gemm(
    x: torch.Tensor,
    w_base: torch.Tensor,
    z_scaled: torch.Tensor,
    w_lora: torch.Tensor,
    table: MoETileTable,
    *,
    n_out: int,
    w_base_major: str = "K",
    w_lora_major: str = "K",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, k_base = x.shape
    k_lora = z_scaled.shape[1]
    if out is None:
        out = torch.empty((m, n_out), dtype=x.dtype, device=x.device)
    if m == 0:
        return out

    key = (
        k_base,
        k_lora,
        n_out,
        table.num_experts,
        table.num_slots,
        w_base_major,
        w_lora_major,
    )
    fn = _FUSED_GEMM_CACHE.get(key)
    stream = _current_cuda_stream()
    wb_flat = (
        w_base.view(table.num_experts * n_out, k_base)
        if w_base_major == "K"
        else w_base.view(table.num_experts * k_base, n_out)
    )
    wl_flat = (
        w_lora.view(table.num_slots * table.num_experts * n_out, k_lora)
        if w_lora_major == "K"
        else w_lora.view(table.num_slots * table.num_experts * k_lora, n_out)
    )
    if fn is None:
        op = CuteFusedBaseLoRAGemm(
            k_base=k_base,
            k_lora=k_lora,
            n_out=n_out,
            num_experts=table.num_experts,
            num_slots=table.num_slots,
            w_base_major=w_base_major,
            w_lora_major=w_lora_major,
            sms=_sm_count(),
        )
        fn = cute.compile(
            op,
            _dl(x, dynamic_dim0=True),
            _dl(wb_flat),
            _dl(z_scaled, dynamic_dim0=True),
            _dl(wl_flat),
            _dl(out, dynamic_dim0=True),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.num_tiles),
            stream,
        )
        _FUSED_GEMM_CACHE[key] = fn
    fn(
        _dl(x, dynamic_dim0=True),
        _dl(wb_flat),
        _dl(z_scaled, dynamic_dim0=True),
        _dl(wl_flat),
        _dl(out, dynamic_dim0=True),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.num_tiles),
        stream,
    )
    return out


# ---------------------------------------------------------------------------
# Fused Triton SwiGLU Backward (1 HBM pass: reads da + h, writes dh)
# ---------------------------------------------------------------------------


@triton.jit
def _fused_weighted_swiglu_bwd_kernel(
    da_ptr,  # [M, I] bf16
    h_ptr,  # [M, 2*I] bf16 (gate in [0:I], up in [I:2*I])
    probs_ptr,  # [M] fp32 (optional)
    dh_ptr,  # [M, 2*I] bf16 out
    dprobs_ptr,  # [M] fp32 out (only if HAS_PROBS)
    M,
    INTER: tl.constexpr,
    HAS_PROBS: tl.constexpr,
    CLAMP_LIMIT: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    """Fused 1-pass weighted (optionally clamped) SwiGLU backward: dh + exact d_probs in 1 pass."""
    row = tl.program_id(0).to(tl.int64)
    if row >= M:
        return
    ri = tl.arange(0, BLOCK_I)
    mask = ri < INTER

    da = tl.load(da_ptr + row * INTER + ri, mask=mask, other=0.0).to(tl.float32)
    h_base = row * (2 * INTER) + ri
    g = tl.load(h_ptr + h_base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(h_ptr + h_base + INTER, mask=mask, other=0.0).to(tl.float32)

    if CLAMP_LIMIT > 0.0:
        g_c = tl.minimum(g, CLAMP_LIMIT)
        u_c = tl.maximum(tl.minimum(u, CLAMP_LIMIT), -CLAMP_LIMIT)
    else:
        g_c = g
        u_c = u

    sig = tl.sigmoid(g_c)
    silu_g = g_c * sig

    if HAS_PROBS:
        p = tl.load(probs_ptr + row)
        dprob = tl.sum(da * silu_g * u_c, axis=0)
        tl.store(dprobs_ptr + row, dprob)
        da = da * p

    du = da * silu_g
    dg = da * u_c * sig * (1.0 + g_c * (1.0 - sig))
    if CLAMP_LIMIT > 0.0:
        dg = tl.where(g <= CLAMP_LIMIT, dg, 0.0)
        du = tl.where((u >= -CLAMP_LIMIT) & (u <= CLAMP_LIMIT), du, 0.0)

    tl.store(dh_ptr + h_base, dg.to(tl.bfloat16), mask=mask)
    tl.store(dh_ptr + h_base + INTER, du.to(tl.bfloat16), mask=mask)


def fused_swiglu_bwd(
    da: torch.Tensor,
    h: torch.Tensor,
    probs: torch.Tensor | None = None,
    clamp_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Fused 1-pass (weighted, optionally clamped) SwiGLU backward: returns (dh [M, 2I], d_probs_or_None)."""
    m, inter = da.shape
    dh = torch.empty_like(h)
    has_probs = probs is not None
    dprobs = (
        torch.empty((m,), dtype=torch.float32, device=da.device)
        if has_probs
        else None
    )
    if m == 0:
        return dh, (dprobs.to(probs.dtype) if has_probs else None)
    probs_f32 = (
        probs.reshape(-1).to(torch.float32).contiguous()
        if has_probs
        else torch.empty((1,), dtype=torch.float32, device=da.device)
    )
    dprobs_buf = dprobs if has_probs else torch.empty((1,), dtype=torch.float32, device=da.device)
    bi = triton.next_power_of_2(inter)
    _fused_weighted_swiglu_bwd_kernel[(m,)](
        da,
        h,
        probs_f32,
        dh,
        dprobs_buf,
        m,
        INTER=inter,
        HAS_PROBS=has_probs,
        CLAMP_LIMIT=float(clamp_limit or 0.0),
        BLOCK_I=bi,
        num_warps=4,
    )
    if has_probs:
        return dh, dprobs.to(probs.dtype).view_as(probs)
    return dh, None
