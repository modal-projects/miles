"""Blackwell SM100 CuTeDSL Single-Pass Base+LoRA GEMM with Direct NVLink Scatter Epilogue.

Fuses the routed-expert GEMM epilogue with direct posted-write NVLink stores into peer
`torch.distributed._symmetric_memory` combine slots, eliminating intermediate `[M, H]` HBM
writes, unpermute kernels, and separate combine communication passes.

Each `128 x 256 x 64` tcgen05 tile caches its 128 peer destination row addresses
`(peer_ptrs[dst_rank[r]] + dst_slot[r] * N_out * 2)` in 1 KB of SMEM, then all 128 epilogue
threads issue coalesced 128-bit `st.global.cs.v4.b32` posted stores straight from SMEM into
peer combine buffers concurrently with the next tile's MMA.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import torch

try:
    import cutlass
    import cutlass.cute as cute
    import cutlass.utils as utils
    import cutlass.utils.blackwell_helpers as sm100_utils
    from cutlass.cute.nvgpu import cpasync, tcgen05

    _HAS_CUTEDSL = True
except ImportError:  # CPU-only test hosts do not ship nvidia-cutlass-dsl.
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
    utils = sm100_utils = cpasync = tcgen05 = None  # type: ignore[assignment]

from miles.kernels.lora.cutedsl_multilora import (
    MoETileTable,
    _asm,
    _current_cuda_stream,
    _dl,
    _sm_count,
    ld_shared_v4_b32,
    named_barrier,
    pack_bf16x2,
    st_shared_v4_b32,
)


def st_global_cs_v4_b32(addr: Any, w: list[Any]) -> None:
    """128-bit coalesced streaming posted store (bypasses local L2 on NVLink TX)."""
    _asm(
        None,
        [addr.ir_value()] + [v.ir_value() for v in w],
        "st.global.cs.v4.b32 [$0],{$1,$2,$3,$4};",
        "l,r,r,r,r,~{memory}",
    )


class CuteFusedBaseLoRAGemmScatter:
    """Single-pass 128x256x64 Base + LoRA GEMM scattering directly to peer SymmMem slots."""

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
        assert n_out % 256 == 0
        assert k_lora in (32, 64)
        assert w_base_major in ("K", "MN")
        assert w_lora_major in ("K", "MN")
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
        peer_ptrs: cute.Tensor,
        dst_rank: cute.Tensor,
        dst_slot: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        stream: Any,
    ):
        bf = cutlass.BFloat16
        S = self.stages
        km = tcgen05.OperandMajorMode.K
        mn = tcgen05.OperandMajorMode.MN
        wb_mode = km if self.w_base_major == "K" else mn
        wl_mode = km if self.w_lora_major == "K" else mn
        one4 = (1, 1, 1, 1)

        def sl(lay):
            return cute.slice_(lay, (None, None, None, 0))

        mma_base = sm100_utils.make_trivial_tiled_mma(
            bf, bf, km, wb_mode, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler_base[:2]
        )
        mma_lora = sm100_utils.make_trivial_tiled_mma(
            bf, bf, km, wl_mode, cutlass.Float32, tcgen05.CtaGroup.ONE, self.tiler_lora[:2]
        )
        sA_l = sm100_utils.make_smem_layout_a(mma_base, self.tiler_base, bf, S)
        sB_l = sm100_utils.make_smem_layout_b(mma_base, self.tiler_base, bf, S)
        sZL_l = sm100_utils.make_smem_layout_a(mma_lora, self.tiler_lora, bf, 1)
        sWL_l = sm100_utils.make_smem_layout_b(mma_lora, self.tiler_lora, bf, 1)

        m_dyn = cute.size(x, mode=[0])
        m_dyn64 = cutlass.Int64(m_dyn)
        x3 = cute.make_tensor(
            x.iterator, cute.make_layout((m_dyn, self.K_base, 1), stride=(self.K_base, 1, m_dyn64 * self.K_base))
        )
        z3 = cute.make_tensor(
            z.iterator, cute.make_layout((m_dyn, self.K_lora, 1), stride=(self.K_lora, 1, m_dyn64 * self.K_lora))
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

        self.x_bytes = cute.size_in_bytes(bf, sl(sA_l))
        self.wb_bytes = cute.size_in_bytes(bf, sl(sB_l))
        self.zl_bytes = cute.size_in_bytes(bf, sl(sZL_l))
        self.wl_bytes = cute.size_in_bytes(bf, sl(sWL_l))
        self.o_bytes = 128 * 128 * 2
        a_total = cute.size_in_bytes(bf, sA_l)
        b_total = cute.size_in_bytes(bf, sB_l)
        zl_total = cute.size_in_bytes(bf, sZL_l)
        wl_total = cute.size_in_bytes(bf, sWL_l)

        @cute.struct
        class Storage:
            full: cute.struct.MemRange[cutlass.Int64, S]
            empty: cute.struct.MemRange[cutlass.Int64, S]
            l_full: cute.struct.MemRange[cutlass.Int64, 1]
            l_empty: cute.struct.MemRange[cutlass.Int64, 1]
            acc_full: cute.struct.MemRange[cutlass.Int64, 2]
            acc_empty: cute.struct.MemRange[cutlass.Int64, 2]
            tmem_holder: cutlass.Int32
            sRowBase: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 128], 16]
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
            peer_ptrs,
            dst_rank,
            dst_slot,
            tiles,
            num_tiles,
            sA_l,
            sB_l,
            sZL_l,
            sWL_l,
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
        peer_ptrs: cute.Tensor,
        dst_rank: cute.Tensor,
        dst_slot: cute.Tensor,
        tiles: cute.Tensor,
        num_tiles: cute.Tensor,
        sA_l: cute.ComposedLayout,
        sB_l: cute.ComposedLayout,
        sZL_l: cute.ComposedLayout,
        sWL_l: cute.ComposedLayout,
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
        sRowBase = st.sRowBase.get_tensor(cute.make_layout((128,), stride=(1,)))
        full = st.full.data_ptr()
        empty = st.empty.data_ptr()
        l_full = st.l_full.data_ptr()
        l_empty = st.l_empty.data_ptr()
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
        acc_fake = mma_base.make_fragment_C(mma_base.partition_shape_C(self.tiler_base[:2]))
        tAcc0 = cute.make_tensor(acc_ptr, acc_fake.layout)
        tAcc1 = cute.make_tensor(acc_ptr + 256, acc_fake.layout)

        cute.arch.griddepcontrol_wait()

        nt = num_tiles[0]
        total_items = nt * self.n_tiles
        one = cute.make_layout(1)
        thr_b = mma_base.get_slice(0)
        thr_l = mma_lora.get_slice(0)

        if warp == 0:
            with cute.arch.elect_one():
                cpasync.prefetch_descriptor(tma_x)
                cpasync.prefetch_descriptor(tma_wb)
                cpasync.prefetch_descriptor(tma_z)
                cpasync.prefetch_descriptor(tma_wl)

            step = cutlass.Int32(0)
            l_step = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                e_id = tiles[tid, 2]
                sl_id = tiles[tid, 3]
                pair = sl_id * self.E + e_id

                tx_off = cute.domain_offset((row_start, 0, 0), tx)
                gX = cute.local_tile(
                    tx_off, cute.slice_(self.tiler_base, (None, 0, None)), (0, None, 0)
                )
                if cutlass.const_expr(self.w_base_major == "K"):
                    twb_off = cute.domain_offset((e_id * self.N_out, 0, 0), twb)
                    gWB = cute.local_tile(
                        twb_off, cute.slice_(self.tiler_base, (0, None, None)), (nb, None, 0)
                    )
                else:
                    gWB = cute.local_tile(
                        twb, cute.slice_(self.tiler_base, (0, None, None)), (nb, None, e_id)
                    )

                tXsX, tXgX = cpasync.tma_partition(
                    tma_x,
                    0,
                    one,
                    cute.group_modes(sA, 0, 3),
                    cute.group_modes(thr_b.partition_A(gX), 0, 3),
                )
                tWsW, tWgW = cpasync.tma_partition(
                    tma_wb,
                    0,
                    one,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(thr_b.partition_B(gWB), 0, 3),
                )

                for kt in cutlass.range(self.k_tiles, unroll=1):
                    s = step % S
                    phase = (step // S) % 2
                    if step >= S:
                        cute.arch.mbarrier_wait(empty + s, phase ^ 1)
                    with cute.arch.elect_one():
                        cute.arch.mbarrier_arrive_and_expect_tx(full + s, self.x_bytes + self.wb_bytes)
                    cute.copy(tma_x, tXgX[(None, kt)], tXsX[(None, s)], tma_bar_ptr=full + s)
                    cute.copy(tma_wb, tWgW[(None, kt)], tWsW[(None, s)], tma_bar_ptr=full + s)
                    step = step + 1

                if l_step >= 1:
                    cute.arch.mbarrier_wait(l_empty, (l_step - 1) % 2)

                tz_off = cute.domain_offset((row_start, 0, 0), tz)
                gZ = cute.local_tile(
                    tz_off, cute.slice_(self.tiler_lora, (None, 0, None)), (0, None, 0)
                )
                if cutlass.const_expr(self.w_lora_major == "K"):
                    twl_off = cute.domain_offset((pair * self.N_out, 0, 0), twl)
                    gWL = cute.local_tile(
                        twl_off, cute.slice_(self.tiler_lora, (0, None, None)), (nb, None, 0)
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
            p_row_in = et // 16
            p_col_vec = (et % 16) * 8
            p_half = p_col_vec // 64
            p_cc = (p_col_vec % 64) // 8
            sw_xor = et % 8
            row_stride_bytes = cutlass.Int64(self.N_out * 2)

            acc_idx = cutlass.Int32(0)
            item = bid
            while item < total_items:
                tid = item // self.n_tiles
                nb = item % self.n_tiles
                row_start = tiles[tid, 0]
                row_len = tiles[tid, 1]
                ab = acc_idx % 2
                acc_phase = (acc_idx // 2) % 2

                # Preload 128 peer destination row addresses into SMEM while MMA completes.
                if et < row_len:
                    dr = dst_rank[row_start + et]
                    ds = dst_slot[row_start + et]
                    sRowBase[et] = peer_ptrs[dr] + cutlass.Int64(ds) * row_stride_bytes

                cute.arch.mbarrier_wait(acc_full + ab, acc_phase)

                for half_n in cutlass.range_constexpr(2):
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

                    named_barrier(3, 128)

                    box_n = nb * 2 + half_n
                    col_byte_off = cutlass.Int64((box_n * 128 + p_col_vec) * 2)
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
                            st_global_cs_v4_b32(sRowBase[rr] + col_byte_off, w4)
                    named_barrier(3, 128)

                acc_idx = acc_idx + 1
                item = item + self.sms

        cute.arch.barrier()
        if warp == 1:
            cute.arch.relinquish_tmem_alloc_permit()
            cute.arch.dealloc_tmem(acc_ptr, self.tmem_cols)


_SCATTER_GEMM_CACHE: dict[tuple[Any, ...], Any] = {}


def cute_fused_base_lora_gemm_scatter(
    x: torch.Tensor,
    w_base: torch.Tensor,
    z_scaled: torch.Tensor,
    w_lora: torch.Tensor,
    peer_ptrs: torch.Tensor,
    dst_rank: torch.Tensor,
    dst_slot: torch.Tensor,
    table: MoETileTable,
    *,
    n_out: int,
    w_base_major: str = "K",
    w_lora_major: str = "K",
) -> None:
    """Single-pass Base+LoRA GEMM writing directly to peer NVLink SymmMem combine slots."""
    if not _HAS_CUTEDSL:
        raise RuntimeError("cute_fused_base_lora_gemm_scatter requires nvidia-cutlass-dsl on Blackwell.")
    m, k_base = x.shape
    if m == 0:
        return
    k_lora = z_scaled.shape[1]
    key = (
        k_base,
        k_lora,
        n_out,
        table.num_experts,
        table.num_slots,
        w_base_major,
        w_lora_major,
    )
    fn = _SCATTER_GEMM_CACHE.get(key)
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
        op = CuteFusedBaseLoRAGemmScatter(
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
            _dl(peer_ptrs),
            _dl(dst_rank, dynamic_dim0=True),
            _dl(dst_slot, dynamic_dim0=True),
            _dl(table.tiles, dynamic_dim0=True),
            _dl(table.num_tiles),
            stream,
        )
        _SCATTER_GEMM_CACHE[key] = fn
    fn(
        _dl(x, dynamic_dim0=True),
        _dl(wb_flat),
        _dl(z_scaled, dynamic_dim0=True),
        _dl(wl_flat),
        _dl(peer_ptrs),
        _dl(dst_rank, dynamic_dim0=True),
        _dl(dst_slot, dynamic_dim0=True),
        _dl(table.tiles, dynamic_dim0=True),
        _dl(table.num_tiles),
        stream,
    )
