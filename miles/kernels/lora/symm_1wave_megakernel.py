"""100% Posted-Write NVLink-5 1-Wave Zero-DeepEP CuTeDSL Multi-LoRA MoE Megakernel.

Replaces DeepEP dispatch/combine + permute/unpermute + multihot scatter with:
1. Deduplicated posted-write NVLink dispatch (`_dedup_push_nvlink_kernel`) overlapped on a
   high-priority auxiliary stream concurrently with `shared_experts_compute`.
2. Deterministic chunk-histogram routing into contiguous `(local_expert, adapter_slot)` buckets
   with Pass-1 -> Pass-2 checkpoint recompute route caching.
3. Single-wave CuTeDSL `CuteFusedBaseLoRAFC1SwiGLU` + `CuteFusedBaseLoRAGemmScatter`, scattering
   FC2 outputs and FC1 dgrads directly into peer `torch.distributed._symmetric_memory` slots.
4. Contiguous-bucket `torch._grouped_mm` BF16 LoRA wgrads overlapped on `s_lora`, plus compact
   deduplicated `rx_dedup` activation saving when non-full recompute keeps activations live.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only test hosts do not ship triton.
    triton = tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

from miles.kernels.lora.cutedsl_fused_moe import (
    cute_fused_base_lora_fc1_swiglu,
    cute_fused_base_lora_gemm,
    fused_swiglu_bwd,
)
from miles.kernels.lora.cutedsl_multilora import build_moe_tile_table, cute_tile_shrink
from miles.kernels.lora.cutedsl_scatter_moe import cute_fused_base_lora_gemm_scatter
from miles.kernels.lora.deepep_multilora import _dense_route_topk, patch_fast_topk_router

_META_STRIDE = 8  # [T_local, end_0, end_1, end_2, end_3, 0, 0, 0]
_NAMED_SYMM_GROUPS: dict[tuple[int, ...], dist.ProcessGroup] = {}
_POOLS_1W: dict[tuple[str, int, int], _Symm1WavePool] = {}


def _resolve_symm_group(group: dist.ProcessGroup) -> tuple[dist.ProcessGroup, str]:
    """Return `(raw_group, group_name)` valid for `torch.distributed._symmetric_memory`."""
    raw = getattr(group, "group", group)
    try:
        name = raw.group_name
        if name:
            return raw, name
    except RuntimeError:
        pass
    if dist.is_initialized() and dist.get_world_size(raw) == dist.get_world_size():
        world = dist.group.WORLD
        assert world is not None
        return world, world.group_name
    import torch.distributed.distributed_c10d as c10d

    ranks = tuple(sorted(dist.get_process_group_ranks(raw)))
    name = f"spindle_symm_{'_'.join(map(str, ranks))}"
    try:
        c10d._resolve_process_group(name)
    except (KeyError, ValueError, RuntimeError):
        c10d._register_process_group(name, raw)
    symm_mem.enable_symm_mem_for_group(name)
    return raw, name


if _HAS_TRITON:

    @triton.jit
    def _gather_peer_meta_kernel(
        PtrsMeta,
        OutMeta,
        WORLD: tl.constexpr,
        META_STRIDE: tl.constexpr,
    ):
        r = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, META_STRIDE)
        src = tl.load(PtrsMeta + r).to(tl.pointer_type(tl.int32))
        tl.store(OutMeta + r * META_STRIDE + offs, tl.load(src + offs))

    @triton.jit
    def _local_send_count_kernel(
        TopkIdx,
        ChunkSendCounts,
        T,
        E_LOC: tl.constexpr,
        TOPK: tl.constexpr,
        WORLD: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
    ):
        ch = tl.program_id(0).to(tl.int64)
        chunk_sz = (T + NUM_CHUNKS - 1) // NUM_CHUNKS
        t0 = ch * chunk_sz
        t1 = tl.minimum(t0 + chunk_sz, T)
        BLOCK_T: tl.constexpr = 64
        TOPK_P2: tl.constexpr = 8 if TOPK <= 8 else 16
        rk = tl.arange(0, TOPK_P2)
        mk = rk < TOPK
        for d in tl.static_range(WORLD):
            cnt = 0
            t = t0
            while t < t1:
                rt = t + tl.arange(0, BLOCK_T)
                mt = rt < t1
                eids = tl.load(TopkIdx + rt[:, None] * TOPK + rk[None, :], mask=mt[:, None] & mk[None, :], other=-1)
                hit = tl.sum((mt[:, None] & mk[None, :] & ((eids // E_LOC) == d)).to(tl.int32), axis=1) > 0
                cnt += tl.sum(hit.to(tl.int32), axis=0)
                t += BLOCK_T
            tl.store(ChunkSendCounts + ch * WORLD + d, cnt)

    @triton.jit
    def _local_send_plan_kernel(
        TopkIdx,
        ChunkSendStarts,
        OutSendTok,
        T,
        CAP_T: tl.constexpr,
        E_LOC: tl.constexpr,
        TOPK: tl.constexpr,
        WORLD: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
    ):
        ch = tl.program_id(0).to(tl.int64)
        chunk_sz = (T + NUM_CHUNKS - 1) // NUM_CHUNKS
        t0 = ch * chunk_sz
        t1 = tl.minimum(t0 + chunk_sz, T)
        BLOCK_T: tl.constexpr = 64
        TOPK_P2: tl.constexpr = 8 if TOPK <= 8 else 16
        rk = tl.arange(0, TOPK_P2)
        mk = rk < TOPK
        for d in tl.static_range(WORLD):
            cur = tl.load(ChunkSendStarts + ch * WORLD + d)
            t = t0
            while t < t1:
                rt = t + tl.arange(0, BLOCK_T)
                mt = rt < t1
                eids = tl.load(TopkIdx + rt[:, None] * TOPK + rk[None, :], mask=mt[:, None] & mk[None, :], other=-1)
                hit = tl.sum((mt[:, None] & mk[None, :] & ((eids // E_LOC) == d)).to(tl.int32), axis=1) > 0
                hit_i = hit.to(tl.int32)
                u = cur + tl.cumsum(hit_i, axis=0) - 1
                tl.store(OutSendTok + d * CAP_T + u, rt.to(tl.int32), mask=hit)
                cur += tl.sum(hit_i, axis=0)
                t += BLOCK_T

    @triton.jit
    def _dedup_push_nvlink_kernel(
        LocalX,
        SendTok,
        SendCnt,
        PtrsDedup,
        MY_RANK: tl.constexpr,
        CAP_T: tl.constexpr,
        CTAS_PER_PEER: tl.constexpr,
        R_TILE: tl.constexpr,
        H_U64: tl.constexpr,
    ):
        dr = tl.program_id(0).to(tl.int64)
        pid = tl.program_id(1).to(tl.int64)
        n_send = tl.load(SendCnt + dr).to(tl.int64)
        rank_byte_off = tl.full((), MY_RANK, tl.int64) * CAP_T * H_U64 * 8
        dst_base = tl.load(PtrsDedup + dr) + rank_byte_off
        src_base = LocalX.to(tl.int64)
        step = CTAS_PER_PEER * R_TILE
        u0 = pid * R_TILE
        while u0 < n_send:
            u_idx = u0 + tl.arange(0, R_TILE)
            rm = u_idx < n_send
            st = tl.load(SendTok + dr * CAP_T + u_idx, mask=rm, other=0).to(tl.int64)
            for c0 in tl.static_range(0, H_U64, 512):
                col = c0 + tl.arange(0, 512)
                cm = col < H_U64
                src_ptrs = (src_base + (st[:, None] * H_U64 + col[None, :]) * 8).to(tl.pointer_type(tl.uint64))
                v = tl.load(src_ptrs, mask=rm[:, None] & cm[None, :])
                dst_ptrs = (dst_base + (u_idx[:, None] * H_U64 + col[None, :]) * 8).to(
                    tl.pointer_type(tl.uint64)
                )
                tl.store(dst_ptrs, v, mask=rm[:, None] & cm[None, :], eviction_policy="evict_first")
            u0 += step

    @triton.jit
    def _recv_route_pass1_kernel(
        PtrsIds,
        AllMeta,
        ChunkUniqCounts,
        ChunkBucketHist,
        E_LO: tl.constexpr,
        E_LOC: tl.constexpr,
        S_SLOTS: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
        META_STRIDE: tl.constexpr,
    ):
        sr = tl.program_id(0).to(tl.int64)
        ch = tl.program_id(1).to(tl.int64)
        t_sr = tl.load(AllMeta + sr * META_STRIDE).to(tl.int64)
        chunk_sz = (t_sr + NUM_CHUNKS - 1) // NUM_CHUNKS
        t0 = ch * chunk_sz
        t1 = tl.minimum(t0 + chunk_sz, t_sr)
        ids_base = tl.load(PtrsIds + sr).to(tl.pointer_type(tl.int32))
        hist_base = ChunkBucketHist + (sr * NUM_CHUNKS + ch) * (E_LOC * S_SLOTS)
        e0 = tl.load(AllMeta + sr * META_STRIDE + 1) if S_SLOTS > 1 else 2147483647
        e1 = tl.load(AllMeta + sr * META_STRIDE + 2) if S_SLOTS > 2 else 2147483647
        e2 = tl.load(AllMeta + sr * META_STRIDE + 3) if S_SLOTS > 3 else 2147483647
        BLOCK_T: tl.constexpr = 64
        TOPK_P2: tl.constexpr = 8 if TOPK <= 8 else 16
        rk = tl.arange(0, TOPK_P2)
        mk = rk < TOPK
        u_cnt = 0
        t = t0
        while t < t1:
            rt = t + tl.arange(0, BLOCK_T)
            mt = rt < t1
            eids = tl.load(ids_base + rt[:, None] * TOPK + rk[None, :], mask=mt[:, None] & mk[None, :], other=-1)
            loc_e = eids - E_LO
            valid = mt[:, None] & mk[None, :] & (loc_e >= 0) & (loc_e < E_LOC)
            hit = tl.sum(valid.to(tl.int32), axis=1) > 0
            u_cnt += tl.sum(hit.to(tl.int32), axis=0)
            rt_i32 = rt.to(tl.int32)
            sa = tl.zeros((BLOCK_T,), dtype=tl.int32)
            if S_SLOTS > 1:
                sa += (rt_i32 >= e0).to(tl.int32)
            if S_SLOTS > 2:
                sa += (rt_i32 >= e1).to(tl.int32)
            if S_SLOTS > 3:
                sa += (rt_i32 >= e2).to(tl.int32)
            bucket = loc_e * S_SLOTS + sa[:, None]
            tl.atomic_add(hist_base + bucket, 1, mask=valid)
            t += BLOCK_T
        tl.store(ChunkUniqCounts + sr * NUM_CHUNKS + ch, u_cnt)

    @triton.jit
    def _recv_route_pass2_kernel(
        PtrsIds,
        PtrsProbs,
        AllMeta,
        ChunkPerRankUStarts,
        RankCompactOffsets,
        ChunkBucketStarts,
        OutSR,
        OutDedupRow,
        OutCompactRow,
        OutSS,
        OutProb,
        OutSlot,
        CAP_T: tl.constexpr,
        E_LO: tl.constexpr,
        E_LOC: tl.constexpr,
        S_SLOTS: tl.constexpr,
        TOPK: tl.constexpr,
        NUM_CHUNKS: tl.constexpr,
        META_STRIDE: tl.constexpr,
    ):
        sr = tl.program_id(0).to(tl.int64)
        ch = tl.program_id(1).to(tl.int64)
        t_sr = tl.load(AllMeta + sr * META_STRIDE).to(tl.int64)
        chunk_sz = (t_sr + NUM_CHUNKS - 1) // NUM_CHUNKS
        t0 = ch * chunk_sz
        t1 = tl.minimum(t0 + chunk_sz, t_sr)
        ids_base = tl.load(PtrsIds + sr).to(tl.pointer_type(tl.int32))
        probs_base = tl.load(PtrsProbs + sr).to(tl.pointer_type(tl.float32))
        cur_base = ChunkBucketStarts + (sr * NUM_CHUNKS + ch) * (E_LOC * S_SLOTS)
        u_cur = tl.load(ChunkPerRankUStarts + sr * NUM_CHUNKS + ch)
        sr_compact_off = tl.load(RankCompactOffsets + sr)
        e0 = tl.load(AllMeta + sr * META_STRIDE + 1) if S_SLOTS > 1 else 2147483647
        e1 = tl.load(AllMeta + sr * META_STRIDE + 2) if S_SLOTS > 2 else 2147483647
        e2 = tl.load(AllMeta + sr * META_STRIDE + 3) if S_SLOTS > 3 else 2147483647
        BLOCK_T: tl.constexpr = 64
        TOPK_P2: tl.constexpr = 8 if TOPK <= 8 else 16
        rk = tl.arange(0, TOPK_P2)
        mk = rk < TOPK
        t = t0
        while t < t1:
            rt = t + tl.arange(0, BLOCK_T)
            mt = rt < t1
            eids = tl.load(ids_base + rt[:, None] * TOPK + rk[None, :], mask=mt[:, None] & mk[None, :], other=-1)
            loc_e = eids - E_LO
            valid = mt[:, None] & mk[None, :] & (loc_e >= 0) & (loc_e < E_LOC)
            hit = tl.sum(valid.to(tl.int32), axis=1) > 0
            hit_i = hit.to(tl.int32)
            local_u = u_cur + tl.cumsum(hit_i, axis=0) - 1
            dedup_row = (sr * CAP_T).to(tl.int32) + local_u
            compact_row = sr_compact_off + local_u
            u_cur += tl.sum(hit_i, axis=0)

            rt_i32 = rt.to(tl.int32)
            sa = tl.zeros((BLOCK_T,), dtype=tl.int32)
            if S_SLOTS > 1:
                sa += (rt_i32 >= e0).to(tl.int32)
            if S_SLOTS > 2:
                sa += (rt_i32 >= e1).to(tl.int32)
            if S_SLOTS > 3:
                sa += (rt_i32 >= e2).to(tl.int32)
            bucket = loc_e * S_SLOTS + sa[:, None]
            pos = tl.atomic_add(cur_base + bucket, 1, mask=valid)
            slot_id_2d = (rt[:, None] * TOPK + rk[None, :]).to(tl.int32)
            p = tl.load(probs_base + slot_id_2d, mask=valid, other=0.0)
            tl.store(OutSR + pos, sr.to(tl.int32), mask=valid)
            tl.store(OutDedupRow + pos, tl.broadcast_to(dedup_row[:, None], (BLOCK_T, TOPK_P2)), mask=valid)
            tl.store(OutCompactRow + pos, tl.broadcast_to(compact_row[:, None], (BLOCK_T, TOPK_P2)), mask=valid)
            tl.store(OutSS + pos, slot_id_2d, mask=valid)
            tl.store(OutProb + pos, p, mask=valid)
            tl.store(OutSlot + pos, tl.broadcast_to(sa[:, None], (BLOCK_T, TOPK_P2)), mask=valid)
            t += BLOCK_T

    @triton.jit
    def _fast_local_gather_kernel(
        InDedup,
        DedupRow,
        OutPX,
        M_TOTAL,
        R_TILE: tl.constexpr,
        H_U64: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        r_idx = pid * R_TILE + tl.arange(0, R_TILE)
        rm = r_idx < M_TOTAL
        drow = tl.load(DedupRow + r_idx, mask=rm, other=0).to(tl.int64)
        in_u64 = InDedup.to(tl.pointer_type(tl.uint64))
        out_u64 = OutPX.to(tl.pointer_type(tl.uint64))
        for c0 in tl.static_range(0, H_U64, 512):
            col = c0 + tl.arange(0, 512)
            cm = col < H_U64
            v = tl.load(in_u64 + drow[:, None] * H_U64 + col[None, :], mask=rm[:, None] & cm[None, :])
            tl.store(out_u64 + r_idx[:, None] * H_U64 + col[None, :], v, mask=rm[:, None] & cm[None, :])

    @triton.jit
    def _scatter_dprobs_kernel(
        SrcDProbs,
        DstRank,
        DstSlot,
        PtrsDProbs,
        M_TOTAL,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < M_TOTAL
        dr = tl.load(DstRank + offs, mask=m, other=0)
        ds = tl.load(DstSlot + offs, mask=m, other=0).to(tl.int64)
        dp = tl.load(SrcDProbs + offs, mask=m, other=0.0)
        base = tl.load(PtrsDProbs + dr, mask=m, other=0)
        tl.store((base + ds * 4).to(tl.pointer_type(tl.float32)), dp, mask=m)

    @triton.jit
    def _bf16_consume_slots_kernel(
        Slots,
        Out,
        T_TOK,
        TOPK: tl.constexpr,
        H_DIM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        if t >= T_TOK:
            return
        offs = blk * BLOCK + tl.arange(0, BLOCK)
        m = offs < H_DIM
        acc = tl.zeros((BLOCK,), dtype=tl.float32)
        for k in tl.static_range(TOPK):
            acc += tl.load(Slots + (t * TOPK + k) * H_DIM + offs, mask=m, other=0.0).to(tl.float32)
        tl.store(Out + t * H_DIM + offs, acc.to(tl.bfloat16), mask=m)


class _Symm1WavePool:
    """Shared SymmMem workspace across MoE layers with strict alternating double-gate barriers."""

    def __init__(
        self, group: dist.ProcessGroup, group_name: str, H: int, topk: int, device: torch.device
    ) -> None:
        self.group = group
        self.group_name = group_name
        self.world_size = dist.get_world_size(group)
        self.rank = dist.get_rank(group)
        self.H = H
        self.topk = topk
        self.device = device
        self.cap_T = 0

        self.s_lora = torch.cuda.Stream(device=device)
        self.s_aux = torch.cuda.Stream(device=device, priority=-1)

        self.sym_meta = symm_mem.empty((_META_STRIDE,), dtype=torch.int32, device=device)
        self.hdl_meta = symm_mem.rendezvous(self.sym_meta, self.group_name)
        self.ptrs_meta = torch.tensor(self.hdl_meta.buffer_ptrs, dtype=torch.int64, device=device)
        self.all_meta = torch.empty((self.world_size, _META_STRIDE), dtype=torch.int32, device=device)

        self.sym_dedup: Tensor | None = None
        self.hdl_dedup: Any = None
        self.ptrs_dedup: Tensor | None = None
        self.sym_slots: Tensor | None = None
        self.hdl_slots: Any = None
        self.ptrs_slots: Tensor | None = None
        self.sym_ids: Tensor | None = None
        self.hdl_ids: Any = None
        self.ptrs_ids: Tensor | None = None
        self.sym_probs: Tensor | None = None
        self.hdl_probs: Any = None
        self.ptrs_probs: Tensor | None = None
        self.sym_dprobs: Tensor | None = None
        self.hdl_dprobs: Any = None
        self.ptrs_dprobs: Tensor | None = None

        self.NUM_CHUNKS = 32
        self.chunk_send_cnts = torch.empty(
            (self.NUM_CHUNKS, self.world_size), dtype=torch.int32, device=device
        )
        self.chunk_uniq_cnts = torch.empty(
            (self.world_size, self.NUM_CHUNKS), dtype=torch.int32, device=device
        )
        self._chunk_bhist: dict[int, Tensor] = {}
        self.send_tok: Tensor | None = None
        self.buf_sr: Tensor | None = None
        self.buf_drow: Tensor | None = None
        self.buf_crow: Tensor | None = None
        self.buf_ss: Tensor | None = None
        self.buf_sp: Tensor | None = None
        self.buf_sa: Tensor | None = None

    def ensure_capacity(self, t_local: int) -> None:
        if self.cap_T >= 65536 and t_local <= self.cap_T:
            return
        need = torch.tensor([t_local], dtype=torch.int64, device=self.device)
        dist.all_reduce(need, op=dist.ReduceOp.MAX, group=self.group)
        max_t = int(need.item())
        if max_t > self.cap_T:
            new_cap = max(((max_t + 16383) // 16384) * 16384, 65536)
            self._alloc(new_cap)

    def _alloc(self, cap_T: int) -> None:
        torch.cuda.synchronize(self.device)
        dist.barrier(group=self.group)
        self.sym_dedup = self.hdl_dedup = self.sym_slots = self.hdl_slots = None
        self.sym_ids = self.hdl_ids = self.sym_probs = self.hdl_probs = None
        self.sym_dprobs = self.hdl_dprobs = None
        torch.cuda.empty_cache()

        self.sym_dedup = symm_mem.empty(
            (self.world_size * cap_T, self.H), dtype=torch.bfloat16, device=self.device
        )
        self.hdl_dedup = symm_mem.rendezvous(self.sym_dedup, self.group_name)
        self.ptrs_dedup = torch.tensor(self.hdl_dedup.buffer_ptrs, dtype=torch.int64, device=self.device)

        self.sym_slots = symm_mem.empty(
            (cap_T * self.topk, self.H), dtype=torch.bfloat16, device=self.device
        )
        self.hdl_slots = symm_mem.rendezvous(self.sym_slots, self.group_name)
        self.ptrs_slots = torch.tensor(self.hdl_slots.buffer_ptrs, dtype=torch.int64, device=self.device)

        self.sym_ids = symm_mem.empty((cap_T, self.topk), dtype=torch.int32, device=self.device)
        self.hdl_ids = symm_mem.rendezvous(self.sym_ids, self.group_name)
        self.ptrs_ids = torch.tensor(self.hdl_ids.buffer_ptrs, dtype=torch.int64, device=self.device)

        self.sym_probs = symm_mem.empty((cap_T, self.topk), dtype=torch.float32, device=self.device)
        self.hdl_probs = symm_mem.rendezvous(self.sym_probs, self.group_name)
        self.ptrs_probs = torch.tensor(self.hdl_probs.buffer_ptrs, dtype=torch.int64, device=self.device)

        self.sym_dprobs = symm_mem.empty((cap_T, self.topk), dtype=torch.float32, device=self.device)
        self.hdl_dprobs = symm_mem.rendezvous(self.sym_dprobs, self.group_name)
        self.ptrs_dprobs = torch.tensor(
            self.hdl_dprobs.buffer_ptrs, dtype=torch.int64, device=self.device
        )

        self.send_tok = torch.empty((self.world_size, cap_T), dtype=torch.int32, device=self.device)
        max_rows = self.world_size * cap_T * self.topk
        self.buf_sr = torch.empty((max_rows,), dtype=torch.int32, device=self.device)
        self.buf_drow = torch.empty((max_rows,), dtype=torch.int32, device=self.device)
        self.buf_crow = torch.empty((max_rows,), dtype=torch.int32, device=self.device)
        self.buf_ss = torch.empty((max_rows,), dtype=torch.int32, device=self.device)
        self.buf_sp = torch.empty((max_rows,), dtype=torch.float32, device=self.device)
        self.buf_sa = torch.empty((max_rows,), dtype=torch.int32, device=self.device)
        self.cap_T = cap_T

    def get_bhist(self, num_buckets: int) -> Tensor:
        t = self._chunk_bhist.get(num_buckets)
        if t is None:
            t = torch.empty(
                (self.world_size, self.NUM_CHUNKS, num_buckets), dtype=torch.int32, device=self.device
            )
            self._chunk_bhist[num_buckets] = t
        return t


def get_1wave_pool(group: dist.ProcessGroup, H: int, topk: int, device: torch.device) -> _Symm1WavePool:
    symm_group, name = _resolve_symm_group(group)
    key = (name, H, topk)
    pool = _POOLS_1W.get(key)
    if pool is None:
        pool = _Symm1WavePool(symm_group, name, H, topk, device)
        _POOLS_1W[key] = pool
    return pool


def _pack_1w_lora_weights(
    packed_cache: Any,
    opt_epoch: int,
    w1_As: tuple[Tensor, ...],
    w3_As: tuple[Tensor, ...],
    w1_Bs: tuple[Tensor, ...],
    w3_Bs: tuple[Tensor, ...],
    w2_As: tuple[Tensor, ...],
    w2_Bs: tuple[Tensor, ...],
    inter: int,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    if getattr(packed_cache, "epoch", -1) != opt_epoch or getattr(packed_cache, "a1_cat", None) is None:
        S = len(w1_As)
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
        packed_cache.epoch = opt_epoch
    return (
        packed_cache.a1_cat,
        packed_cache.b1_cat,
        packed_cache.b1_gate,
        packed_cache.b1_up,
        packed_cache.a2_cat,
        packed_cache.b2_cat,
    )


class _Symm1WavePushScatterMoE(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_2d: Tensor,
        topk_probs: Tensor,
        topk_idx: Tensor,
        w1_base: Tensor,
        w2_base: Tensor,
        scales: Tensor,
        slot_ends: tuple[int, ...],
        pool: _Symm1WavePool,
        packed_cache: Any,
        opt_epoch: int,
        save_for_bwd: bool,
        route_cache_holder: Any,
        pre_push_state: Any,
        save_compact_px: bool,
        *lora_params: Tensor,
    ) -> Tensor:
        S = len(lora_params) // 6
        w1_As = lora_params[0:S]
        w3_As = lora_params[S : 2 * S]
        w1_Bs = lora_params[2 * S : 3 * S]
        w3_Bs = lora_params[3 * S : 4 * S]
        w2_As = lora_params[4 * S : 5 * S]
        w2_Bs = lora_params[5 * S : 6 * S]

        E_local = w1_base.shape[0]
        H = w1_base.shape[2]
        inter = w2_base.shape[2]
        R = w1_As[0].shape[1]
        T_local = x_2d.shape[0]
        device = x_2d.device
        main_s = torch.cuda.current_stream(device)

        x_c = x_2d.contiguous()
        pool.ensure_capacity(T_local)
        cap_T = pool.cap_T
        a1_cat, b1_cat, b1_gate, b1_up, a2_cat, b2_cat = _pack_1w_lora_weights(
            packed_cache, opt_epoch, w1_As, w3_As, w1_Bs, w3_Bs, w2_As, w2_Bs, inter
        )

        cached_route, send_cnt, send_tok_pre = pre_push_state
        main_s.wait_stream(pool.s_aux)
        pool.hdl_dedup.barrier()

        if cached_route is not None:
            send_tok, send_cnt, M_total, recv_cnts_list, offs_es, tab, sr, drow, crow, ss, sp = cached_route
        else:
            _gather_peer_meta_kernel[(pool.world_size,)](
                pool.ptrs_meta,
                pool.all_meta,
                WORLD=pool.world_size,
                META_STRIDE=_META_STRIDE,
                num_warps=1,
            )

            num_buckets = E_local * S
            bhist = pool.get_bhist(num_buckets)
            bhist.zero_()
            e_lo = pool.rank * E_local
            _recv_route_pass1_kernel[(pool.world_size, pool.NUM_CHUNKS)](
                pool.ptrs_ids,
                pool.all_meta,
                pool.chunk_uniq_cnts,
                bhist,
                E_LO=e_lo,
                E_LOC=E_local,
                S_SLOTS=S,
                TOPK=pool.topk,
                NUM_CHUNKS=pool.NUM_CHUNKS,
                META_STRIDE=_META_STRIDE,
                num_warps=4,
            )
            u_per_rank_ends = torch.cumsum(pool.chunk_uniq_cnts, dim=1, dtype=torch.int32)
            u_per_rank_starts = u_per_rank_ends - pool.chunk_uniq_cnts
            recv_cnts_gpu = u_per_rank_ends[:, -1].contiguous()
            rank_compact_ends = torch.cumsum(recv_cnts_gpu, dim=0, dtype=torch.int32)
            rank_compact_offs = (rank_compact_ends - recv_cnts_gpu).contiguous()

            hist_bwc = bhist.permute(2, 0, 1).contiguous()
            b_ends_flat = torch.cumsum(hist_bwc.view(-1), dim=0, dtype=torch.int32)
            b_starts = (
                (b_ends_flat - hist_bwc.view(-1))
                .view(num_buckets, pool.world_size, pool.NUM_CHUNKS)
                .permute(1, 2, 0)
                .contiguous()
            )
            offs_es = b_ends_flat.view(num_buckets, pool.world_size * pool.NUM_CHUNKS)[:, -1].contiguous()
            exp_counts = hist_bwc.sum(dim=(1, 2)).view(E_local, S).sum(dim=1).to(torch.int32)

            _recv_route_pass2_kernel[(pool.world_size, pool.NUM_CHUNKS)](
                pool.ptrs_ids,
                pool.ptrs_probs,
                pool.all_meta,
                u_per_rank_starts,
                rank_compact_offs,
                b_starts,
                pool.buf_sr,
                pool.buf_drow,
                pool.buf_crow,
                pool.buf_ss,
                pool.buf_sp,
                pool.buf_sa,
                CAP_T=cap_T,
                E_LO=e_lo,
                E_LOC=E_local,
                S_SLOTS=S,
                TOPK=pool.topk,
                NUM_CHUNKS=pool.NUM_CHUNKS,
                META_STRIDE=_META_STRIDE,
                num_warps=4,
            )
            meta_host = torch.cat([offs_es[-1:], recv_cnts_gpu]).tolist()
            M_total = int(meta_host[0])
            recv_cnts_list = [int(v) for v in meta_host[1:]]
            if M_total > 0:
                tab = build_moe_tile_table(
                    exp_counts,
                    pool.buf_sa[:M_total],
                    num_slots=S,
                    num_experts=E_local,
                    num_rows=M_total,
                    single_slot=-1,
                    bm=128,
                    ep_size=1,
                )
            else:
                tab = None

            need_keep_route = save_for_bwd or (route_cache_holder is not None and route_cache_holder.training)
            if need_keep_route:
                send_tok = send_tok_pre.clone()
                sr = pool.buf_sr[:M_total].clone()
                drow = pool.buf_drow[:M_total].clone()
                crow = pool.buf_crow[:M_total].clone()
                ss = pool.buf_ss[:M_total].clone()
                sp = pool.buf_sp[:M_total].clone()
                if not save_for_bwd and route_cache_holder is not None and route_cache_holder.training:
                    route_cache_holder._spindle_1w_route = (
                        T_local,
                        slot_ends,
                        (send_tok, send_cnt, M_total, recv_cnts_list, offs_es, tab, sr, drow, crow, ss, sp),
                    )
            else:
                send_tok = send_tok_pre
                sr = pool.buf_sr[:M_total]
                drow = pool.buf_drow[:M_total]
                crow = pool.buf_crow[:M_total]
                ss = pool.buf_ss[:M_total]
                sp = pool.buf_sp[:M_total]

        if M_total > 0:
            px = torch.empty((M_total, H), dtype=torch.bfloat16, device=device)
            _fast_local_gather_kernel[(triton.cdiv(M_total, 4),)](
                pool.sym_dedup, drow, px, M_total, R_TILE=4, H_U64=H // 4, num_warps=8
            )
            z1 = cute_tile_shrink(
                px, a1_cat.reshape(S * E_local * 2 * R, H), tab, n=2 * R, k=H, scales=scales
            )
            clamp_limit = float(
                getattr(getattr(route_cache_holder, "config", None), "activation_func_clamp_value", None) or 0.0
            )
            act, h_pre = cute_fused_base_lora_fc1_swiglu(
                px, w1_base, z1, b1_cat, tab, probs=sp, save_h=save_for_bwd, clamp_limit=clamp_limit
            )
            if save_for_bwd and save_compact_px:
                slices = [
                    pool.sym_dedup[r_i * cap_T : r_i * cap_T + rc]
                    for r_i, rc in enumerate(recv_cnts_list)
                    if rc > 0
                ]
                px_saved = torch.cat(slices, dim=0) if slices else px[:0]
                del px
            else:
                px_saved = px if save_for_bwd else None
                if not save_for_bwd:
                    del px
            z2 = cute_tile_shrink(
                act, a2_cat.reshape(S * E_local * R, inter), tab, n=R, k=inter, scales=scales
            )
            cute_fused_base_lora_gemm_scatter(
                act, w2_base, z2, b2_cat, pool.ptrs_slots, sr, ss, tab, n_out=H
            )
        else:
            px_saved = z1 = z2 = act = h_pre = None

        pool.hdl_slots.barrier()

        out_y = torch.empty((T_local, H), dtype=x_c.dtype, device=device)
        if T_local > 0:
            _bf16_consume_slots_kernel[(T_local, triton.cdiv(H, 512))](
                pool.sym_slots, out_y, T_local, TOPK=pool.topk, H_DIM=H, BLOCK=512, num_warps=4
            )

        if save_for_bwd:
            clamp_limit = float(
                getattr(getattr(route_cache_holder, "config", None), "activation_func_clamp_value", None) or 0.0
            )
            ctx.pool = pool
            ctx.meta = (S, E_local, H, inter, R, T_local, M_total, cap_T, topk_probs.dtype, save_compact_px, clamp_limit)
            ctx.route = (send_tok, send_cnt, offs_es, tab, sr, drow, crow, ss, sp)
            ctx.weights = (w1_base, w2_base, a1_cat, b1_gate, b1_up, a2_cat, b2_cat, scales)
            ctx.act = (px_saved, z1, z2, act, h_pre)
        return out_y

    @staticmethod
    def backward(ctx: Any, dy_in: Tensor) -> tuple[Any, ...]:
        pool: _Symm1WavePool = ctx.pool
        S, E_local, H, inter, R, T_local, M_total, cap_T, probs_dtype, save_compact_px, clamp_limit = ctx.meta
        send_tok, send_cnt, offs_es, tab, sr, drow, crow, ss, sp = ctx.route
        w1_base, w2_base, a1_cat, b1_gate, b1_up, a2_cat, b2_cat, scales = ctx.weights
        px_saved, z1, z2, act, h_pre = ctx.act
        device = dy_in.device
        main_s = torch.cuda.current_stream(device)

        dy_c = dy_in.to(torch.bfloat16).contiguous()
        if T_local > 0:
            ctas_peer = max(16, 128 // pool.world_size)
            _dedup_push_nvlink_kernel[(pool.world_size, ctas_peer)](
                dy_c,
                send_tok,
                send_cnt,
                pool.ptrs_dedup,
                MY_RANK=pool.rank,
                CAP_T=cap_T,
                CTAS_PER_PEER=ctas_peer,
                R_TILE=8,
                H_U64=H // 4,
                num_warps=8,
            )
        pool.hdl_dedup.barrier()

        if M_total > 0:
            dy_exp = torch.empty((M_total, H), dtype=torch.bfloat16, device=device)
            _fast_local_gather_kernel[(triton.cdiv(M_total, 4),)](
                pool.sym_dedup, drow, dy_exp, M_total, R_TILE=4, H_U64=H // 4, num_warps=8
            )
            dz2 = cute_tile_shrink(
                dy_exp, b2_cat.view(S * E_local * H, R), tab, n=R, k=H, b_major="MN", scales=scales
            )
            ev_dz2 = main_s.record_event()
            with torch.cuda.stream(pool.s_lora):
                pool.s_lora.wait_event(ev_dz2)
                dy_exp.record_stream(pool.s_lora)
                z2.record_stream(pool.s_lora)
                act.record_stream(pool.s_lora)
                dz2.record_stream(pool.s_lora)
                dB2 = torch._grouped_mm(dy_exp.t(), z2, offs=offs_es, out_dtype=torch.bfloat16).view(
                    E_local, S, H, R
                ).transpose(0, 1)
                dA2 = torch._grouped_mm(dz2.t(), act, offs=offs_es, out_dtype=torch.bfloat16).view(
                    E_local, S, R, inter
                ).transpose(0, 1)

            dact = cute_fused_base_lora_gemm(
                dy_exp, w2_base, dz2, a2_cat, tab, n_out=inter, w_base_major="MN", w_lora_major="MN"
            )
            ctx.act = None
            del dy_exp, act, z2, dz2
            dh, dprobs = fused_swiglu_bwd(dact, h_pre, probs=sp, clamp_limit=clamp_limit)
            del dact, h_pre
            ev_dp = main_s.record_event()
            with torch.cuda.stream(pool.s_aux):
                pool.s_aux.wait_event(ev_dp)
                dprobs.record_stream(pool.s_aux)
                _scatter_dprobs_kernel[(triton.cdiv(M_total, 256),)](
                    dprobs, sr, ss, pool.ptrs_dprobs, M_total, BLOCK=256, num_warps=4
                )

            dz1_g = cute_tile_shrink(
                dh,
                b1_gate.view(S * E_local * inter, R),
                tab,
                n=R,
                k=inter,
                b_major="MN",
                scales=scales,
                x_col_offset=0,
            )
            dz1_u = cute_tile_shrink(
                dh,
                b1_up.view(S * E_local * inter, R),
                tab,
                n=R,
                k=inter,
                b_major="MN",
                scales=scales,
                x_col_offset=inter,
            )
            dz1 = torch.cat([dz1_g, dz1_u], dim=1)
            del dz1_g, dz1_u
            ev_dz1 = main_s.record_event()
            with torch.cuda.stream(pool.s_lora):
                pool.s_lora.wait_event(ev_dz1)
                dh.record_stream(pool.s_lora)
                z1.record_stream(pool.s_lora)
                dz1.record_stream(pool.s_lora)
                dB1g = torch._grouped_mm(
                    dh[:, :inter].t(), z1[:, :R], offs=offs_es, out_dtype=torch.bfloat16
                ).view(E_local, S, inter, R).transpose(0, 1)
                dB1u = torch._grouped_mm(
                    dh[:, inter:].t(), z1[:, R:], offs=offs_es, out_dtype=torch.bfloat16
                ).view(E_local, S, inter, R).transpose(0, 1)
                if save_compact_px:
                    px = torch.empty((M_total, H), dtype=torch.bfloat16, device=device)
                    px_saved.record_stream(pool.s_lora)
                    crow.record_stream(pool.s_lora)
                    _fast_local_gather_kernel[(triton.cdiv(M_total, 4),)](
                        px_saved, crow, px, M_total, R_TILE=4, H_U64=H // 4, num_warps=8
                    )
                else:
                    px = px_saved
                    px.record_stream(pool.s_lora)
                dA1 = torch._grouped_mm(dz1.t(), px, offs=offs_es, out_dtype=torch.bfloat16).view(
                    E_local, S, 2 * R, H
                ).transpose(0, 1)
                del px, px_saved

            cute_fused_base_lora_gemm_scatter(
                dh,
                w1_base,
                dz1,
                a1_cat,
                pool.ptrs_slots,
                sr,
                ss,
                tab,
                n_out=H,
                w_base_major="MN",
                w_lora_major="MN",
            )
            main_s.wait_stream(pool.s_aux)
        else:
            dB2 = torch.zeros((S, E_local, H, R), dtype=torch.bfloat16, device=device)
            dA2 = torch.zeros((S, E_local, R, inter), dtype=torch.bfloat16, device=device)
            dB1g = torch.zeros((S, E_local, inter, R), dtype=torch.bfloat16, device=device)
            dB1u = torch.zeros((S, E_local, inter, R), dtype=torch.bfloat16, device=device)
            dA1 = torch.zeros((S, E_local, 2 * R, H), dtype=torch.bfloat16, device=device)

        pool.hdl_slots.barrier()

        dx_out = torch.empty((T_local, H), dtype=dy_in.dtype, device=device)
        if T_local > 0:
            _bf16_consume_slots_kernel[(T_local, triton.cdiv(H, 512))](
                pool.sym_slots, dx_out, T_local, TOPK=pool.topk, H_DIM=H, BLOCK=512, num_warps=4
            )
            d_topk_probs = pool.sym_dprobs[:T_local].to(probs_dtype).clone()
        else:
            d_topk_probs = torch.empty((0, pool.topk), dtype=probs_dtype, device=device)

        main_s.wait_stream(pool.s_lora)
        if M_total > 0:
            dA1.record_stream(main_s)
            dB1g.record_stream(main_s)
            dB1u.record_stream(main_s)
            dA2.record_stream(main_s)
            dB2.record_stream(main_s)
        d_w1_As = [dA1[s, :, :R, :].contiguous() for s in range(S)]
        d_w3_As = [dA1[s, :, R:, :].contiguous() for s in range(S)]
        d_w1_Bs = [dB1g[s].contiguous() for s in range(S)]
        d_w3_Bs = [dB1u[s].contiguous() for s in range(S)]
        d_w2_As = [dA2[s].contiguous() for s in range(S)]
        d_w2_Bs = [dB2[s].contiguous() for s in range(S)]
        ctx.act = None

        return (
            dx_out,
            d_topk_probs,
            None,
            None,
            None,
            None,
            None,
            None,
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


if _HAS_TRITON:

    @triton.jit
    def _extract_topk_from_sparse_bf16_kernel(
        Probs,
        RMap,
        OutIdx,
        OutProbs,
        T,
        E_TOTAL: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        """Extract exact (topk_idx [T, TOPK], topk_probs [T, TOPK]) from sparse [T, E] (probs, routing_map)."""
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        k = 0
        row_off = t * E_TOTAL
        out_off = t * TOPK
        for e in range(E_TOTAL):
            m = tl.load(RMap + row_off + e)
            if m != 0:
                if k < TOPK:
                    p = tl.load(Probs + row_off + e).to(tl.float32)
                    tl.store(OutIdx + out_off + k, e)
                    tl.store(OutProbs + out_off + k, p)
                    k += 1

    @triton.jit
    def _scatter_dprobs_to_sparse_bf16_kernel(
        TopkIdx,
        DProbs,
        GradSparse,
        T,
        E_TOTAL: tl.constexpr,
        TOPK: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        in_off = t * TOPK
        out_off = t * E_TOTAL
        for k in range(TOPK):
            e = tl.load(TopkIdx + in_off + k).to(tl.int64)
            dp = tl.load(DProbs + in_off + k)
            tl.store(GradSparse + out_off + e, dp)


class _ExtractTopkRoutingBF16(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, probs: Tensor, routing_map: Tensor, topk: int) -> tuple[Tensor, Tensor]:
        T, E_total = probs.shape
        device = probs.device
        out_idx = torch.zeros((T, topk), dtype=torch.int32, device=device)
        out_probs = torch.zeros((T, topk), dtype=torch.float32, device=device)
        if T > 0:
            _extract_topk_from_sparse_bf16_kernel[(T,)](
                probs.contiguous(),
                routing_map.to(torch.uint8).contiguous(),
                out_idx,
                out_probs,
                T,
                E_TOTAL=E_total,
                TOPK=topk,
                num_warps=4,
            )
        ctx.save_for_backward(out_idx)
        ctx.shape = (T, E_total)
        ctx.dtype = probs.dtype
        ctx.topk = topk
        return out_idx, out_probs

    @staticmethod
    def backward(ctx: Any, _g_idx: Tensor | None, g_probs: Tensor) -> tuple[Tensor, None, None]:
        (out_idx,) = ctx.saved_tensors
        T, E_total = ctx.shape
        grad_sparse = torch.zeros((T, E_total), dtype=ctx.dtype, device=g_probs.device)
        if T > 0:
            _scatter_dprobs_to_sparse_bf16_kernel[(T,)](
                out_idx,
                g_probs.to(ctx.dtype).contiguous(),
                grad_sparse,
                T,
                E_TOTAL=E_total,
                TOPK=ctx.topk,
                num_warps=4,
            )
        return grad_sparse, None, None


def install_symm_1wave_megakernel(
    mlp: Any,
    fc1_adapter: Any,
    fc2_adapter: Any,
    base_holder: Any,
    packed_cache: Any,
    get_opt_epoch: Any,
) -> bool:
    """Install 100% Posted-Write 1-Wave Zero-DeepEP Megakernel onto `MoELayer.forward`."""
    if not _HAS_TRITON:
        return False
    dispatcher = mlp.token_dispatcher
    ep_group = getattr(dispatcher, "ep_group", None)
    ep_size = int(getattr(dispatcher, "ep_size", 1))
    topk = int(mlp.router.topk)
    num_slots = len(fc1_adapter.adapters)

    if (
        ep_group is None
        or ep_size <= 1
        or num_slots > 4
        or mlp.config.moe_latent_size
        or mlp.config.moe_expert_capacity_factor is not None
        or mlp.config.moe_shared_expert_overlap
        or getattr(mlp, "moe_layer_recompute", False)
    ):
        return False

    patch_fast_topk_router()
    original_forward = mlp.forward
    ad1 = fc1_adapter.adapters
    ad2 = fc2_adapter.adapters

    def megakernel_forward(
        hidden_states: Tensor,
        intermediate_tensors: Any = None,
        padding_mask: Tensor | None = None,
        input_ids: Tensor | None = None,
        packed_seq_params: Any = None,
    ):
        if intermediate_tensors is not None or padding_mask is not None:
            return original_forward(
                hidden_states,
                intermediate_tensors=intermediate_tensors,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
            )

        routed_topk = _dense_route_topk(mlp.router, hidden_states)
        if routed_topk is None:
            probs_sp, rmap_sp = mlp.route(hidden_states, None, input_ids, packed_seq_params)
            topk_idx, topk_probs = _ExtractTopkRoutingBF16.apply(probs_sp, rmap_sp, topk)
        else:
            topk_probs, topk_idx = routed_topk
        orig_shape = hidden_states.shape
        H = orig_shape[-1]
        x_2d = hidden_states.reshape(-1, H)
        device = x_2d.device

        counts = fc1_adapter.token_counts_by_slot
        if counts is not None and sum(int(c) for c in counts) != x_2d.shape[0]:
            try:
                counts = fc1_adapter._local_token_counts(x_2d.shape[0])
            except Exception:
                counts = None
        if counts is None or sum(int(c) for c in counts) != x_2d.shape[0]:
            return original_forward(
                hidden_states,
                intermediate_tensors=intermediate_tensors,
                padding_mask=padding_mask,
                input_ids=input_ids,
                packed_seq_params=packed_seq_params,
            )
        ends: list[int] = []
        acc = 0
        for c in counts:
            acc += int(c)
            ends.append(acc)
        while len(ends) < num_slots:
            ends.append(acc)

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
        base = base_holder()
        pool = get_1wave_pool(ep_group, H, topk, device)
        T_local = x_2d.shape[0]
        E_local = base.w1.shape[0]
        ends_t = tuple(ends)
        x_c = x_2d.contiguous()
        pool.ensure_capacity(T_local)
        cap_T = pool.cap_T
        save_for_bwd = torch.is_grad_enabled()

        cached_route = None
        if save_for_bwd:
            cand = getattr(mlp, "_spindle_1w_route", None)
            if cand is not None and cand[0] == T_local and cand[1] == ends_t:
                mlp._spindle_1w_route = None
                cached_route = cand[2]

        main_s = torch.cuda.current_stream(device)
        ev_in = main_s.record_event()
        with torch.cuda.stream(pool.s_aux):
            pool.s_aux.wait_event(ev_in)
            x_c.record_stream(pool.s_aux)
            topk_idx.record_stream(pool.s_aux)
            topk_probs.record_stream(pool.s_aux)
            if cached_route is not None:
                send_tok_pre, send_cnt = cached_route[0], cached_route[1]
                if T_local > 0:
                    ctas_peer = max(16, 128 // pool.world_size)
                    _dedup_push_nvlink_kernel[(pool.world_size, ctas_peer)](
                        x_c,
                        send_tok_pre,
                        send_cnt,
                        pool.ptrs_dedup,
                        MY_RANK=pool.rank,
                        CAP_T=cap_T,
                        CTAS_PER_PEER=ctas_peer,
                        R_TILE=8,
                        H_U64=H // 4,
                        num_warps=8,
                    )
            else:
                meta_list = (
                    [T_local] + [int(e) for e in ends_t] + [0] * (_META_STRIDE - 1 - len(ends_t))
                )
                pool.sym_meta.copy_(
                    torch.tensor(meta_list[:_META_STRIDE], dtype=torch.int32, device=device)
                )
                if T_local > 0:
                    ids_i32 = topk_idx.detach().to(torch.int32).contiguous()
                    probs_f32 = topk_probs.detach().float().contiguous()
                    pool.sym_ids[:T_local].copy_(ids_i32)
                    pool.sym_probs[:T_local].copy_(probs_f32)
                    _local_send_count_kernel[(pool.NUM_CHUNKS,)](
                        ids_i32,
                        pool.chunk_send_cnts,
                        T_local,
                        E_LOC=E_local,
                        TOPK=pool.topk,
                        WORLD=pool.world_size,
                        NUM_CHUNKS=pool.NUM_CHUNKS,
                        num_warps=4,
                    )
                    send_ends = torch.cumsum(pool.chunk_send_cnts, dim=0, dtype=torch.int32)
                    send_starts = send_ends - pool.chunk_send_cnts
                    send_cnt = send_ends[-1].contiguous()
                    _local_send_plan_kernel[(pool.NUM_CHUNKS,)](
                        ids_i32,
                        send_starts,
                        pool.send_tok,
                        T_local,
                        CAP_T=cap_T,
                        E_LOC=E_local,
                        TOPK=pool.topk,
                        WORLD=pool.world_size,
                        NUM_CHUNKS=pool.NUM_CHUNKS,
                        num_warps=4,
                    )
                    ctas_peer = max(16, 128 // pool.world_size)
                    _dedup_push_nvlink_kernel[(pool.world_size, ctas_peer)](
                        x_c,
                        pool.send_tok,
                        send_cnt,
                        pool.ptrs_dedup,
                        MY_RANK=pool.rank,
                        CAP_T=cap_T,
                        CTAS_PER_PEER=ctas_peer,
                        R_TILE=8,
                        H_U64=H // 4,
                        num_warps=8,
                    )
                else:
                    send_cnt = torch.zeros((pool.world_size,), dtype=torch.int32, device=device)
                send_tok_pre = pool.send_tok

        # Run shared experts concurrently on main_s while dedup_push runs on pool.s_aux.
        shared_output = mlp.shared_experts_compute(hidden_states)

        save_compact_px = save_for_bwd and (
            T_local > 131072
            or getattr(mlp.config, "recompute_method", None) == "block"
            or getattr(mlp.config, "recompute_granularity", None) != "full"
        )

        all_params = (
            *[a.w1_A for a in ad1],
            *[a.w3_A for a in ad1],
            *[a.w1_B for a in ad1],
            *[a.w3_B for a in ad1],
            *[a.w2_A for a in ad2],
            *[a.w2_B for a in ad2],
        )
        routed_2d = _Symm1WavePushScatterMoE.apply(
            x_c,
            topk_probs,
            topk_idx,
            base.w1,
            base.w2,
            scales,
            ends_t,
            pool,
            packed_cache,
            get_opt_epoch(),
            save_for_bwd,
            mlp,
            (cached_route, send_cnt, send_tok_pre),
            save_compact_px,
            *all_params,
        )
        output = routed_2d.reshape(orig_shape)
        if shared_output is not None:
            output = output + shared_output
        return output, None

    mlp.forward = megakernel_forward
    return True
