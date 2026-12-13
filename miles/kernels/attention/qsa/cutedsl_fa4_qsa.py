"""SM100 2-CTA head_dim=256 QSA sparse attention built on FlashAttention-4 CuTeDSL.

Specializes ``flash_attn.cute``'s SM100 2-CTA head_dim=256 forward and backward
(dQ + dK/dV) kernels with a 1-bit-per-block QSA mask packed directly from the
indexer's token selection:

- Forward & dQ read one ``int32`` word per query row per 128-token K tile
  (32 4-token blocks = 128 tokens, row-major ``[T, ceil(max_seqlen / 128)]``),
  applying SM100 R2P masking in forward and register bit-test in dQ.
- dK/dV reads four contiguous ``int32`` words per 4-token K block per 128-token
  Q tile (``[total_k_blocks, ceil(max_seqlen / 128), 4]``).
- 100% bit-exact deterministic (zero atomics, zero semaphores) and supports
  arbitrary variable-length packed sequences via ``cu_seqlens``.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import os
import re
import tempfile
from typing import Any

import torch
from torch import Tensor

try:
    import cuda.bindings.driver as cuda
    import cutlass
    import cutlass.cute as cute
    import triton
    import triton.language as tl

    _HAS_TRITON = True
    _HAS_CUTEDSL = True
except ImportError:  # CPU-only test hosts do not ship nvidia-cutlass-dsl or triton.
    cuda = cutlass = cute = triton = tl = None  # type: ignore[assignment]
    _HAS_TRITON = False
    _HAS_CUTEDSL = False


_PATCHED_MODULES: dict[str, Any] | None = None
_PATCH_CHECKED = False
_FWD_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}
_BWD_COMPILE_CACHE: dict[tuple[Any, ...], Any] = {}
_TENSORMAP_WS_CACHE: dict[torch.device, Tensor] = {}


def _replace_once(src: str, old: str, new: str, tag: str) -> str:
    cnt = src.count(old)
    if cnt != 1:
        raise RuntimeError(f"FA4 QSA anchor '{tag}' matched {cnt} times (expected 1)")
    return src.replace(old, new, 1)


def _load_patched_module(mod_name: str, src: str) -> Any:
    digest = hashlib.sha256(src.encode()).hexdigest()[:16]
    path = os.path.join(tempfile.gettempdir(), f"{mod_name}_{digest}.py")
    if not os.path.exists(path):
        tmp_path = f"{path}.{os.getpid()}.tmp"
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(src)
        os.replace(tmp_path, path)
    spec = importlib.util.spec_from_file_location(f"{mod_name}_{digest}", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _get_patched_modules() -> dict[str, Any] | None:
    """Build and cache QSA-masked SM100 2-CTA hd=256 modules from flash_attn.cute."""
    global _PATCHED_MODULES, _PATCH_CHECKED
    if _PATCH_CHECKED:
        return _PATCHED_MODULES
    _PATCH_CHECKED = True

    if not (_HAS_TRITON and _HAS_CUTEDSL):
        return None
    try:
        from flash_attn.cute import flash_fwd_sm100 as fa4_fwd_mod
        from flash_attn.cute import interface as fa4_iface
        from flash_attn.cute import sm100_hd256_2cta_fmha_backward_dkdvkernel as fa4_dkdv_mod
        from flash_attn.cute import sm100_hd256_2cta_fmha_backward_dqkernel as fa4_dq_mod
    except Exception:
        return None

    try:
        # 1. Forward: FlashAttentionForwardSm100 (2-CTA, is_causal=True) + 1 int32 word/row/tile + R2P.
        fwd_src = inspect.getsource(fa4_fwd_mod)
        fwd_helper = """
from flash_attn.cute.mask import apply_packed_mask_chunk as _qsa_apply_packed_mask_chunk

@cute.jit
def _qsa_expand_8_to_32(b: cutlass.Uint32) -> cutlass.Uint32:
    x = (b | (b << cutlass.Uint32(12))) & cutlass.Uint32(0x000F000F)
    x = (x | (x << cutlass.Uint32(6))) & cutlass.Uint32(0x03030303)
    x = (x | (x << cutlass.Uint32(3))) & cutlass.Uint32(0x11111111)
    return x | (x << cutlass.Uint32(1)) | (x << cutlass.Uint32(2)) | (x << cutlass.Uint32(3))
"""
        fwd_src = _replace_once(
            fwd_src,
            "class FlashAttentionForwardSm100:",
            fwd_helper + "\nclass FlashAttentionForwardSm100:",
            "fwd_class",
        )
        fwd_src = _replace_once(
            fwd_src,
            "        if const_expr(mask_fn is not None):\n            mask_fn(tSrS_t2r, n_block=n_block)\n        # Masked iterations reduce over post-mask values in software.\n        if const_expr(self.use_ldred_rowmax and mask_fn is None):",
            "        if const_expr(mask_fn is not None):\n"
            "            mask_fn(tSrS_t2r, n_block=n_block)\n"
            "        if const_expr(aux_data.tensors is not None):\n"
            "            tScS_qsa = thr_tmem_load.partition_D(tScS)\n"
            "            qsa_row_local = tScS_qsa[0][0] + m_block * self.m_block_size\n"
            "            qsa_row_safe = qsa_row_local if qsa_row_local < seqlen.seqlen_q else Int32(0)\n"
            "            qsa_psel = aux_data.tensors[0]\n"
            "            qsa_word = cutlass.Uint32(qsa_psel[seqlen.offset_q + qsa_row_safe, n_block])\n"
            "            for qsa_c in cutlass.range_constexpr(4):\n"
            "                qsa_b = (qsa_word >> cutlass.Uint32(qsa_c * 8)) & cutlass.Uint32(0xFF)\n"
            "                _qsa_apply_packed_mask_chunk(tSrS_t2r, qsa_c, _qsa_expand_8_to_32(qsa_b))\n"
            "        # Masked iterations reduce over post-mask values in software.\n"
            "        if const_expr(self.use_ldred_rowmax and mask_fn is None and aux_data.tensors is None):",
            "fwd_softmax_qsa",
        )
        qsa_fwd_mod = _load_patched_module("miles_qsa_fa4_fwd_sm100", fwd_src)

        # 2. Backward dQ: BlackwellFusedMultiHeadAttentionBackwardDQKernel + psel_u32 [T, max_w].
        dq_src = inspect.getsource(fa4_dq_mod)
        dq_src = _replace_once(
            dq_src,
            "        scale_softmax: cutlass.Float32,\n        max_seqlen_q: Optional[Int32],\n        stream: cuda.CUstream,\n    ):",
            "        scale_softmax: cutlass.Float32,\n        max_seqlen_q: Optional[Int32],\n        psel_u32: cute.Tensor,\n        stream: cuda.CUstream,\n    ):",
            "dq_call_sig",
        )
        dq_src = _replace_once(
            dq_src,
            "            lse_smem_layout,\n            sum_odo_smem_layout,\n            self.tile_sched_params,\n        ).launch(",
            "            lse_smem_layout,\n            sum_odo_smem_layout,\n            self.tile_sched_params,\n            psel_u32,\n        ).launch(",
            "dq_launch_args",
        )
        dq_src, n_sub = re.subn(
            r"(        lse_smem_layout: cute\.Layout,\n"
            r"        sum_odo_smem_layout: cute\.Layout,\n"
            r"        tile_sched_params:.*?,\n)(    \):)",
            r"\1        psel_u32: cute.Tensor,\n\2",
            dq_src,
            count=1,
            flags=re.DOTALL,
        )
        if n_sub != 1:
            raise RuntimeError(f"dq_kernel_sig matched {n_sub}")
        dq_src = _replace_once(
            dq_src,
            "                        mma_s_consumer, mma_dp_consumer, ds_mma_producer = self.compute_step(\n"
            "                            (need_apply_mask, window_size_left, window_size_right),\n"
            "                            (\n"
            "                                seqlen_q,\n"
            "                                seqlen_k,\n"
            "                                scale_softmax,\n"
            "                                batch_coord,\n"
            "                                curr_block_coord[0],\n"
            "                                varlen,\n"
            "                            ),\n"
            "                            (tStS, tScS_iter, tdPtdP, tdPcdP_iter, sLSE, sSum_OdO),",
            "                        qsa_q_base = cuseqlen_q if cutlass.const_expr(cum_seqlen_q is not None) else batch_coord * seqlen_q\n"
            "                        mma_s_consumer, mma_dp_consumer, ds_mma_producer = self.compute_step(\n"
            "                            (need_apply_mask, window_size_left, window_size_right),\n"
            "                            (\n"
            "                                seqlen_q,\n"
            "                                seqlen_k,\n"
            "                                scale_softmax,\n"
            "                                batch_coord,\n"
            "                                curr_block_coord[0],\n"
            "                                varlen,\n"
            "                                qsa_q_base,\n"
            "                            ),\n"
            "                            (tStS, tScS_iter, tdPtdP, tdPcdP_iter, sLSE, sSum_OdO, psel_u32),",
            "dq_call_compute_step",
        )
        dq_src = _replace_once(
            dq_src,
            "        seqlen_q, seqlen_k, scale_softmax, batch_coord, block_m_idx, varlen = value_args\n        tStS, tScS, tdPtdP, tdPcdP, sLSE, sSum_OdO = tensor_args",
            "        seqlen_q, seqlen_k, scale_softmax, batch_coord, block_m_idx, varlen, qsa_q_base = value_args\n        tStS, tScS, tdPtdP, tdPcdP, sLSE, sSum_OdO, psel_u32 = tensor_args",
            "dq_unpack_compute_step",
        )
        dq_src = _replace_once(
            dq_src,
            "                window_size_left,\n                window_size_right,\n            )\n\n        log2_e = cutlass.Float32(math.log2(math.e))",
            "                window_size_left,\n"
            "                window_size_right,\n"
            "            )\n"
            "        qsa_q_local = cute.get(tTMEM_LOADcS[0], mode=[0])\n"
            "        qsa_q_safe = qsa_q_local if qsa_q_local < seqlen_q else Int32(0)\n"
            "        qsa_word = psel_u32[qsa_q_base + qsa_q_safe, step]\n"
            "        for qsa_k in cutlass.range(cute.size(tTMEM_LOADrS), unroll_full=True):\n"
            "            qsa_col = cute.get(tTMEM_LOADcS[qsa_k], mode=[1]) & Int32(127)\n"
            "            if ((qsa_word >> (qsa_col >> Int32(2))) & Int32(1)) == Int32(0):\n"
            "                tTMEM_LOADrS[qsa_k] = -cutlass.Float32.inf\n\n"
            "        log2_e = cutlass.Float32(math.log2(math.e))",
            "dq_apply_qsa_mask",
        )
        qsa_dq_mod = _load_patched_module("miles_qsa_fa4_hd256_dq", dq_src)

        # 3. Backward dK/dV: BlackwellFusedMultiHeadAttentionBackwardDKDVKernel + psel_T_u32 [total_kb, max_w, 4].
        dk_src = inspect.getsource(fa4_dkdv_mod)
        dk_src, n_sub = re.subn(
            r"(        scale_softmax: cutlass\.Float32,\n"
            r"        max_seqlen_k:.*?\n)(        stream: cuda\.CUstream.*?\n    \):)",
            r"\1        psel_T_u32: cute.Tensor,\n        cu_k_blocks: cute.Tensor,\n\2",
            dk_src,
            count=1,
            flags=re.DOTALL,
        )
        if n_sub != 1:
            raise RuntimeError(f"dk_call_sig matched {n_sub}")
        dk_src = _replace_once(
            dk_src,
            "            sdK_epi_layout,\n            sdV_epi_layout,\n            self.tile_sched_params,\n        ).launch(",
            "            sdK_epi_layout,\n            sdV_epi_layout,\n            self.tile_sched_params,\n            psel_T_u32,\n            cu_k_blocks,\n        ).launch(",
            "dk_launch_args",
        )
        dk_src, n_sub = re.subn(
            r"(        sdK_epi_layout: cute\.ComposedLayout,\n"
            r"        sdV_epi_layout: cute\.ComposedLayout,\n"
            r"        tile_sched_params:.*?,\n)(    \):)",
            r"\1        psel_T_u32: cute.Tensor,\n        cu_k_blocks: cute.Tensor,\n\2",
            dk_src,
            count=1,
            flags=re.DOTALL,
        )
        if n_sub != 1:
            raise RuntimeError(f"dk_kernel_sig matched {n_sub}")
        dk_src = _replace_once(
            dk_src,
            "                    sdK_epi_layout,\n                    sdV_epi_layout,\n                )\n\n                cute.arch.barrier(\n                    barrier_id=self.epilogue_sync_bar_id,",
            "                    sdK_epi_layout,\n                    sdV_epi_layout,\n                    psel_T_u32,\n                    cu_k_blocks,\n                )\n\n                cute.arch.barrier(\n                    barrier_id=self.epilogue_sync_bar_id,",
            "dk_call_compute",
        )
        dk_src = _replace_once(
            dk_src,
            "        sdK_epi_layout: cute.ComposedLayout,\n        sdV_epi_layout: cute.ComposedLayout,\n    ):",
            "        sdK_epi_layout: cute.ComposedLayout,\n        sdV_epi_layout: cute.ComposedLayout,\n        psel_T_u32: cute.Tensor,\n        cu_k_blocks: cute.Tensor,\n    ):",
            "dk_compute_sig",
        )
        dk_src = _replace_once(
            dk_src,
            "        Q, K, _, _ = problem_shape\n        _, blk_coord_k, _, _ = blk_coord",
            "        Q, K, _, _ = problem_shape\n        _, blk_coord_k, _, (_, blk_coord_b) = blk_coord\n        qsa_k_blk_base = cu_k_blocks[blk_coord_b]",
            "dk_blk_coord_b",
        )
        dk_src = _replace_once(
            dk_src,
            "            # Compute P = softmax(S, LSE)\n            cute.copy(tiled_t2r, tTR_tST, tTR_rST)\n\n            if is_masked_tile:",
            "            # Compute P = softmax(S, LSE)\n"
            "            cute.copy(tiled_t2r, tTR_tST, tTR_rST)\n\n"
            "            qsa_k_local = cute.get(tTR_cST[0], mode=[0]) + blk_coord_k * self.tile_shape_K\n"
            "            qsa_k_safe = qsa_k_local if qsa_k_local < K else Int32(0)\n"
            "            qsa_k_blk = qsa_k_blk_base + (qsa_k_safe >> Int32(2))\n"
            "            qsa_w0 = psel_T_u32[qsa_k_blk, iter_index, Int32(0)]\n"
            "            qsa_w1 = psel_T_u32[qsa_k_blk, iter_index, Int32(1)]\n"
            "            qsa_w2 = psel_T_u32[qsa_k_blk, iter_index, Int32(2)]\n"
            "            qsa_w3 = psel_T_u32[qsa_k_blk, iter_index, Int32(3)]\n"
            "            for qsa_i in cutlass.range(cute.size(tTR_rST), unroll_full=True):\n"
            "                qsa_qs = cute.get(tTR_cST[qsa_i], mode=[1])\n"
            "                qsa_qw = qsa_qs >> Int32(5)\n"
            "                qsa_qb = qsa_qs & Int32(31)\n"
            "                qsa_ww = qsa_w0 if qsa_qw == Int32(0) else (qsa_w1 if qsa_qw == Int32(1) else (qsa_w2 if qsa_qw == Int32(2) else qsa_w3))\n"
            "                if ((qsa_ww >> qsa_qb) & Int32(1)) == Int32(0):\n"
            "                    tTR_rST[qsa_i] = -cutlass.Float32.inf\n\n"
            "            if is_masked_tile:",
            "dk_mask_rST",
        )
        dk_src = _replace_once(
            dk_src,
            "            # For causal, force dS to zero at masked (q,k) so dK/dV accumulation is correct\n            if cutlass.const_expr(self.is_causal):",
            "            for qsa_i in cutlass.range(cute.size(tTR_rdPT), unroll_full=True):\n"
            "                qsa_qs = cute.get(tTR_cdPT[qsa_i], mode=[1])\n"
            "                qsa_qw = qsa_qs >> Int32(5)\n"
            "                qsa_qb = qsa_qs & Int32(31)\n"
            "                qsa_ww = qsa_w0 if qsa_qw == Int32(0) else (qsa_w1 if qsa_qw == Int32(1) else (qsa_w2 if qsa_qw == Int32(2) else qsa_w3))\n"
            "                if ((qsa_ww >> qsa_qb) & Int32(1)) == Int32(0):\n"
            "                    tTR_rdPT[qsa_i] = cutlass.Float32(0.0)\n"
            "            # For causal, force dS to zero at masked (q,k) so dK/dV accumulation is correct\n"
            "            if cutlass.const_expr(self.is_causal):",
            "dk_mask_rdPT",
        )
        qsa_dkdv_mod = _load_patched_module("miles_qsa_fa4_hd256_dkdv", dk_src)

        _PATCHED_MODULES = {
            "fwd": qsa_fwd_mod,
            "dq": qsa_dq_mod,
            "dkdv": qsa_dkdv_mod,
            "iface": fa4_iface,
        }
    except Exception:
        _PATCHED_MODULES = None
    return _PATCHED_MODULES


def is_fa4_qsa_supported(
    head_dim: int,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> bool:
    """Return True if SM100 2-CTA hd=256 QSA kernels are available for this shape."""
    if head_dim != 256 or block_size != 4 or dtype != torch.bfloat16 or device.type != "cuda":
        return False
    major, _ = torch.cuda.get_device_capability(device)
    if major not in (10, 11):
        return False
    return _get_patched_modules() is not None


if _HAS_TRITON:

    @triton.jit
    def _pack_psel_rowmajor_kernel(
        SEL_IDX,
        SEQ_START,
        PSEL,
        stride_sel_t,
        stride_ps_t,
        K_BLKS,
        MAX_W,
        BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0)
        s0 = tl.load(SEQ_START + t)
        row_ptr = PSEL + t * stride_ps_t
        for start in range(0, K_BLKS, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            m = offs < K_BLKS
            idx = tl.load(SEL_IDX + t * stride_sel_t + offs * BLK, mask=m, other=-1)
            valid = m & (idx >= 0)
            local_blk = (idx - s0) >> 2
            w_idx = local_blk >> 5
            bit_k = local_blk & 31
            tl.atomic_or(row_ptr + w_idx, (1 << bit_k).to(tl.int32), mask=valid & (w_idx < MAX_W))

    @triton.jit
    def _transpose_psel_rowmajor_kernel(
        PSEL,
        CU_Q,
        CU_KB,
        PSEL_T,
        stride_ps_t,
        stride_pt_b,
        stride_pt_q,
    ):
        kw = tl.program_id(0)
        qt = tl.program_id(1)
        b = tl.program_id(2)
        if kw > qt:
            return
        q_start = tl.load(CU_Q + b)
        q_end = tl.load(CU_Q + b + 1)
        kb_start = tl.load(CU_KB + b)
        kb_end = tl.load(CU_KB + b + 1)
        seq_len = q_end - q_start
        n_kb = kb_end - kb_start
        if qt * 128 >= seq_len or kw * 32 >= n_kb:
            return

        offs_32 = tl.arange(0, 32)
        kb_valid = (kw * 32 + offs_32) < n_kb
        g_kb = kb_start + kw * 32 + offs_32

        for sub in tl.static_range(4):
            q_loc = qt * 128 + sub * 32 + offs_32
            q_in = q_loc < seq_len
            w_q = tl.load(PSEL + (q_start + q_loc) * stride_ps_t + kw, mask=q_in, other=0)
            bits = (w_q[:, None] >> offs_32[None, :]) & 1
            w_k = tl.sum(bits << offs_32[:, None], axis=0).to(tl.int32)
            tl.store(PSEL_T + g_kb * stride_pt_b + qt * stride_pt_q + sub, w_k, mask=kb_valid)

    @triton.jit
    def _pack_local_blocks_rowmajor_kernel(
        BLK_IDX,
        BLK_BASE,
        POS,
        PSEL,
        stride_bi_t,
        stride_ps_t,
        K_BLKS,
        MAX_W,
        BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        t = tl.program_id(0)
        bb = tl.load(BLK_BASE + t)
        pos = tl.load(POS + t)
        row_ptr = PSEL + t * stride_ps_t
        for start in range(0, K_BLKS, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            m = offs < K_BLKS
            g_blk = tl.load(BLK_IDX + t * stride_bi_t + offs, mask=m, other=-1)
            valid = m & (g_blk >= 0)
            local_blk = g_blk - bb
            w_idx = local_blk >> 5
            bit_k = local_blk & 31
            tl.atomic_or(
                row_ptr + w_idx,
                (1 << bit_k).to(tl.int32),
                mask=valid & (local_blk >= 0) & (w_idx < MAX_W),
            )
        # Include the current partial block whenever (pos + 1) % BLK != 0, matching Qwen38NextAttention.
        if (pos + 1) % BLK != 0:
            tail_blk = pos >> 2
            tw = tail_blk >> 5
            if tw < MAX_W:
                tl.atomic_or(row_ptr + tw, (1 << (tail_blk & 31)).to(tl.int32))

    @triton.jit
    def _expand_blocks_to_padded_tokens_kernel(
        BLK_IDX,
        BLK_BASE,
        TOK_BASE,
        POS,
        OUT_TOK,
        stride_bi_t,
        stride_out_t,
        K_BLKS,
        K_PAD,
        BLK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Expand [T, K_BLKS] compressed block ids + current partial tail into [T, K_PAD] token ids."""
        t = tl.program_id(0).to(tl.int64)
        bb = tl.load(BLK_BASE + t)
        tb = tl.load(TOK_BASE + t)
        pos = tl.load(POS + t)
        max_tok = tb + pos
        out_row = OUT_TOK + t * stride_out_t
        r_blk = tl.arange(0, BLK)
        for start in range(0, K_BLKS, BLOCK_K):
            offs = start + tl.arange(0, BLOCK_K)
            m = offs < K_BLKS
            g_blk = tl.load(BLK_IDX + t * stride_bi_t + offs, mask=m, other=-1)
            valid = m & (g_blk >= 0)
            toks = tb + (g_blk - bb)[:, None] * BLK + r_blk[None, :]
            tok_ok = valid[:, None] & (toks >= tb) & (toks <= max_tok)
            dst_cols = offs[:, None] * BLK + r_blk[None, :]
            tl.store(out_row + dst_cols, tl.where(tok_ok, toks, -1).to(tl.int32), mask=m[:, None])
        # Append current partial block tokens at [K_BLKS * BLK .. K_BLKS * BLK + BLK)
        tail_pos = ((pos + 1) // BLK) * BLK + r_blk
        tail_tok = tb + tail_pos
        tail_ok = tail_pos <= pos
        base_tail = K_BLKS * BLK
        tl.store(out_row + base_tail + r_blk, tl.where(tail_ok, tail_tok, -1).to(tl.int32))
        # Pad remaining slots up to K_PAD with -1
        pad_start = base_tail + BLK
        p_offs = pad_start + tl.arange(0, 128)
        pm = p_offs < K_PAD
        tl.store(out_row + p_offs, tl.full((128,), -1, dtype=tl.int32), mask=pm)


def fast_qsa_indexer_gather_indices(
    indexer: Any,
    hidden_states_2d: Tensor,
    positions: Tensor,
    rotary_pos_emb: Tensor,
    cu_seqlens: Tensor,
    block_size: int = 4,
    chunk_size: int = 4096,
) -> Tensor:
    """Chunked Triton indexer -> padded token gather indices ``[1, T, K_pad]`` int32 for FA4 Sparse MLA.

    Used for long contexts (``max_seqlen > 81920``, e.g. 128k/256k) where ``O(T * topk)``
    FA4 Sparse MLA beats ``O(T^2)`` dense-tile bit-packed QSA by 2.4x+ and avoids multi-GB bitmasks.
    """
    import math

    from miles.kernels.attention.dsa.topk import SCORE_ROW_ALIGN, canonical_dsa_topk
    from miles.kernels.attention.dsa.triton.indexer_fwd import indexer_fwd
    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import PackedBlockLayout

    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    device = hidden_states_2d.device
    layout = PackedBlockLayout(cu_i32, positions, block_size) if cu_i32.numel() > 2 else None
    q, block_k = indexer.project_qk(hidden_states_2d, positions, rotary_pos_emb, layout=layout)
    q_c = q.contiguous()
    bk_c = block_k.contiguous()
    T, heads, dim = q_c.shape
    nb = bk_c.shape[0]
    k = min(indexer.block_topk, nb)

    if layout is None:
        blk_base = torch.zeros(T, dtype=torch.int32, device=device)
        tok_base = torch.zeros(T, dtype=torch.int32, device=device)
    else:
        blk_base = layout.token_block_start.to(torch.int32).contiguous()
        tok_base = layout.token_start.to(torch.int32).contiguous()
    pos_i32 = positions.to(torch.int32).contiguous()
    ks_all = blk_base
    ke_all = (blk_base + (pos_i32 + 1) // block_size).to(torch.int32).contiguous()

    nb_pad = ((nb + SCORE_ROW_ALIGN - 1) // SCORE_ROW_ALIGN) * SCORE_ROW_ALIGN
    slab = min(chunk_size, T)
    block_idx = torch.empty((T, k), dtype=torch.int32, device=device)
    w_buf = torch.full((slab, heads), 1.0 / math.sqrt(dim), dtype=torch.float32, device=device)
    logits_buf = torch.empty((slab, nb_pad), dtype=torch.float32, device=device)
    block_rows = max(128, heads)
    for start in range(0, T, slab):
        end = min(start + slab, T)
        m = end - start
        ks = ks_all[start:end].contiguous()
        ke = ke_all[start:end].contiguous()
        l_sl = logits_buf[:m]
        indexer_fwd(
            q_c[start:end].contiguous(),
            bk_c,
            w_buf[:m],
            ks,
            ke,
            l_sl[:, :nb],
            clean_logits=False,
            block_rows=block_rows,
            block_n=128,
            num_warps=4,
            num_stages=2,
        )
        block_idx[start:end] = canonical_dsa_topk(l_sl, k, ks, ke)
    del logits_buf, w_buf, q_c, bk_c

    raw_k = k * block_size + block_size
    k_pad = ((raw_k + 127) // 128) * 128
    out_tok = torch.empty((1, T, k_pad), dtype=torch.int32, device=device)
    _expand_blocks_to_padded_tokens_kernel[(T,)](
        block_idx,
        blk_base,
        tok_base,
        pos_i32,
        out_tok[0],
        block_idx.stride(0),
        out_tok.stride(1),
        k,
        k_pad,
        BLK=block_size,
        BLOCK_K=128,
        num_warps=4,
    )
    return out_tok


def qsa_fa4_sparse_mla_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    idx_pad: Tensor,
    softmax_scale: float,
) -> Tensor:
    """Exact ``O(T * topk)`` QSA via SM100 FA4 ``gather_kv_indices`` with ``[K | V]`` 512-dim embedding.

    Supports any ``Hkv >= 1`` (``Hkv=2`` for TP=1, ``Hkv=1`` for TP=2) with ``D=256``.
    Runs one KV group at a time to cap peak workspace at ~26 GiB even at 256k context.
    """
    from flash_attn.cute import interface as fa4

    T, Hq, D = q.shape
    Hkv = k.shape[1]
    G = Hq // Hkv
    det = torch.are_deterministic_algorithms_enabled()
    outs: list[Tensor] = []
    for g in range(Hkv):
        q_g = q[:, g * G : (g + 1) * G, :]
        k_g = k[:, g : g + 1, :]
        v_g = v[:, g : g + 1, :]
        qv_g = torch.cat([q_g, torch.zeros_like(q_g)], dim=-1).unsqueeze(0).contiguous()
        kv_g = torch.cat([k_g, v_g], dim=-1).unsqueeze(0).contiguous()
        o_512, _ = fa4.flash_attn_func(
            None,
            None,
            kv_g,
            qv=qv_g,
            gather_kv_indices=idx_pad,
            softmax_scale=softmax_scale,
            deterministic=det,
            gather_bwd_recompute_p=True,
        )
        outs.append(o_512[0, :, :, D : 2 * D])
    return outs[0].contiguous() if Hkv == 1 else torch.cat(outs, dim=1).contiguous()


def fast_qsa_indexer_bitmask(
    indexer: Any,
    hidden_states_2d: Tensor,
    positions: Tensor,
    rotary_pos_emb: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    block_size: int = 4,
    chunk_size: int = 8192,
) -> tuple[Tensor, Tensor]:
    """Fused chunked Triton indexer + canonical topk -> ``(psel_u32 [T, max_w], cu_k_blocks [B+1])``.

    Avoids the ``[T, NB, H]`` FP32 einsum (38.8 GB at 64k ctx) and the ``[T, NB]``
    uint8 bitmap by running ``miles.kernels.attention.dsa.triton.indexer_fwd`` and
    ``canonical_dsa_topk`` in 8192-query slabs (< 0.9 GB peak) and packing directly
    into the 32-bit block bitmask.
    """
    import math

    from miles.kernels.attention.dsa.topk import SCORE_ROW_ALIGN, canonical_dsa_topk
    from miles.kernels.attention.dsa.triton.indexer_fwd import indexer_fwd
    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import PackedBlockLayout

    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    device = hidden_states_2d.device
    layout = PackedBlockLayout(cu_i32, positions, block_size) if cu_i32.numel() > 2 else None
    q, block_k = indexer.project_qk(hidden_states_2d, positions, rotary_pos_emb, layout=layout)
    q_c = q.contiguous()
    bk_c = block_k.contiguous()
    T, heads, dim = q_c.shape
    nb = bk_c.shape[0]
    k = min(indexer.block_topk, nb)

    if layout is None:
        blk_base = torch.zeros(T, dtype=torch.int32, device=device)
    else:
        blk_base = layout.token_block_start.to(torch.int32).contiguous()
    pos_i32 = positions.to(torch.int32).contiguous()
    ks_all = blk_base
    ke_all = (blk_base + (pos_i32 + 1) // block_size).to(torch.int32).contiguous()

    use_triton_indexer = _HAS_TRITON and heads > 0 and (heads & (heads - 1)) == 0 and dim >= 16 and (dim & (dim - 1)) == 0
    nb_pad = ((nb + SCORE_ROW_ALIGN - 1) // SCORE_ROW_ALIGN) * SCORE_ROW_ALIGN
    slab = min(chunk_size, T)
    block_idx = torch.empty((T, k), dtype=torch.int32, device=device)
    if use_triton_indexer:
        w_buf = torch.full((slab, heads), 1.0 / math.sqrt(dim), dtype=torch.float32, device=device)
        logits_buf = torch.empty((slab, nb_pad), dtype=torch.float32, device=device)
        block_rows = max(128, heads)
        for start in range(0, T, slab):
            end = min(start + slab, T)
            m = end - start
            ks = ks_all[start:end].contiguous()
            ke = ke_all[start:end].contiguous()
            l_sl = logits_buf[:m]
            indexer_fwd(
                q_c[start:end].contiguous(),
                bk_c,
                w_buf[:m],
                ks,
                ke,
                l_sl[:, :nb],
                clean_logits=False,
                block_rows=block_rows,
                block_n=128,
                num_warps=4,
                num_stages=2,
            )
            block_idx[start:end] = canonical_dsa_topk(l_sl, k, ks, ke)
    else:
        cols = torch.arange(nb, dtype=torch.int32, device=device).unsqueeze(0)
        inv_sqrt_d = 1.0 / math.sqrt(dim)
        bk_f = bk_c.float()
        for start in range(0, T, slab):
            end = min(start + slab, T)
            scores = torch.einsum("mhd,nd->mnh", q_c[start:end].float(), bk_f)
            logits = torch.relu(scores).sum(dim=-1) * inv_sqrt_d
            valid = (cols >= ks_all[start:end].unsqueeze(1)) & (cols < ke_all[start:end].unsqueeze(1))
            logits = logits.masked_fill(~valid, float("-inf"))
            bs, bi = torch.topk(logits, k, dim=-1)
            block_idx[start:end] = bi.to(torch.int32).masked_fill(bs == float("-inf"), -1)

    max_w = max((max_seqlen + 127) // 128, 1)
    psel = torch.zeros((T, max_w), dtype=torch.int32, device=device)
    _pack_local_blocks_rowmajor_kernel[(T,)](
        block_idx,
        blk_base,
        pos_i32,
        psel,
        block_idx.stride(0),
        psel.stride(0),
        k,
        max_w,
        BLK=block_size,
        BLOCK_K=256,
        num_warps=4,
    )
    lens = cu_i32[1:] - cu_i32[:-1]
    kb_lens = (lens + block_size - 1) // block_size
    cu_kb = torch.zeros_like(cu_i32)
    cu_kb[1:] = torch.cumsum(kb_lens, dim=0)
    return psel, cu_kb


def pack_qsa_selection_bitmask(
    selection: Tensor,
    seq_start: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    block_size: int = 4,
) -> tuple[Tensor, Tensor]:
    """Pack ``selection [T, K]`` token indices into row-major ``psel_u32 [T, max_w]`` and ``cu_k_blocks [B+1]``."""
    T, k_sel = selection.shape
    device = selection.device
    max_w = max((max_seqlen + 127) // 128, 1)
    psel = torch.zeros((T, max_w), dtype=torch.int32, device=device)
    k_blks = (k_sel + block_size - 1) // block_size
    sel_c = selection.contiguous()
    ss_c = seq_start.to(torch.int32).contiguous()
    _pack_psel_rowmajor_kernel[(T,)](
        sel_c,
        ss_c,
        psel,
        sel_c.stride(0),
        psel.stride(0),
        k_blks,
        max_w,
        BLK=block_size,
        BLOCK_K=256,
        num_warps=4,
    )
    cu_i32 = cu_seqlens.to(torch.int32).contiguous()
    lens = cu_i32[1:] - cu_i32[:-1]
    kb_lens = (lens + block_size - 1) // block_size
    cu_kb = torch.zeros_like(cu_i32)
    cu_kb[1:] = torch.cumsum(kb_lens, dim=0)
    return psel, cu_kb


def transpose_qsa_bitmask(
    psel_u32: Tensor,
    cu_seqlens: Tensor,
    cu_k_blocks: Tensor,
    max_seqlen: int,
) -> Tensor:
    """Transpose ``psel_u32 [T, max_w]`` -> ``psel_T_u32 [total_kb, max_w, 4]`` for dK/dV."""
    device = psel_u32.device
    max_w = psel_u32.shape[1]
    total_kb = max(int(cu_k_blocks[-1].item()), 1)
    n_seqs = cu_seqlens.numel() - 1
    psel_T = torch.zeros((total_kb, max_w, 4), dtype=torch.int32, device=device)
    _transpose_psel_rowmajor_kernel[(max_w, max_w, n_seqs)](
        psel_u32,
        cu_seqlens,
        cu_k_blocks,
        psel_T,
        psel_u32.stride(0),
        psel_T.stride(0),
        psel_T.stride(1),
        num_warps=4,
    )
    return psel_T


def qsa_fa4_2cta_fwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    psel_u32: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor]:
    """Run SM100 2-CTA hd=256 QSA forward. Returns ``(out [T, Hq, D], lse [Hq, T])``."""
    # GPU-only flash_attn.cute imports live here so CPU test hosts stay importable.
    from flash_attn.cute.utils import AuxData
    from quack.compile_utils import make_fake_tensor as fake_tensor

    mods = _get_patched_modules()
    assert mods is not None, "SM100 FA4 QSA modules unavailable"

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    cu_c = cu_seqlens.to(torch.int32).contiguous()
    psel_c = psel_u32.contiguous()
    T, Hq, D = qc.shape
    Hkv = kc.shape[1]
    device = qc.device

    out = torch.empty_like(qc)
    lse = torch.empty((Hq, T), dtype=torch.float32, device=device)

    tm_ws = _TENSORMAP_WS_CACHE.get(device)
    if tm_ws is None:
        num_sms = torch.cuda.get_device_properties(device).multi_processor_count
        tm_ws = torch.empty((max(num_sms * 4, 2048), 16), dtype=torch.int64, device=device)
        _TENSORMAP_WS_CACHE[device] = tm_ws

    key = (qc.dtype, Hq, Hkv, D)
    compiled = _FWD_COMPILE_CACHE.get(key)
    if compiled is None:
        fwd_obj = mods["fwd"].FlashAttentionForwardSm100(
            head_dim=D,
            head_dim_v=D,
            qhead_per_kvhead=Hq // Hkv,
            is_causal=True,
            is_local=False,
            pack_gqa=False,
            m_block_size=128,
            n_block_size=128,
            q_stage=1,
            is_varlen_q=True,
            is_static_persistent=True,
            use_2cta_instrs=True,
            use_clc_scheduler=False,
            has_aux_tensors=True,
        )
        dt = cutlass.BFloat16
        sym_t, sym_b1, sym_w, sym_ws = cute.sym_int(), cute.sym_int(), cute.sym_int(), cute.sym_int()
        compiled = cute.compile(
            fwd_obj,
            fake_tensor(dt, (sym_t, Hq, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hq, D), divisibility=8),
            fake_tensor(cutlass.Float32, (Hq, sym_t), divisibility=1),
            cutlass.Float32(scale),
            fake_tensor(cutlass.Int32, (sym_b1,), divisibility=1),
            fake_tensor(cutlass.Int32, (sym_b1,), divisibility=1),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            AuxData(tensors=[fake_tensor(cutlass.Int32, (sym_t, sym_w), divisibility=1)]),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            cutlass.Int32(max_seqlen),
            fake_tensor(cutlass.Int64, (sym_ws, 16), divisibility=16),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _FWD_COMPILE_CACHE[key] = compiled

    compiled(
        qc,
        kc,
        vc,
        out,
        lse,
        float(scale),
        cu_c,
        cu_c,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        AuxData(tensors=[psel_c]),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        int(max_seqlen),
        tm_ws,
    )
    return out, lse


def qsa_fa4_2cta_bwd(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    lse: Tensor,
    cu_seqlens: Tensor,
    psel_u32: Tensor,
    psel_T_u32: Tensor,
    cu_k_blocks: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run SM100 2-CTA hd=256 deterministic QSA backward. Returns ``(dq, dk, dv)``."""
    # GPU-only flash_attn.cute imports live here so CPU test hosts stay importable.
    from flash_attn.cute.cute_dsl_utils import assume_tensor_aligned
    from flash_attn.cute.utils import as_bshkrd_tensor, as_shhb_tensor
    from quack.compile_utils import make_fake_tensor as fake_tensor

    mods = _get_patched_modules()
    assert mods is not None, "SM100 FA4 QSA modules unavailable"

    qc, kc, vc = q.contiguous(), k.contiguous(), v.contiguous()
    oc, doc = o.contiguous(), do.contiguous().to(qc.dtype)
    lse_c = lse.contiguous()
    cu_c = cu_seqlens.to(torch.int32).contiguous()
    psel_c = psel_u32.contiguous()
    psel_T_c = psel_T_u32.contiguous()
    cu_kb_c = cu_k_blocks.to(torch.int32).contiguous()

    T, Hq, D = qc.shape
    Hkv = kc.shape[1]
    H_r = Hq // Hkv
    device = qc.device

    m_blk = 128
    total_q_padded = ((T + cu_c.shape[0] * m_blk - 1) // m_blk) * m_blk
    dpsum = torch.empty((Hq, total_q_padded), dtype=torch.float32, device=device)
    lse_log2 = torch.empty((Hq, total_q_padded), dtype=torch.float32, device=device)
    mods["iface"]._bwd_preprocess(
        oc,
        doc,
        dpsum,
        lse_c,
        lse_log2,
        None,
        cu_c,
        None,
        None,
        cutlass.BFloat16,
        D,
        D,
        m_blk,
        fake_mode=False,
    )

    dq = torch.empty_like(qc)
    dk = torch.empty_like(kc)
    dv = torch.empty_like(vc)

    key = (qc.dtype, Hq, Hkv, D)
    compiled = _BWD_COMPILE_CACHE.get(key)
    if compiled is None:
        dq_k = mods["dq"].BlackwellFusedMultiHeadAttentionBackwardDQKernel(
            cutlass.Float32,
            (128, 128, 256),
            True,
            None,
            None,
            False,
            False,
            use_clc_scheduler=False,
        )
        dk_k = mods["dkdv"].BlackwellFusedMultiHeadAttentionBackwardDKDVKernel(
            cutlass.Float32,
            (128, 64, 256),
            True,
            None,
            None,
            use_clc_scheduler=False,
        )

        @cute.jit
        def _bwd_launcher(
            Q: cute.Tensor,
            K: cute.Tensor,
            V: cute.Tensor,
            dO: cute.Tensor,
            lse_l2: cute.Tensor,
            dp_s: cute.Tensor,
            dQ: cute.Tensor,
            dK: cute.Tensor,
            dV: cute.Tensor,
            scale_s: cutlass.Float32,
            cu_q: cute.Tensor,
            cu_k: cute.Tensor,
            psel: cute.Tensor,
            psel_T: cute.Tensor,
            cu_kb: cute.Tensor,
            stream: cuda.CUstream = None,
        ):
            b = cu_q.shape[0] - 1
            Q, K, V, dQ, dK, dV, dO = [assume_tensor_aligned(t) for t in (Q, K, V, dQ, dK, dV, dO)]
            Q5 = as_bshkrd_tensor(Q, Hkv, H_r, True)
            K5 = as_bshkrd_tensor(K, Hkv, 1, True)
            V5 = as_bshkrd_tensor(V, Hkv, 1, True)
            dQ5 = as_bshkrd_tensor(dQ, Hkv, H_r, True)
            dK5 = as_bshkrd_tensor(dK, Hkv, 1, True)
            dV5 = as_bshkrd_tensor(dV, Hkv, 1, True)
            dO5 = as_bshkrd_tensor(dO, Hkv, H_r, True)
            sLSE = as_shhb_tensor(lse_l2, Hkv, H_r, b, True)
            sDP = as_shhb_tensor(dp_s, Hkv, H_r, b, True)
            dq_k(Q5, K5, V5, dQ5, dO5, sLSE, sDP, cu_q, cu_k, None, None, scale_s, None, psel, stream)
            dk_k(Q5, K5, V5, dK5, dV5, dO5, sLSE, sDP, cu_q, cu_k, None, None, scale_s, None, psel_T, cu_kb, stream)

        dt = cutlass.BFloat16
        sym_t, sym_b1, sym_lse, sym_w, sym_kb = (
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
            cute.sym_int(),
        )
        compiled = cute.compile(
            _bwd_launcher,
            fake_tensor(dt, (sym_t, Hq, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hq, D), divisibility=8),
            fake_tensor(cutlass.Float32, (Hq, sym_lse), divisibility=4),
            fake_tensor(cutlass.Float32, (Hq, sym_lse), divisibility=4),
            fake_tensor(dt, (sym_t, Hq, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            fake_tensor(dt, (sym_t, Hkv, D), divisibility=8),
            cutlass.Float32(scale),
            fake_tensor(cutlass.Int32, (sym_b1,), divisibility=1),
            fake_tensor(cutlass.Int32, (sym_b1,), divisibility=1),
            fake_tensor(cutlass.Int32, (sym_t, sym_w), divisibility=1),
            fake_tensor(cutlass.Int32, (sym_kb, sym_w, 4), divisibility=1),
            fake_tensor(cutlass.Int32, (sym_b1,), divisibility=1),
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options="--enable-tvm-ffi",
        )
        _BWD_COMPILE_CACHE[key] = compiled

    compiled(
        qc,
        kc,
        vc,
        doc,
        lse_log2,
        dpsum,
        dq,
        dk,
        dv,
        float(scale),
        cu_c,
        cu_c,
        psel_c,
        psel_T_c,
        cu_kb_c,
    )
    return dq, dk, dv


class _QSAFA4Attn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        cu_seqlens: Tensor,
        max_seqlen: int,
        psel_u32: Tensor,
        cu_k_blocks: Tensor,
        scale: float,
        cached_o: Tensor | None,
        cached_lse: Tensor | None,
    ) -> Tensor:
        if cached_o is not None and cached_lse is not None:
            out, lse = cached_o, cached_lse
        else:
            out, lse = qsa_fa4_2cta_fwd(q, k, v, cu_seqlens, max_seqlen, psel_u32, scale)
        ctx.save_for_backward(q, k, v, out, lse, cu_seqlens, psel_u32, cu_k_blocks)
        ctx.max_seqlen = max_seqlen
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[Any, ...]:
        q, k, v, out, lse, cu_seqlens, psel_u32, cu_k_blocks = ctx.saved_tensors
        psel_T = transpose_qsa_bitmask(psel_u32, cu_seqlens, cu_k_blocks, ctx.max_seqlen)
        dq, dk, dv = qsa_fa4_2cta_bwd(
            q,
            k,
            v,
            out,
            grad_out,
            lse,
            cu_seqlens,
            psel_u32,
            psel_T,
            cu_k_blocks,
            ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None


def qsa_fa4_2cta_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    max_seqlen: int,
    psel_u32: Tensor,
    cu_k_blocks: Tensor,
    scale: float,
    *,
    cached_o: Tensor | None = None,
    cached_lse: Tensor | None = None,
) -> Tensor:
    """Autograd entry point for SM100 2-CTA hd=256 QSA sparse attention."""
    return _QSAFA4Attn.apply(
        q,
        k,
        v,
        cu_seqlens,
        max_seqlen,
        psel_u32,
        cu_k_blocks,
        scale,
        cached_o,
        cached_lse,
    )
