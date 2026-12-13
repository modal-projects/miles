"""Fused Pure-BF16 Triton kernels for Qwen4 `ReplicatedGatedDeltaNet` (GDN).

Replaces `torch.split` + `repeat_interleave` + `.contiguous()` + elementwise gate kernels
with single-pass fused forward/backward Triton kernels and packs frozen `[in_proj_b; in_proj_a]`.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only test hosts do not ship triton.
    triton = tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_PACKED_GDN_BA_CACHE: dict[tuple[int, ...], Tensor] = {}


if _HAS_TRITON:

    @triton.jit
    def _gdn_split_repeat_fwd_kernel(
        MixedQKV,
        OutQ,
        OutK,
        OutV,
        T,
        STRIDE_QKV: tl.constexpr,
        KEY_DIM: tl.constexpr,
        HK: tl.constexpr,
        HV: tl.constexpr,
        DK: tl.constexpr,
        DV: tl.constexpr,
        REP: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        hv = tl.program_id(1).to(tl.int64)
        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mt = rt < T
        hk = hv // REP
        row_qkv = MixedQKV + rt[:, None] * STRIDE_QKV

        ok = tl.arange(0, DK)
        q_val = tl.load(row_qkv + hk * DK + ok[None, :], mask=mt[:, None], other=0)
        k_val = tl.load(row_qkv + KEY_DIM + hk * DK + ok[None, :], mask=mt[:, None], other=0)
        tl.store(OutQ + (rt[:, None] * HV + hv) * DK + ok[None, :], q_val, mask=mt[:, None])
        tl.store(OutK + (rt[:, None] * HV + hv) * DK + ok[None, :], k_val, mask=mt[:, None])

        ov = tl.arange(0, DV)
        v_val = tl.load(row_qkv + 2 * KEY_DIM + hv * DV + ov[None, :], mask=mt[:, None], other=0)
        tl.store(OutV + (rt[:, None] * HV + hv) * DV + ov[None, :], v_val, mask=mt[:, None])

    @triton.jit
    def _gdn_split_repeat_bwd_kernel(
        DQ,
        DK_IN,
        DV,
        OutDMixedQKV,
        T,
        STRIDE_QKV: tl.constexpr,
        KEY_DIM: tl.constexpr,
        HK: tl.constexpr,
        HV: tl.constexpr,
        DK: tl.constexpr,
        DV_DIM: tl.constexpr,
        REP: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        hk = tl.program_id(1).to(tl.int64)
        rt = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        mt = rt < T
        row_out = OutDMixedQKV + rt[:, None] * STRIDE_QKV
        ok = tl.arange(0, DK)
        ov = tl.arange(0, DV_DIM)

        acc_q = tl.zeros((BLOCK_T, DK), dtype=tl.float32)
        acc_k = tl.zeros((BLOCK_T, DK), dtype=tl.float32)
        for r in tl.static_range(REP):
            hv = hk * REP + r
            acc_q += tl.load(
                DQ + (rt[:, None] * HV + hv) * DK + ok[None, :], mask=mt[:, None], other=0
            ).to(tl.float32)
            acc_k += tl.load(
                DK_IN + (rt[:, None] * HV + hv) * DK + ok[None, :], mask=mt[:, None], other=0
            ).to(tl.float32)
            dv_val = tl.load(
                DV + (rt[:, None] * HV + hv) * DV_DIM + ov[None, :], mask=mt[:, None], other=0
            )
            tl.store(row_out + 2 * KEY_DIM + hv * DV_DIM + ov[None, :], dv_val, mask=mt[:, None])
        tl.store(row_out + hk * DK + ok[None, :], acc_q.to(tl.bfloat16), mask=mt[:, None])
        tl.store(row_out + KEY_DIM + hk * DK + ok[None, :], acc_k.to(tl.bfloat16), mask=mt[:, None])

    @triton.jit
    def _gdn_gate_fwd_kernel(
        B_in,
        A_in,
        A_log,
        Dt_bias,
        OutBeta,
        OutG,
        T,
        STRIDE_B: tl.constexpr,
        STRIDE_A: tl.constexpr,
        HV: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rt = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        rh = tl.arange(0, HV)
        mt = rt < T
        b = tl.load(B_in + rt[:, None] * STRIDE_B + rh[None, :], mask=mt[:, None], other=0.0).to(
            tl.float32
        )
        a = tl.load(A_in + rt[:, None] * STRIDE_A + rh[None, :], mask=mt[:, None], other=0.0).to(
            tl.float32
        )
        alog = tl.load(A_log + rh).to(tl.float32)
        dtb = tl.load(Dt_bias + rh).to(tl.float32)

        beta = tl.sigmoid(b)
        x = a + dtb[None, :]
        sp = tl.where(x > 20.0, x, tl.log(1.0 + tl.exp(x)))
        g = -tl.exp(alog)[None, :] * sp

        tl.store(OutBeta + rt[:, None] * HV + rh[None, :], beta.to(OutBeta.dtype.element_ty), mask=mt[:, None])
        tl.store(OutG + rt[:, None] * HV + rh[None, :], g, mask=mt[:, None])

    @triton.jit
    def _gdn_gate_bwd_kernel(
        DBeta,
        DG,
        Beta,
        A_in,
        A_log,
        Dt_bias,
        OutDB,
        OutDA,
        T,
        STRIDE_A: tl.constexpr,
        HV: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        rt = pid * BLOCK_T + tl.arange(0, BLOCK_T)
        rh = tl.arange(0, HV)
        mt = rt < T
        dbeta = tl.load(DBeta + rt[:, None] * HV + rh[None, :], mask=mt[:, None], other=0.0).to(
            tl.float32
        )
        dg = tl.load(DG + rt[:, None] * HV + rh[None, :], mask=mt[:, None], other=0.0).to(tl.float32)
        beta = tl.load(Beta + rt[:, None] * HV + rh[None, :], mask=mt[:, None], other=0.0).to(
            tl.float32
        )
        a = tl.load(A_in + rt[:, None] * STRIDE_A + rh[None, :], mask=mt[:, None], other=0.0).to(
            tl.float32
        )
        alog = tl.load(A_log + rh).to(tl.float32)
        dtb = tl.load(Dt_bias + rh).to(tl.float32)

        db = dbeta * beta * (1.0 - beta)
        x = a + dtb[None, :]
        dsp = tl.where(x > 20.0, 1.0, tl.sigmoid(x))
        da = dg * (-tl.exp(alog)[None, :]) * dsp

        tl.store(OutDB + rt[:, None] * HV + rh[None, :], db.to(OutDB.dtype.element_ty), mask=mt[:, None])
        tl.store(OutDA + rt[:, None] * HV + rh[None, :], da.to(OutDA.dtype.element_ty), mask=mt[:, None])


class _FusedGDNSplitRepeat(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        mixed_qkv: Tensor,
        num_k_heads: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        B, S_len, W = mixed_qkv.shape
        T = B * S_len
        rep = num_v_heads // num_k_heads
        key_dim = num_k_heads * head_k_dim
        x2d = mixed_qkv.reshape(T, W).contiguous()
        q = torch.empty((T, num_v_heads, head_k_dim), dtype=x2d.dtype, device=x2d.device)
        k = torch.empty((T, num_v_heads, head_k_dim), dtype=x2d.dtype, device=x2d.device)
        v = torch.empty((T, num_v_heads, head_v_dim), dtype=x2d.dtype, device=x2d.device)
        if T > 0:
            _gdn_split_repeat_fwd_kernel[(triton.cdiv(T, 16), num_v_heads)](
                x2d,
                q,
                k,
                v,
                T,
                STRIDE_QKV=W,
                KEY_DIM=key_dim,
                HK=num_k_heads,
                HV=num_v_heads,
                DK=head_k_dim,
                DV=head_v_dim,
                REP=rep,
                BLOCK_T=16,
                num_warps=4,
            )
        ctx.meta = (B, S_len, W, key_dim, num_k_heads, num_v_heads, head_k_dim, head_v_dim, rep)
        return (
            q.view(B, S_len, num_v_heads, head_k_dim),
            k.view(B, S_len, num_v_heads, head_k_dim),
            v.view(B, S_len, num_v_heads, head_v_dim),
        )

    @staticmethod
    def backward(ctx: Any, dq: Tensor, dk: Tensor, dv: Tensor) -> tuple[Tensor, None, None, None, None]:
        B, S_len, W, key_dim, num_k_heads, num_v_heads, head_k_dim, head_v_dim, rep = ctx.meta
        T = B * S_len
        dq_c = dq.reshape(T, num_v_heads, head_k_dim).contiguous()
        dk_c = dk.reshape(T, num_v_heads, head_k_dim).contiguous()
        dv_c = dv.reshape(T, num_v_heads, head_v_dim).contiguous()
        dmixed = torch.empty((T, W), dtype=dq_c.dtype, device=dq_c.device)
        if T > 0:
            _gdn_split_repeat_bwd_kernel[(triton.cdiv(T, 16), num_k_heads)](
                dq_c,
                dk_c,
                dv_c,
                dmixed,
                T,
                STRIDE_QKV=W,
                KEY_DIM=key_dim,
                HK=num_k_heads,
                HV=num_v_heads,
                DK=head_k_dim,
                DV_DIM=head_v_dim,
                REP=rep,
                BLOCK_T=16,
                num_warps=4,
            )
        return dmixed.view(B, S_len, W), None, None, None, None


class _FusedGDNGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        b: Tensor,
        a: Tensor,
        A_log: Tensor,
        dt_bias: Tensor,
    ) -> tuple[Tensor, Tensor]:
        B, S_len, Hv = b.shape
        T = B * S_len
        b2 = b.reshape(T, Hv)
        a2 = a.reshape(T, Hv)
        beta = torch.empty((T, Hv), dtype=b.dtype, device=b.device)
        g = torch.empty((T, Hv), dtype=torch.float32, device=b.device)
        if T > 0:
            _gdn_gate_fwd_kernel[(triton.cdiv(T, 32),)](
                b2,
                a2,
                A_log,
                dt_bias,
                beta,
                g,
                T,
                STRIDE_B=b2.stride(0),
                STRIDE_A=a2.stride(0),
                HV=Hv,
                BLOCK_T=32,
                num_warps=4,
            )
        ctx.save_for_backward(beta, a2, A_log, dt_bias)
        ctx.orig_shape = (B, S_len, Hv)
        ctx.in_dtype = b.dtype
        return beta.view(B, S_len, Hv), g.view(B, S_len, Hv)

    @staticmethod
    def backward(ctx: Any, dbeta: Tensor, dg: Tensor) -> tuple[Tensor, Tensor, None, None]:
        beta, a2, A_log, dt_bias = ctx.saved_tensors
        B, S_len, Hv = ctx.orig_shape
        T = B * S_len
        dbeta_c = dbeta.reshape(T, Hv).contiguous()
        dg_c = dg.reshape(T, Hv).contiguous()
        db = torch.empty((T, Hv), dtype=ctx.in_dtype, device=dbeta.device)
        da = torch.empty((T, Hv), dtype=ctx.in_dtype, device=dbeta.device)
        if T > 0:
            _gdn_gate_bwd_kernel[(triton.cdiv(T, 32),)](
                dbeta_c,
                dg_c,
                beta,
                a2,
                A_log,
                dt_bias,
                db,
                da,
                T,
                STRIDE_A=a2.stride(0),
                HV=Hv,
                BLOCK_T=32,
                num_warps=4,
            )
        return db.view(B, S_len, Hv), da.view(B, S_len, Hv), None, None


def _get_packed_gdn_ba_proj(w_b: Tensor, w_a: Tensor) -> Tensor:
    key = (w_b.data_ptr(), w_a.data_ptr(), int(w_b._version), int(w_a._version))
    cached = _PACKED_GDN_BA_CACHE.get(key)
    if cached is not None and cached.device == w_b.device:
        return cached
    total_out = w_b.shape[0] + w_a.shape[0]
    padded_out = ((total_out + 15) // 16) * 16
    packed = torch.zeros((padded_out, w_b.shape[1]), dtype=w_b.dtype, device=w_b.device)
    packed[: w_b.shape[0]] = w_b.detach()
    packed[w_b.shape[0] : total_out] = w_a.detach()
    if len(_PACKED_GDN_BA_CACHE) > 256:
        _PACKED_GDN_BA_CACHE.clear()
    _PACKED_GDN_BA_CACHE[key] = packed
    return packed


_CONV1D_MAX_ELEMS = 2**31 - 1


def _safe_short_conv1d(
    conv1d: Any,
    mixed_qkv: Tensor,
    cu_seqlens: Tensor | None,
) -> Tensor:
    """Channel-chunk `ShortConvolution` whenever `numel() > INT32_MAX` (e.g. 256k context)."""
    if mixed_qkv.numel() <= _CONV1D_MAX_ELEMS:
        out, _ = conv1d(x=mixed_qkv, cu_seqlens=cu_seqlens, cp_context=None)
        return out
    from fla.modules.conv.causal_conv1d import causal_conv1d
    from miles_plugins.models.linear_attn import _ContiguousGrad

    tokens = mixed_qkv.shape[0] * mixed_qkv.shape[1]
    max_chunk_elems = min(2**30, _CONV1D_MAX_ELEMS)
    width = max(128, (max_chunk_elems // max(tokens, 1) // 128) * 128)
    conv_w = conv1d.weight[:, 0]
    bias = getattr(conv1d, "bias", None)
    chunks = []
    for offset, (chunk, cw) in enumerate(
        zip(mixed_qkv.split(width, dim=-1), conv_w.split(width), strict=True)
    ):
        cb = bias[offset * width : offset * width + chunk.shape[-1]] if bias is not None else None
        chunks.append(
            _ContiguousGrad.apply(
                causal_conv1d(
                    x=chunk.contiguous(),
                    weight=cw,
                    bias=cb,
                    activation="silu",
                    backend=conv1d.backend,
                    cu_seqlens=cu_seqlens,
                    cp_context=None,
                )[0]
            )
        )
    return torch.cat(chunks, dim=-1)


def patch_fused_gdn() -> bool:
    """Patch `ReplicatedGatedDeltaNet.forward` with fused split/repeat/gate and packed b/a proj."""
    if not _HAS_TRITON:
        return False
    try:
        import miles_plugins.models.qwen3_8_next.gdn as gdn_mod
    except ImportError:
        return False

    if getattr(gdn_mod, "_spindle_fused_gdn_patched", False):
        return True

    orig_fwd = gdn_mod.ReplicatedGatedDeltaNet.forward

    def fast_gdn_forward(self: Any, hidden_states: Tensor, cu_seqlens: Tensor | None = None) -> Tensor:
        from miles_plugins.models.cp_utils import build_gdn_cp_context

        cp_context = build_gdn_cp_context(self, cu_seqlens, hidden_states.device)
        if (
            cp_context is not None
            or not hidden_states.is_cuda
            or hidden_states.dtype != torch.bfloat16
            or self.num_v_heads % self.num_k_heads != 0
            or (self.head_k_dim & (self.head_k_dim - 1)) != 0
            or (self.head_v_dim & (self.head_v_dim - 1)) != 0
            or (self.num_v_heads & (self.num_v_heads - 1)) != 0
        ):
            return orig_fwd(self, hidden_states, cu_seqlens=cu_seqlens)

        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states)
        z = self.in_proj_z(hidden_states).reshape(batch_size, seq_len, -1, self.head_v_dim)
        w_b, w_a = self.in_proj_b.weight, self.in_proj_a.weight
        if (
            not w_b.requires_grad
            and not w_a.requires_grad
            and type(self.in_proj_b) is torch.nn.Linear
            and type(self.in_proj_a) is torch.nn.Linear
        ):
            ba = F.linear(hidden_states, _get_packed_gdn_ba_proj(w_b, w_a))
            nb = w_b.shape[0]
            b = ba[..., :nb]
            a = ba[..., nb : nb + w_a.shape[0]]
        else:
            b = self.in_proj_b(hidden_states)
            a = self.in_proj_a(hidden_states)

        mixed_qkv = _safe_short_conv1d(self.conv1d, mixed_qkv, cu_seqlens)
        query, key, value = _FusedGDNSplitRepeat.apply(
            mixed_qkv, self.num_k_heads, self.num_v_heads, self.head_k_dim, self.head_v_dim
        )

        if not self.A_log.requires_grad and not self.dt_bias.requires_grad:
            beta, g = _FusedGDNGate.apply(b, a, self.A_log, self.dt_bias)
        else:
            beta = b.sigmoid().contiguous()
            g = (-self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)).contiguous()

        core_attn_out, _ = self.chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=cu_seqlens,
        )

        z_shape_og = z.shape
        core_attn_out = self.norm(
            core_attn_out.reshape(-1, core_attn_out.shape[-1]),
            z.reshape(-1, z.shape[-1]),
        )
        core_attn_out = core_attn_out.reshape(z_shape_og).reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    gdn_mod.ReplicatedGatedDeltaNet.forward = fast_gdn_forward
    gdn_mod._spindle_fused_gdn_patched = True
    return True
