"""Fused BF16/Triton Hyper-Connection kernels for Qwen4-35B-A3B.

Eliminates Ampere `cutlass_80` align2 GEMM fallbacks (`w_inject`, N=4/K=4) and backward
`normed`/`w_down`/`w_inject` recomputation while keeping native BF16 Blackwell Tensor Cores
for `R=64` projections:
- Packs `[w_down; w_inject; 0_pad]` (`16`-row aligned) so forward computes both `z1` and
  `u_inject` in one Tensor Core GEMM.
- Saves `(z1, s1, h_post)` so backward skips `_grouped_rmsnorm_fwd`, `w_down`, and `w_inject`
  forward GEMMs and computes `normed` on-the-fly inside `_sig_mul_mean_bwd_onthefly_kernel`.
- Fuses `dn += du @ w_inject` inside `_rmsnorm_bwd_fused_inj_kernel`, eliminating the
  `dnormed.addmm_(du, w_inject)` align2 GEMM and 1.07 GB HBM RMW per call.
- Falls back cleanly when HC weights require grad, `w_inject is None`, or shapes are unaligned.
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

_PACKED_WDOWN_INJ_CACHE: dict[tuple[int, int, int, int], Tensor] = {}


if _HAS_TRITON:

    @triton.jit(do_not_specialize=["T"])
    def _grouped_rmsnorm_bf16_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        rstd_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t = pid // N
        c = pid % N
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        base = t * (N * C) + c * C
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / C + EPS)
        y = x * rstd * (1.0 + w)
        tl.store(out_ptr + base + offs, y.to(tl.bfloat16), mask=mask)
        tl.store(rstd_ptr + t * N + c, rstd)

    @triton.jit(do_not_specialize=["T"])
    def _hc_z1_inj_post_kernel(
        z1_inj_ptr,
        out_s1_ptr,
        out_z1_ptr,
        out_hpost_ptr,
        T,
        STRIDE_IN: tl.constexpr,
        R: tl.constexpr,
        N: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        inv_n = 1.0 / N
        rk = tl.arange(0, R)
        z = tl.load(z1_inj_ptr + t * STRIDE_IN + rk).to(tl.float32) * inv_n
        s = z * tl.sigmoid(z)
        tl.store(out_z1_ptr + t * R + rk, z.to(tl.bfloat16))
        tl.store(out_s1_ptr + t * R + rk, s.to(tl.bfloat16))
        rn = tl.arange(0, N)
        u = tl.load(z1_inj_ptr + t * STRIDE_IN + R + rn).to(tl.float32) * inv_n
        tl.store(out_hpost_ptr + t * N + rn, 2.0 * tl.sigmoid(u))

    @triton.jit(do_not_specialize=["T"])
    def _sigmoid_mul_mean_fwd_kernel(
        u2_ptr,
        normed_ptr,
        out_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        acc = tl.zeros([BLOCK_C], dtype=tl.float32)
        for c in tl.static_range(N):
            base = t * (N * C) + c * C
            u = tl.load(u2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            acc += tl.sigmoid(u) * nrm
        acc = acc / N
        tl.store(out_ptr + t * C + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["T"])
    def _sigmoid_mul_mean_bwd_kernel(
        dmixed_ptr,
        u2_ptr,
        normed_ptr,
        dz2_ptr,
        dnormed_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        dm = tl.load(dmixed_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32) / N
        for c in tl.static_range(N):
            base = t * (N * C) + c * C
            u = tl.load(u2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
            g = tl.sigmoid(u)
            dz2 = dm * nrm * g * (1.0 - g)
            dn = dm * g
            tl.store(dz2_ptr + base + offs, dz2.to(tl.bfloat16), mask=mask)
            tl.store(dnormed_ptr + base + offs, dn.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["T"])
    def _sig_mul_mean_bwd_onthefly_kernel(
        dmixed_ptr,
        u2_ptr,
        x_ptr,
        w_ptr,
        rstd_ptr,
        dz2_ptr,
        dnormed_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        dm = tl.load(dmixed_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32) * (1.0 / N)
        for c in tl.static_range(N):
            col = c * C + offs
            base = t * (N * C) + col
            u = tl.load(u2_ptr + base, mask=mask, other=0.0).to(tl.float32)
            x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
            w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + t * N + c)
            nrm = (x * rstd * (1.0 + w)).to(tl.bfloat16).to(tl.float32)
            g = tl.sigmoid(u)
            dz2 = dm * nrm * g * (1.0 - g)
            dn = dm * g
            tl.store(dz2_ptr + base, dz2.to(tl.bfloat16), mask=mask)
            tl.store(dnormed_ptr + base, dn.to(tl.bfloat16), mask=mask)

    @triton.jit(do_not_specialize=["T"])
    def _hc_bwd_dz1_du_kernel(
        ds1_ptr,
        z1_ptr,
        dhpost_ptr,
        hpost_ptr,
        out_dz1_ptr,
        out_du_ptr,
        T,
        R: tl.constexpr,
        N: tl.constexpr,
    ):
        t = tl.program_id(0).to(tl.int64)
        if t >= T:
            return
        inv_n = 1.0 / N
        rk = tl.arange(0, R)
        ds1 = tl.load(ds1_ptr + t * R + rk).to(tl.float32)
        z1 = tl.load(z1_ptr + t * R + rk).to(tl.float32)
        sig = tl.sigmoid(z1)
        dz1 = ds1 * sig * (1.0 + z1 * (1.0 - sig)) * inv_n
        tl.store(out_dz1_ptr + t * R + rk, dz1.to(tl.bfloat16))
        rn = tl.arange(0, N)
        hp = tl.load(hpost_ptr + t * N + rn)
        dhp = tl.load(dhpost_ptr + t * N + rn)
        su = hp * 0.5
        du = dhp * (2.0 * inv_n) * su * (1.0 - su)
        tl.store(out_du_ptr + t * N + rn, du)

    @triton.jit(do_not_specialize=["T"])
    def _grouped_rmsnorm_bf16_bwd_kernel(
        x_ptr,
        w_ptr,
        rstd_ptr,
        dnormed_ptr,
        dx_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t = pid // N
        c = pid % N
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        base = t * (N * C) + c * C
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
        dn = tl.load(dnormed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        rstd = tl.load(rstd_ptr + t * N + c)
        x_hat = x * rstd
        g = dn * (1.0 + w)
        dot = tl.sum(g * x_hat, axis=0) / C
        dx = (g - x_hat * dot) * rstd
        tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["T"])
    def _rmsnorm_bwd_fused_inj_kernel(
        x_ptr,
        w_ptr,
        rstd_ptr,
        dnormed_ptr,
        du_ptr,
        winj_ptr,
        dx_ptr,
        T,
        N: tl.constexpr,
        C: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        t = pid // N
        c = pid % N
        if t >= T:
            return
        offs = tl.arange(0, BLOCK_C)
        mask = offs < C
        col = c * C + offs
        base = t * (N * C) + col
        x = tl.load(x_ptr + base, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + col, mask=mask, other=0.0).to(tl.float32)
        dn = tl.load(dnormed_ptr + base, mask=mask, other=0.0).to(tl.float32)
        for j in tl.static_range(N):
            du_j = tl.load(du_ptr + t * N + j)
            wi_j = tl.load(winj_ptr + j * (N * C) + col, mask=mask, other=0.0).to(tl.float32)
            dn += du_j * wi_j
        rstd = tl.load(rstd_ptr + t * N + c)
        x_hat = x * rstd
        g = dn * (1.0 + w)
        dot = tl.sum(g * x_hat, axis=0) / C
        dx = (g - x_hat * dot) * rstd
        tl.store(dx_ptr + base, dx.to(dx_ptr.dtype.element_ty), mask=mask)


def _block_c(c: int) -> int:
    return triton.next_power_of_2(c)


def _get_packed_wdown_inj(w_down: Tensor, w_inject: Tensor) -> Tensor:
    key = (w_down.data_ptr(), w_inject.data_ptr(), int(w_down._version), int(w_inject._version))
    cached = _PACKED_WDOWN_INJ_CACHE.get(key)
    if cached is not None and cached.device == w_down.device:
        return cached
    R, W = w_down.shape
    n = w_inject.shape[0]
    padded_out = ((R + n + 15) // 16) * 16
    packed = torch.zeros((padded_out, W), dtype=w_down.dtype, device=w_down.device)
    packed[:R] = w_down.detach()
    packed[R : R + n] = w_inject.detach()
    if len(_PACKED_WDOWN_INJ_CACHE) > 256:
        _PACKED_WDOWN_INJ_CACHE.clear()
    _PACKED_WDOWN_INJ_CACHE[key] = packed
    return packed


class _FusedBF16HCMixInject(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x2d: Tensor,
        weight: Tensor,
        w_down: Tensor,
        w_up: Tensor,
        w_inject: Tensor | None,
        n: int,
        eps: float,
    ) -> tuple[Tensor, Tensor]:
        T, W = x2d.shape
        C = W // n
        R = w_down.shape[0]
        bc = _block_c(C)
        fast_v3 = (
            w_inject is not None
            and (R & (R - 1)) == 0
            and (n & (n - 1)) == 0
            and R >= 16
            and not weight.requires_grad
            and not w_down.requires_grad
            and not w_up.requires_grad
            and not w_inject.requires_grad
        )
        normed = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
        rstd = torch.empty((T, n), dtype=torch.float32, device=x2d.device)
        if T > 0:
            _grouped_rmsnorm_bf16_fwd_kernel[(T * n,)](
                x2d, weight, normed, rstd, T, N=n, C=C, EPS=eps, BLOCK_C=bc, num_warps=8
            )

        if fast_v3:
            assert w_inject is not None
            w_packed = _get_packed_wdown_inj(w_down, w_inject)
            z1_inj = F.linear(normed, w_packed)
            z1 = torch.empty((T, R), dtype=torch.bfloat16, device=x2d.device)
            s1 = torch.empty((T, R), dtype=torch.bfloat16, device=x2d.device)
            h_post = torch.empty((T, n), dtype=torch.float32, device=x2d.device)
            if T > 0:
                _hc_z1_inj_post_kernel[(T,)](
                    z1_inj, s1, z1, h_post, T, STRIDE_IN=w_packed.shape[0], R=R, N=n, num_warps=2
                )
            u2 = F.linear(s1, w_up)
            mixed = torch.empty((T, C), dtype=x2d.dtype, device=x2d.device)
            if T > 0:
                _sigmoid_mul_mean_fwd_kernel[(T,)](
                    u2, normed, mixed, T, N=n, C=C, BLOCK_C=bc, num_warps=8
                )
            ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, z1, s1, h_post)
            ctx.n, ctx.eps, ctx.fast_v3 = n, eps, True
            return mixed, h_post

        z1 = F.linear(normed, w_down) * (1.0 / n)
        u2 = F.linear(F.silu(z1), w_up)
        mixed = torch.empty((T, C), dtype=x2d.dtype, device=x2d.device)
        if T > 0:
            _sigmoid_mul_mean_fwd_kernel[(T,)](u2, normed, mixed, T, N=n, C=C, BLOCK_C=bc)
        if w_inject is not None:
            h_post = 2.0 * torch.sigmoid(F.linear(normed, w_inject).float() * (1.0 / n))
        else:
            h_post = x2d.new_empty(0, dtype=torch.float32)
        ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd)
        ctx.n, ctx.eps, ctx.fast_v3 = n, eps, False
        return mixed, h_post

    @staticmethod
    def backward(ctx: Any, dmixed: Tensor, dh_post: Tensor | None) -> tuple[Any, ...]:
        n, eps = ctx.n, ctx.eps
        if ctx.fast_v3 and dh_post is not None and dh_post.numel() > 0:
            x2d, weight, w_down, w_up, w_inject, rstd, z1, s1, h_post = ctx.saved_tensors
            T, W = x2d.shape
            C = W // n
            R = w_down.shape[0]
            bc = _block_c(C)

            u2 = F.linear(s1, w_up)
            dm = dmixed.to(torch.bfloat16).contiguous()
            dz2 = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
            dnormed = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
            if T > 0:
                _sig_mul_mean_bwd_onthefly_kernel[(T,)](
                    dm, u2, x2d, weight, rstd, dz2, dnormed, T, N=n, C=C, BLOCK_C=bc, num_warps=8
                )
            ds1 = dz2 @ w_up
            dz1 = torch.empty((T, R), dtype=torch.bfloat16, device=x2d.device)
            du = torch.empty((T, n), dtype=torch.float32, device=x2d.device)
            if T > 0:
                _hc_bwd_dz1_du_kernel[(T,)](
                    ds1, z1, dh_post.float().contiguous(), h_post, dz1, du, T, R=R, N=n, num_warps=2
                )
            dnormed.addmm_(dz1, w_down)
            dx = torch.empty_like(x2d)
            if T > 0:
                _rmsnorm_bwd_fused_inj_kernel[(T * n,)](
                    x2d, weight, rstd, dnormed, du, w_inject, dx, T, N=n, C=C, BLOCK_C=bc, num_warps=8
                )
            return (dx, None, None, None, None, None, None)

        x2d, weight, w_down, w_up, w_inject, rstd = ctx.saved_tensors[:6]
        T, W = x2d.shape
        C = W // n
        bc = _block_c(C)

        normed = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
        if T > 0:
            _grouped_rmsnorm_bf16_fwd_kernel[(T * n,)](
                x2d, weight, normed, rstd, T, N=n, C=C, EPS=eps, BLOCK_C=bc
            )
        z1_bf16 = F.linear(normed, w_down) * (1.0 / n)
        s1_bf16 = F.silu(z1_bf16)
        u2_bf16 = F.linear(s1_bf16, w_up)

        dmixed_bf16 = dmixed.to(torch.bfloat16).contiguous()
        dz2 = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
        dnormed = torch.empty((T, W), dtype=torch.bfloat16, device=x2d.device)
        if T > 0:
            _sigmoid_mul_mean_bwd_kernel[(T,)](
                dmixed_bf16, u2_bf16, normed, dz2, dnormed, T, N=n, C=C, BLOCK_C=bc
            )

        dw_up = (dz2.t() @ s1_bf16).to(w_up.dtype) if ctx.needs_input_grad[3] else None
        ds1 = dz2 @ w_up
        z1_f = z1_bf16.float()
        sig_z1 = torch.sigmoid(z1_f)
        dz1 = ((ds1.float() * sig_z1 * (1.0 + z1_f * (1.0 - sig_z1))) * (1.0 / n)).to(torch.bfloat16)
        dw_down = (dz1.t() @ normed).to(w_down.dtype) if ctx.needs_input_grad[2] else None
        dnormed.addmm_(dz1, w_down)

        dw_inject = None
        if w_inject is not None and dh_post is not None and dh_post.numel() > 0:
            u = F.linear(normed, w_inject).float() * (1.0 / n)
            sig_u = torch.sigmoid(u)
            du = (dh_post.float() * (2.0 / n) * sig_u * (1.0 - sig_u)).to(torch.bfloat16)
            if ctx.needs_input_grad[4]:
                dw_inject = (du.t() @ normed).to(w_inject.dtype)
            dnormed.addmm_(du, w_inject)

        dweight = None
        if ctx.needs_input_grad[1]:
            x_hat = (x2d.float().view(T, n, C) * rstd.unsqueeze(-1)).view(T, W)
            dweight = (dnormed.float() * x_hat).sum(dim=0).to(weight.dtype)

        dx = torch.empty_like(x2d)
        if T > 0:
            _grouped_rmsnorm_bf16_bwd_kernel[(T * n,)](
                x2d, weight, rstd, dnormed, dx, T, N=n, C=C, BLOCK_C=bc
            )
        return (dx, dweight, dw_down, dw_up, dw_inject, None, None)


def fused_hc_mix_inject(
    x: Tensor,
    weight: Tensor,
    w_down: Tensor,
    w_up: Tensor,
    w_inject: Tensor | None,
    n: int,
    eps: float,
) -> tuple[Tensor, Tensor]:
    lead = x.shape[:-1]
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    mixed, h_post = _FusedBF16HCMixInject.apply(x2d, weight, w_down, w_up, w_inject, n, eps)
    mixed = mixed.reshape(*lead, -1)
    if w_inject is not None:
        h_post = h_post.reshape(*lead, n)
    return mixed, h_post
