"""CUDA residual mixtures for frozen depth queries without a stacked fp32 bank."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable

from miles_plugins.models.inkling2.residual import attn_res_mix as eager_mix


@triton.jit
def _pick_pointer(pointers, strides: tl.constexpr, index):
    pointer = pointers[0]
    stride = strides[0]
    for i in tl.static_range(1, len(pointers)):
        pointer = tl.where(index == i, pointers[i], pointer)
        stride = tl.where(index == i, strides[i], stride)
    return pointer, stride


@triton.jit
def _mix_stats(
    SOURCES,
    ADD,
    Q,
    INV,
    LOG,
    STRIDES: tl.constexpr,
    ADD_STRIDE: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    NS: tl.constexpr,
    NQ: tl.constexpr,
    HAS_ADD: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.program_id(1)
    h = tl.arange(0, BH)
    ptr, stride = _pick_pointer(SOURCES, STRIDES, source)
    value = tl.load(ptr + row * stride + h, h < H, 0).to(tl.float32)
    if HAS_ADD:
        if source == NS - 1:
            value += tl.load(ADD + row * ADD_STRIDE + h, h < H, 0).to(tl.float32)
    inv = tl.rsqrt(tl.sum(value * value, 0) / H + 1e-6)
    tl.store(INV + row * NS + source, inv)
    for q in tl.static_range(NQ):
        query = tl.load(Q + q * H + h, h < H, 0).to(tl.float32) * (H**-0.5)
        score = tl.sum(value * query, 0) * inv
        tl.store(LOG + (q * T + row) * NS + source, score)


@triton.jit
def _mix_values(
    SOURCES,
    ADD,
    INV,
    LOG,
    P,
    OUT,
    STRIDES: tl.constexpr,
    ADD_STRIDE: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    NS: tl.constexpr,
    NQ: tl.constexpr,
    HAS_ADD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    BH: tl.constexpr,
    BN: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tile = tl.program_id(1)
    h = tile * BH + tl.arange(0, BH)
    n = tl.arange(0, BN)
    for q in tl.static_range(NQ):
        score = tl.load(LOG + (q * T + row) * NS + n, n < NS, float("-inf"))
        probability = tl.softmax(score, 0)
        if tile == 0:
            tl.store(P + (q * T + row) * NS + n, probability, n < NS)
        result = tl.full((BH,), 0, tl.float32)
        for source in tl.static_range(NS):
            value = tl.load(SOURCES[source] + row * STRIDES[source] + h, h < H, 0).to(tl.float32)
            if HAS_ADD and source == NS - 1:
                value += tl.load(ADD + row * ADD_STRIDE + h, h < H, 0).to(tl.float32)
            if NORMALIZE:
                value *= tl.load(INV + row * NS + source)
            p = tl.sum(tl.where(n == source, probability, 0), 0)
            result += p * value
        tl.store(OUT + (q * T + row) * H + h, result, h < H)


@triton.jit
def _mix_delta(DY, OUT, DELTA, T: tl.constexpr, H: tl.constexpr, BH: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    q = tl.program_id(1)
    h = tl.arange(0, BH)
    dy = tl.load(DY + (q * T + row) * H + h, h < H, 0)
    out = tl.load(OUT + (q * T + row) * H + h, h < H, 0)
    tl.store(DELTA + q * T + row, tl.sum(dy * out, 0))


@triton.jit
def _mix_backward(
    SOURCES,
    ADD,
    Q,
    INV,
    LOG,
    P,
    DY,
    DELTA,
    GRADS,
    STRIDES: tl.constexpr,
    ADD_STRIDE: tl.constexpr,
    T: tl.constexpr,
    H: tl.constexpr,
    NS: tl.constexpr,
    NQ: tl.constexpr,
    HAS_ADD: tl.constexpr,
    NORMALIZE: tl.constexpr,
    BH: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    source = tl.program_id(1)
    h = tl.arange(0, BH)
    ptr, stride = _pick_pointer(SOURCES, STRIDES, source)
    value = tl.load(ptr + row * stride + h, h < H, 0).to(tl.float32)
    if HAS_ADD:
        if source == NS - 1:
            value += tl.load(ADD + row * ADD_STRIDE + h, h < H, 0).to(tl.float32)
    inv = tl.load(INV + row * NS + source)
    gradient = tl.full((BH,), 0, tl.float32)
    coefficient = tl.full((), 0, tl.float32)
    for q in tl.static_range(NQ):
        dy = tl.load(DY + (q * T + row) * H + h, h < H, 0).to(tl.float32)
        query = tl.load(Q + q * H + h, h < H, 0).to(tl.float32) * (H**-0.5)
        p = tl.load(P + (q * T + row) * NS + source)
        score = tl.load(LOG + (q * T + row) * NS + source)
        delta = tl.load(DELTA + q * T + row)
        dp = tl.sum(dy * value, 0)
        if NORMALIZE:
            dp *= inv
        ds = p * (dp - delta)
        gradient += dy * p * (inv if NORMALIZE else 1) + query * ds * inv
        coefficient += ds * score
        if NORMALIZE:
            coefficient += p * dp
    gradient -= value * (inv * inv / H) * coefficient
    ptr, _ = _pick_pointer(GRADS, STRIDES, source)
    tl.store(ptr + row * H + h, gradient, h < H)


class _FusedMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, queries, addend, normalize, *sources):
        t, _, h = sources[0].shape
        ns = len(sources)
        nq = len(queries)
        inv = torch.empty((t, ns), device=queries.device, dtype=torch.float32)
        logits = torch.empty((nq, t, ns), device=queries.device, dtype=torch.float32)
        probabilities = torch.empty_like(logits)
        out = torch.empty((nq, t, h), device=queries.device, dtype=torch.float32)
        strides = tuple(x.stride(0) for x in sources)
        astride = 0 if addend is None else addend.stride(0)
        extra = sources[0] if addend is None else addend
        _mix_stats[(t, ns)](
            sources,
            extra,
            queries,
            inv,
            logits,
            strides,
            astride,
            t,
            h,
            ns,
            nq,
            addend is not None,
            triton.next_power_of_2(h),
            num_warps=8,
        )
        _mix_values[(t, triton.cdiv(h, 256))](
            sources,
            extra,
            inv,
            logits,
            probabilities,
            out,
            strides,
            astride,
            t,
            h,
            ns,
            nq,
            addend is not None,
            normalize,
            256,
            triton.next_power_of_2(ns),
            num_warps=4,
        )
        ctx.normalize = normalize
        ctx.ns = ns
        ctx.astride = astride
        ctx.strides = strides
        ctx.save_for_backward(queries, addend, inv, logits, probabilities, out, *sources)
        return out.view(nq, t, 1, h)

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        queries, addend, inv, logits, p, out, *sources = ctx.saved_tensors
        sources = tuple(sources)
        nq, t, h = out.shape
        ns = ctx.ns
        dy = dy.contiguous()
        delta = torch.empty((nq, t), device=dy.device, dtype=torch.float32)
        grads = tuple(torch.empty_like(x, memory_format=torch.contiguous_format) for x in sources)
        extra = sources[0] if addend is None else addend
        _mix_delta[(t, nq)](dy, out, delta, t, h, triton.next_power_of_2(h), num_warps=8)
        _mix_backward[(t, ns)](
            sources,
            extra,
            queries,
            inv,
            logits,
            p,
            dy,
            delta,
            grads,
            ctx.strides,
            ctx.astride,
            t,
            h,
            ns,
            nq,
            addend is not None,
            ctx.normalize,
            triton.next_power_of_2(h),
            num_warps=8,
        )
        return None, grads[-1] if addend is not None else None, None, *grads


def attn_res_mix(sources, queries, *, normalize_values, partial_addend=None):
    """Use fused first-order input gradients when depth queries are frozen."""
    tensors = sources if partial_addend is None else [*sources, partial_addend]
    shape = sources[0].shape
    supported = (
        queries.is_cuda
        and not queries.requires_grad
        and queries.is_contiguous()
        and len(shape) == 3
        and shape[1] == 1
        and all(value.dtype == torch.bfloat16 and value.shape == shape and value.stride(-1) == 1 for value in tensors)
    )
    if not supported:
        return eager_mix(sources, queries, normalize_values=normalize_values, partial_addend=partial_addend)
    return list(_FusedMix.apply(queries, partial_addend, normalize_values, *sources).unbind(0))
