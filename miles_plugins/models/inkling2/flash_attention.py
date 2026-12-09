"""CUDA FlashAttention with a local backward for Inkling2's learned relative bias."""

from collections.abc import Sequence
from functools import cache

import cutlass.cute as cute
import torch
import triton
import triton.language as tl
from cutlass.cute import Float32
from flash_attn.cute.interface import flash_attn_func
from flash_attn.cute.seqlen_info import SeqlenInfoQK
from torch.autograd.function import once_differentiable

from miles_plugins.models.inkling2.context_parallel import AttentionSpan


@triton.jit
def _bias_backward(
    Q,
    K,
    V,
    R,
    OUT,
    L,
    DO,
    DL,
    IND,
    START,
    DR,
    N: tl.constexpr,
    NK: tl.constexpr,
    H: tl.constexpr,
    HK: tl.constexpr,
    D: tl.constexpr,
    E: tl.constexpr,
    SCALE: tl.constexpr,
    WINDOW: tl.constexpr,
    QM: tl.constexpr,
    BK: tl.constexpr,
    BD: tl.constexpr,
    ROW_START: tl.constexpr,
    BM: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    # A 64K relative-bias buffer exceeds signed 32-bit element offsets.
    rows = (ROW_START + tile * QM + tl.arange(0, BM)).to(tl.int64)
    valid = (rows < N) & (tl.arange(0, BM) < QM)
    dims = tl.arange(0, BD)
    first = tl.load(IND + ROW_START + tile * QM)
    query = tl.load(IND + rows, valid, 0)
    start = tl.load(START + rows, valid, 0)
    kvh = h // (H // HK)
    q = tl.load(Q + rows[:, None] * H * D + h * D + dims[None, :], valid[:, None] & (dims[None, :] < D), 0)
    do = tl.load(DO + rows[:, None] * H * D + h * D + dims[None, :], valid[:, None] & (dims[None, :] < D), 0)
    out = tl.load(OUT + rows[:, None] * H * D + h * D + dims[None, :], valid[:, None] & (dims[None, :] < D), 0).to(
        tl.float32
    )
    lse = tl.load(L + rows * H + h, valid, 0)
    dlse = tl.load(DL + rows * H + h, valid, 0)
    delta = tl.sum(do.to(tl.float32) * out, axis=1)
    for kt in range(tl.cdiv(E + QM - 1, BK)):
        keys = first - E + 1 + kt * BK + tl.arange(0, BK)
        k = tl.load(
            K + keys[None, :] * HK * D + kvh * D + dims[:, None],
            (keys[None, :] >= 0) & (keys[None, :] < NK) & (dims[:, None] < D),
            0,
        )
        v = tl.load(
            V + keys[None, :] * HK * D + kvh * D + dims[:, None],
            (keys[None, :] >= 0) & (keys[None, :] < NK) & (dims[:, None] < D),
            0,
        )
        distance = query[:, None] - keys[None, :]
        relative = tl.load(
            R + rows[:, None] * H * E + h * E + distance, valid[:, None] & (distance >= 0) & (distance < E), 0
        ).to(tl.float32)
        score = tl.dot(q, k, input_precision="ieee") * SCALE + relative
        keep = (
            valid[:, None]
            & (keys[None, :] >= start[:, None])
            & (keys[None, :] < NK)
            & (distance >= 0)
            & (distance < E)
            & (distance <= WINDOW)
        )
        probability = tl.exp(tl.where(keep, score - lse[:, None], float("-inf")))
        derivative = probability * (tl.dot(do, v, input_precision="ieee") - delta[:, None] + dlse[:, None])
        tl.store(
            DR + rows[:, None] * H * E + h * E + distance,
            derivative,
            valid[:, None] & (distance >= 0) & (distance < E),
        )


class _RelativeBiasGradient(torch.autograd.Function):
    """Keep FA4's Q/K/V backward and bound bias gradients to their finite window."""

    @staticmethod
    def forward(ctx, out, lse, q, k, v, relative, indices, spans, window):
        if indices is None:
            indices = torch.arange(q.shape[0], device=q.device)
        lengths = [span.query_stop - span.query_start for span in spans]
        starts = torch.repeat_interleave(
            torch.tensor([span.key_start for span in spans], device=q.device),
            torch.tensor(lengths, device=q.device),
            output_size=q.shape[0],
        )
        ctx.spans = tuple(spans)
        ctx.window = window
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            relative.contiguous(),
            out.contiguous(),
            lse.contiguous(),
            indices,
            starts,
        )
        return out, lse

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_out, grad_lse):
        q, k, v, relative, out, lse, indices, starts = ctx.saved_tensors
        tokens, heads, dim = q.shape
        extent = relative.shape[-1]
        gradient = torch.empty_like(relative)
        if grad_out is None:
            grad_out = torch.zeros_like(out)
        if grad_lse is None:
            grad_lse = torch.zeros_like(lse)
        grad_out = grad_out.contiguous()
        grad_lse = grad_lse.contiguous()
        for span in ctx.spans:
            _bias_backward[(triton.cdiv(span.query_stop - span.query_start, 32), heads)](
                q,
                k,
                v,
                relative,
                out,
                lse,
                grad_out,
                grad_lse,
                indices,
                starts,
                gradient,
                span.query_stop,
                k.shape[0],
                heads,
                k.shape[1],
                dim,
                extent,
                dim**-0.5,
                extent - 1 if ctx.window is None else ctx.window,
                32,
                64,
                max(16, triton.next_power_of_2(dim)),
                span.query_start,
                32,
                num_warps=4,
            )
        return grad_out, grad_lse, None, None, None, gradient, None, None, None


@cache
def _relative_score(extent: int):
    # Match the sampler's relative-bias callback in inkling_common/attn.py.
    @cute.jit
    def score_mod(
        scores: cute.TensorSSA,
        b_idx: cute.TensorSSA,
        h_idx: cute.TensorSSA,
        q_idx: cute.TensorSSA,
        kv_idx: cute.TensorSSA,
        seqlen_info: SeqlenInfoQK,
        aux_tensors: list[cute.Tensor],
    ) -> cute.TensorSSA:
        bias = aux_tensors[0]
        distance = (q_idx + seqlen_info.seqlen_k - seqlen_info.seqlen_q) - kv_idx
        global_q = seqlen_info.offset_q + q_idx
        d = distance[0]
        index = d if d >= 0 else 0
        index = index if index < extent else extent - 1
        value = bias[global_q[0], h_idx[0], index]
        value = Float32(value) if d == index else Float32(0.0)
        return scores + value

    return score_mod


@cute.jit
def _score_backward(grad, score, batch_idx, head_idx, q_idx, kv_idx, seqlen_info, aux_tensors):
    return grad


def relative_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    seqlens: list[int],
    *,
    window: int | None,
    block_mask_cache: dict,
    query_indices: torch.Tensor | None = None,
    autotune: bool = True,
    query_spans: Sequence[AttentionSpan] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_mask_cache, autotune
    if query_spans is None:
        if query_indices is not None:
            raise ValueError("context-parallel FlashAttention requires host query spans")
        query_spans, offset = [], 0
        for length in seqlens:
            query_spans.append(AttentionSpan(offset, offset + length, offset, offset + length))
            offset += length
    outputs, normalizers = [], []
    for span in query_spans:
        query = slice(span.query_start, span.query_stop)
        keys = slice(span.key_start, span.key_stop)
        out, lse = flash_attn_func(
            q[query].unsqueeze(0),
            k[keys].unsqueeze(0),
            v[keys].unsqueeze(0),
            causal=True,
            window_size=(window, 0),
            score_mod=_relative_score(rel_logits.shape[-1]),
            score_mod_bwd=_score_backward,
            aux_tensors=[rel_logits[query].detach().contiguous()],
            return_lse=True,
        )
        outputs.append(out.squeeze(0))
        normalizers.append(lse.squeeze(0).transpose(0, 1))
    out, lse = torch.cat(outputs), torch.cat(normalizers)
    if torch.is_grad_enabled() and rel_logits.requires_grad:
        out, lse = _RelativeBiasGradient.apply(out, lse, q, k, v, rel_logits, query_indices, query_spans, window)
    return out, lse
