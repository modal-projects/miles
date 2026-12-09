"""Token-independent attention residual mixtures with bounded indexing and memory."""

import math

import torch

_MAX_MIX_ELEMENTS = 1 << 30


def attn_res_mix(
    sources: list[torch.Tensor],
    queries: torch.Tensor,
    *,
    normalize_values: bool,
    partial_addend: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Mix residual depth independently per token, bounding batched outer products.

    Large depth banks can exceed signed 32-bit indexing in the native Triton
    bmm backward. Token chunks keep intermediates below that limit and reduce
    their peak memory without splitting the depth softmax or hidden reduction.
    """
    rows = max(1, _MAX_MIX_ELEMENTS // (len(sources) * math.prod(sources[0].shape[1:])))
    if sources[0].shape[0] <= rows:
        return _attn_res_mix(sources, queries, normalize_values=normalize_values, partial_addend=partial_addend)
    chunks = [
        _attn_res_mix(
            [source[start : start + rows] for source in sources],
            queries,
            normalize_values=normalize_values,
            partial_addend=None if partial_addend is None else partial_addend[start : start + rows],
        )
        for start in range(0, sources[0].shape[0], rows)
    ]
    return [torch.cat(parts, dim=0) for parts in zip(*chunks, strict=True)]


def _attn_res_mix(
    sources: list[torch.Tensor],
    queries: torch.Tensor,
    *,
    normalize_values: bool,
    partial_addend: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Block attention residual: per token, softmax attention across depth.

    ``sources`` are the completed blocks followed by the current partial block;
    ``partial_addend`` is added to the partial block in fp32 (the attention output of a
    non-boundary layer, which the engine does not round into the partial). Each row of
    ``queries`` ([n_queries, hidden]) yields one fp32 mixture.
    """
    values = torch.stack([s.float() for s in sources])
    if partial_addend is not None:
        values = torch.cat((values[:-1], (values[-1] + partial_addend.float()).unsqueeze(0)))
    inv_rms = torch.rsqrt(values.square().mean(dim=-1) + 1e-6)
    scaled_queries = queries.float() * queries.shape[-1] ** -0.5
    logits = torch.einsum("n...d,qd,n...->q...n", values, scaled_queries, inv_rms)
    probabilities = torch.softmax(logits, dim=-1)
    if normalize_values:
        values = values * inv_rms.unsqueeze(-1)
    return list(torch.einsum("q...n,n...d->q...d", probabilities, values).unbind(0))
