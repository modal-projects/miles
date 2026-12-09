"""Causal short convolutions over packed full streams and selected context shards."""

import torch
import torch.nn.functional as F


def short_conv(
    x: torch.Tensor,
    positions: torch.Tensor,
    static_weight: torch.Tensor,
    *,
    dynamic_weight: torch.Tensor | None = None,
    query_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Residual causal short convolution over packed sequences ([T, C] -> [T, C]).

    ``static_weight`` is [W, C] indexed by lag (lag 0 is the current token).
    ``dynamic_weight`` is [T, heads, W]; it is shared by the channels of a head and added
    to the static weight. The output is scaled by (W * (2 if dynamic else 1) + 1) ** -0.5.
    """
    width = static_weight.shape[0]
    weight = static_weight.float().unsqueeze(0)
    if query_indices is not None:
        positions = positions.index_select(0, query_indices)
        if dynamic_weight is not None:
            dynamic_weight = dynamic_weight.index_select(0, query_indices)
    if dynamic_weight is not None:
        head_dim = x.shape[-1] // dynamic_weight.shape[1]
        dynamic = dynamic_weight.float().repeat_interleave(head_dim, dim=1).transpose(1, 2)
        weight = weight + dynamic
    xf = x.float()
    out = xf if query_indices is None else xf.index_select(0, query_indices)
    for lag in range(width):
        shifted = (
            F.pad(xf, (0, 0, lag, 0))[: xf.shape[0]]
            if query_indices is None
            else xf.index_select(0, (query_indices - lag).clamp_min(0))
        )
        shifted = shifted * (positions >= lag).unsqueeze(-1)
        out = out + weight[:, lag] * shifted
    scale = (width * (2 if dynamic_weight is not None else 1) + 1) ** -0.5
    return (out * scale).to(x.dtype)
