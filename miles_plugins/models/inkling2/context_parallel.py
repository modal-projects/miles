"""Packed zigzag context shards with differentiable full-sequence gathers."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.distributed.nn.functional import all_gather


@dataclass(frozen=True)
class AttentionSpan:
    """A local query slice and its causal KV prefix in the full packed stream."""

    query_start: int
    query_stop: int
    key_start: int
    key_stop: int


@dataclass(frozen=True)
class ContextLayout:
    seqlens: tuple[int, ...]
    indices: torch.Tensor
    restore_order: torch.Tensor
    spans: tuple[AttentionSpan, ...]

    @classmethod
    def build(cls, seqlens: Sequence[int], rank: int, size: int, device: torch.device) -> "ContextLayout":
        if size < 2 or not 0 <= rank < size:
            raise ValueError("context layout requires a valid rank and CP size >= 2")
        if any(length <= 0 or length % (2 * size) for length in seqlens):
            raise ValueError("packed context lengths must be positive multiples of 2 * CP")
        by_rank, spans_by_rank = [], []
        for peer in range(size):
            pieces, spans, offset, local_offset = [], [], 0, 0
            for length in seqlens:
                width = length // (2 * size)
                for chunk in (peer, 2 * size - peer - 1):
                    stop = offset + (chunk + 1) * width
                    spans.append(AttentionSpan(local_offset, local_offset + width, offset, stop))
                    pieces.append(torch.arange(stop - width, stop, device=device))
                    local_offset += width
                offset += length
            by_rank.append(torch.cat(pieces))
            spans_by_rank.append(tuple(spans))
        return cls(tuple(seqlens), by_rank[rank], torch.cat(by_rank).argsort(), spans_by_rank[rank])

    def gather(self, tensor: torch.Tensor, group: torch.distributed.ProcessGroup) -> torch.Tensor:
        if tensor.shape[0] != self.indices.numel():
            raise ValueError("projected tokens do not match the packed context shard")
        return torch.cat(all_gather(tensor.contiguous(), group=group), dim=0).index_select(0, self.restore_order)

    def local(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.indices)
