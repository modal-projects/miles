"""Packed zigzag context shards with differentiable full-sequence gathers."""

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch.distributed.nn.functional import all_gather


@dataclass(frozen=True)
class ContextLayout:
    seqlens: tuple[int, ...]
    indices: torch.Tensor
    restore_order: torch.Tensor

    @classmethod
    def build(cls, seqlens: Sequence[int], rank: int, size: int, device: torch.device) -> "ContextLayout":
        if size < 2 or not 0 <= rank < size:
            raise ValueError("context layout requires a valid rank and CP size >= 2")
        if any(length <= 0 or length % (2 * size) for length in seqlens):
            raise ValueError("packed context lengths must be positive multiples of 2 * CP")
        by_rank = []
        for peer in range(size):
            pieces, offset = [], 0
            for length in seqlens:
                width = length // (2 * size)
                for chunk in (peer, 2 * size - peer - 1):
                    pieces.append(torch.arange(offset + chunk * width, offset + (chunk + 1) * width, device=device))
                offset += length
            by_rank.append(torch.cat(pieces))
        return cls(tuple(seqlens), by_rank[rank], torch.cat(by_rank).argsort())

    def gather(self, tensor: torch.Tensor, group: torch.distributed.ProcessGroup) -> torch.Tensor:
        if tensor.shape[0] != self.indices.numel():
            raise ValueError("projected tokens do not match the packed context shard")
        return torch.cat(all_gather(tensor.contiguous(), group=group), dim=0).index_select(0, self.restore_order)

    def local(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.index_select(0, self.indices)
