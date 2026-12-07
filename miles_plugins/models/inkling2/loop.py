"""Mini's fixed-pass decoder, ported from radixark/miles#4981 to Megatron.

The same layer objects (and adapter slots) are visited on every pass. Cross-pass
banks stay in the autograd graph and belong to this forward call only.
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LoopConfig:
    core_start: int
    core_end: int
    num_passes: int
    gate_rank: int

    @classmethod
    def from_text_config(cls, text: dict) -> "LoopConfig | None":
        loop = text.get("loop_config")
        if loop is None:
            return None
        if loop.get("is_varloop", False):
            raise ValueError("Inkling2 Mini requires fixed-pass loops")
        config = cls(**{key: loop[key] for key in cls.__dataclass_fields__})
        if not 0 < config.core_start < config.core_end < text["num_hidden_layers"]:
            raise ValueError("Inkling2 Mini requires a prelude, core, and coda")
        if config.num_passes < 1 or config.gate_rank < 1:
            raise ValueError("Inkling2 Mini loop passes and gate rank must be positive")
        return config


class MessageController(nn.Module):
    def __init__(self, hidden: int, rank: int):
        super().__init__()
        self.down_weight = nn.Parameter(torch.zeros(rank, 2 * hidden, dtype=torch.float32))
        self.gain_weight = nn.Parameter(torch.zeros(hidden, rank, dtype=torch.float32))
        self.forget_weight = nn.Parameter(torch.zeros(hidden, rank, dtype=torch.float32))

    def forward(self, destination: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
        sources = torch.stack((destination.float(), message.float()), dim=-2)
        sources = sources * torch.rsqrt(sources.square().mean(-1, keepdim=True) + 1e-6)
        hidden = F.linear(sources.flatten(-2).bfloat16(), self.down_weight.bfloat16())
        gain = F.linear(hidden, self.gain_weight.bfloat16()).float()
        forget = F.linear(hidden, self.forget_weight.bfloat16()).float()
        return (1 - forget.tanh()) * destination.float() + gain.tanh() * message.float()


class LoopQueries(nn.Module):
    def __init__(self, hidden: int, layers: int):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(2 * layers, hidden, dtype=torch.float32))
        self.kv_queries = nn.Parameter(torch.zeros(2 * layers, hidden, dtype=torch.float32))

    def forward(self, bank: list[torch.Tensor], index: int, module: str) -> torch.Tensor:
        queries = self.queries if module in ("attn", "mlp") else self.kv_queries
        query = queries[2 * index + int(module in ("mlp", "v"))]
        values = torch.stack([value.float() for value in bank])
        normalized = values * torch.rsqrt(values.square().mean(-1, keepdim=True) + 1e-6)
        scores = (normalized * (query * query.shape[-1] ** -0.5)).sum(-1)
        return (scores.softmax(dim=0).unsqueeze(-1) * normalized).sum(0)


def run_loop(
    layers: nn.ModuleList,
    partial: torch.Tensor,
    loop: LoopConfig,
    queries: LoopQueries,
    run_layer: Callable,
) -> torch.Tensor:
    blocks: list[torch.Tensor] = []
    for layer in layers[: loop.core_start]:
        partial, blocks = run_layer(layer, partial, blocks, None)
    prelude_blocks, prelude_partial = list(blocks), partial
    for pass_index in range(loop.num_passes):
        bank = None
        if pass_index:
            bank = [*blocks[len(prelude_blocks) + 1 :], partial]
            blocks, partial = list(prelude_blocks), prelude_partial
        for index, layer in enumerate(layers[loop.core_start : loop.core_end]):
            messages = None if bank is None else (queries, bank, index)
            partial, blocks = run_layer(layer, partial, blocks, messages)
    for layer in layers[loop.core_end :]:
        partial, blocks = run_layer(layer, partial, blocks, None)
    return partial


def run_layer(layer, partial, blocks, messages, packed_seq_params, recompute: bool):
    count = len(blocks)
    bank = [] if messages is None else messages[1]

    def forward(partial_, *tensors):
        context = torch.stack(tensors[:count], dim=-2) if count else None
        loop_messages = None if messages is None else (messages[0], list(tensors[count:]), messages[2])
        output, context = layer(
            partial_, context=context, packed_seq_params=packed_seq_params, loop_messages=loop_messages
        )
        return output, *context.unbind(-2)

    if recompute and torch.is_grad_enabled():
        output, *new_blocks = checkpoint(forward, partial, *blocks, *bank, use_reentrant=False)
    else:
        output, *new_blocks = forward(partial, *blocks, *bank)
    return output, new_blocks
