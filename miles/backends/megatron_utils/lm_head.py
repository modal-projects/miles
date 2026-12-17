"""``--log-probs-backend fused_lm_head``: the model returns the output layer's input instead of its logits.

``GPTModel``'s ``output_processor`` hook runs in place of the vocab-parallel output layer. The processor
gathers the layer's input over the tensor-parallel group and returns it as ``[b, s, h]``; the loss then runs
the output layer itself on the rows it scores, a tile at a time (``fused_lm_head_log_probs_and_entropy``),
through ``LMHeadContext.project``.
"""

import inspect
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import torch
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.utils import unwrap_model

from miles.backends.megatron_utils.megatron_config import ACTOR_ROLE


@dataclass
class LMHeadContext:
    """One micro-batch's output layer, recorded by ``hidden_states_output_processor`` during the forward."""

    output_layer: torch.nn.Module | None = None
    output_weight: torch.Tensor | None = None  # the shared embedding when tied; None: the layer's own weight
    scale_logits: Callable[[torch.Tensor], torch.Tensor] | None = None  # GPTModel's MuP output scaling

    def project(self, hidden_rows: torch.Tensor, rows: torch.Tensor | None = None) -> torch.Tensor:
        """``[n, h]`` rows, whole on every TP rank, to this rank's ``[n, V / TP]`` logits; called once per tile
        by ``fused_lm_head_log_probs_and_entropy``.

        Runs the output layer itself, which sums the hidden gradient over TP in its backward; the rows are
        already gathered, so its own sequence-parallel gather is off, here and when checkpointing replays it.
        """
        base_layer = _base_output_layer(self.output_layer)
        weight = (
            self.output_weight
            if self.output_weight is not None
            else getattr(base_layer, "weight", None)  # config-access-exempt: nn.Module weight attribute
        )
        if weight is not None and hidden_rows.dtype != weight.dtype:
            # combined-1F1B PostProcessNode unconditionally upcasts outputs via float16_to_fp32.
            hidden_rows = hidden_rows.to(weight.dtype)
        with _sequence_parallel_off(self.output_layer), _tile_adapter_splits(self.output_layer, rows):
            logits, _ = self.output_layer(
                hidden_rows.unsqueeze(1), weight=self.output_weight, runtime_gather_output=False
            )
        if self.scale_logits is not None:
            logits = self.scale_logits(logits)
        return logits.squeeze(1)


def _base_output_layer(output_layer: torch.nn.Module) -> torch.nn.Module:
    # config-access-exempt: Bridge MultiLoRALinear wraps the Megatron output layer in `to_wrap`.
    return output_layer.to_wrap if hasattr(output_layer, "tokens_per_adapter_splits") else output_layer


def _compute_tiled_splits(original: Sequence[int], rows: torch.Tensor) -> tuple[int, ...]:
    """Derive per-slot token counts for ``rows`` (sorted ascending) from full-microbatch slot counts."""
    boundaries = torch.tensor(list(accumulate(original))[:-1], dtype=rows.dtype, device=rows.device)
    cuts = torch.searchsorted(rows, boundaries).tolist()
    return tuple(b - a for a, b in zip((0, *cuts), (*cuts, rows.numel()), strict=True))


@contextmanager
def _sequence_parallel_off(output_layer: torch.nn.Module) -> Iterator[None]:
    layer = _base_output_layer(output_layer)
    sequence_parallel = layer.sequence_parallel
    layer.sequence_parallel = False
    try:
        yield
    finally:
        layer.sequence_parallel = sequence_parallel


@contextmanager
def _tile_adapter_splits(output_layer: torch.nn.Module, rows: torch.Tensor | None) -> Iterator[None]:
    """Give a multi-LoRA output layer (Bridge or Native) the slot counts for the selected, ordered rows."""
    # config-access-exempt: Bridge MultiLoRALinear exposes tokens_per_adapter_splits on the wrapper.
    if hasattr(output_layer, "tokens_per_adapter_splits"):
        if rows is None:
            raise ValueError("multi-LoRA output projection needs source row indices")
        if output_layer.to_wrap.config.tensor_model_parallel_size != 1:
            raise ValueError("multi-LoRA fused output projection needs tensor parallel size 1")
        original = output_layer.tokens_per_adapter_splits
        if original is None:
            raise ValueError("multi-LoRA output projection needs adapter token splits")
        output_layer.tokens_per_adapter_splits = _compute_tiled_splits(original, rows)
        try:
            yield
        finally:
            output_layer.tokens_per_adapter_splits = original
        return

    # config-access-exempt: Native Multi-LoRA LMHeadSpec records its adapter on output_layer.
    native_adapter = getattr(output_layer, "_native_lora_adapter", None)
    if native_adapter is not None and hasattr(native_adapter, "token_counts_by_slot"):
        if rows is None:
            raise ValueError("multi-LoRA output projection needs source row indices")
        original = native_adapter.token_counts_by_slot
        if original is None:
            raise ValueError("multi-LoRA output projection needs adapter token splits")
        native_adapter.token_counts_by_slot = _compute_tiled_splits(original, rows)
        try:
            yield
        finally:
            native_adapter.token_counts_by_slot = original
        return

    yield


def hidden_states_output_processor(
    *,
    hidden_states: torch.Tensor,
    output_layer: torch.nn.Module,
    output_weight: torch.Tensor | None,
    context: LMHeadContext,
    scale_logits: Callable[[torch.Tensor], torch.Tensor] | None = None,  # absent before Megatron had MuP
    **_: Any,
) -> torch.Tensor:
    """``GPTModel`` ``output_processor``: the ``[s, b, h]`` decoder output as ``[b, s, h]``, whole on every TP rank.

    With sequence parallelism the gather's backward only splits the gradient back: ``project`` has already
    summed it over the group, tile by tile.
    """
    layer = _base_output_layer(output_layer)
    if layer.sequence_parallel:
        # no backward reduce-scatter here: project runs the layer with SP off, whose backward all-reduces dhidden
        hidden_states = gather_from_sequence_parallel_region(
            hidden_states, tensor_parallel_output_grad=False, group=layer.tp_group
        )
    context.output_layer = output_layer
    context.output_weight = output_weight
    context.scale_logits = scale_logits
    return hidden_states.transpose(0, 1).contiguous()


def lm_head_forward_kwargs(
    args: Any, model_chunks: Sequence[torch.nn.Module]
) -> tuple[dict[str, Any], LMHeadContext | None]:
    """The model kwargs that switch the output layer to ``hidden_states_output_processor``, and their context.

    Empty unless ``--log-probs-backend fused_lm_head`` and the actor's model: the critic's value head keeps its output.
    """
    if args.log_probs_backend != "fused_lm_head" or model_chunks[0].role != ACTOR_ROLE:
        return {}, None
    context = LMHeadContext()
    return {"output_processor": hidden_states_output_processor, "output_processor_context": context}, context


def check_model_takes_output_processor(model_chunks: Sequence[torch.nn.Module]) -> None:
    """Fail at model build, not at the first forward, on a model without ``GPTModel``'s hook (e.g. ``HybridModel``)."""
    for chunk in model_chunks:
        module = unwrap_model(chunk)
        # the class's forward: in bridge mode miles wraps the instance's in a (*args, **kwargs) pass-through
        signature = inspect.signature(type(module).forward)
        if "output_processor" not in signature.parameters and not (
            type(module).__name__ == "Qwen3VLModel"
            and any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
        ):
            raise ValueError(
                f"--log-probs-backend fused_lm_head needs a model whose forward takes output_processor "
                f"(GPTModel); {type(module).__name__} does not"
            )
