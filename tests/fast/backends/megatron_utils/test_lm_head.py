"""``--log-probs-backend fused_lm_head`` switches the output layer only when asked, and only on models with the hook."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.megatron_utils.lm_head import (
    LMHeadContext,
    check_model_takes_output_processor,
    hidden_states_output_processor,
    lm_head_forward_kwargs,
)


class _ModelWithHook(torch.nn.Module):
    def forward(self, input_ids, *, output_processor=None, output_processor_context=None):
        raise NotImplementedError


class _OutputLayer(torch.nn.Module):  # ColumnParallelLinear's call signature, on one rank
    sequence_parallel = False

    def __init__(self, hidden, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, hidden))

    def forward(self, x, weight=None, runtime_gather_output=None):
        return x @ (self.weight if weight is None else weight).t(), None


class _ModelWithoutHook(torch.nn.Module):  # stands for HybridModel, whose forward has no output_processor
    def forward(self, input_ids):
        raise NotImplementedError


def _model(role):
    chunk = _ModelWithHook()
    chunk.role = role
    return [chunk]


@pytest.mark.parametrize(
    ("backend", "role"),
    [("fused", "actor"), ("torch", "actor"), ("fused_lm_head", "critic")],
    ids=["fused", "torch", "critic"],
)
def test_the_model_keeps_its_output_unless_fused_lm_head_on_the_actor(backend, role):
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend=backend), _model(role)) == ({}, None)


def test_other_backends_never_read_the_role():
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused"), [_ModelWithHook()]) == ({}, None)


def test_fused_lm_head_on_the_actor_passes_the_processor_and_its_context():
    kwargs, context = lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused_lm_head"), _model("actor"))
    assert kwargs["output_processor"] is hidden_states_output_processor
    assert kwargs["output_processor_context"] is context
    assert isinstance(context, LMHeadContext) and context.output_layer is None


@pytest.mark.parametrize("scale", [None, 0.5], ids=["megatron_without_mup", "mup"])
def test_project_scales_the_logits_as_the_model_would(scale):
    layer, context = _OutputLayer(hidden=8, vocab=16), LMHeadContext()
    hidden = hidden_states_output_processor(
        hidden_states=torch.randn(4, 1, 8),
        output_layer=layer,
        output_weight=None,
        context=context,
        **({} if scale is None else {"scale_logits": lambda logits: logits * scale}),
    )
    rows = hidden.squeeze(0)
    logits = rows @ layer.weight.t()
    torch.testing.assert_close(context.project(rows), logits if scale is None else logits * scale)


def test_project_casts_fp32_hidden_rows_to_output_weight_dtype():
    """combined-1F1B PostProcessNode upcasts postprocess outputs to fp32; project must match weight dtype."""
    layer, context = _OutputLayer(hidden=8, vocab=16).to(torch.bfloat16), LMHeadContext()
    hidden_bf16 = torch.randn(4, 1, 8, dtype=torch.bfloat16)
    hidden = hidden_states_output_processor(
        hidden_states=hidden_bf16,
        output_layer=layer,
        output_weight=None,
        context=context,
    )
    rows_fp32 = hidden.squeeze(0).float()
    expected = rows_fp32.to(torch.bfloat16) @ layer.weight.t()
    out = context.project(rows_fp32)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected)


def test_project_routes_selected_rows_to_their_multi_lora_slots():
    class MultiLoRAOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_wrap = SimpleNamespace(
                sequence_parallel=False, config=SimpleNamespace(tensor_model_parallel_size=1)
            )
            self.tokens_per_adapter_splits = (3, 4, 2)
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            slot_bias = torch.cat([self.biases[i].expand(n, 1) for i, n in enumerate(self.tokens_per_adapter_splits)])
            return x + slot_bias.unsqueeze(1), None

    layer = MultiLoRAOutput()
    context = LMHeadContext(output_layer=layer)
    selected = torch.tensor([1, 2, 4, 7, 8])
    output = context.project(torch.ones(5, 1), selected)
    torch.testing.assert_close(output[:, 0], torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0]))
    output.sum().backward()
    torch.testing.assert_close(layer.biases.grad[:, 0], torch.tensor([2.0, 1.0, 2.0]))
    assert layer.tokens_per_adapter_splits == (3, 4, 2)


def test_project_routes_selected_rows_to_native_multi_lora_slots():
    class NativeMultiLoRAOutput(torch.nn.Module):
        sequence_parallel = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, 1))
            self._native_lora_adapter = SimpleNamespace(token_counts_by_slot=(3, 4, 2))
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            counts = self._native_lora_adapter.token_counts_by_slot
            slot_bias = (
                torch.cat([self.biases[i].expand(n, 1) for i, n in enumerate(counts)])
                if sum(counts)
                else self.biases[:0]
            )
            return x + slot_bias.unsqueeze(1), None

    layer = NativeMultiLoRAOutput()
    context = LMHeadContext(output_layer=layer)
    selected = torch.tensor([1, 2, 4, 7, 8])
    output = context.project(torch.ones(5, 1), selected)
    torch.testing.assert_close(output[:, 0], torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0]))
    output.sum().backward()
    torch.testing.assert_close(layer.biases.grad[:, 0], torch.tensor([2.0, 1.0, 2.0]))
    assert layer._native_lora_adapter.token_counts_by_slot == (3, 4, 2)

    # Empty tile (e.g. empty CP rank) and single-slot case stay well-typed.
    empty_out = context.project(torch.ones(0, 1), torch.empty(0, dtype=torch.long))
    assert empty_out.shape == (0, 1)
    assert layer._native_lora_adapter.token_counts_by_slot == (3, 4, 2)

    layer._native_lora_adapter.token_counts_by_slot = (9,)
    single_out = context.project(torch.ones(2, 1), torch.tensor([2, 6]))
    torch.testing.assert_close(single_out[:, 0], torch.tensor([1.0, 1.0]))
    assert layer._native_lora_adapter.token_counts_by_slot == (9,)


def test_a_model_with_the_hook_is_accepted():
    check_model_takes_output_processor([_ModelWithHook(), _ModelWithHook()])


def test_a_bridge_model_whose_instance_forward_is_wrapped_is_accepted():
    model = _ModelWithHook()
    model.forward = lambda *args, **kwargs: None  # miles' bridge-mode logits-only wrapper
    check_model_takes_output_processor([model])


def test_a_model_without_the_hook_is_rejected_before_the_forward():
    with pytest.raises(ValueError, match="_ModelWithoutHook does not"):
        check_model_takes_output_processor([_ModelWithHook(), _ModelWithoutHook()])
