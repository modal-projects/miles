"""Long-context output scaling preserves logprobs and first-order gradients."""

from types import SimpleNamespace

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from miles_plugins.models.inkling2.memory import (
    _ActivationOffloader,
    offload_saved_tensors,
    offloaded_softcap_logits,
    residual_context,
)


@pytest.mark.parametrize("vocab_start,vocab_size", [(0, 13), (8, 13), (16, 13)])
@pytest.mark.parametrize("reuse_output", [False, True])
def test_offloaded_logits_match_scaling_and_mask_gradients(vocab_start, vocab_size, reuse_output):
    torch.manual_seed(13)
    source = torch.randn(7, 1, 11, dtype=torch.float64) * 30
    actual_input = source.clone().requires_grad_()
    expected_input = source.clone().requires_grad_()
    logits = actual_input * 1
    output = offloaded_softcap_logits(logits, 30.0, vocab_start, vocab_size, chunk_rows=3)
    expected = 30 * torch.tanh(expected_input / 30)
    valid = max(0, min(source.shape[-1], vocab_size - vocab_start))
    expected = expected.masked_fill(torch.arange(source.shape[-1]) >= valid, torch.finfo(source.dtype).min)
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
    assert output.data_ptr() == logits.data_ptr()
    gradient = output.detach() if reuse_output else torch.randn_like(output)
    reference_gradient = gradient.clone()
    (actual_grad,) = torch.autograd.grad(output, actual_input, gradient)
    (expected_grad,) = torch.autograd.grad(expected, expected_input, reference_gradient)
    torch.testing.assert_close(actual_grad, expected_grad, rtol=1e-14, atol=1e-14)
    if not reuse_output:
        torch.testing.assert_close(gradient, reference_gradient, rtol=0, atol=0)


def test_offloaded_logits_without_autograd():
    source = torch.randn(5, 11)
    expected = 30 * torch.tanh(source / 30)
    expected[:, 9:] = torch.finfo(source.dtype).min
    actual = offloaded_softcap_logits(source, 30.0, 0, 9, chunk_rows=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_offloaded_layer_preserves_checkpoint_recomputation_gradients():
    class Layer(torch.nn.Module):
        def __init__(self, enabled):
            super().__init__()
            self.config = SimpleNamespace(inkling2=SimpleNamespace(long_context=enabled))
            self.weight = torch.nn.Parameter(torch.randn(11, 11, dtype=torch.float64))

        @offload_saved_tensors
        def forward(self, value):
            return torch.tanh(value @ self.weight).square()

    reference, actual = Layer(False), Layer(True)
    actual.load_state_dict(reference.state_dict())
    x = torch.randn(7, 11, dtype=torch.float64, requires_grad=True)
    y = x.detach().clone().requires_grad_()
    checkpoint(reference, x, use_reentrant=True).sum().backward()
    checkpoint(actual, y, use_reentrant=True).sum().backward()
    torch.testing.assert_close(y.grad, x.grad, rtol=0, atol=0)
    torch.testing.assert_close(actual.weight.grad, reference.weight.grad, rtol=0, atol=0)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_activation_offload_preserves_resident_parameter_views(requires_grad):
    weight = torch.nn.Parameter(torch.randn(11, 7), requires_grad=requires_grad)
    offloader = _ActivationOffloader([weight])
    view = weight[2:].t()
    packed_weight = offloader.pack(view)
    assert isinstance(packed_weight, torch.Tensor)
    assert packed_weight.untyped_storage().data_ptr() == weight.untyped_storage().data_ptr()
    torch.testing.assert_close(offloader.unpack(packed_weight), view, rtol=0, atol=0)
    activation = torch.randn_like(view)
    packed_activation = offloader.pack(activation)
    assert isinstance(packed_activation, tuple)
    torch.testing.assert_close(offloader.unpack(packed_activation), activation, rtol=0, atol=0)


@pytest.mark.parametrize("updated", [False, True])
def test_checkpointed_context_reuse_preserves_identity_and_gradients(updated):
    torch.manual_seed(23)
    source = torch.randn(7, 1, 11, dtype=torch.float64)
    bank = torch.randn(7, 1, 3, 11, dtype=torch.float64)
    results = []
    for reuse in (False, True):
        value, context = source.clone().requires_grad_(), bank.clone().requires_grad_()

        def layer(value, context, reuse=reuse):
            blocks = list(context.unbind(-2))
            output = torch.tanh(value + sum(blocks))
            if updated:
                blocks.append(value)
            return output, residual_context(blocks, context, updated=updated or not reuse)

        output, returned_context = checkpoint(layer, value, context, use_reentrant=True)
        if reuse and not updated:
            assert returned_context.data_ptr() == context.data_ptr()
        (output.square().sum() + returned_context.square().sum()).backward()
        results.append((output.detach(), returned_context.detach(), value.grad, context.grad))
    for actual, expected in zip(results[1], results[0], strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
