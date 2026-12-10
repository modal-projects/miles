"""Packed convolution halos stay exact when computing only local context outputs."""

from copy import deepcopy

import pytest
import torch

from miles_plugins.models.inkling2.context_parallel import ContextLayout
from miles_plugins.models.inkling2.convolution import short_conv


@pytest.mark.parametrize("size,rank", [(2, 0), (4, 1), (8, 7)])
@pytest.mark.parametrize("dynamic", [False, True])
def test_selected_context_convolution_matches_full_outputs_and_all_gradients(size, rank, dynamic):
    torch.manual_seed(41)
    lengths = [4 * size, 6 * size]
    total = sum(lengths)
    inputs = [
        torch.randn(total, 8, dtype=torch.float64, requires_grad=True),
        torch.randn(4, 8, dtype=torch.float64, requires_grad=True),
    ]
    if dynamic:
        inputs.append(torch.randn(total, 2, 4, dtype=torch.float64, requires_grad=True))
    reference = deepcopy(inputs)
    layout = ContextLayout.build(lengths, rank, size, torch.device("cpu"))
    positions = torch.cat([torch.arange(length) for length in lengths])
    expected = layout.local(
        short_conv(reference[0], positions, reference[1], dynamic_weight=reference[2] if dynamic else None)
    )
    actual = short_conv(
        inputs[0], positions, inputs[1], dynamic_weight=inputs[2] if dynamic else None, query_indices=layout.indices
    )
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    gradient = torch.randn_like(actual)
    (actual * gradient).sum().backward()
    (expected * gradient).sum().backward()
    for value, ref in zip(inputs, reference, strict=True):
        torch.testing.assert_close(value.grad, ref.grad, atol=2e-6, rtol=1e-6)
