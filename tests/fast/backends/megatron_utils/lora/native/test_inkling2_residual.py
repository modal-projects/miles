"""Token chunking preserves the residual depth softmax and its gradients."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from miles_plugins.models.inkling2 import residual


@pytest.mark.parametrize("normalize_values", [False, True])
@pytest.mark.parametrize("partial_addend", [False, True])
@pytest.mark.parametrize("queries", [1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_chunked_residual_mix_preserves_values_and_checkpointed_gradients(
    monkeypatch, normalize_values, partial_addend, queries, dtype
):
    torch.manual_seed(71)
    bank = torch.randn(11, 2, 4, 7, dtype=dtype)
    query = torch.randn(queries, 7)
    addend = torch.randn(11, 2, 7, dtype=dtype)
    results = []
    for chunked in (False, True):
        b, q, a = [value.clone().requires_grad_() for value in (bank, query, addend)]
        monkeypatch.setattr(residual, "_MAX_MIX_ELEMENTS", 4 * 2 * 7 * (4 if chunked else 11))

        def mix(b, q, a):
            return tuple(
                residual.attn_res_mix(
                    list(b.unbind(-2)),
                    q,
                    normalize_values=normalize_values,
                    partial_addend=a if partial_addend else None,
                )
            )

        outputs = checkpoint(mix, b, q, a, use_reentrant=True)
        # The last two tokens represent a separate, unscored padding segment.
        sum(out[:-2].square().sum() for out in outputs).backward()
        assert torch.count_nonzero(b.grad[-2:]) == 0
        if partial_addend:
            assert torch.count_nonzero(a.grad[-2:]) == 0
        results.append((outputs, b.grad, q.grad, a.grad))
    torch.testing.assert_close(
        results[1],
        results[0],
        rtol=0.02 if dtype == torch.bfloat16 else 2e-5,
        atol=0.02 if dtype == torch.bfloat16 else 2e-5,
    )


def test_residual_chunks_bound_each_depth_bank(monkeypatch):
    monkeypatch.setattr(residual, "_MAX_MIX_ELEMENTS", 4 * 7 * 3)
    sizes = []
    original = residual._attn_res_mix

    def record(sources, *args, **kwargs):
        sizes.append(len(sources) * sources[0].numel())
        return original(sources, *args, **kwargs)

    monkeypatch.setattr(residual, "_attn_res_mix", record)
    sources = [torch.ones(11, 1, 7) for _ in range(4)]
    (out,) = residual.attn_res_mix(sources, torch.zeros(1, 7), normalize_values=False)
    assert sizes == [84, 84, 84, 56]
    torch.testing.assert_close(out, sources[0], rtol=0, atol=0)
