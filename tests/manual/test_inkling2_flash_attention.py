"""Check FA4 outputs, LSE gradients, and learned-bias gradients against FlexAttention.

Requires the Inkling2 CUDA release stack. For a full-width context shard:

    python tests/manual/test_inkling2_flash_attention.py --tokens 65536 --full-width --context-parallel-size 8 --rank 7
"""

import argparse
import json
import time

import torch

from miles_plugins.models.inkling2.context_parallel import ContextLayout
from miles_plugins.models.inkling2.flash_attention import relative_attention as flash_attention
from miles_plugins.models.inkling2.ops import relative_attention as flex_attention


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--full-width", action="store_true")
    parser.add_argument("--context-parallel-size", type=int, default=2)
    parser.add_argument("--rank", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(9)
    torch.set_num_threads(4)
    lengths = [args.tokens, 128]
    device = torch.device("cuda")
    layout = ContextLayout.build(lengths, args.rank, args.context_parallel_size, device)
    tokens = layout.indices.numel()
    heads, kv_heads, dim, extent = (48, 8, 128, 1024) if args.full_width else (4, 2, 16, 16)
    values = [
        torch.randn(tokens, heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(sum(lengths), kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(sum(lengths), kv_heads, dim, device=device, dtype=torch.bfloat16, requires_grad=True),
        torch.randn(tokens, heads, extent, device=device, dtype=torch.bfloat16, requires_grad=True),
    ]
    gradient = torch.randn_like(values[0]) / tokens
    lse_gradient = torch.randn(tokens, heads, device=device) / tokens
    padding = layout.indices >= args.tokens
    gradient[padding] = 0
    lse_gradient[padding] = 0
    for window in (extent - 1, None):
        reference = None
        for name, attend in (("flex", flex_attention), ("fa4", flash_attention)):
            cache = {}
            kwargs = {"query_spans": layout.spans} if name == "fa4" else {}
            for step in range(3):
                for value in values:
                    value.grad = None
                torch.cuda.synchronize()
                started = time.monotonic()
                out, lse = attend(
                    *values,
                    lengths,
                    window=window,
                    block_mask_cache=cache,
                    query_indices=layout.indices,
                    autotune=False,
                    **kwargs,
                )
                ((out.float() * gradient).sum() + (lse * lse_gradient).sum()).backward()
                torch.cuda.synchronize()
                assert all(torch.isfinite(value.grad).all() for value in values)
                assert not torch.count_nonzero(values[0].grad[padding])
                assert not torch.count_nonzero(values[3].grad[padding])
                assert not torch.count_nonzero(values[1].grad[args.tokens :])
                assert not torch.count_nonzero(values[2].grad[args.tokens :])
                print(
                    "ATTENTION_PARITY_TIMING",
                    json.dumps(dict(backend=name, step=step, window=window, seconds=time.monotonic() - started)),
                    flush=True,
                )
            result = (out.detach().cpu(), lse.detach().cpu(), [value.grad.cpu() for value in values])
            if reference is None:
                reference = result
            else:
                torch.testing.assert_close(result[0], reference[0], atol=0.01, rtol=0.05)
                torch.testing.assert_close(result[1], reference[1], atol=1e-4, rtol=1e-4)
                for actual, expected in zip(result[2], reference[2], strict=True):
                    error = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
                    assert error < 0.02, error
                    torch.testing.assert_close(actual, expected, atol=2e-6 if args.full_width else 5e-5, rtol=0.05)
        print("ATTENTION_OUTPUT_AND_GRADIENT_PARITY_OK", args.tokens, args.rank, window, flush=True)


if __name__ == "__main__":
    main()
