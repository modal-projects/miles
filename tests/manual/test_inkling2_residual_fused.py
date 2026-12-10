"""Check CUDA residual mixtures, strided banks, frozen queries, and their gradients.

Run with the Inkling2 CUDA release stack. --full-width also measures a CP8 shard.
"""

import argparse
import time

import torch

from miles_plugins.models.inkling2.residual import attn_res_mix as eager_mix
from miles_plugins.models.inkling2.residual_fused import attn_res_mix as fused_mix


def check_case(sources, queries, *, normalize, addend):
    inputs = [*sources, *([] if addend is None else [addend])]
    if queries.requires_grad:
        inputs.append(queries)
    reference = eager_mix(sources, queries, normalize_values=normalize, partial_addend=addend)
    weights = [torch.randn_like(value) for value in reference]
    gradients = torch.autograd.grad(sum((x * w).sum() for x, w in zip(reference, weights, strict=True)), inputs)
    actual = fused_mix(sources, queries, normalize_values=normalize, partial_addend=addend)
    actual_gradients = torch.autograd.grad(sum((x * w).sum() for x, w in zip(actual, weights, strict=True)), inputs)
    for value, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, expected, atol=2e-5, rtol=2e-4)
    for value, expected in zip(actual_gradients, gradients, strict=True):
        error = (value.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-12)
        assert error < 0.005, error
        torch.testing.assert_close(value, expected, atol=0.03125, rtol=0.025)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-width", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(99)
    torch.set_num_threads(4)
    for count, queries_count in ((2, 1), (7, 3), (9, 1)):
        for normalize in (False, True):
            for has_addend in (False, True):
                bank = torch.randn(257, 1, count, 128, device="cuda", dtype=torch.bfloat16)
                sources = [value.detach().requires_grad_() for value in bank.unbind(-2)]
                queries = torch.randn(queries_count, 128, device="cuda")
                addend = torch.randn_like(sources[0], requires_grad=True) if has_addend else None
                check_case(sources, queries, normalize=normalize, addend=addend)
                print("STRIDED_RESIDUAL_PARITY", count, queries_count, normalize, has_addend, flush=True)
    queries.requires_grad_()
    check_case(sources, queries, normalize=True, addend=addend)
    print("TRAINABLE_QUERY_FALLBACK_PARITY", flush=True)
    if args.full_width:
        for count, queries_count, normalize in ((7, 3, True), (9, 1, False)):
            sources = [
                torch.randn(8208, 1, 4608, device="cuda", dtype=torch.bfloat16, requires_grad=True)
                for _ in range(count)
            ]
            queries = torch.randn(queries_count, 4608, device="cuda")
            for backend, mix in (("eager", eager_mix), ("fused", fused_mix)):
                for step in range(4):
                    for source in sources:
                        source.grad = None
                    torch.cuda.synchronize()
                    started = time.monotonic()
                    outputs = mix(sources, queries, normalize_values=normalize)
                    sum(value.square().mean() for value in outputs).backward()
                    torch.cuda.synchronize()
                    print(
                        "RESIDUAL_TIMING", count, queries_count, backend, step, time.monotonic() - started, flush=True
                    )
    print("FUSED_RESIDUAL_PARITY_PASSED", flush=True)


if __name__ == "__main__":
    main()
