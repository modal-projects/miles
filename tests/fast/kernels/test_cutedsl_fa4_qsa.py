"""Unit tests for SM100 2-CTA head_dim=256 QSA sparse attention."""

from __future__ import annotations

import pytest
import torch

from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import (
    active_generation,
)
from miles.kernels.attention.qsa.cutedsl_fa4_qsa import (
    is_fa4_qsa_supported,
    pack_qsa_selection_bitmask,
    qsa_fa4_2cta_attention,
)


@pytest.mark.parametrize(
    ("head_dim", "block_size", "dtype", "device_type"),
    [
        (128, 4, torch.bfloat16, "cuda"),
        (256, 8, torch.bfloat16, "cuda"),
        (256, 4, torch.float16, "cuda"),
        (256, 4, torch.bfloat16, "cpu"),
    ],
)
def test_is_fa4_qsa_supported_rejects_unsupported_configs(
    head_dim: int,
    block_size: int,
    dtype: torch.dtype,
    device_type: str,
) -> None:
    assert not is_fa4_qsa_supported(head_dim, block_size, dtype, torch.device(device_type))


def test_gen7_registered_in_active_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "gen7_cutedsl_fast_qsa")
    assert active_generation() == "gen7_cutedsl_fast_qsa"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_fa4_qsa_supported(256, 4, torch.bfloat16, torch.device("cuda"))),
    reason="Requires SM100/SM110 GPU with flash_attn.cute",
)
@pytest.mark.parametrize(
    ("seqlens", "mode"),
    [
        ([503, 777, 768], "random"),
        ([1, 13, 129, 512], "random"),
        ([389, 635], "empty_tiles"),
    ],
)
def test_qsa_fa4_2cta_varlen_parity_and_determinism(seqlens: list[int], mode: str) -> None:
    from miles.kernels.attention.qsa.block_sparse_attention import qsa_block_sparse_attention
    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import PackedBlockLayout, packed_positions

    device = torch.device("cuda")
    Hq, Hkv, D = 16, 2, 256
    scale = D**-0.5
    T = sum(seqlens)
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    positions = packed_positions(cu, T)
    layout = PackedBlockLayout(cu, positions, 4)
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)

    if mode == "random":
        k_blks = 65
        sel_idx = torch.full((T, k_blks * 4), -1, dtype=torch.int32, device=device)
        sel_u8 = torch.zeros((T, layout.num_blocks), dtype=torch.uint8, device=device)
        for b_i, L in enumerate(seqlens):
            s0 = int(cu[b_i])
            bb0 = int(blk_base[s0])
            for r in range(L):
                n_b = r // 4 + 1
                chosen = torch.randint(0, n_b, (k_blks - 1,), device=device, dtype=torch.int32)
                tail = torch.tensor([r // 4], device=device, dtype=torch.int32)
                blks_r = torch.cat([chosen, tail])
                toks_r = (blks_r.unsqueeze(-1) * 4 + torch.arange(4, device=device, dtype=torch.int32)).reshape(-1)
                toks_r = torch.where(toks_r <= r, toks_r + s0, -1)
                sel_idx[s0 + r] = toks_r
                sel_u8[s0 + r, bb0 + blks_r.long()] = 1
    else:
        sel_idx = torch.full((T, 8), -1, dtype=torch.int32, device=device)
        sel_u8 = torch.zeros((T, layout.num_blocks), dtype=torch.uint8, device=device)
        for r in range(T):
            s0 = int(tok_base[r])
            p = int(positions[r])
            b = 0 if 256 <= p < 300 else (p // 4)
            for j in range(4):
                if b * 4 + j <= p:
                    sel_idx[r, j] = s0 + b * 4 + j
            sel_u8[r, int(blk_base[r]) + b] = 1

    q = (torch.randn(T, Hq, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    k = (torch.randn(T, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    v = (torch.randn(T, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    do = torch.randn(T, Hq, D, dtype=torch.bfloat16, device=device) * 0.2

    o_ref = qsa_block_sparse_attention(
        q,
        k,
        v,
        sel_u8,
        tok_base,
        (positions + tok_base).to(torch.int32),
        blk_base,
        tok_base,
        layout.block_first_token.to(torch.int32),
        layout.block_last_token.to(torch.int32),
        scale,
        4,
    )
    o_ref.backward(do)

    psel, cu_kb = pack_qsa_selection_bitmask(sel_idx, tok_base, cu, max(seqlens), block_size=4)
    q1 = q.detach().clone().requires_grad_(True)
    k1 = k.detach().clone().requires_grad_(True)
    v1 = v.detach().clone().requires_grad_(True)
    o1 = qsa_fa4_2cta_attention(q1, k1, v1, cu, max(seqlens), psel, cu_kb, scale)
    o1.backward(do)

    for a, b in [(o1, o_ref), (q1.grad, q.grad), (k1.grad, k.grad), (v1.grad, v.grad)]:
        assert not torch.isnan(a).any()
        rel = float(((a.float() - b.float()).norm() / (b.float().norm() + 1e-8)).item())
        assert rel < 0.005, f"rel={rel}"

    # Bit-exact determinism check.
    q2 = q.detach().clone().requires_grad_(True)
    k2 = k.detach().clone().requires_grad_(True)
    v2 = v.detach().clone().requires_grad_(True)
    o2 = qsa_fa4_2cta_attention(q2, k2, v2, cu, max(seqlens), psel, cu_kb, scale)
    o2.backward(do)
    assert torch.equal(o1, o2)
    assert torch.equal(q1.grad, q2.grad)
    assert torch.equal(k1.grad, k2.grad)
    assert torch.equal(v1.grad, v2.grad)


@pytest.mark.skipif(
    not (torch.cuda.is_available() and is_fa4_qsa_supported(256, 4, torch.bfloat16, torch.device("cuda"))),
    reason="Requires SM100/SM110 GPU with flash_attn.cute",
)
@pytest.mark.parametrize("Hkv", [1, 2])
def test_qsa_fa4_sparse_mla_parity_and_determinism(Hkv: int) -> None:
    from miles.kernels.attention.qsa.block_sparse_attention import qsa_block_sparse_attention
    from miles.kernels.attention.qsa.cutedsl_fa4_qsa import qsa_fa4_sparse_mla_attention
    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import PackedBlockLayout, packed_positions

    device = torch.device("cuda")
    Hq, D = 8 * Hkv, 256
    scale = D**-0.5
    seqlens = [512, 768]
    T = sum(seqlens)
    cu = torch.tensor([0, *torch.tensor(seqlens).cumsum(0).tolist()], dtype=torch.int32, device=device)
    positions = packed_positions(cu, T)
    layout = PackedBlockLayout(cu, positions, 4)
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)

    k_blks = 64
    k_pad = 384
    idx_pad = torch.full((1, T, k_pad), -1, dtype=torch.int32, device=device)
    sel_u8 = torch.zeros((T, layout.num_blocks), dtype=torch.uint8, device=device)
    for b_i, L in enumerate(seqlens):
        s0 = int(cu[b_i])
        bb0 = int(blk_base[s0])
        for r in range(L):
            n_b = r // 4 + 1
            perm = torch.randperm(n_b, device=device, dtype=torch.int32)
            chosen = perm[: min(k_blks, n_b)]
            if int(r // 4) not in chosen.tolist():
                chosen[-1] = r // 4
            toks_r = (chosen.unsqueeze(-1) * 4 + torch.arange(4, device=device, dtype=torch.int32)).reshape(-1)
            toks_r = torch.where(toks_r <= r, toks_r + s0, -1)
            idx_pad[0, s0 + r, : toks_r.numel()] = toks_r
            sel_u8[s0 + r, bb0 + chosen.long()] = 1

    q = (torch.randn(T, Hq, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    k = (torch.randn(T, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    v = (torch.randn(T, Hkv, D, dtype=torch.bfloat16, device=device) * 0.2).requires_grad_(True)
    do = torch.randn(T, Hq, D, dtype=torch.bfloat16, device=device) * 0.2

    o_ref = qsa_block_sparse_attention(
        q,
        k,
        v,
        sel_u8,
        tok_base,
        (positions + tok_base).to(torch.int32),
        blk_base,
        tok_base,
        layout.block_first_token.to(torch.int32),
        layout.block_last_token.to(torch.int32),
        scale,
        4,
    )
    o_ref.backward(do)

    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        q1 = q.detach().clone().requires_grad_(True)
        k1 = k.detach().clone().requires_grad_(True)
        v1 = v.detach().clone().requires_grad_(True)
        o1 = qsa_fa4_sparse_mla_attention(q1, k1, v1, idx_pad, scale)
        o1.backward(do)

        for a, b in [(o1, o_ref), (q1.grad, q.grad), (k1.grad, k.grad), (v1.grad, v.grad)]:
            assert not torch.isnan(a).any()
            rel = float(((a.float() - b.float()).norm() / (b.float().norm() + 1e-8)).item())
            assert rel < 0.005, f"rel={rel}"

        q2 = q.detach().clone().requires_grad_(True)
        k2 = k.detach().clone().requires_grad_(True)
        v2 = v.detach().clone().requires_grad_(True)
        o2 = qsa_fa4_sparse_mla_attention(q2, k2, v2, idx_pad, scale)
        o2.backward(do)
        assert torch.equal(o1, o2)
        assert torch.equal(q1.grad, q2.grad)
        for a, b in [(k1.grad, k2.grad), (v1.grad, v2.grad)]:
            rel = float(((a.float() - b.float()).norm() / (b.float().norm() + 1e-8)).item())
            assert rel < 1e-3, f"repeatability rel={rel}"
    finally:
        torch.use_deterministic_algorithms(prev_det)
