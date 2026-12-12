"""Unit tests for SM100 DeepEP multi-LoRA helpers (indices_to_multihot & zero-A2A slot reconstruction)."""

from __future__ import annotations

import pytest
import torch

from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import (
    active_generation,
)
from miles.kernels.lora.deepep_multilora import (
    indices_to_multihot_triton,
    reconstruct_deepep_slot_ids,
)


def test_gen8_registered_in_active_generation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "gen8_cutedsl_deepep")
    assert active_generation() == "gen8_cutedsl_deepep"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA + Triton")
def test_indices_to_multihot_triton_fwd_bwd_parity() -> None:
    device = torch.device("cuda")
    T, topk, num_local = 4096, 8, 64
    # Build unique local expert indices per row with -1 entries (remote experts).
    perm = torch.argsort(torch.rand(T, num_local, device=device), dim=-1)[:, :topk]
    keep = torch.rand(T, topk, device=device) > 0.35
    indices = torch.where(keep, perm, torch.full_like(perm, -1)).to(torch.int64)
    probs = torch.softmax(torch.randn(T, topk, dtype=torch.float32, device=device), dim=-1)
    probs_ref = probs.clone().requires_grad_(True)
    probs_tri = probs.clone().requires_grad_(True)

    # Reference implementation matching Megatron's _DeepepManager._indices_to_multihot.
    mask = indices != -1
    row_idx = torch.arange(T, device=device).repeat_interleave(mask.sum(dim=1))
    col_idx = indices[mask]
    ref_map = torch.zeros((T, num_local), dtype=torch.bool, device=device)
    ref_probs = torch.zeros((T, num_local), dtype=torch.float32, device=device)
    ref_map[row_idx, col_idx] = True
    ref_probs[row_idx, col_idx] = probs_ref[mask]

    tri_map, tri_probs = indices_to_multihot_triton(indices, probs_tri, num_local)
    assert torch.equal(tri_map, ref_map)
    assert torch.equal(tri_probs, ref_probs)

    grad_out = torch.randn_like(ref_probs)
    ref_probs.backward(grad_out)
    tri_probs.backward(grad_out)
    assert torch.equal(probs_tri.grad, probs_ref.grad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA + Triton")
def test_reconstruct_deepep_slot_ids_uneven_and_empty_slots() -> None:
    device = torch.device("cuda")
    # 4 EP ranks, 4 adapter slots with empty slots on ranks 1 and 2.
    counts_by_rank = [
        [100, 200, 300, 400],
        [500, 0, 500, 0],
        [0, 0, 0, 1000],
        [250, 250, 250, 250],
    ]
    all_ends = torch.tensor(counts_by_rank, dtype=torch.int32, device=device).cumsum(dim=1).to(torch.int32)
    recv_counts = [317, 412, 289, 503]
    rank_ends = torch.tensor(recv_counts, dtype=torch.int32, device=device).cumsum(dim=0).to(torch.int32)
    rank_prefix_matrix = torch.zeros((4, 4), dtype=torch.int32, device=device)
    rank_prefix_matrix[:, 2] = rank_ends

    src_idx_list = []
    expected_list = []
    for r, n_tok in enumerate(recv_counts):
        src_t = torch.randint(0, 1000, (n_tok,), dtype=torch.int32, device=device)
        src_idx_list.append(src_t)
        true_slots = torch.repeat_interleave(
            torch.arange(4, dtype=torch.int32, device=device),
            torch.tensor(counts_by_rank[r], dtype=torch.int32, device=device),
        )
        expected_list.append(true_slots[src_t.long()])

    recv_src_idx = torch.cat(src_idx_list)
    expected = torch.cat(expected_list)
    got = reconstruct_deepep_slot_ids(rank_prefix_matrix, recv_src_idx, all_ends, ep_rank=2)
    assert torch.equal(got, expected)
