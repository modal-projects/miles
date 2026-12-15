"""Slot isolation on expert-major tokens, including empty slots and padded ranks."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules import expert_slots, moe
from miles.backends.megatron_utils.lora.native.modules.expert_slots import NativeMultiLoRAExpertAdapter
from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext


def _context():
    return AttachContext(
        lora=LoRAConfig(rank=4, alpha=8, dropout=0, target_modules=None, num_slots=3),
        transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )


@pytest.mark.parametrize("projection", ["gate_up", "up", "down"])
@pytest.mark.parametrize("counts", [(3, 0, 2), (0, 0, 0)])
@pytest.mark.parametrize("shared_outer", [True, False])
def test_expert_major_forward_and_gradients_match_per_token_reference(monkeypatch, projection, counts, shared_outer):
    context = _context()
    context = replace(context, lora=replace(context.lora, experts_shared_outer_loras=shared_outer))
    common = dict(
        hf_prefix="model.layers.0.mlp.experts.",
        reference=torch.empty(()),
        context=context,
        num_local_experts=2,
        moe_intermediate=5,
        width=6,
        is_ep=False,
    )
    build = (
        (lambda: LoRAGroupedFC2(hf_leaf="down_proj", **common))
        if projection == "down"
        else (
            lambda: LoRAGroupedFC1(
                hf_leaves=("up_proj",) if projection == "up" else ("gate_proj", "up_proj"), **common
            )
        )
    )
    adapter = NativeMultiLoRAExpertAdapter([build() for _ in counts], context)
    for slot in range(3):
        adapter.init_slot(slot, slot + 1, 6)
        with torch.no_grad():
            for name, parameter in adapter.adapters[slot].named_parameters():
                if name.endswith("_B"):
                    parameter.normal_()
                    parameter[..., slot + 1 :].zero_()
    slot_ids = torch.repeat_interleave(torch.arange(3), torch.tensor(counts))
    # top-2 dispatch duplicates each token once into each expert's segment.
    permutation = torch.arange(sum(counts)).repeat(2)
    dispatched_slots = slot_ids[permutation]
    per_expert = [sum(counts), sum(counts)]
    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", lambda _d, ids, _n: ids[permutation])
    dispatcher = SimpleNamespace(hidden_shape_before_permute=(sum(counts), 6))
    adapter.routing = expert_slots.build_expert_slot_routing(dispatcher, per_expert, counts, context, "cpu")
    x = torch.randn(len(permutation), 5 if projection == "down" else 6, requires_grad=True)
    actual = adapter(x, nn.Identity())
    expected = []
    for row, slot, expert in zip(x, dispatched_slots.tolist(), [0] * sum(counts) + [1] * sum(counts), strict=True):
        single = adapter.adapters[slot]
        if projection == "down":
            b = single.w2_B if shared_outer else single.w2_B[expert]
            delta = b @ (single.w2_A[expert] @ row)
        else:
            delta = torch.cat([b[expert] @ ((a if shared_outer else a[expert]) @ row) for _, a, b in single.factors()])
        expected.append((6 / (slot + 1)) * delta)
    reference = torch.stack(expected) if expected else actual.new_empty(actual.shape)
    torch.testing.assert_close(actual, reference)
    if sum(counts):
        actual.sum().backward()
    for slot, single in enumerate(adapter.adapters):
        for name, parameter in single.named_parameters():
            if counts[slot]:
                assert parameter.grad is not None
            else:
                # an empty slot skips its per-expert GEMMs
                assert parameter.grad is None or not parameter.grad.any()
            rank = adapter.lora_ranks_by_slot[slot]
            padded = parameter[..., rank:, :] if name.endswith("_A") else parameter[..., rank:]
            assert torch.count_nonzero(padded) == 0


def test_expert_routing_narrows_the_sequence_parallel_shard(monkeypatch):
    context = _context()
    context = replace(
        context, tp_size=2, tp_rank=1, transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=True)
    )
    seen = []

    def co_permute(_dispatcher, ids, _experts):
        seen.extend(ids.tolist())
        return ids

    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", co_permute)
    routing = expert_slots.build_expert_slot_routing(
        SimpleNamespace(hidden_shape_before_permute=(3, 6)), [3], (2, 4, 0), context, "cpu"
    )
    assert seen == [1, 1, 1]
    assert routing.counts == ((0,), (3,), (0,))


@pytest.mark.parametrize("ep_rank", [0, 3])
@pytest.mark.parametrize("is_ep", [False, True])
@pytest.mark.parametrize("shared_outer", [False, True])
def test_ep_shared_outer_marks_non_zero_ep_ranks_shared(monkeypatch, ep_rank, is_ep, shared_outer):
    """Only EP rank 0 counts replicated shared-outer factors in Megatron's global grad norm."""
    if is_ep:
        monkeypatch.setattr(moe, "_ep_rank", lambda: ep_rank)
    else:
        monkeypatch.setattr(moe, "_ep_rank", lambda: pytest.fail("_ep_rank called when is_ep=False"))

    context = _context()
    context = replace(context, lora=replace(context.lora, experts_shared_outer_loras=shared_outer))
    common = dict(
        hf_prefix="model.layers.0.mlp.experts.",
        reference=torch.empty(()),
        context=context,
        num_local_experts=2,
        moe_intermediate=5,
        width=6,
        is_ep=is_ep,
    )
    fc1 = LoRAGroupedFC1(hf_leaves=("gate_proj", "up_proj"), **common)
    fc2 = LoRAGroupedFC2(hf_leaf="down_proj", **common)

    for param in (fc1.w1_A, fc1.w3_A, fc2.w2_B):
        if is_ep and shared_outer:
            assert param.allreduce is False
            assert param._lora_grad_sum_group == "ep"
            assert param.shared is (ep_rank != 0)
        else:
            assert not getattr(param, "shared", False)
            assert getattr(param, "allreduce", True) is (not is_ep)

    for param in (fc1.w1_B, fc1.w3_B, fc2.w2_A):
        assert not getattr(param, "shared", False)
        assert getattr(param, "allreduce", True) is (not is_ep)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="TE's fused permute needs a GPU")
def test_fused_permute_moves_slot_ids_with_their_tokens():
    from megatron.core.transformer.moe.moe_utils import permute

    num_tokens, num_experts, topk = 300, 8, 2
    torch.manual_seed(0)
    chosen = torch.rand(num_tokens, num_experts, device="cuda").topk(topk, dim=-1).indices
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda").scatter_(1, chosen, True)
    slot_ids = torch.repeat_interleave(
        torch.arange(3, device="cuda", dtype=torch.int32), torch.tensor([120, 0, 180], device="cuda")
    )
    token_index = torch.arange(num_tokens, device="cuda", dtype=torch.float32).view(-1, 1).expand(-1, 16)
    rows, *_ = permute(token_index.contiguous(), routing_map, num_out_tokens=num_tokens * topk, fused=True)
    dispatcher = SimpleNamespace(
        config=SimpleNamespace(moe_permute_fusion=True),
        routing_map=routing_map,
        num_out_tokens=num_tokens * topk,
        ep_size=1,
        num_global_tokens_per_local_expert=routing_map.sum(dim=0),
        sort_input_by_local_experts=torch.arange(num_experts, device="cuda"),
    )
    actual = expert_slots._co_permute_slot_ids(dispatcher, slot_ids, num_experts)
    assert torch.equal(actual, slot_ids[rows[:, 0].long()])
