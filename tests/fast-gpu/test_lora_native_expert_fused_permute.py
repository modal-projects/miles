"""Expert LoRA slot ids follow their tokens through Transformer Engine's fused MoE permute."""

from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.moe.moe_utils import permute, sort_chunks_by_idxs
from tests.ci.ci_register import register_cuda_ci

from miles.backends.megatron_utils.lora.native.modules import expert_slots

register_cuda_ci(
    est_time=60, suite="stage-b-2-gpu-h200", labels=["lora"], hardware=["hopper", "blackwell"], num_gpus=1
)


@pytest.mark.parametrize("source_ranks", [1, 2])
def test_fused_permute_moves_slot_ids_with_their_tokens(source_ranks):
    num_tokens, num_experts, topk = 300, 8, 2
    torch.manual_seed(0)
    chosen = torch.rand(num_tokens, num_experts, device="cuda").topk(topk, dim=-1).indices
    routing_map = torch.zeros(num_tokens, num_experts, dtype=torch.bool, device="cuda").scatter_(1, chosen, True)
    slot_ids = torch.repeat_interleave(
        torch.arange(3, device="cuda", dtype=torch.int32), torch.tensor([120, 0, 180], device="cuda")
    )
    # With source_ranks=2 the expert-major rows are read as (rank, local expert) chunks, as after an EP all-to-all,
    # and the sort to local-expert-major order is not the identity.
    local_experts = num_experts // source_ranks
    chunk_sizes = routing_map.sum(dim=0).view(source_ranks, local_experts)
    sort_order = torch.arange(num_experts, device="cuda").view(source_ranks, local_experts).T.ravel()
    token_index = torch.arange(num_tokens, device="cuda", dtype=torch.float32).view(-1, 1).expand(-1, 16)
    rows, *_ = permute(token_index.contiguous(), routing_map, num_out_tokens=num_tokens * topk, fused=True)
    rows, _ = sort_chunks_by_idxs(rows, chunk_sizes.ravel(), sort_order, fused=True)
    dispatcher = SimpleNamespace(
        config=SimpleNamespace(moe_permute_fusion=True),
        routing_map=routing_map,
        num_out_tokens=num_tokens * topk,
        ep_size=1,
        num_global_tokens_per_local_expert=chunk_sizes,
        sort_input_by_local_experts=sort_order,
    )
    actual = expert_slots._co_permute_slot_ids(dispatcher, slot_ids, local_experts)
    assert torch.equal(actual, slot_ids[rows[:, 0].long()])
