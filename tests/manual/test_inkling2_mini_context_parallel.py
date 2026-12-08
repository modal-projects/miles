"""Mini CP=2 versus CP=1, including checkpointed loops and empty response ranks.

Requires the Inkling-2-Mini release stack and two GPUs. Only the checkpoint
config is read; weights are synthetic. Run with:

    torchrun --standalone --nproc-per-node=2 tests/manual/test_inkling2_mini_context_parallel.py --config-json /path/to/config.json
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace
import torch
import torch.distributed as dist
from megatron.core import parallel_state
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.tensor_parallel.random import model_parallel_cuda_manual_seed
from miles.backends.training_utils.parallel import set_parallel_state
from miles_plugins.models.inkling2.context_parallel import ContextLayout
from miles_plugins.models.inkling2.model import Inkling2GPTModel, build_inkling2_config, get_inkling2_block_spec


def check_gradients(sharded, reference, rank):
    squared_error, squared_reference, worst = 0.0, 0.0, 0.0
    for (name, parameter), (ref_name, ref_parameter) in zip(
        sharded.named_parameters(), reference.named_parameters(), strict=True
    ):
        assert name == ref_name
        gradient = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.clone()
        dist.all_reduce(gradient)
        expected = torch.zeros_like(ref_parameter) if ref_parameter.grad is None else ref_parameter.grad
        delta = gradient.float() - expected.float()
        squared_error += delta.double().square().sum().item()
        squared_reference += expected.double().square().sum().item()
        worst = max(worst, delta.abs().max().item())
        torch.testing.assert_close(
            gradient, expected, atol=2e-3, rtol=0.03, msg=lambda message, name=name: f"{name}: {message}"
        )
    relative = (squared_error / squared_reference) ** 0.5
    assert relative < 0.03, relative
    print("CP_FORWARD_BACKWARD_PARITY_OK", rank, "max_grad_error", worst, "relative_error", relative, flush=True)


def main():
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    rank = dist.get_rank()
    parallel_state.initialize_model_parallel(context_parallel_size=2)
    set_parallel_state(SimpleNamespace(cp=SimpleNamespace(rank=rank, size=2, group=dist.group.WORLD)))
    model_parallel_cuda_manual_seed(1234)
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-json", required=True)
    options = parser.parse_args()
    text = json.loads(Path(options.config_json).read_text())["text_config"]
    text.update(
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
        swa_num_attention_heads=2,
        swa_num_key_value_heads=1,
        head_dim=16,
        swa_head_dim=16,
        d_rel=2,
        rel_extent=16,
        sliding_window_size=16,
        local_layer_ids=[0, 1, 2],
        n_routed_experts=4,
        num_experts_per_tok=2,
        intermediate_size=16,
        vocab_size=64,
        unpadded_vocab_size=63,
        n_layers_per_attn_res_block=1,
        loop_config=dict(core_start=1, core_end=3, num_passes=3, gate_rank=4, is_varloop=False),
    )
    args = SimpleNamespace(
        tensor_model_parallel_size=1,
        pipeline_model_parallel_size=1,
        expert_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=1,
        sequence_parallel=False,
        recompute_granularity="full",
        recompute_method="uniform",
        recompute_num_layers=1,
        bf16=True,
    )

    def make(cp):
        args.context_parallel_size = cp
        config = build_inkling2_config(text, args)
        with torch.device("cuda"):
            return Inkling2GPTModel(
                config=config,
                transformer_layer_spec=get_inkling2_block_spec(config),
                vocab_size=64,
                max_sequence_length=64,
                position_embedding_type="none",
                share_embeddings_and_output_weights=False,
            ).cuda()

    reference = make(1)
    with torch.no_grad():
        for name, p in reference.named_parameters():
            if any(s in name for s in ("controllers", "loop_queries", "sconv", "rel_proj")):
                p.normal_(std=0.04)
    sharded = make(2)
    sharded.load_state_dict(reference.state_dict())
    cu = torch.tensor([0, 32, 64], dtype=torch.int32, device="cuda")
    packed = PackedSeqParams(qkv_format="thd", cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_q=32, max_seqlen_kv=32)
    packed.cu_seqlens_host = (0, 32, 64)
    layout = ContextLayout.build([32, 32], rank, 2, torch.device("cuda"))
    tokens = (torch.arange(64, device="cuda") % 63).view(1, -1)
    positions = torch.cat([torch.arange(32, device="cuda")] * 2).view(1, -1)
    ref = reference(input_ids=tokens, position_ids=positions, attention_mask=None, packed_seq_params=packed)
    out = sharded(
        input_ids=tokens[:, layout.indices],
        position_ids=positions[:, layout.indices],
        attention_mask=None,
        packed_seq_params=packed,
    )
    expected = ref[:, layout.indices]
    print("CP_FORWARD", rank, (out - expected).abs().max().item(), flush=True)
    torch.testing.assert_close(out, expected, atol=2e-3, rtol=5e-3)
    reference_loss = ref[..., :63].square().sum().div(ref.numel())
    assert torch.isfinite(reference_loss)
    reference_loss.backward()
    local_loss = out[..., :63].square().sum().div(ref.numel())
    assert torch.isfinite(local_loss)
    local_loss.backward()
    check_gradients(sharded, reference, rank)
    reference.zero_grad(set_to_none=True)
    sharded.zero_grad(set_to_none=True)
    ref = reference(input_ids=tokens, position_ids=positions, attention_mask=None, packed_seq_params=packed)
    out = sharded(
        input_ids=tokens[:, layout.indices],
        position_ids=positions[:, layout.indices],
        attention_mask=None,
        packed_seq_params=packed,
    )
    ref[:, -1:, :63].square().sum().div(ref.numel()).backward()
    selected = (layout.indices == 63).nonzero().flatten()
    loss = out[:, selected, :63].square().sum() if selected.numel() else out[..., :0].sum()
    loss.div(ref.numel()).backward()
    check_gradients(sharded, reference, rank)
    print("CP_EMPTY_RESPONSE_RANK_PARITY_OK", rank, flush=True)
    parallel_state.destroy_model_parallel()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
