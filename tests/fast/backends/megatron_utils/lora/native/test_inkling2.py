"""Inkling2 native attention/unembedding slots; no GPU or checkpoint required."""

from __future__ import annotations

import json
from copy import deepcopy
from datetime import timedelta
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.hf_adapter import export_lora_hf_named
from miles.backends.megatron_utils.lora.native.modules.linear import (
    assert_every_adapter_slotted,
    iter_multi_lora_adapters,
    iter_slot_adapters,
)
from miles.backends.megatron_utils.lora.native.registry import (
    MODEL_SPECS,
    resolve_adapter_targets,
    validate_native_lora_args,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.training_utils.data.context_parallel import slice_with_cp
from miles.utils.lora.hf_lora_targets import resolve_hf_lora_targets
from miles_plugins.models.inkling2.context_parallel import ContextLayout
from miles_plugins.models.inkling2.loop import LoopConfig, MessageController, run_layer, run_loop


class Linear(nn.Module):
    def __init__(self, width: int, rows: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.randn(rows, width), requires_grad=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return x @ self.weight.t(), None


class Model(nn.Module):
    def __init__(self, passes: int = 1) -> None:
        super().__init__()
        self.passes = passes
        self.post_process = True
        self.layer = nn.Module()
        self.layer.layer_number = 1
        attn = self.layer.self_attention = nn.Module()
        attn.num_heads, attn.head_dim, attn.d_rel = 2, 2, 1
        attn.linear_q = Linear(8, 12)
        attn.linear_k = Linear(8, 4)
        attn.linear_v = Linear(8, 4)
        attn.linear_proj = Linear(4, 8)
        self.output_layer = Linear(8, 12)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn = self.layer.self_attention
        for _ in range(self.passes):
            q, _ = attn.linear_q(x)
            k, _ = attn.linear_k(x)
            v, _ = attn.linear_v(x)
            x, _ = attn.linear_proj(q[..., :4] + k + v)
        return self.output_layer(x)[0]


def attach(model: Model, slots: int | None, *, long_context: bool = False) -> Model:
    spec = MODEL_SPECS["inkling2"]
    context = AttachContext(
        lora=LoRAConfig(rank=4, alpha=8, dropout=0, target_modules=None, num_slots=slots),
        transformer_config=SimpleNamespace(hidden_size=8, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=spec.declared_naming,
    )
    spec.attention.attach(model.layer.self_attention, model.layer, context)
    spec.lm_head.attach(model, SimpleNamespace(inkling2_long_context=long_context), context)
    return model


@pytest.mark.parametrize("passes", [1, 3])
@pytest.mark.parametrize("long_context", [False, True])
def test_inkling2_mixed_slots_match_independent_adapters_and_keep_sink_frozen(passes, long_context) -> None:
    torch.manual_seed(42)
    base = Model(passes).double()
    multi = attach(deepcopy(base), 2, long_context=long_context)
    singles = [attach(deepcopy(base), None) for _ in range(2)]
    assert_every_adapter_slotted([multi])
    multis = list(iter_multi_lora_adapters([multi]))
    assert len(multis) == 5  # fused Q/R/gate, K, V, O, and unembedding
    counts = (3, 2)
    for adapter in multis:
        adapter.token_counts_by_slot = counts
        for slot in range(2):
            adapter.init_slot(slot, lora_rank=4, lora_alpha=8)
            with torch.no_grad():
                for p in adapter.adapters[slot].parameters():
                    p.normal_(std=0.05)
    for slot, single in enumerate(singles):
        single_adapters = [
            single.layer.self_attention.lora_q_adapter,
            single.layer.self_attention.lora_k_adapter,
            single.layer.self_attention.lora_v_adapter,
            single.layer.self_attention.lora_o_adapter,
            single.lora_lm_head_adapter,
        ]
        for target, source in zip(single_adapters, iter_slot_adapters([multi], slot), strict=True):
            target.load_state_dict(source.state_dict())
    x = torch.randn(sum(counts), 1, 8, dtype=torch.float64)
    actual = multi(x)
    expected = torch.cat([single(part) for single, part in zip(singles, x.split(counts), strict=True)])
    torch.testing.assert_close(actual, expected)
    actual.square().sum().backward()
    for single, part in zip(singles, x.split(counts), strict=True):
        single(part).square().sum().backward()
    for slot, single in enumerate(singles):
        actual_grads = [p.grad for a in iter_slot_adapters([multi], slot) for p in a.parameters()]
        expected_grads = [p.grad for p in single.parameters() if p.requires_grad]
        for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
            torch.testing.assert_close(actual_grad, expected_grad)
    q_adapter = multi.layer.self_attention.lora_q_adapter
    delta = q_adapter(x, multi.layer.self_attention.linear_q)
    assert torch.count_nonzero(delta[..., -2:]) == 0
    for slot in range(2):
        exported = dict(export_lora_hf_named(iter_slot_adapters([multi], slot), dtype=torch.float64))
        assert len(exported) == 14
        assert exported["model.llm.unembed.lora_B.weight"].shape == (12, 4)
        assert not any("sink" in name or "experts" in name for name in exported)
    before = multi(x).detach().clone()
    for adapter in multis:
        adapter.clear_slot(0)
    torch.testing.assert_close(multi(x)[counts[0] :], before[counts[0] :])


@pytest.mark.parametrize("model_type", ["inkling2", "inkling2_loop"])
def test_inkling2_native_targets_reject_experts(model_type) -> None:
    config = {"model_type": model_type, "text_config": {"n_shared_experts": 0}}
    targets = resolve_hf_lora_targets(config, target_modules=["attn", "unembed"])
    options = dict(hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=False)
    served = resolve_adapter_targets(config, targets, **options)
    assert "lm_head" in served
    assert not any("experts" in name for name in targets)
    with pytest.raises(AssertionError, match="shared-outer expert adapters"):
        resolve_adapter_targets(config, [*targets, "model.llm.layers.*.mlp.experts.down_proj"], **options)


def test_inkling2_default_single_lora_retains_expert_targets() -> None:
    config = {"model_type": "inkling2", "text_config": {"n_shared_experts": 0}}
    targets = resolve_hf_lora_targets(config)
    assert any(".experts." in target for target in targets)
    served = resolve_adapter_targets(
        config, targets, hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=True
    )
    assert any(".experts." in target for target in served)
    assert MODEL_SPECS["inkling2"].experts is not None


def test_inkling2_multi_lora_rejects_experts_at_startup(tmp_path) -> None:
    config = {"model_type": "inkling2", "text_config": {"n_shared_experts": 0}}
    (tmp_path / "config.json").write_text(json.dumps(config))
    args = SimpleNamespace(
        overlap_param_gather=False,
        moe_shared_expert_overlap=False,
        overlap_grad_reduce=False,
        hf_checkpoint=str(tmp_path),
        hf_lora_targets=resolve_hf_lora_targets(config),
        multi_lora=True,
    )
    with pytest.raises(AssertionError, match="attention and unembedding only"):
        validate_native_lora_args(args, [])


@pytest.mark.parametrize("recompute", [False, True])
def test_mini_loop_reuses_weights_and_backpropagates_through_previous_pass(recompute):
    class Layer(nn.Module):
        def __init__(self, value):
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(float(value)))
            self.visits = 0

        def forward(self, partial, *, context, packed_seq_params, loop_messages):
            self.visits += 1
            blocks = [] if context is None else list(context.unbind(-2))
            message = 0 if loop_messages is None else sum(loop_messages[1])
            return partial + self.weight + message, torch.stack([*blocks, partial], dim=-2)

    layers = nn.ModuleList([Layer(i + 1) for i in range(4)])
    x = torch.ones(2, 1, 1, requires_grad=True)
    loop = LoopConfig(core_start=1, core_end=3, num_passes=2, gate_rank=1)
    actual = run_loop(
        layers,
        x,
        loop,
        None,
        lambda layer, partial, blocks, messages: run_layer(layer, partial, blocks, messages, None, recompute),
    )
    # First core pass: 4 -> 7. Both second-pass layers read that same [4, 7] bank.
    torch.testing.assert_close(actual, torch.full_like(actual, 33))
    assert [layer.visits for layer in layers] == [1, 2, 2, 1]
    actual.sum().backward()
    torch.testing.assert_close(x.grad, torch.full_like(x, 5))
    assert [layer.weight.grad.item() for layer in layers] == [10, 10, 6, 2]


def test_mini_controller_matches_explicit_bf16_gate_math():
    torch.manual_seed(42)
    controller = MessageController(hidden=8, rank=2)
    with torch.no_grad():
        for parameter in controller.parameters():
            parameter.normal_()
    destination, message = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    normalized = [
        value * torch.rsqrt(value.square().mean(-1, keepdim=True) + 1e-6) for value in (destination, message)
    ]
    hidden = torch.cat(normalized, dim=-1).bfloat16() @ controller.down_weight.bfloat16().t()
    gain = (hidden @ controller.gain_weight.bfloat16().t()).float().tanh()
    forget = (hidden @ controller.forget_weight.bfloat16().t()).float().tanh()
    expected = destination * (1 - forget) + message * gain
    torch.testing.assert_close(controller(destination, message), expected, rtol=0, atol=0)


@pytest.mark.parametrize("field,value", [("is_varloop", True), ("num_passes", 0), ("core_start", -1)])
def test_mini_refuses_unsupported_loop_config(field, value):
    loop = dict(core_start=6, core_end=18, num_passes=3, gate_rank=64, is_varloop=False)
    loop[field] = value
    with pytest.raises(ValueError):
        LoopConfig.from_text_config({"num_hidden_layers": 24, "loop_config": loop})


@pytest.mark.parametrize("size", [2, 4, 8])
def test_context_layout_matches_the_batch_builders_packed_zigzag(size):

    lengths = [4 * size, 6 * size, 2 * size]
    full = torch.arange(sum(lengths) * 3).reshape(-1, 3).double()
    layouts = [ContextLayout.build(lengths, rank, size, full.device) for rank in range(size)]
    shards = [layout.local(full) for layout in layouts]
    torch.testing.assert_close(torch.cat(shards).index_select(0, layouts[0].restore_order), full)
    for rank, layout in enumerate(layouts):
        state = SimpleNamespace(cp=SimpleNamespace(rank=rank, size=size))
        expected = torch.cat([slice_with_cp(piece, 0, parallel_state=state) for piece in full.split(lengths)])
        torch.testing.assert_close(layout.local(full), expected)


@pytest.mark.parametrize("lengths,size", [([7], 2), ([8, 0], 2), ([16], 0)])
def test_context_layout_rejects_unrepresentable_packed_boundaries(lengths, size):

    with pytest.raises(ValueError):
        ContextLayout.build(lengths, 0, size, torch.device("cpu"))


@pytest.mark.parametrize("size", [2, 4, 8])
@pytest.mark.parametrize("window", [None, 3])
def test_context_spans_preserve_packed_attention_and_gradients(size, window):
    torch.manual_seed(17)
    lengths = [4 * size, 6 * size, 2 * size]
    total = sum(lengths)
    actual = [torch.randn(total, 4, dtype=torch.float64, requires_grad=True) for _ in range(3)]
    reference = [value.detach().clone().requires_grad_() for value in actual]
    segment = torch.repeat_interleave(torch.arange(len(lengths)), torch.tensor(lengths))
    rows = torch.arange(total)
    distance = rows[:, None] - rows[None, :]
    keep = (distance >= 0) & (segment[:, None] == segment[None, :])
    if window is not None:
        keep &= distance <= window
    q, k, v = reference
    expected = (q @ k.T / 2).masked_fill(~keep, -torch.inf).softmax(-1) @ v
    expected.square().sum().backward()
    losses = []
    for rank in range(size):
        layout = ContextLayout.build(lengths, rank, size, rows.device)
        q, k, v = actual
        local_q = layout.local(q)
        outputs = []
        for span in layout.spans:
            queries = local_q[span.query_start : span.query_stop]
            keys, values = k[span.key_start : span.key_stop], v[span.key_start : span.key_stop]
            # FlashAttention aligns shorter query slices with the end of their KV prefix.
            distance = torch.arange(len(queries))[:, None] + len(keys) - len(queries) - torch.arange(len(keys))
            keep = distance >= 0
            if window is not None:
                keep &= distance <= window
            outputs.append((queries @ keys.T / 2).masked_fill(~keep, -torch.inf).softmax(-1) @ values)
        output = torch.cat(outputs)
        torch.testing.assert_close(output, layout.local(expected), atol=1e-12, rtol=1e-12)
        losses.append(output.square().sum())
    sum(losses).backward()
    for value, expected_value in zip(actual, reference, strict=True):
        torch.testing.assert_close(value.grad, expected_value.grad, atol=1e-12, rtol=1e-12)


def _context_gather_gradient_worker(rank: int, init_file: str):

    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2, timeout=timedelta(seconds=45)
    )
    try:
        layout = ContextLayout.build([8, 12], rank, 2, torch.device("cpu"))
        reference = torch.arange(60, dtype=torch.float64).reshape(20, 3).requires_grad_()
        local = layout.local(reference.detach()).clone().requires_grad_()
        starts = torch.ones(20, 1, dtype=torch.float64)
        starts[[0, 8]] = 0

        def convolve(values):
            shifted = torch.nn.functional.pad(values, (0, 0, 1, 0))[:-1]
            return values.sin() + shifted * starts * 0.7

        expected = convolve(reference)
        actual = layout.local(convolve(layout.gather(local, dist.group.WORLD)))
        torch.testing.assert_close(actual, layout.local(expected), rtol=0, atol=0)
        expected.square().sum().backward()
        actual.square().sum().backward()
        torch.testing.assert_close(local.grad, layout.local(reference.grad), rtol=1e-12, atol=1e-12)
    finally:
        dist.destroy_process_group()


def test_context_gather_routes_gradients_across_rank_and_sequence_boundaries(tmp_path):
    mp.spawn(_context_gather_gradient_worker, args=(str(tmp_path / "cp-init"),), nprocs=2, join=True)
