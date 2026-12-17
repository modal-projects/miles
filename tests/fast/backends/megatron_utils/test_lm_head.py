"""``--log-probs-backend fused_lm_head`` switches the output layer only when asked, and only on models with the hook."""

import sys
import types
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.megatron_utils.lm_head import (
    LMHeadContext,
    check_model_takes_output_processor,
    hidden_states_output_processor,
    lm_head_forward_kwargs,
)


class _ModelWithHook(torch.nn.Module):
    def forward(self, input_ids, *, output_processor=None, output_processor_context=None):
        raise NotImplementedError


class _OutputLayer(torch.nn.Module):  # ColumnParallelLinear's call signature, on one rank
    sequence_parallel = False

    def __init__(self, hidden, vocab):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab, hidden))

    def forward(self, x, weight=None, runtime_gather_output=None):
        return x @ (self.weight if weight is None else weight).t(), None


class _ModelWithoutHook(torch.nn.Module):  # stands for HybridModel, whose forward has no output_processor
    def forward(self, input_ids):
        raise NotImplementedError


def _model(role):
    chunk = _ModelWithHook()
    chunk.role = role
    return [chunk]


@pytest.mark.parametrize(
    ("backend", "role"),
    [("fused", "actor"), ("torch", "actor"), ("fused_lm_head", "critic")],
    ids=["fused", "torch", "critic"],
)
def test_the_model_keeps_its_output_unless_fused_lm_head_on_the_actor(backend, role):
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend=backend), _model(role)) == ({}, None)


def test_other_backends_never_read_the_role():
    assert lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused"), [_ModelWithHook()]) == ({}, None)


def test_fused_lm_head_on_the_actor_passes_the_processor_and_its_context():
    kwargs, context = lm_head_forward_kwargs(SimpleNamespace(log_probs_backend="fused_lm_head"), _model("actor"))
    assert kwargs["output_processor"] is hidden_states_output_processor
    assert kwargs["output_processor_context"] is context
    assert isinstance(context, LMHeadContext) and context.output_layer is None


@pytest.mark.parametrize("scale", [None, 0.5], ids=["megatron_without_mup", "mup"])
def test_project_scales_the_logits_as_the_model_would(scale):
    layer, context = _OutputLayer(hidden=8, vocab=16), LMHeadContext()
    hidden = hidden_states_output_processor(
        hidden_states=torch.randn(4, 1, 8),
        output_layer=layer,
        output_weight=None,
        context=context,
        **({} if scale is None else {"scale_logits": lambda logits: logits * scale}),
    )
    rows = hidden.squeeze(0)
    logits = rows @ layer.weight.t()
    torch.testing.assert_close(context.project(rows), logits if scale is None else logits * scale)


def test_project_casts_fp32_hidden_rows_to_output_weight_dtype():
    """combined-1F1B PostProcessNode upcasts postprocess outputs to fp32; project must match weight dtype."""
    layer, context = _OutputLayer(hidden=8, vocab=16).to(torch.bfloat16), LMHeadContext()
    hidden_bf16 = torch.randn(4, 1, 8, dtype=torch.bfloat16)
    hidden = hidden_states_output_processor(
        hidden_states=hidden_bf16,
        output_layer=layer,
        output_weight=None,
        context=context,
    )
    rows_fp32 = hidden.squeeze(0).float()
    expected = rows_fp32.to(torch.bfloat16) @ layer.weight.t()
    out = context.project(rows_fp32)
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out, expected)


def test_project_routes_selected_rows_to_their_multi_lora_slots():
    class MultiLoRAOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_wrap = SimpleNamespace(
                sequence_parallel=False, config=SimpleNamespace(tensor_model_parallel_size=1)
            )
            self.tokens_per_adapter_splits = (3, 4, 2)
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            slot_bias = torch.cat([self.biases[i].expand(n, 1) for i, n in enumerate(self.tokens_per_adapter_splits)])
            return x + slot_bias.unsqueeze(1), None

    layer = MultiLoRAOutput()
    context = LMHeadContext(output_layer=layer)
    selected = torch.tensor([1, 2, 4, 7, 8])
    output = context.project(torch.ones(5, 1), selected)
    torch.testing.assert_close(output[:, 0], torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0]))
    output.sum().backward()
    torch.testing.assert_close(layer.biases.grad[:, 0], torch.tensor([2.0, 1.0, 2.0]))
    assert layer.tokens_per_adapter_splits == (3, 4, 2)


def test_project_routes_selected_rows_to_native_multi_lora_slots():
    class NativeMultiLoRAOutput(torch.nn.Module):
        sequence_parallel = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1, 1))
            self._native_lora_adapter = SimpleNamespace(token_counts_by_slot=(3, 4, 2))
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            counts = self._native_lora_adapter.token_counts_by_slot
            slot_bias = (
                torch.cat([self.biases[i].expand(n, 1) for i, n in enumerate(counts)])
                if sum(counts)
                else self.biases[:0]
            )
            return x + slot_bias.unsqueeze(1), None

    layer = NativeMultiLoRAOutput()
    context = LMHeadContext(output_layer=layer)
    selected = torch.tensor([1, 2, 4, 7, 8])
    output = context.project(torch.ones(5, 1), selected)
    torch.testing.assert_close(output[:, 0], torch.tensor([1.0, 1.0, 2.0, 3.0, 3.0]))
    output.sum().backward()
    torch.testing.assert_close(layer.biases.grad[:, 0], torch.tensor([2.0, 1.0, 2.0]))
    assert layer._native_lora_adapter.token_counts_by_slot == (3, 4, 2)

    # Empty tile (e.g. empty CP rank) and single-slot case stay well-typed.
    empty_out = context.project(torch.ones(0, 1), torch.empty(0, dtype=torch.long))
    assert empty_out.shape == (0, 1)
    assert layer._native_lora_adapter.token_counts_by_slot == (3, 4, 2)

    layer._native_lora_adapter.token_counts_by_slot = (9,)
    single_out = context.project(torch.ones(2, 1), torch.tensor([2, 6]))
    torch.testing.assert_close(single_out[:, 0], torch.tensor([1.0, 1.0]))
    assert layer._native_lora_adapter.token_counts_by_slot == (9,)


def test_a_model_with_the_hook_is_accepted():
    check_model_takes_output_processor([_ModelWithHook(), _ModelWithHook()])


def test_a_bridge_model_whose_instance_forward_is_wrapped_is_accepted():
    model = _ModelWithHook()
    model.forward = lambda *args, **kwargs: None  # miles' bridge-mode logits-only wrapper
    check_model_takes_output_processor([model])


def test_a_model_without_the_hook_is_rejected_before_the_forward():
    with pytest.raises(ValueError, match="_ModelWithoutHook does not"):
        check_model_takes_output_processor([_ModelWithHook(), _ModelWithoutHook()])


def test_project_empty_tile_passes_zero_adapter_splits_for_bridge_and_native():
    """Padded empty tiles (rows.numel() == 0) pass all-zero slot counts to both Bridge and Native Multi-LoRA."""
    seen_bridge: list[tuple[int, ...]] = []
    seen_native: list[tuple[int, ...]] = []

    class BridgeMultiLoRAOutput(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.to_wrap = SimpleNamespace(
                sequence_parallel=False,
                config=SimpleNamespace(tensor_model_parallel_size=1),
                weight=torch.nn.Parameter(torch.ones(4, 3)),
            )
            self.tokens_per_adapter_splits = (3, 4, 2)
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            seen_bridge.append(tuple(self.tokens_per_adapter_splits))
            parts = [self.biases[i].expand(n, 4) for i, n in enumerate(self.tokens_per_adapter_splits)]
            slot_bias = torch.cat(parts, dim=0)
            return x @ self.to_wrap.weight.t() + slot_bias.unsqueeze(1), None

    class NativeMultiLoRAOutput(torch.nn.Module):
        sequence_parallel = False

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(4, 3))
            self._native_lora_adapter = SimpleNamespace(token_counts_by_slot=(3, 4, 2))
            self.biases = torch.nn.Parameter(torch.arange(3.0).unsqueeze(1))

        def forward(self, x, weight=None, runtime_gather_output=None):
            counts = self._native_lora_adapter.token_counts_by_slot
            seen_native.append(tuple(counts))
            parts = [self.biases[i].expand(n, 4) for i, n in enumerate(counts)]
            slot_bias = torch.cat(parts, dim=0)
            return x @ self.weight.t() + slot_bias.unsqueeze(1), None

    empty_rows = torch.empty(0, dtype=torch.long)

    bridge_layer = BridgeMultiLoRAOutput()
    bridge_ctx = LMHeadContext(output_layer=bridge_layer)
    bridge_hidden = torch.randn(0, 3, requires_grad=True)
    bridge_out = bridge_ctx.project(bridge_hidden, empty_rows)
    assert bridge_out.shape == (0, 4)
    assert seen_bridge == [(0, 0, 0)]
    assert bridge_layer.tokens_per_adapter_splits == (3, 4, 2)
    bridge_out.sum().backward()
    assert bridge_hidden.grad is not None and bridge_hidden.grad.shape == (0, 3)

    native_layer = NativeMultiLoRAOutput()
    native_ctx = LMHeadContext(output_layer=native_layer)
    native_hidden = torch.randn(0, 3, requires_grad=True)
    native_out = native_ctx.project(native_hidden, empty_rows)
    assert native_out.shape == (0, 4)
    assert seen_native == [(0, 0, 0)]
    assert native_layer._native_lora_adapter.token_counts_by_slot == (3, 4, 2)
    native_out.sum().backward()
    assert native_hidden.grad is not None and native_hidden.grad.shape == (0, 3)


def test_tile_sync_group_resolves_gtp_weight_remat_group(monkeypatch):
    """LMHeadContext.tile_sync_group returns the GTP weight-remat group iff the output layer is GTP-sharded."""
    plain = _OutputLayer(hidden=8, vocab=16)
    assert LMHeadContext(output_layer=plain).tile_sync_group is None
    assert LMHeadContext().tile_sync_group is None

    remat_group = object()
    gtp_layer = _OutputLayer(hidden=8, vocab=16)
    gtp_layer.weight.is_gtp_weight_remat = True
    gtp_layer.weight.group = remat_group
    assert LMHeadContext(output_layer=gtp_layer).tile_sync_group is remat_group

    # Tied output weight overrides base_layer.weight.
    tied_group = object()
    tied_weight = torch.nn.Parameter(torch.randn(16, 8))
    tied_weight.is_gtp_weight_remat = True
    tied_weight.group = tied_group
    assert LMHeadContext(output_layer=plain, output_weight=tied_weight).tile_sync_group is tied_group

    # Bridge MultiLoRALinear wrapper resolves through to_wrap.
    wrapped = SimpleNamespace(tokens_per_adapter_splits=(2, 2), to_wrap=gtp_layer)
    assert LMHeadContext(output_layer=wrapped).tile_sync_group is remat_group

    # Fallback to mpu.get_gtp_weight_remat_group when gtp_remat_size > 1 without weight.group.
    fallback_group = object()
    from megatron.core import parallel_state as mpu

    monkeypatch.setattr(mpu, "get_gtp_weight_remat_group", lambda check_initialized=False: fallback_group)
    fallback_layer = _OutputLayer(hidden=8, vocab=16)
    fallback_layer.gtp_remat_size = 4
    assert LMHeadContext(output_layer=fallback_layer).tile_sync_group is fallback_group


def _import_fused_log_probs_for_cpu():
    """Import fused_log_probs even on CPU-only hosts without triton installed."""
    try:
        import miles.backends.training_utils.loss.hub.fused_log_probs as flp

        return flp
    except ModuleNotFoundError:
        stub = types.ModuleType("miles.kernels.softmax.token_log_softmax")
        stub.VocabRange = SimpleNamespace
        stub.ShardStats = SimpleNamespace
        stub.SoftmaxStats = SimpleNamespace
        sys.modules["miles.kernels.softmax.token_log_softmax"] = stub
        import miles.backends.training_utils.loss.hub.fused_log_probs as flp

        return flp


def _cpu_fused_log_probs_and_entropy(
    logits: torch.Tensor,
    rows: torch.Tensor,
    targets: torch.Tensor,
    *,
    tp_group=None,
    vocab_size=None,
    temperature: float = 1.0,
    with_entropy: bool = False,
    entropy_requires_grad: bool = True,
    inplace_backward: bool = False,
):
    del tp_group, inplace_backward
    selected = logits.index_select(0, rows.long())
    if vocab_size is not None:
        selected = selected[:, :vocab_size]
    scaled = selected.float() / (float(temperature) if temperature > 0 else 1.0)
    log_p = F.log_softmax(scaled, dim=-1)
    if rows.numel() == 0:
        lp = log_p[:, 0]
        ent = log_p[:, 0] if with_entropy else None
        if ent is not None and not entropy_requires_grad:
            ent = ent.detach()
        return lp, ent
    lp = log_p.gather(-1, targets.long().unsqueeze(-1)).squeeze(-1)
    if not with_entropy:
        return lp, None
    probs = log_p.exp()
    ent = -(probs * log_p).sum(dim=-1)
    if not entropy_requires_grad:
        ent = ent.detach()
    return lp, ent


def _run_gtp_tile_sync_worker(rank: int, world_size: int, port: int, *, rank0_rows: int) -> None:
    init_gloo(rank, world_size, port=port)
    flp = _import_fused_log_probs_for_cpu()
    orig_op = flp.fused_log_probs_and_entropy
    flp.fused_log_probs_and_entropy = _cpu_fused_log_probs_and_entropy
    try:
        g = torch.Generator().manual_seed(100 + rank)
        n_tokens, hidden_dim, vocab = 12, 8, 16
        tile_rows = 4
        hidden_base = torch.randn(n_tokens, hidden_dim, generator=g, dtype=torch.float32)
        weight_base = torch.randn(vocab, hidden_dim, generator=torch.Generator().manual_seed(42), dtype=torch.float32)

        n_selected = rank0_rows if rank == 0 else 9  # 0 or 3 rows (1 tile) vs 9 rows (3 tiles)
        rows = torch.arange(n_selected, dtype=torch.long)
        targets = torch.randint(0, vocab, (n_selected,), generator=g, dtype=torch.long)

        # Reference: single-rank without tile_sync_group.
        hidden_ref = hidden_base.clone().requires_grad_(True)
        weight_ref = weight_base.clone().requires_grad_(True)
        lp_ref, ent_ref = flp.fused_lm_head_log_probs_and_entropy(
            hidden_ref,
            lambda h, _r: h @ weight_ref.t(),
            rows,
            targets,
            tp_group=None,
            vocab_size=vocab,
            with_entropy=True,
            tile_rows=tile_rows,
            tile_sync_group=None,
        )
        loss_ref = (lp_ref.sum() + 0.25 * ent_ref.sum()) if n_selected else (lp_ref.sum() * 0.0 + hidden_ref.sum() * 0.0)
        loss_ref.backward()

        # Synced across WORLD: every tile projection executes a collective mimicking GTP weight AG.
        hidden_sync = hidden_base.clone().requires_grad_(True)
        weight_sync = weight_base.clone().requires_grad_(True)
        project_calls = 0

        def gtp_project(tile_hidden: torch.Tensor, _row_tile: torch.Tensor) -> torch.Tensor:
            nonlocal project_calls
            project_calls += 1
            # Real collective across tile_sync_group in both forward and checkpointed backward replay:
            # would deadlock immediately if ranks executed unequal tile counts!
            ping = torch.tensor([1], dtype=torch.int64)
            dist.all_reduce(ping, group=dist.group.WORLD)
            assert int(ping.item()) == world_size
            return tile_hidden @ weight_sync.t()

        lp_sync, ent_sync = flp.fused_lm_head_log_probs_and_entropy(
            hidden_sync,
            gtp_project,
            rows,
            targets,
            tp_group=None,
            vocab_size=vocab,
            with_entropy=True,
            tile_rows=tile_rows,
            tile_sync_group=dist.group.WORLD,
        )
        assert project_calls == 3, f"expected 3 forward tile projections on rank {rank}, got {project_calls}"
        loss_sync = (
            (lp_sync.sum() + 0.25 * ent_sync.sum()) if n_selected else (lp_sync.sum() * 0.0 + hidden_sync.sum() * 0.0)
        )
        loss_sync.backward()
        # Checkpointed backward replays every tile (including padded empty tiles) so GTP backward AG stays synced.
        assert project_calls == 6, f"expected 6 total (fwd+bwd) tile projections on rank {rank}, got {project_calls}"

        torch.testing.assert_close(lp_sync, lp_ref, rtol=0, atol=0)
        torch.testing.assert_close(ent_sync, ent_ref, rtol=0, atol=0)
        torch.testing.assert_close(hidden_sync.grad, hidden_ref.grad, rtol=1e-6, atol=1e-6)
        if n_selected > 0:
            torch.testing.assert_close(weight_sync.grad, weight_ref.grad, rtol=1e-6, atol=1e-6)
        else:
            assert weight_sync.grad is None or torch.count_nonzero(weight_sync.grad) == 0
    finally:
        flp.fused_log_probs_and_entropy = orig_op
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("rank0_rows", [3, 0], ids=["unequal_tiles", "empty_rank"])
def test_fused_lm_head_tile_sync_group_pads_unequal_tiles_without_deadlock(rank0_rows: int):
    run_multiprocess(partial(_run_gtp_tile_sync_worker, rank0_rows=rank0_rows), world_size=2)
