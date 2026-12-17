from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_layer import TransformerLayer
from torch import nn

from miles.backends.megatron_utils import parallel as parallel_mod
from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules.linear import LoRALinear, NativeMultiLoRAAdapter
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles.backends.megatron_utils.parallel import (
    get_packed_seq_params,
    model_needs_cp_layout_views,
    verify_allgather_cp_support,
)


class _Layer(TransformerLayer):
    """A ``TransformerLayer`` holding only what the check reads."""

    def __init__(self, attention: nn.Module, *, cp_size: int):
        nn.Module.__init__(self)
        self.config = SimpleNamespace(context_parallel_size=cp_size)
        self.self_attention = attention


class _ZigzagAttention(nn.Module):
    pass


class _ContiguousAttention(nn.Module):
    supports_allgather_cp = True


class _ConfiguredAttention(nn.Module):
    def __init__(self, supports_allgather_cp: bool):
        super().__init__()
        self.supports_allgather_cp = supports_allgather_cp


def _model(*layers: nn.Module) -> list[nn.Module]:
    return [nn.ModuleDict({"decoder": nn.ModuleList(layers)})]


def test_rejects_zigzag_attention_and_names_the_layer() -> None:
    model = _model(_Layer(_ContiguousAttention(), cp_size=2), _Layer(_ZigzagAttention(), cp_size=2))

    with pytest.raises(ValueError, match=r"layer decoder\.1 uses _ZigzagAttention"):
        verify_allgather_cp_support(model, allgather_cp=True)


def test_rejects_layer_that_opts_out_per_instance() -> None:
    model = _model(_Layer(_ConfiguredAttention(supports_allgather_cp=False), cp_size=2))

    with pytest.raises(ValueError, match="_ConfiguredAttention"):
        verify_allgather_cp_support(model, allgather_cp=True)


def test_accepts_contiguous_attention_and_skips_layers_outside_the_cp_split() -> None:
    model = _model(
        _Layer(_ContiguousAttention(), cp_size=2),
        _Layer(_ConfiguredAttention(supports_allgather_cp=True), cp_size=2),
        _Layer(IdentityOp(), cp_size=2),
        # e.g. a vision tower, which runs with its own CP size of 1
        _Layer(_ZigzagAttention(), cp_size=1),
    )

    verify_allgather_cp_support(model, allgather_cp=True)


def test_zigzag_attention_is_fine_without_allgather_cp() -> None:
    verify_allgather_cp_support(_model(_Layer(_ZigzagAttention(), cp_size=2)), allgather_cp=False)


def test_empty_model_passes() -> None:
    verify_allgather_cp_support([], allgather_cp=True)


def test_hybrid_model_activates_mcore_cp_layout_conversion_when_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel_mod, "_has_mcore_cp_layout_conversion", lambda: True)
    gdn = _Layer(_ContiguousAttention(), cp_size=2)
    full = _Layer(_ZigzagAttention(), cp_size=2)
    model = _model(gdn, full)

    activated = verify_allgather_cp_support(model, allgather_cp=True, allow_cp_layout_conversion=True)

    assert activated is True
    assert model_needs_cp_layout_views(model) is True
    assert gdn.cp_boundary_layout == "contiguous"
    assert gdn.self_attention.cp_input_layout == "contiguous"
    assert full.cp_boundary_layout == "contiguous"


def test_pure_zigzag_model_stays_rejected_even_when_conversion_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel_mod, "_has_mcore_cp_layout_conversion", lambda: True)
    model = _model(_Layer(_ZigzagAttention(), cp_size=2))

    with pytest.raises(ValueError, match="assumes the zigzag CP split"):
        verify_allgather_cp_support(model, allgather_cp=True, allow_cp_layout_conversion=True)


def test_hybrid_conversion_rejects_cuda_graphs_and_odd_tp_sp(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel_mod, "_has_mcore_cp_layout_conversion", lambda: True)

    full_cg = _Layer(_ZigzagAttention(), cp_size=2)
    full_cg.config = SimpleNamespace(context_parallel_size=2, cuda_graph_impl="transformer_engine")
    with pytest.raises(ValueError, match="cuda_graph_impl"):
        verify_allgather_cp_support(
            _model(_Layer(_ContiguousAttention(), cp_size=2), full_cg),
            allgather_cp=True,
            allow_cp_layout_conversion=True,
        )

    full_odd = _Layer(_ZigzagAttention(), cp_size=2)
    full_odd.config = SimpleNamespace(context_parallel_size=2, sequence_parallel=True, tensor_model_parallel_size=3)
    with pytest.raises(ValueError, match="odd TP=3"):
        verify_allgather_cp_support(
            _model(_Layer(_ContiguousAttention(), cp_size=2), full_odd),
            allgather_cp=True,
            allow_cp_layout_conversion=True,
        )


def test_hybrid_conversion_swaps_full_attention_multi_lora_counts_to_zigzag(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(parallel_mod, "_has_mcore_cp_layout_conversion", lambda: True)
    seen_counts = []

    class _FullAttnWithMultiLoRA(nn.Module):
        def __init__(self):
            super().__init__()
            ctx = AttachContext(
                lora=LoRAConfig(rank=2, alpha=4.0, dropout=0.0, target_modules=None, num_slots=2),
                transformer_config=SimpleNamespace(hidden_size=4, sequence_parallel=False),
                tp_size=1,
                tp_rank=0,
                naming=None,
            )
            proj = ProjectionSpec("q_proj", "q", ShardLayout.COLUMN)
            ref = torch.empty(4, 4)
            self.lora_q = NativeMultiLoRAAdapter(
                [LoRALinear(hf_prefix="l.", projection=proj, reference=ref, context=ctx, in_features=4, out_features=4) for _ in range(2)],
                ctx,
            )
            self.lora_q.token_counts_by_slot = (8, 0)

        def forward(self, hidden_states, *, packed_seq_params=None):
            seen_counts.append(self.lora_q.token_counts_by_slot)
            return hidden_states, None

    full_attn = _FullAttnWithMultiLoRA()
    model = _model(_Layer(_ContiguousAttention(), cp_size=2), _Layer(full_attn, cp_size=2))
    assert verify_allgather_cp_support(model, allgather_cp=True, allow_cp_layout_conversion=True) is True

    zigzag_params = SimpleNamespace(zigzag_adapter_token_counts=(4, 4))
    full_attn(torch.zeros(8, 1, 4), packed_seq_params=zigzag_params)
    assert seen_counts == [(4, 4)]
    assert full_attn.lora_q.token_counts_by_slot == (8, 0)


def test_get_packed_seq_params_wires_cp_layout_views_when_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    from miles.backends.training_utils.parallel import GroupInfo, ParallelState

    captured = {}

    def fake_attach(packed_seq_params, *, args, cp_group, tp_group, tp_cp_group, sequence_parallel):
        captured["mode"] = packed_seq_params.cp_partition_mode
        captured["adapter_slots_host"] = packed_seq_params.adapter_slots_host
        captured["n_adapters"] = packed_seq_params.n_adapters
        captured["sequence_parallel"] = sequence_parallel
        packed_seq_params.cp_layout_views = SimpleNamespace(tag="views")
        return packed_seq_params

    monkeypatch.setattr(parallel_mod, "_attach_mcore_cp_layout_views", fake_attach)
    trivial = GroupInfo(rank=0, size=1, group=None)
    cp_info = GroupInfo(rank=0, size=2, group="cp_group")
    state = ParallelState(
        intra_dp=trivial,
        intra_dp_cp=cp_info,
        cp=cp_info,
        tp=trivial,
        pp=trivial,
        ep=trivial,
        etp=trivial,
        indep_dp=trivial,
    )
    monkeypatch.setattr(parallel_mod, "get_parallel_state", lambda: state)

    batch = {
        "cu_seqlens": torch.tensor([0, 8, 16], dtype=torch.int32),
        "cu_seqlens_host": (0, 8, 16),
        "max_seqlen": 8,
        "adapter_slots_host": (0, 1),
        "n_adapters": 2,
    }
    args = Namespace(qkv_format="thd", allgather_cp=True, sequence_parallel=False)
    params = get_packed_seq_params(batch, args, needs_cp_layout_views=True)

    assert params.cp_layout_views.tag == "views"
    assert captured == {
        "mode": "contiguous",
        "adapter_slots_host": (0, 1),
        "n_adapters": 2,
        "sequence_parallel": False,
    }
