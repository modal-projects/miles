"""Muse Glimmer native LoRA: NeoX gated q/g/k/v split/merge (no rotary pair interleave), naming, and targets — no GPU."""

import json
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
from tests.fast.backends.megatron_utils.lora.native.naming_stub import named
from tests.fast.backends.megatron_utils.test_muse_glimmer_checkpoint import checkpoint_config

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.merge import merge_lora_into_weights
from miles.backends.megatron_utils.lora.native.modules.linear import (
    build_qgkv_permutation,
    build_qgkv_rotary_pair_permutation,
)
from miles.backends.megatron_utils.lora.native.naming import ConverterNaming
from miles.backends.megatron_utils.lora.native.registry import (
    MODEL_SPECS,
    resolve_adapter_targets,
    resolve_config_spec,
)
from miles.backends.megatron_utils.lora.native.spec.attention import MuseGlimmerAttentionSpec
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext
from miles.backends.megatron_utils.lora.native.spec.mlp import SplitGateUpMLPSpec
from miles.utils.lora.hf_lora_targets import expand_hf_lora_targets, get_hf_lora_targets, resolve_hf_lora_targets
from miles_plugins.models.muse_glimmer.config import MuseGlimmerConfig
from miles_plugins.models.muse_glimmer.weight_mapping import MuseGlimmerParamMapping

_GLIMMER = MuseGlimmerConfig(
    hidden_size=16,
    intermediate_size=32,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=4,
    vocab_size=32,
    max_position_embeddings=64,
    sliding_window=16,
    layer_types=("sliding_attention", "full_attention"),
    layer_rope_theta=(500000.0, 0.0),
)
_PREFIX = "model.language_model.layers.0.self_attn."
_LAYERS = "model.language_model.layers.*."
_HF_CONFIG = {
    "model_type": "muse_glimmer",
    "text_config": {"model_type": "muse_glimmer_text", "num_hidden_layers": 2},
}
_HF_TEXT_CONFIG = {"model_type": "muse_glimmer_text", "num_hidden_layers": 2}


def _qgkv_mapping(tp: int = 1, rank: int = 0) -> MuseGlimmerParamMapping:
    mapping = MuseGlimmerParamMapping(
        "linear_qkv", {key: key for key in "qgkv"}, _GLIMMER, hf_specs={}, kind="qgkv"
    )
    mapping.partition_dim = 0
    mapping.partition_size = tp
    mapping.partition_rank = rank
    return mapping


@pytest.mark.parametrize("tp", [1, 2])
def test_neox_qgkv_permutation_matches_converter_without_rotary_interleave(tp):
    """A TP shard of q/g/k/v rows packed with rotary_interleaved=False matches Muse Glimmer's converter
    and differs from Muse Spark's rotary-pair permutation."""
    q_rows = _GLIMMER.num_attention_heads // tp * _GLIMMER.head_dim
    kv_rows = _GLIMMER.num_key_value_heads // tp * _GLIMMER.head_dim
    shapes = dict(q=q_rows, g=q_rows, k=kv_rows, v=kv_rows)
    hf_rows = {key: torch.randn(rows, _GLIMMER.hidden_size) for key, rows in shapes.items()}

    neox_perm = build_qgkv_permutation(
        _GLIMMER.num_attention_heads // tp,
        _GLIMMER.num_key_value_heads // tp,
        _GLIMMER.head_dim,
        "cpu",
        rotary_interleaved=False,
    )
    interleaved_perm = build_qgkv_rotary_pair_permutation(
        _GLIMMER.num_attention_heads // tp,
        _GLIMMER.num_key_value_heads // tp,
        _GLIMMER.head_dim,
        "cpu",
    )

    packed = torch.cat([hf_rows[key] for key in "qgkv"]).index_select(0, neox_perm)
    packed_interleaved = torch.cat([hf_rows[key] for key in "qgkv"]).index_select(0, interleaved_perm)

    assert torch.equal(packed, _qgkv_mapping(tp).hf_slices_to_megatron(hf_rows))
    assert not torch.equal(packed, packed_interleaved)


class _Linear(nn.Module):
    def __init__(self, out_features, in_features):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        return x @ self.weight.t(), None


def _layer_with_lora():
    layer = nn.Module()
    layer.layer_number = 1
    q_rows = _GLIMMER.num_attention_heads * _GLIMMER.head_dim
    kv_rows = _GLIMMER.num_key_value_heads * _GLIMMER.head_dim
    layer.self_attention = nn.Module()
    layer.self_attention.linear_qkv = _Linear(2 * q_rows + 2 * kv_rows, _GLIMMER.hidden_size)
    layer.self_attention.linear_proj = _Linear(_GLIMMER.hidden_size, q_rows)
    layer.self_attention.num_attention_heads_per_partition = _GLIMMER.num_attention_heads
    layer.self_attention.num_query_groups_per_partition = _GLIMMER.num_key_value_heads
    layer.self_attention.hidden_size_per_attention_head = _GLIMMER.head_dim

    layer.mlp = nn.Module()
    layer.mlp.linear_fc1 = _Linear(2 * _GLIMMER.intermediate_size, _GLIMMER.hidden_size)
    layer.mlp.linear_fc2 = _Linear(_GLIMMER.hidden_size, _GLIMMER.intermediate_size)

    spec = MODEL_SPECS["muse_glimmer"]
    context = AttachContext(
        lora=LoRAConfig(rank=2, alpha=6, dropout=0.0, target_modules=None),
        transformer_config=SimpleNamespace(
            hidden_size=_GLIMMER.hidden_size,
            ffn_hidden_size=_GLIMMER.intermediate_size,
            sequence_parallel=False,
            attention_output_gate=True,
            rotary_interleaved=False,
            gated_linear_unit=True,
            num_query_groups=_GLIMMER.num_key_value_heads,
        ),
        tp_size=1,
        tp_rank=0,
        naming=spec.declared_naming,
    )
    spec.validate(context)
    MuseGlimmerAttentionSpec().attach(layer.self_attention, layer, context)
    SplitGateUpMLPSpec().attach(layer.mlp, layer, context)

    torch.manual_seed(1)
    with torch.no_grad():
        for name, parameter in layer.named_parameters():
            if "lora" in name:
                parameter.normal_()
    return layer, context.lora.scale


def test_each_adapter_updates_its_hf_projection_and_distinguishes_attn_vs_mlp_gate():
    """Merged into linear_qkv and converted back, each HF projection moves by exact scale * B @ A;
    attention gate_proj and MLP gate_proj carry distinct HF paths."""
    layer, scale = _layer_with_lora()
    attn = layer.self_attention
    weights = {name: parameter for name, parameter in attn.named_parameters() if "lora" not in name}
    merged = merge_lora_into_weights([attn], weights)["linear_qkv.weight"]

    base = _qgkv_mapping().megatron_to_hf(attn.linear_qkv.weight.detach())
    updated = _qgkv_mapping().megatron_to_hf(merged)

    attn_exports = list(attn.lora_qkv_adapter.exports())
    assert [export.hf_name for export in attn_exports] == [
        f"{_PREFIX}{leaf}" for leaf in ("q_proj", "gate_proj", "k_proj", "v_proj")
    ]
    for key, export in zip("qgkv", attn_exports, strict=True):
        torch.testing.assert_close(updated[key] - base[key], scale * export.b.detach() @ export.a.detach())

    mlp_exports = list(layer.mlp.lora_fc1_adapter.exports())
    assert [export.hf_name for export in mlp_exports] == [
        "model.language_model.layers.0.mlp.gate_proj",
        "model.language_model.layers.0.mlp.up_proj",
    ]


def test_the_fused_forward_equals_the_merged_weights_forward():
    layer, _ = _layer_with_lora()
    for block, hosts in (
        (layer.self_attention, ("linear_qkv", "linear_proj")),
        (layer.mlp, ("linear_fc1", "linear_fc2")),
    ):
        weights = {name: parameter for name, parameter in block.named_parameters() if "lora" not in name}
        merged = merge_lora_into_weights([block], weights)
        with torch.no_grad():
            for host in hosts:
                module = getattr(block, host)
                x = torch.randn(5, module.weight.shape[1])
                torch.testing.assert_close(module(x)[0], x @ merged[f"{host}.weight"].t(), rtol=1e-4, atol=1e-4)


def test_declared_naming_matches_raw_converter_naming(tmp_path):
    from miles.backends.megatron_utils.megatron_to_hf.muse_glimmer import _checkpoint_layout

    cfg = checkpoint_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    _checkpoint_layout.cache_clear()

    text = cfg["text_config"]
    hidden, inter = text["hidden_size"], text["intermediate_size"]
    q_rows = text["num_attention_heads"] * text["head_dim"]
    kv_rows = text["num_key_value_heads"] * text["head_dim"]

    layer = nn.Module()
    layer.layer_number = 2
    layer.self_attention = nn.Module()
    layer.self_attention.linear_qkv = _Linear(2 * q_rows + 2 * kv_rows, hidden)
    layer.self_attention.linear_proj = _Linear(hidden, q_rows)
    layer.mlp = nn.Module()
    layer.mlp.linear_fc1 = _Linear(2 * inter, hidden)
    layer.mlp.linear_fc2 = _Linear(hidden, inter)
    for p in layer.parameters():
        p.data = p.data.to(torch.bfloat16)

    converter = ConverterNaming(
        SimpleNamespace(hf_checkpoint=str(tmp_path)), "museglimmerconfig", tp_size=1, is_hf_name=lambda _: True
    )
    declared = MODEL_SPECS["muse_glimmer"].declared_naming

    for weight, leaves in (
        (layer.self_attention.linear_qkv.weight, ["q_proj", "gate_proj", "k_proj", "v_proj"]),
        (layer.self_attention.linear_proj.weight, ["o_proj"]),
        (layer.mlp.linear_fc1.weight, ["gate_proj", "up_proj"]),
        (layer.mlp.linear_fc2.weight, ["down_proj"]),
    ):
        assert declared.block_prefix(layer, weight, leaves) == converter.block_prefix(layer, weight, leaves)


@pytest.mark.parametrize("hf_config", [_HF_CONFIG, _HF_TEXT_CONFIG], ids=["multimodal", "text-only"])
@pytest.mark.parametrize(
    "groups, modules",
    [
        (
            ["attn"],
            ["self_attn.q_proj", "self_attn.gate_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"],
        ),
        (
            ["mlp"],
            ["mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"],
        ),
    ],
    ids=["attention", "dense-mlp"],
)
def test_target_groups_resolve_and_attach_cleanly(hf_config, groups, modules):
    model_type, spec = resolve_config_spec(hf_config)
    assert model_type in ("muse_glimmer", "muse_glimmer_text")
    assert spec.experts is None

    targets = expand_hf_lora_targets(
        resolve_hf_lora_targets(hf_config, target_modules=groups), get_hf_lora_targets(hf_config)
    )
    assert targets == [f"{_LAYERS}{module}" for module in modules]
    served = resolve_adapter_targets(
        hf_config, targets, hf_modules=[], lora_type="canonical_lora", experts_shared_outer_loras=False
    )
    assert served == targets


def test_validation_rejects_tp_gt_kv_groups_and_interleaved_rope():
    spec = MuseGlimmerAttentionSpec()
    valid_cfg = SimpleNamespace(attention_output_gate=True, rotary_interleaved=False, num_query_groups=2)
    spec.validate(valid_cfg, tp_size=1)
    spec.validate(valid_cfg, tp_size=2)
    with pytest.raises(AssertionError, match="num_query_groups"):
        spec.validate(valid_cfg, tp_size=4)
    with pytest.raises(AssertionError, match="rotary_interleaved"):
        spec.validate(
            SimpleNamespace(attention_output_gate=True, rotary_interleaved=True, num_query_groups=2), tp_size=1
        )
    # Attach smoke with named() stub verifies single-projection targeting (only attention gate_proj).
    attn = nn.Module()
    q_rows, kv_rows = _GLIMMER.num_attention_heads * _GLIMMER.head_dim, _GLIMMER.num_key_value_heads * _GLIMMER.head_dim
    attn.linear_qkv = _Linear(2 * q_rows + 2 * kv_rows, _GLIMMER.hidden_size)
    attn.linear_proj = _Linear(_GLIMMER.hidden_size, q_rows)
    attn.num_attention_heads_per_partition = _GLIMMER.num_attention_heads
    attn.num_query_groups_per_partition = _GLIMMER.num_key_value_heads
    attn.hidden_size_per_attention_head = _GLIMMER.head_dim
    ctx = AttachContext(
        lora=LoRAConfig(rank=2, alpha=4, dropout=0.0, target_modules=[f"{_LAYERS}self_attn.gate_proj"]),
        transformer_config=SimpleNamespace(
            hidden_size=_GLIMMER.hidden_size, sequence_parallel=False, attention_output_gate=True
        ),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    assert spec.attach(attn, None, named(ctx, _PREFIX)) == 1
    assert [e.hf_name for e in attn.lora_qkv_adapter.exports()] == [f"{_PREFIX}gate_proj"]
