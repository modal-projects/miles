"""Muse Glimmer checkpoint config, weight mapping, and raw Megatron <-> HF conversion checks — no GPU."""

import json
import math
from types import SimpleNamespace

import pytest
import torch

from miles_plugins.models.muse_glimmer.config import map_to_megatron_fields, parse_muse_glimmer_config
from miles_plugins.models.muse_glimmer.weight_mapping import (
    TensorSpec,
    build_mappings,
    hf_tensor_specs,
)

HIDDEN, INTERMEDIATE, LAYERS, HEADS, KV_HEADS, HEAD_DIM, VOCAB = 32, 64, 4, 4, 2, 8, 64


def checkpoint_config():
    return {
        "architectures": ["MuseGlimmerForConditionalGeneration"],
        "model_type": "muse_glimmer",
        "dtype": "bfloat16",
        "image_token_id": 200092,
        "video_token_id": 200091,
        "out_hidden_size": 6144,
        "projector_hidden_size": 4096,
        "projector_hidden_act": "gelu",
        "tie_word_embeddings": False,
        "text_config": {
            "model_type": "muse_glimmer_text",
            "attention_bias": False,
            "attention_dropout": 0.0,
            "bos_token_id": 200000,
            "eos_token_id": 200001,
            "final_logit_softcapping": 20.0,
            "head_dim": HEAD_DIM,
            "hidden_activation": "silu",
            "hidden_size": HIDDEN,
            "initializer_range": 0.02,
            "intermediate_size": INTERMEDIATE,
            "layer_rope_theta": [500000.0, 500000.0, 500000.0, 0],
            "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention", "full_attention"],
            "max_position_embeddings": 1024,
            "num_attention_heads": HEADS,
            "num_hidden_layers": LAYERS,
            "num_key_value_heads": KV_HEADS,
            "output_multiplier": 0.19611613513818404,
            "post_norm_eps": 1e-8,
            "qk_scale_factor": 3.87,
            "rms_norm_eps": 1e-5,
            "rope_parameters": {"rope_theta": 500000.0, "rope_type": "default"},
            "sliding_window": 256,
            "tie_word_embeddings": False,
            "vocab_size": VOCAB,
        },
        "vision_config": {
            "model_type": "muse_glimmer_vision",
            "hidden_act": "gelu",
            "hidden_size": 16,
            "intermediate_size": 32,
            "layer_norm_eps": 1e-5,
            "layer_types": ["window_attention", "full_attention"],
            "max_position_embeddings": 64,
            "merge_size": 2,
            "num_attention_heads": 2,
            "num_hidden_layers": 2,
            "patch_size": 14,
            "patch_temporal": 2,
            "pos_emb_height": 4,
            "pos_emb_width": 4,
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    }


def _random_hf_tensors(glimmer, seed=0):
    generator = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(spec.shape, generator=generator).to(spec.dtype)
        for name, spec in hf_tensor_specs(glimmer).items()
    }


def _read_mapping(mapping, hf_tensors):
    specs = {name: TensorSpec(tuple(t.shape), t.dtype) for name, t in hf_tensors.items()}
    if isinstance(mapping.hf_param, dict):
        slices = {
            key: hf_tensors[hf_name][mapping.hf_selection(hf_name, specs[hf_name])]
            for key, hf_name in mapping.hf_param.items()
        }
    else:
        hf_name = mapping.hf_param
        slices = hf_tensors[hf_name][mapping.hf_selection(hf_name, specs[hf_name])]
    return mapping.hf_slices_to_megatron(slices)


def test_config_parses_schedules_and_megatron_fields():
    glimmer = parse_muse_glimmer_config(checkpoint_config())
    assert (glimmer.hidden_size, glimmer.intermediate_size, glimmer.num_hidden_layers) == (
        HIDDEN,
        INTERMEDIATE,
        LAYERS,
    )
    assert (glimmer.num_attention_heads, glimmer.num_key_value_heads, glimmer.head_dim, glimmer.vocab_size) == (
        HEADS,
        KV_HEADS,
        HEAD_DIM,
        VOCAB,
    )
    assert glimmer.no_rope_freq == [0, 0, 0, 1]
    assert glimmer.window_size == (255, 0)
    assert glimmer.window_attn_skip_freq == [1, 1, 1, 0]
    assert math.isclose(glimmer.softmax_scale, 3.87 / math.sqrt(HEAD_DIM))
    assert math.isclose(glimmer.output_multiplier, 0.19611613513818404)
    assert glimmer.final_logit_softcapping == 20.0
    assert glimmer.hf_text_prefix == "model.language_model."
    mg = map_to_megatron_fields(glimmer)
    assert mg["rotary_interleaved"] is False
    assert mg["attention_output_gate"] is True
    assert mg["qk_layernorm"] is True
    assert mg["post_self_attn_layernorm"] is True
    assert mg["post_mlp_layernorm"] is True
    assert mg["num_moe_experts"] is None


def test_checkpoint_names_cover_dense_decoder_only():
    glimmer = parse_muse_glimmer_config(checkpoint_config())
    specs = hf_tensor_specs(glimmer)
    layer0 = {name.removeprefix("model.language_model.layers.0.") for name in specs if ".layers.0." in name}
    assert layer0 == {
        "input_layernorm.weight",
        "post_attention_layernorm.weight",
        "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight",
        "self_attn.q_proj.weight",
        "self_attn.gate_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "mlp.gate_proj.weight",
        "mlp.up_proj.weight",
        "mlp.down_proj.weight",
    }
    assert {name for name in specs if ".layers." not in name} == {
        "model.language_model.embed_tokens.weight",
        "model.language_model.norm.weight",
        "lm_head.weight",
    }


@pytest.mark.parametrize("tp", [1, 2, 4])
def test_qgkv_sharding_preserves_neox_order_and_matches_global_pack(tp):
    """Q/gate/K/V rows keep straight NeoX order (no rotary interleaving) across TP1, TP2, and TP4 (tp > kv_heads)."""
    glimmer = parse_muse_glimmer_config(checkpoint_config())
    hf_tensors = _random_hf_tensors(glimmer, seed=3)

    global_mapping = next(
        m for m in build_mappings(glimmer) if m.megatron_param == "decoder.layers.0.self_attention.linear_qkv.weight"
    )
    global_qkv = _read_mapping(global_mapping, hf_tensors)

    # First query group starts directly with q_proj's first (HEADS // KV_HEADS * HEAD_DIM) rows — no pair interleave.
    q_per_group = HEADS // KV_HEADS * HEAD_DIM
    assert torch.equal(
        global_qkv[:q_per_group],
        hf_tensors["model.language_model.layers.0.self_attn.q_proj.weight"][:q_per_group],
    )
    assert torch.equal(
        global_qkv[q_per_group : 2 * q_per_group],
        hf_tensors["model.language_model.layers.0.self_attn.gate_proj.weight"][:q_per_group],
    )

    shards = []
    for rank in range(tp):
        m = next(
            m
            for m in build_mappings(glimmer)
            if m.megatron_param == "decoder.layers.0.self_attention.linear_qkv.weight"
        )
        m.partition_dim = 0
        m.partition_size = tp
        m.partition_rank = rank
        shards.append(_read_mapping(m, hf_tensors))
    assert torch.equal(torch.cat(shards, dim=0), global_qkv)


def test_load_and_raw_export_round_trip_bit_exact(tmp_path):
    from miles.backends.megatron_utils.megatron_to_hf.muse_glimmer import (
        _checkpoint_layout,
        convert_muse_glimmer_to_hf,
    )

    _checkpoint_layout.cache_clear()
    cfg = checkpoint_config()
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    glimmer = parse_muse_glimmer_config(cfg)
    hf_tensors = _random_hf_tensors(glimmer, seed=7)
    args = SimpleNamespace(hf_checkpoint=str(tmp_path))

    exported = {}
    for mapping in build_mappings(glimmer):
        mg_tensor = _read_mapping(mapping, hf_tensors)
        for hf_name, tensor in convert_muse_glimmer_to_hf(args, f"module.module.{mapping.megatron_param}", mg_tensor):
            exported[hf_name] = tensor
    assert set(exported) == set(hf_tensors)
    for name, expected in hf_tensors.items():
        torch.testing.assert_close(exported[name], expected, rtol=0, atol=0)


def test_muse_glimmer_spec_uses_buildable_submodules():
    from functools import partial

    from megatron.core.transformer.spec_utils import ModuleSpec, build_module

    from miles_plugins.models.muse_glimmer.spec import MuseGlimmerRMSNorm, get_muse_glimmer_spec

    glimmer = parse_muse_glimmer_config(checkpoint_config())
    config = SimpleNamespace(
        glimmer=glimmer,
        num_layers=glimmer.num_hidden_layers,
        pipeline_model_parallel_size=1,
        virtual_pipeline_model_parallel_size=None,
        account_for_embedding_in_pipeline_split=False,
        account_for_loss_in_pipeline_split=False,
        num_layers_in_first_pipeline_stage=None,
        num_layers_in_last_pipeline_stage=None,
        pipeline_model_parallel_layout=None,
        params_dtype=torch.bfloat16,
        sequence_parallel=False,
    )
    block_spec = get_muse_glimmer_spec(config, pp_rank=0)
    layer_spec = block_spec.layer_specs[0]
    subs = layer_spec.submodules
    attn_subs = subs.self_attention.submodules
    for item in (
        block_spec.layer_norm,
        subs.input_layernorm,
        subs.post_self_attn_layernorm,
        subs.pre_mlp_layernorm,
        subs.post_mlp_layernorm,
        subs.mlp,
        attn_subs.q_layernorm,
        attn_subs.k_layernorm,
    ):
        assert not isinstance(item, partial)
        assert isinstance(item, ModuleSpec)

    in_norm = build_module(subs.input_layernorm, config=config, hidden_size=glimmer.hidden_size, eps=1e-5)
    post_norm = build_module(subs.post_self_attn_layernorm, config=config, hidden_size=glimmer.hidden_size, eps=1e-5)
    final_norm = build_module(block_spec.layer_norm, config=config, hidden_size=glimmer.hidden_size, eps=1e-5)
    q_norm = build_module(attn_subs.q_layernorm, hidden_size=glimmer.head_dim, config=config, eps=1e-5)
    assert isinstance(in_norm, MuseGlimmerRMSNorm) and in_norm.zero_centered and in_norm.eps == glimmer.rms_norm_eps
    assert isinstance(post_norm, MuseGlimmerRMSNorm) and post_norm.zero_centered and post_norm.eps == glimmer.post_norm_eps
    assert isinstance(final_norm, MuseGlimmerRMSNorm) and not final_norm.zero_centered and final_norm.eps == glimmer.rms_norm_eps
    assert isinstance(q_norm, MuseGlimmerRMSNorm) and q_norm.weight is None
