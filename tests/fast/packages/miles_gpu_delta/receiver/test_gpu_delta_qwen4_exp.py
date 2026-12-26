"""Unit tests for Qwen4-MoE / Qwen4-Exp GPU-delta policy, stacked-expert slicing, and receiver mapping."""

from __future__ import annotations

import json
import sys
import types

import numpy as np
import safetensors.torch
import torch
from miles_gpu_delta.receiver.models import model_mapping
from miles_gpu_delta.receiver.models.qwen4_exp import Qwen4ExpMapping
from miles_gpu_delta.utils import publication


def test_qwen4_static_policy_freezes_visual_mtp_and_ple_embedding():
    policy = publication.static_policy(
        {"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": {"num_hidden_layers": 40}}
    )
    assert policy.expand_stacked_experts is True
    assert publication.static_tensor_reason("mtp.fc_hidden.weight", policy) == publication.STATIC_DRAFT
    assert publication.static_tensor_reason("model.visual.blocks.0.attn.qkv.weight", policy) == (
        publication.FROZEN_MODULE
    )
    assert (
        publication.static_tensor_reason(
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight", policy
        )
        == publication.FROZEN_MODULE
    )
    assert (
        publication.static_tensor_reason("model.language_model.layers.2.ple.ple_embedding.ngram_heads_offsets", policy)
        == publication.FROZEN_MODULE
    )
    # Mutable PLE projections/norms, hyper-connections, and QSA indexer must remain mutable!
    for mutable in (
        "model.language_model.layers.2.ple.conv1d.weight",
        "model.language_model.layers.2.ple.key_proj.weight",
        "model.language_model.layers.2.ple.norm_conv.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
    ):
        assert publication.static_tensor_reason(mutable, policy) is None


def test_qwen4_stacked_experts_expand_to_exact_contiguous_per_expert_bytes(tmp_path):
    torch.manual_seed(0)
    gate_up = torch.randn((4, 12, 8), dtype=torch.bfloat16)
    down = torch.randn((4, 8, 6), dtype=torch.bfloat16)
    norm = torch.randn((8,), dtype=torch.bfloat16)
    ple_shard = torch.randn((16, 8), dtype=torch.bfloat16)
    mtp_experts = torch.randn((4, 12, 8), dtype=torch.bfloat16)

    (tmp_path / "config.json").write_text(
        json.dumps({"architectures": ["Qwen4MoeForConditionalGeneration"], "text_config": {"num_hidden_layers": 4}})
    )
    safetensors.torch.save_file(
        {
            "model.language_model.layers.0.mlp.experts.gate_up_proj": gate_up,
            "model.language_model.layers.0.mlp.experts.down_proj": down,
            "model.language_model.layers.2.ple.norm_conv.weight": norm,
            "model.language_model.layers.2.ple.ple_embedding.ngram_embedding.shard_0.weight": ple_shard,
            "mtp.layers.0.mlp.experts.gate_up_proj": mtp_experts,
        },
        str(tmp_path / "model.safetensors"),
    )

    plan = publication.read_checkpoint_plan(tmp_path)
    by_name = {entry["name"]: entry for entry in plan}
    assert "model.language_model.layers.0.mlp.experts.gate_up_proj" not in by_name
    assert "model.language_model.layers.0.mlp.experts.down_proj" not in by_name
    assert "model.language_model.layers.2.ple.norm_conv.weight" in by_name
    assert len(by_name) == 4 * 3 + 1

    reader = publication.make_checkpoint_reader(tmp_path)
    try:
        for e in range(4):
            g_name = f"model.language_model.layers.0.mlp.experts.{e}.gate_proj.weight"
            u_name = f"model.language_model.layers.0.mlp.experts.{e}.up_proj.weight"
            d_name = f"model.language_model.layers.0.mlp.experts.{e}.down_proj.weight"
            assert by_name[g_name]["shape"] == [6, 8]
            assert by_name[u_name]["shape"] == [6, 8]
            assert by_name[d_name]["shape"] == [8, 6]
            g_raw = publication.read_canonical_tensor(reader, g_name, by_name[g_name])
            u_raw = publication.read_canonical_tensor(reader, u_name, by_name[u_name])
            d_raw = publication.read_canonical_tensor(reader, d_name, by_name[d_name])
            np.testing.assert_array_equal(g_raw, gate_up[e, :6].contiguous().view(torch.uint8).reshape(-1).numpy())
            np.testing.assert_array_equal(u_raw, gate_up[e, 6:].contiguous().view(torch.uint8).reshape(-1).numpy())
            np.testing.assert_array_equal(d_raw, down[e].contiguous().view(torch.uint8).reshape(-1).numpy())
    finally:
        reader.close()


def test_qwen4_mapping_binds_ple_conv1d_and_refreshes_hc_mix_up_padded(monkeypatch):
    class _FakeGemmaNorm(torch.nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(dim, dtype=torch.bfloat16))
            self.gemma_weight = torch.ones(dim, dtype=torch.bfloat16)

    class _FakeGatedResidual(torch.nn.Module):
        def __init__(self, hc_count: int = 4):
            super().__init__()
            self.hc_count = hc_count
            self._jit_mix_ok = True
            self._mix_up_weight_padded = None
            self.input_mix_weight_up = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)

    class _FakePLE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1d = torch.nn.Conv1d(16, 16, 4, groups=16, bias=False, dtype=torch.bfloat16)

    class _FakeIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_layernorm = _FakeGemmaNorm(8)

    class _FakeLayer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.ple = _FakePLE()
            self.indexer = _FakeIndexer()
            self.attn_hyper_connection = _FakeGatedResidual(hc_count=4)

    class _FakeInner(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_FakeLayer()])

    class _FakeModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = types.SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"])
            self.model = _FakeInner()

    def _fake_permute_pad(w, hc_count):
        return (w * float(hc_count)).contiguous()

    fake_layernorm = types.ModuleType("sglang.srt.layers.layernorm")
    fake_layernorm.GemmaRMSNorm = _FakeGemmaNorm
    fake_hc_mod = types.ModuleType("sglang.kernels.ops.gemm.hc_mix_splitk")
    fake_hc_mod.permute_pad_up_weight = _fake_permute_pad
    for mod_name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.layers", types.ModuleType("sglang.srt.layers")),
        ("sglang.srt.layers.layernorm", fake_layernorm),
        ("sglang.kernels", types.ModuleType("sglang.kernels")),
        ("sglang.kernels.ops", types.ModuleType("sglang.kernels.ops")),
        ("sglang.kernels.ops.gemm", types.ModuleType("sglang.kernels.ops.gemm")),
        ("sglang.kernels.ops.gemm.hc_mix_splitk", fake_hc_mod),
    ):
        monkeypatch.setitem(sys.modules, mod_name, mod)

    model = _FakeModel()
    mapping = model_mapping(model, shadows=None)
    assert isinstance(mapping, Qwen4ExpMapping)

    # 1. ple.conv1d.weight binds as plain replicated Conv1d (not GDN mamba_v2_sharded_weight_loader).
    conv_binding = mapping.bind(
        "model.language_model.layers.0.ple.conv1d.weight",
        {"dtype": "BF16", "shape": [16, 1, 4], "encoding": "xor_bytes"},
    )
    assert conv_binding is not None

    # 2. indexer.q_layernorm.weight registers GemmaRMSNorm gemma_weight ComputedImage.
    qnorm_binding = mapping.bind(
        "model.language_model.layers.0.self_attn.indexer.q_layernorm.weight",
        {"dtype": "BF16", "shape": [8], "encoding": "xor_raw_bytes"},
    )
    assert qnorm_binding is not None

    # 3. attn_hyper_connection.input_mix_weight_up.weight materializes & refreshes _mix_up_weight_padded.
    hc_binding = mapping.bind(
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        {"dtype": "BF16", "shape": [16, 8], "encoding": "xor_bytes"},
    )
    assert hc_binding is not None
    hc_mod = model.model.layers[0].attn_hyper_connection
    assert hc_mod._mix_up_weight_padded is not None

    mapping.finish()
    derived_by_name = {img.name: img for img in mapping.derived}
    assert "model.layers.0.indexer.q_layernorm.gemma_weight" in derived_by_name
    assert "model.layers.0.attn_hyper_connection._mix_up_weight_padded" in derived_by_name

    # Verify ComputedImage updates _mix_up_weight_padded accurately when input_mix_weight_up changes.
    with torch.no_grad():
        hc_mod.input_mix_weight_up.weight.fill_(1.5)
    img = derived_by_name["model.layers.0.attn_hyper_connection._mix_up_weight_padded"]
    (recomputed,) = img.compute(*img.sources)
    assert torch.allclose(recomputed, torch.full_like(hc_mod.input_mix_weight_up.weight, 6.0))
