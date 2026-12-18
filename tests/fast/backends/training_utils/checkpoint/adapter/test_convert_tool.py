"""The offline converter turns a sampler export into a 2D-per-expert PEFT export."""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from tests.fast.backends.training_utils.checkpoint.adapter.test_adapter_dir import FULL, MODULE, RUN, FakeMembers

from miles.backends.training_utils.checkpoint.adapter.adapter_dir import save_adapter_dir
from miles.backends.training_utils.checkpoint.adapter.adapter_exports import write_peft_adapter, write_sampler_adapter
from miles.backends.training_utils.checkpoint.adapter.adapter_state import (
    AdapterState,
    LocalShardSpec,
    _save_adapter_state,
)
from miles.backends.training_utils.checkpoint.adapter.commit import commit_adapter_dir, resolve_adapter_dir
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    AdapterParametrization,
    write_parametrization,
)
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets

EXPERTS = tuple(f"model.layers.0.mlp.experts.{p}" for p in ("gate_proj", "up_proj", "down_proj"))


def _load_tool():
    tool_path = Path(__file__).parents[6] / "tools" / "convert_lora_adapter_to_peft.py"
    spec = importlib.util.spec_from_file_location("convert", tool_path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    return tool


@pytest.mark.parametrize("shared_outer", [False, True])
def test_sampler_export_converts_to_per_expert_peft(tmp_path, monkeypatch, shared_outer):
    run = AdapterParametrization("m", 2, 4.0, "canonical_lora", EXPERTS, shared_outer)
    weights = {
        f"{m}.lora_{f}": torch.randn(3, 2, 8) if f == "A" else torch.randn(3, 8, 2) for m in EXPERTS for f in "AB"
    }
    if shared_outer:
        for key, value in list(weights.items()):
            if key.endswith(("gate_proj.lora_A", "up_proj.lora_A", "down_proj.lora_B")):
                weights[key] = value[:1]
    write_sampler_adapter(
        tmp_path / "src", weights, run, get_hf_lora_targets({"model_type": "qwen3"}), lora_dropout=0.0
    )
    config = tmp_path / "config.json"
    config.write_text(
        json.dumps(
            {
                "model_type": "qwen3_moe",
                "num_hidden_layers": 1,
                "mlp_only_layers": [],
                "decoder_sparse_step": 1,
                "num_local_experts": 3,
                "num_experts": 3,
            }
        )
    )
    tool = _load_tool()
    monkeypatch.setattr(
        sys, "argv", ["convert", str(tmp_path / "src"), str(tmp_path / "dst"), "--hf-config", str(config)]
    )
    tool.main()
    write_peft_adapter(
        tmp_path / "eager", weights, run, get_hf_lora_targets(json.loads(config.read_text())), lora_dropout=0.0
    )
    for filename in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "dst" / filename).read_bytes() == (tmp_path / "eager" / filename).read_bytes()
    out = load_file(tmp_path / "dst" / "adapter_model.safetensors")
    assert torch.equal(
        out["base_model.model.model.layers.0.mlp.experts.2.down_proj.lora_B.weight"],
        weights[f"{EXPERTS[2]}.lora_B"][0 if shared_outer else 2].bfloat16(),
    )
    assert len(out) == 3 * 2 * 3


def test_a_training_dir_converts_with_the_dropout_passed_in(tmp_path, monkeypatch):
    written = save_adapter_dir(tmp_path, "w", FakeMembers(), 0, RUN, tenant_digest=None)
    commit_adapter_dir(tmp_path, "w", written, overwrite=False)
    src = resolve_adapter_dir(tmp_path, "w", tenant=None).path
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 1}))
    tool = _load_tool()
    argv = ["convert", str(src), str(tmp_path / "dst"), "--hf-config", str(config)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(AssertionError, match="--lora-dropout"):
        tool.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--lora-dropout", "0.05"])
    tool.main()
    assert json.loads((tmp_path / "dst" / "adapter_config.json").read_text())["lora_dropout"] == 0.05
    out = load_file(tmp_path / "dst" / "adapter_model.safetensors")
    assert torch.equal(out[f"base_model.model.{MODULE}.lora_B.weight"], FULL["lora_B"].bfloat16())


def test_compact_sampler_requires_consistent_external_metadata(tmp_path, monkeypatch):
    src, dst = tmp_path / "sampler", tmp_path / "export"
    hf = {"model_type": "qwen3"}
    config = tmp_path / "config.json"
    config.write_text(json.dumps(hf))
    weights = {f"{MODULE}.{key}": value for key, value in FULL.items()}
    write_sampler_adapter(src, weights, RUN, get_hf_lora_targets(hf), lora_dropout=0.1)
    metadata = (src / "adapter_parametrization.json").rename(tmp_path / "metadata.json")
    argv = [
        "convert",
        str(src),
        str(dst),
        "--hf-config",
        str(config),
        "--base-model-name-or-path",
        "example/base",
        "--revision",
        "v1",
    ]
    tool = _load_tool()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="--adapter-parametrization"):
        tool.main()
    monkeypatch.setattr(sys, "argv", [*argv, "--adapter-parametrization", str(metadata)])
    original = metadata.read_text()
    metadata.write_text(json.dumps(json.loads(original) | {"lora_rank": 1}))
    with pytest.raises(ValueError, match="rank or alpha"):
        tool.main()
    assert not dst.exists()
    metadata.write_text(original)
    tool.main()
    saved = json.loads((dst / "adapter_config.json").read_text())
    assert (saved["base_model_name_or_path"], saved["revision"], saved["lora_dropout"]) == ("example/base", "v1", 0.1)


def test_training_shared_experts_match_eager(tmp_path, monkeypatch):
    src = tmp_path / "training"
    src.mkdir()
    run = replace(RUN, target_modules=EXPERTS, experts_shared_outer_loras=True)
    weights = {}
    for module in EXPERTS:
        down = module.endswith("down_proj")
        weights[f"{module}.lora_A"] = torch.randn(3 if down else 1, 2, 4)
        weights[f"{module}.lora_B"] = torch.randn(1 if down else 3, 5, 2)
    specs = [LocalShardSpec(key, tuple(v.shape), (0, 0, 0), tuple(v.shape)) for key, v in weights.items()]
    _save_adapter_state(src, AdapterState(specs, list(weights.values()), [], [], None, has_optimizer_state=False))
    write_parametrization(src, run)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"model_type": "qwen3", "num_experts": 3}))
    monkeypatch.setattr(
        sys, "argv", ["convert", str(src), str(tmp_path / "dst"), "--hf-config", str(config), "--lora-dropout", "0.1"]
    )
    _load_tool().main()
    write_peft_adapter(
        tmp_path / "eager", weights, run, get_hf_lora_targets(json.loads(config.read_text())), lora_dropout=0.1
    )
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "dst" / name).read_bytes() == (tmp_path / "eager" / name).read_bytes()


def test_shared_fused_factors_keep_eager_packed_layout(tmp_path, monkeypatch):
    hf = {"model_type": "gpt_oss", "num_hidden_layers": 1, "num_local_experts": 3}
    targets = get_hf_lora_targets(hf)
    gate, up, down = EXPERTS
    run = replace(RUN, target_modules=EXPERTS, shared_lora_a_groups=((gate, up),), experts_shared_outer_loras=True)
    weights = {
        f"{gate}.lora_A": torch.randn(1, 2, 4),
        f"{gate}.lora_B": torch.randn(3, 5, 2),
        f"{up}.lora_B": torch.randn(3, 5, 2),
        f"{down}.lora_A": torch.randn(3, 2, 5),
        f"{down}.lora_B": torch.randn(1, 4, 2),
    }
    src, out = tmp_path / "sampler", tmp_path / "export"
    write_sampler_adapter(src, weights, run, targets, lora_dropout=0.0)
    config = tmp_path / "config.json"
    config.write_text(json.dumps(hf))
    monkeypatch.setattr(sys, "argv", ["convert", str(src), str(out), "--hf-config", str(config)])
    _load_tool().main()
    write_peft_adapter(tmp_path / "eager", weights, run, targets, lora_dropout=0.0)
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        assert (tmp_path / "eager" / name).read_bytes() == (out / name).read_bytes()
