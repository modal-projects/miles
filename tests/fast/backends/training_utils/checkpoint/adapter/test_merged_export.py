"""Offline export against small indexed HF checkpoints with noncanonical FP8 scales."""

import hashlib
import json
import math
import struct

import pytest
import torch
import transformers.modeling_utils as modeling_utils
from safetensors.torch import load_file, save_file

from miles.backends.training_utils.checkpoint.adapter import adapter_exports, merged_export
from miles.backends.training_utils.checkpoint.adapter.adapter_exports import (
    portable_factors,
    write_peft_adapter,
    write_sampler_adapter,
    write_streaming_peft_adapter,
)
from miles.backends.training_utils.checkpoint.adapter.adapter_state import (
    AdapterState,
    LocalShardSpec,
    _save_adapter_state,
)
from miles.backends.training_utils.checkpoint.adapter.block_fp8 import quantize_block_fp8
from miles.backends.training_utils.checkpoint.adapter.merged_export import _device_identity, merge_lora_adapter
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    AdapterParametrization,
    write_parametrization,
)
from miles.backends.training_utils.checkpoint.adapter.readers import ExportFactor
from miles.backends.training_utils.checkpoint.adapter.tile_codec import TensorGroup, TileCodec
from miles.utils.lora.hf_lora_targets import get_hf_lora_targets

FP8 = torch.float8_e4m3fn
DENSE = "model.layers.0.self_attn.q_proj"
EXPERT = "model.layers.0.mlp.experts"
SHARDS = ("model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def _snapshot(tmp_path, *, zero=False, peft=False, missing_scale=False, split_scale=False):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    config = {
        "model_type": "qwen3",
        "num_experts": 3,
        "_name_or_path": "example/base",
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
    }
    (base / "config.json").write_text(json.dumps(config))
    (base / "tokenizer.json").write_bytes(b'{"version":"1.0"}\n')
    modules = [DENSE, "lm_head", *(f"{EXPERT}.{p}_proj" for p in ("gate", "up", "down"))]
    run = AdapterParametrization("example/base", 2, 3.0, "canonical_lora", tuple(modules), True)
    g = torch.Generator().manual_seed(71)
    shapes = {DENSE: (135, 131), "lm_head": (1029, 11)}
    shards = [
        {"model.norm.weight": torch.tensor([-0.0, 0.125]).bfloat16()},
        {"vision.weight": torch.tensor([-0.0, 2.75]), "router.weight": torch.arange(5, dtype=torch.int32)},
    ]
    factors = {}
    for module in modules:
        expert = ".experts." in module
        n, k = shapes.get(module, (11, 7))
        down = module.endswith("down_proj")
        a = torch.randn((3 if down else 1, 2, k) if expert else (2, k), generator=g).bfloat16()
        b = torch.randn((1 if down else 3, n, 2) if expert else (n, 2), generator=g).bfloat16()
        if zero:
            b.zero_()
        if module == DENSE:
            b[128:].zero_()
        factors[f"{module}.lora_A"], factors[f"{module}.lora_B"] = a, b
        for e in range(3 if expert else 1):
            prefix = module.replace(".experts.", f".experts.{e}.") if expert else module
            w = torch.randn(n, k, generator=g)
            if module == "lm_head":
                shards[1][prefix + ".weight"] = w.bfloat16()
            else:
                shard = e % 2
                shards[shard][prefix + ".weight"] = (w * 61).clamp(-448, 448).to(FP8)
                if not (missing_scale and module == DENSE):
                    shards[1 - shard if split_scale else shard][prefix + ".weight_scale_inv"] = (
                        torch.rand(math.ceil(n / 128), math.ceil(k / 128), generator=g) * 0.08 + 0.006
                    )
    for shard, name in zip(shards, SHARDS, strict=True):
        save_file(shard, base / name, metadata={"format": "pt"})
    index = {key: name for shard, name in zip(shards, SHARDS, strict=True) for key in shard}
    (base / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": index}, indent=3))
    writer = write_peft_adapter if peft else write_sampler_adapter
    writer(adapter, factors, run, get_hf_lora_targets(config), lora_dropout=0.0)
    if peft:
        path = adapter / "adapter_config.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"base_model_name_or_path": run.base_model}))
    return base, adapter, factors


def _reference(q, scales, delta, pow2):
    codes = q.view(torch.uint8).clone()
    new_scales = scales.clone()
    for i, j in ((i, j) for i in range(scales.shape[0]) for j in range(scales.shape[1])):
        sl = (slice(i * 128, (i + 1) * 128), slice(j * 128, (j + 1) * 128))
        if not delta[sl].any():
            continue
        x = q[sl].float() * scales[i, j]
        if pow2:
            x = x.bfloat16().float()
            s = 2.0 ** math.ceil(math.log2(max(x.abs().max().item(), 1e-4) / 448))
            x = (x / s).clamp(-448, 448).to(FP8).float() * s
        x = x + delta[sl]
        s = max(x.abs().max().item(), 1e-4 if pow2 else 1e-10) / 448
        if pow2:
            s = 2.0 ** math.ceil(math.log2(s))
        codes[sl] = (x / s).clamp(-448, 448).to(FP8).view(torch.uint8)
        new_scales[i, j] = s
    return codes, new_scales


@pytest.mark.parametrize(
    ("recipe", "peft", "split_scale"),
    [
        ("deepgemm-pow2-dense", False, True),
        ("deepgemm-pow2-dense-pow2-experts", False, False),
        ("checkpoint", True, False),
    ],
)
def test_merge_matches_block_oracle_and_preserves_frozen_bytes(tmp_path, recipe, peft, split_scale):
    base, adapter, factors = _snapshot(tmp_path, peft=peft, split_scale=split_scale)
    output = tmp_path / "merged"
    merge_lora_adapter(base, adapter, output, recipe=recipe, device="cpu")
    for name in ("config.json", "model.safetensors.index.json", "tokenizer.json"):
        assert (output / name).read_bytes() == (base / name).read_bytes()
    source, result = {}, {}
    manifest = json.loads((output / "merge_manifest.json").read_text())
    for name in SHARDS:
        raw, merged = (p.read_bytes() for p in (base / name, output / name))
        assert hashlib.sha256(raw).hexdigest() == manifest["inputs"]["base_files"][name]
        assert hashlib.sha256(merged).hexdigest() == manifest["shards"][name]
        header_end = 8 + struct.unpack("<Q", raw[:8])[0]
        assert merged[:header_end] == raw[:header_end] and len(merged) == len(raw)
        source.update(load_file(base / name))
        result.update(load_file(output / name))
    for name in ("vision.weight", "router.weight", "model.norm.weight"):
        assert torch.equal(source[name].view(torch.uint8), result[name].view(torch.uint8))
    for name, value in source.items():
        if not name.endswith(".weight") or name in ("vision.weight", "router.weight", "model.norm.weight"):
            continue
        module = name.removesuffix(".weight")
        expert = ".experts." in name
        e = 0
        if expert:
            e = int(name.split(".experts.")[1].split(".")[0])
            module = module.replace(f".experts.{e}.", ".experts.")
        a, b = (factors[f"{module}.lora_{side}"] for side in "AB")
        if expert:
            a, b = a[0 if a.size(0) == 1 else e], b[0 if b.size(0) == 1 else e]
        delta = (b.float() @ a.float()) * 1.5
        if value.dtype == torch.bfloat16:
            assert torch.equal(result[name], (value.float() + delta).bfloat16())
        else:
            scale = name + "_scale_inv"
            pow2 = recipe != "checkpoint" and (not expert or recipe.endswith("pow2-experts"))
            codes, scales = _reference(value, source[scale], delta, pow2)
            assert torch.equal(result[name].view(torch.uint8), codes)
            assert torch.equal(result[scale], scales)


@pytest.mark.parametrize("recipe", ["pow2", "checkpoint"])
def test_zero_delta_preserves_every_shard_byte(tmp_path, recipe):
    base, adapter, _ = _snapshot(tmp_path, zero=True)
    merge_lora_adapter(base, adapter, tmp_path / "merged", recipe=recipe)
    for name in SHARDS:
        assert (base / name).read_bytes() == (tmp_path / "merged" / name).read_bytes()


@pytest.mark.parametrize("pow2", [False, True])
def test_ragged_block_grid_and_zero_floor(pow2):
    x = torch.zeros(576, 6144)
    x[-64:, -128:] = 1.75
    x[-1, -1] = -9.1
    codes, scales = quantize_block_fp8(x, (128, 128), pow2=pow2)
    assert codes.shape == x.shape and scales.shape == (5, 48)
    floor = 2 ** math.ceil(math.log2(1e-4 / 448)) if pow2 else 1e-10 / 448
    assert scales[0, 0] == floor
    s = 2 ** math.ceil(math.log2(9.1 / 448)) if pow2 else x[-1, -1].abs() / 448
    assert scales[-1, -1] == s
    assert torch.equal(codes[-64:, -128:].float(), (x[-64:, -128:] / s).to(FP8).float())


@pytest.mark.parametrize(
    ("damage", "error"),
    [
        ("scale", "companion scale"),
        ("base", "adapter base"),
        ("manifest", "manifest SHA-256"),
        ("revision", "base revision"),
    ],
)
def test_preflight_refusal_precedes_output(tmp_path, damage, error):
    base, adapter, _ = _snapshot(tmp_path, missing_scale=damage == "scale")
    options = {}
    if damage == "base":
        path = adapter / "adapter_parametrization.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | {"base_model": "example/another-base"}))
    elif damage == "manifest":
        options["base_manifest_sha256"] = "0" * 64
    elif damage == "revision":
        options["base_revision"] = "another-revision"
    with pytest.raises(ValueError, match=error):
        merge_lora_adapter(base, adapter, tmp_path / "merged", recipe="checkpoint", **options)
    assert not (tmp_path / "merged").exists()
    assert not (tmp_path / ".merged.partial").exists()


def test_interrupted_merge_reuses_verified_shard(tmp_path, monkeypatch):
    base, adapter, _ = _snapshot(tmp_path)
    output = tmp_path / "merged"
    write = merged_export._write_shard

    def interrupt(base, stage, shard, *args):
        if shard == SHARDS[1]:
            (stage / shard).write_bytes(b"partial")
            raise OSError("interrupted")
        return write(base, stage, shard, *args)

    with monkeypatch.context() as patch:
        patch.setattr(merged_export, "_write_shard", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    assert not output.exists()
    partial = tmp_path / ".merged.partial"
    mtime = (partial / SHARDS[0]).stat().st_mtime_ns
    with pytest.raises(ValueError, match="different inputs"):
        merge_lora_adapter(base, adapter, output, recipe="pow2")
    merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    assert not partial.exists() and (output / SHARDS[0]).stat().st_mtime_ns == mtime
    merge_lora_adapter(base, adapter, tmp_path / "reference", recipe="checkpoint")
    for name in (*SHARDS, "merge_manifest.json"):
        assert (tmp_path / "reference" / name).read_bytes() == (output / name).read_bytes()


def test_manifest_checks_actual_base_content(tmp_path):
    base, adapter, _ = _snapshot(tmp_path)
    entries = {
        p.name: {"size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()}
        for p in base.iterdir()
    }
    manifest = base / ".weights-manifest.json"
    manifest.write_text(json.dumps({"commit": "test-revision", "files": entries}))
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    original = (base / SHARDS[0]).read_bytes()
    (base / SHARDS[0]).write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(ValueError, match="source manifest"):
        merge_lora_adapter(base, adapter, tmp_path / "merged", recipe="checkpoint", base_manifest_sha256=digest)
    assert not (tmp_path / ".merged.partial").exists()
    (base / SHARDS[0]).write_bytes(original)
    merge_lora_adapter(
        base,
        adapter,
        tmp_path / "merged",
        recipe="checkpoint",
        base_manifest_sha256=digest,
        base_revision="test-revision",
    )
    saved = json.loads((tmp_path / "merged" / "merge_manifest.json").read_text())
    assert saved["inputs"]["base_manifest_sha256"] == digest
    assert saved["inputs"]["base_revision"] == "test-revision"
    assert not (tmp_path / "merged" / manifest.name).exists()


def test_codec_can_share_statistics_across_logical_matrices(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    config = {"model_type": "qwen3", "_name_or_path": "example/base"}
    modules = ("model.layers.0.q_proj", "model.layers.0.k_proj")
    keys = tuple(f"{m}.weight" for m in modules)
    tensors = {"packed": torch.ones(2, 8, dtype=torch.bfloat16), "amax": torch.tensor(1.0)}
    save_file(tensors, base / SHARDS[0])
    (base / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: SHARDS[0] for k in tensors}}))
    (base / "config.json").write_text(json.dumps(config))
    run = AdapterParametrization("example/base", 1, 1, "lora", modules, False)
    factors = {
        f"{m}.lora_{side}": torch.ones(shape) * (i + 1)
        for i, m in enumerate(modules)
        for side, shape in (("A", (1, 4)), ("B", (2, 1)))
    }
    write_sampler_adapter(adapter, factors, run, get_hf_lora_targets(config), lora_dropout=0.0)

    class PairedCodec(TileCodec):
        recipes = ("paired",)

        def plan_group(self, key, headers, config, recipe):
            return TensorGroup(dict.fromkeys(keys, (2, 4)), ("packed", "amax"))

        def decode_tile(self, group, region, read):
            i = keys.index(region.key)
            return read("packed", i, i + 1).reshape(2, 4).float()

        def group_stats(self, group, merged_tiles):
            return max(merged.abs().max() for _, merged in merged_tiles)

        def encode_tile(self, group, region, merged, delta, read, stats):
            i = keys.index(region.key)
            yield "packed", i * 16, merged.bfloat16()
            if i == 0:
                yield "amax", 0, stats

    merge_lora_adapter(base, adapter, tmp_path / "merged", recipe="paired", codecs=(PairedCodec(),))
    output = load_file(tmp_path / "merged" / SHARDS[0])
    assert output["amax"].item() == 5
    assert torch.equal(output["packed"].float(), torch.tensor([[2.0] * 8, [5.0] * 8]))


def test_single_shard_snapshot_keeps_original_layout(tmp_path):
    base, adapter, _ = _snapshot(tmp_path, zero=True)
    single = base / "model.safetensors"
    save_file(load_file(base / SHARDS[0]) | load_file(base / SHARDS[1]), single)
    for name in (*SHARDS, "model.safetensors.index.json"):
        (base / name).unlink()
    out = tmp_path / "merged"
    merge_lora_adapter(base, adapter, out, recipe="checkpoint")
    assert sorted(p.name for p in out.glob("*.safetensors")) == [single.name]
    assert single.read_bytes() == (out / single.name).read_bytes()
    assert not (out / "model.safetensors.index.json").exists()


@pytest.mark.parametrize("layout", ["canonical_and_index", "indexed_extra", "single_extra"])
def test_ambiguous_base_safetensors_layout_is_refused(tmp_path, layout):
    base, adapter, _ = _snapshot(tmp_path, zero=True)
    if layout == "canonical_and_index":
        save_file(load_file(base / SHARDS[0]), base / "model.safetensors")
    elif layout == "indexed_extra":
        save_file({"unused.weight": torch.zeros(2, 2)}, base / "extra.safetensors")
    else:
        save_file(load_file(base / SHARDS[0]) | load_file(base / SHARDS[1]), base / "model.safetensors")
        (base / "model.safetensors.index.json").unlink()
        (base / SHARDS[1]).unlink()
    with pytest.raises(ValueError, match="ambiguous base layout"):
        merge_lora_adapter(base, adapter, tmp_path / "merged", recipe="checkpoint")
    assert not (tmp_path / "merged").exists()
    assert not (tmp_path / ".merged.partial").exists()


def test_resume_rejects_stray_file_and_transformers_resolves_merged_shards(tmp_path, monkeypatch):
    base, adapter, _ = _snapshot(tmp_path)
    output = tmp_path / "merged"
    write = merged_export._write_shard

    def interrupt(base, stage, shard, *args):
        if shard == SHARDS[1]:
            raise OSError("interrupted")
        return write(base, stage, shard, *args)

    with monkeypatch.context() as patch:
        patch.setattr(merged_export, "_write_shard", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    stray = tmp_path / ".merged.partial" / "model.safetensors"
    save_file({"unmerged.weight": torch.zeros(2, 2)}, stray)
    with pytest.raises(ValueError, match="unrecognized entries"):
        merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    assert not output.exists()
    stray.unlink()
    merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    resolved, _ = modeling_utils._get_resolved_checkpoint_files(
        str(output),
        variant=None,
        gguf_file=None,
        use_safetensors=True,
        user_agent=None,
        is_remote_code=False,
    )
    assert sorted(resolved) == [str(output / s) for s in SHARDS]


def test_fp8_quantization_rejects_nonfinite_decoded_output(tmp_path):
    x = torch.zeros(2, 3)
    x[0, 0] = torch.tensor(3.36e38, dtype=torch.bfloat16).float()
    with pytest.raises(ValueError, match="nonfinite FP8 output"):
        quantize_block_fp8(x, (128, 128), pow2=True)
    x_max = torch.zeros(2, 3)
    x_max[0, 0] = torch.finfo(torch.float32).max
    codes, scales = quantize_block_fp8(x_max, (128, 128), pow2=False)
    assert torch.isfinite(codes.float() * scales).all()

    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    config = {
        "model_type": "qwen3",
        "_name_or_path": "example/base",
        "quantization_config": {"quant_method": "fp8", "fmt": "e4m3", "weight_block_size": [128, 128]},
    }
    (base / "config.json").write_text(json.dumps(config))
    save_file(
        {
            f"{DENSE}.weight": torch.zeros(2, 3, dtype=FP8),
            f"{DENSE}.weight_scale_inv": torch.ones(1, 1, dtype=torch.float32),
        },
        base / "model.safetensors",
    )
    a = torch.zeros(1, 3, dtype=torch.bfloat16)
    a[0, 0] = 1.0
    b = torch.zeros(2, 1, dtype=torch.bfloat16)
    b[0, 0] = torch.tensor(3.36e38, dtype=torch.bfloat16)
    save_file(
        {f"base_model.model.{DENSE}.lora_A.weight": a, f"base_model.model.{DENSE}.lora_B.weight": b},
        adapter / "adapter_model.safetensors",
    )
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 1,
                "lora_alpha": 1.0,
                "target_modules": ["q_proj"],
                "base_model_name_or_path": "example/base",
            }
        )
    )
    with pytest.raises(ValueError, match="nonfinite FP8 output"):
        merge_lora_adapter(base, adapter, tmp_path / "merged", recipe="pow2")
    assert not (tmp_path / "merged").exists()


@pytest.mark.parametrize("factor_dtype", [torch.float32, torch.float16])
def test_external_peft_preserves_fp32_and_fp16_factor_precision(tmp_path, factor_dtype):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    config = {"model_type": "qwen3", "_name_or_path": "example/base"}
    (base / "config.json").write_text(json.dumps(config))
    base_weight = torch.zeros(2, 2, dtype=torch.bfloat16)
    base_weight[0, 0] = -1.0
    save_file({f"{DENSE}.weight": base_weight}, base / "model.safetensors")
    a = torch.tensor([[1.001, 0.0]], dtype=factor_dtype)
    b = torch.tensor([[1.0], [0.0]], dtype=factor_dtype)
    save_file(
        {f"base_model.model.{DENSE}.lora_A.weight": a, f"base_model.model.{DENSE}.lora_B.weight": b},
        adapter / "adapter_model.safetensors",
    )
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": 1,
                "lora_alpha": 1.0,
                "target_modules": ["q_proj"],
                "base_model_name_or_path": "example/base",
            }
        )
    )
    out = tmp_path / "merged"
    merge_lora_adapter(base, adapter, out, recipe="checkpoint")
    merged = load_file(out / "model.safetensors")[f"{DENSE}.weight"]
    expected = (base_weight.float() + b.float() @ a.float()).bfloat16()
    assert merged[0, 0].item() != 0.0
    assert torch.equal(merged, expected)
    manifest = json.loads((out / "merge_manifest.json").read_text())
    assert manifest["inputs"]["factor_dtype"] == "native"


def test_dcp_training_merge_replays_bf16_factors(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    adapter.mkdir()
    config = {"model_type": "qwen3", "_name_or_path": "example/base"}
    (base / "config.json").write_text(json.dumps(config))
    base_weight = torch.zeros(2, 2, dtype=torch.bfloat16)
    base_weight[0, 0] = -1.0
    save_file({f"{DENSE}.weight": base_weight}, base / "model.safetensors")
    a = torch.tensor([[1.001, 0.0]], dtype=torch.float32)
    b = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    specs = [
        LocalShardSpec(f"{DENSE}.lora_A", (1, 2), (0, 0), (1, 2)),
        LocalShardSpec(f"{DENSE}.lora_B", (2, 1), (0, 0), (2, 1)),
    ]
    _save_adapter_state(adapter, AdapterState(specs, [a, b], [], [], step=1, has_optimizer_state=False))
    write_parametrization(adapter, AdapterParametrization("example/base", 1, 1.0, "lora", (DENSE,), False))
    out = tmp_path / "merged"
    merge_lora_adapter(base, adapter, out, recipe="checkpoint")
    merged = load_file(out / "model.safetensors")[f"{DENSE}.weight"]
    expected = (base_weight.float() + b.bfloat16().float() @ a.bfloat16().float()).bfloat16()
    assert torch.equal(merged, expected)
    assert json.loads((out / "merge_manifest.json").read_text())["inputs"]["factor_dtype"] == "BF16"


def test_resumed_custom_codec_rejects_mismatched_or_unfingerprinted_config(tmp_path, monkeypatch):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    base.mkdir()
    config = {"model_type": "qwen3", "_name_or_path": "example/base"}
    modules = ("model.layers.0.q_proj", "model.layers.0.k_proj")
    save_file({f"{modules[0]}.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, base / SHARDS[0])
    save_file({f"{modules[1]}.weight": torch.zeros(2, 2, dtype=torch.bfloat16)}, base / SHARDS[1])
    (base / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {f"{modules[0]}.weight": SHARDS[0], f"{modules[1]}.weight": SHARDS[1]}})
    )
    (base / "config.json").write_text(json.dumps(config))
    run = AdapterParametrization("example/base", 1, 1.0, "lora", modules, False)
    factors = {f"{m}.lora_{side}": torch.ones((1, 2) if side == "A" else (2, 1)) for m in modules for side in "AB"}
    write_sampler_adapter(adapter, factors, run, get_hf_lora_targets(config), lora_dropout=0.0)

    class ScaledCodec(TileCodec):
        recipes = ("scaled",)

        def __init__(self, scale):
            self.scale = scale

        def plan_group(self, key, headers, config, recipe):
            return TensorGroup({key: headers[key].shape}, (key,))

        def decode_tile(self, group, region, read):
            return read(region.key, region.start, region.stop).float()

        def encode_tile(self, group, region, merged, delta, read, stats):
            value = (merged * self.scale).bfloat16()
            yield region.key, region.start * value.size(1) * value.element_size(), value

    class FingerprintedScaledCodec(ScaledCodec):
        def codec_identity(self):
            return {"version": 1, "scale": self.scale}

    write = merged_export._write_shard

    def interrupt(base, stage, shard, *args):
        if shard == SHARDS[1]:
            raise OSError("interrupted")
        return write(base, stage, shard, *args)

    # Fingerprinted custom codec: mismatched config refused, matching config resumes cleanly.
    out1 = tmp_path / "merged_fp"
    with monkeypatch.context() as patch:
        patch.setattr(merged_export, "_write_shard", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            merge_lora_adapter(base, adapter, out1, recipe="scaled", codecs=(FingerprintedScaledCodec(-2.0),))
    with pytest.raises(ValueError, match="different inputs"):
        merge_lora_adapter(base, adapter, out1, recipe="scaled", codecs=(FingerprintedScaledCodec(5.0),))
    merge_lora_adapter(base, adapter, out1, recipe="scaled", codecs=(FingerprintedScaledCodec(-2.0),))
    assert torch.equal(load_file(out1 / SHARDS[0])[f"{modules[0]}.weight"].float(), torch.full((2, 2), -2.0))
    assert torch.equal(load_file(out1 / SHARDS[1])[f"{modules[1]}.weight"].float(), torch.full((2, 2), -2.0))

    # Unfingerprinted custom codec: fresh run allowed, resume refused even for the same class.
    out2 = tmp_path / "merged_unfp"
    with monkeypatch.context() as patch:
        patch.setattr(merged_export, "_write_shard", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            merge_lora_adapter(base, adapter, out2, recipe="scaled", codecs=(ScaledCodec(-2.0),))
    with pytest.raises(ValueError, match="different inputs"):
        merge_lora_adapter(base, adapter, out2, recipe="scaled", codecs=(ScaledCodec(-2.0),))


def test_cuda_resume_identity_includes_gpu_name(monkeypatch):
    assert _device_identity("cpu") == "cpu"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GPU-A")
    assert _device_identity("cuda") == "cuda:GPU-A"
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "GPU-B")
    assert _device_identity("cuda") == "cuda:GPU-B"


def test_publish_refuses_concurrently_created_empty_directory(tmp_path, monkeypatch):
    base, adapter, _ = _snapshot(tmp_path, zero=True)
    output = tmp_path / "merged"
    real_rename = merged_export._rename_noreplace

    def race_mkdir_merge(src, dst):
        dst.mkdir()
        return real_rename(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(merged_export, "_rename_noreplace", race_mkdir_merge)
        with pytest.raises(FileExistsError):
            merge_lora_adapter(base, adapter, output, recipe="checkpoint")
    assert output.is_dir() and not list(output.iterdir())
    assert (tmp_path / ".merged.partial").is_dir()

    peft_out = tmp_path / "peft_out"
    run = AdapterParametrization("example/base", 1, 1.0, "lora", (DENSE,), False)
    factors = {
        f"{DENSE}.lora_A": ExportFactor((1, 2), lambda _: torch.ones(1, 2, dtype=torch.bfloat16)),
        f"{DENSE}.lora_B": ExportFactor((2, 1), lambda _: torch.ones(2, 1, dtype=torch.bfloat16)),
    }
    plan = portable_factors(factors, run, get_hf_lora_targets({"model_type": "qwen3"}), {"model_type": "qwen3"})
    real_peft_rename = adapter_exports._rename_noreplace

    def race_mkdir_peft(src, dst):
        dst.mkdir()
        return real_peft_rename(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(adapter_exports, "_rename_noreplace", race_mkdir_peft)
        with pytest.raises(FileExistsError):
            write_streaming_peft_adapter(peft_out, plan, run, lora_dropout=0.0)
    assert peft_out.is_dir() and not list(peft_out.iterdir())
