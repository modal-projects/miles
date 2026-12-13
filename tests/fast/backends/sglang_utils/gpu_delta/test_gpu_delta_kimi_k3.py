"""Unit tests for the Kimi-K3 GPU-delta model mapping (MXFP4 and ModelOpt NVFP4 routed experts)."""

from types import SimpleNamespace

import pytest
import torch

from miles.backends.sglang_utils.gpu_delta.bindings import (
    STATIC_CALIBRATION,
    CanonicalShadows,
)
from miles.backends.sglang_utils.gpu_delta.models import kimi_k3 as k3_mod
from miles.backends.sglang_utils.gpu_delta.models.kimi_k3 import KimiK3Mapping, route, sglang_name


def _blocked_scales_padded(scale: torch.Tensor) -> torch.Tensor:
    rows, cols = scale.shape
    padded = torch.zeros(((rows + 127) // 128 * 128, (cols + 3) // 4 * 4), dtype=scale.dtype)
    padded[:rows, :cols] = scale
    return padded.view(padded.shape[0] // 128, 4, 32, padded.shape[1] // 4, 4).permute(0, 3, 2, 1, 4).contiguous()


def _interleave_linear_and_gate(x: torch.Tensor, group_size: int, dim: int = 1) -> torch.Tensor:
    sizes = list(x.shape)
    prev_sizes = sizes[:dim]
    post_sizes = sizes[dim + 1 :]
    x = x.view(*prev_sizes, 2, sizes[dim] // (group_size * 2), group_size, *post_sizes)
    return x.transpose(dim, dim + 1).contiguous().view(*sizes)


@pytest.mark.parametrize(
    "suffix",
    ["weight_packed", "weight", "weight_scale", "weight_scale_2", "input_scale"],
)
@pytest.mark.parametrize("proj", ["w1", "w2", "w3"])
def test_route_admits_mxfp4_and_nvfp4_expert_suffixes(proj, suffix):
    hf_name = f"language_model.layers.1.block_sparse_moe.experts.5.{proj}.{suffix}"
    live = sglang_name(hf_name)
    assert live == f"language_model.model.layers.1.mlp.experts.5.{proj}.{suffix}"
    assert route(live, "kda") == "expert"
    assert route(live, "mla") == "expert"


def test_route_rejects_unknown_expert_suffix():
    live = sglang_name("language_model.layers.1.block_sparse_moe.experts.0.w1.bias")
    with pytest.raises(ValueError, match="unclassified Kimi-K3 canonical tensor"):
        route(live, "kda")


def test_moe_snapshot_admits_mxfp4_and_modelopt_nvfp4_only():
    classes = k3_mod._classes()
    mxfp4_cls = classes["Mxfp4MoEMethod"]
    nvfp4_cls = classes["ModelOptNvFp4FusedMoEMethod"]

    class DummyUnsupportedMethod:
        pass

    for quant_cls in (mxfp4_cls, nvfp4_cls):
        mlp = SimpleNamespace(
            experts=SimpleNamespace(quant_method=quant_cls.__new__(quant_cls)),
            _front_w=torch.zeros(4, 4),
            _front_block_w=None,
        )
        snap = k3_mod._moe_snapshot(mlp)
        assert snap.read() == (mlp._front_w, None)

    bad_mlp = SimpleNamespace(
        experts=SimpleNamespace(quant_method=DummyUnsupportedMethod()),
        _front_w=None,
        _front_block_w=None,
    )
    with pytest.raises(ValueError, match="Mxfp4MoEMethod or ModelOptNvFp4FusedMoEMethod"):
        k3_mod._moe_snapshot(bad_mlp)


@pytest.mark.parametrize("swap_ab", [False, True], ids=["standard-64", "swap-ab-16"])
def test_bind_expert_modelopt_nvfp4_cutedsl_w4a16(monkeypatch, swap_ab):
    """Kimi-K3 ModelOpt NVFP4 experts bind cleanly onto CuTe DSL W4A16 without requiring Mxfp4MoEMethod state."""
    classes = k3_mod._classes()
    nvfp4_cls = classes["ModelOptNvFp4FusedMoEMethod"]

    group = 16 if swap_ab else 64
    experts, rows, cols = (0, 2), 128, 64
    canonical = {
        (expert, proj, suffix): torch.randint(256, (rows, cols // div), dtype=torch.uint8)
        for expert in experts
        for proj in ("w1", "w3")
        for suffix, div in (("weight", 2), ("weight_scale", 16))
    }
    canonical |= {
        (expert, "w2", suffix): torch.randint(256, (cols, rows // div), dtype=torch.uint8)
        for expert in experts
        for suffix, div in (("weight", 2), ("weight_scale", 16))
    }

    def interleaved(suffix):
        # CuTe DSL standard loads [up (w3), gate (w1)] interleaved in 16- or 64-row groups.
        halves = [torch.cat([canonical[e, "w3", suffix], canonical[e, "w1", suffix]]) for e in experts]
        return _interleave_linear_and_gate(torch.stack(halves), group_size=group, dim=1)

    def swizzled_w13():
        return torch.stack([_blocked_scales_padded(s).view(2 * rows, -1) for s in interleaved("weight_scale")])

    quant_method = nvfp4_cls.__new__(nvfp4_cls)
    quant_method.quant_config = SimpleNamespace(is_checkpoint_nvfp4_serialized=True)
    quant_method.runner = SimpleNamespace(runner_backend=SimpleNamespace(value="flashinfer_cutedsl"))
    monkeypatch.setattr(nvfp4_cls, "_is_cutedsl_v2_standard", property(lambda self: True))
    monkeypatch.setattr(nvfp4_cls, "load_up_proj_weight_first", property(lambda self: True))

    # Deliberately omit _situ_routing_bias_bf16 to verify NVFP4 does not touch Mxfp4MoEMethod-only state.
    experts_mod = torch.nn.Module()
    experts_mod.quant_method = quant_method
    experts_mod.use_presharded_weights = False
    experts_mod.use_padded_loading = False
    experts_mod.moe_tp_size = 1
    experts_mod.moe_tp_rank = 0
    experts_mod.moe_runner_config = SimpleNamespace(is_gated=True, activation="situ")
    experts_mod._cutedsl_wrapper = SimpleNamespace(quant_mode="w4a16", swap_ab=swap_ab)
    experts_mod._map_global_expert_id_to_local_expert_id = lambda idx: experts.index(idx) if idx in experts else -1
    experts_mod.w13_weight = interleaved("weight")
    swz13 = swizzled_w13()
    experts_mod.w13_blockscale_swizzled = experts_mod.w13_weight_scale = swz13.view(torch.float8_e4m3fn)
    experts_mod.w13_blockscale_mma = swz13.view(len(experts), 2 * rows // 128, -1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    experts_mod.w2_weight = torch.stack([canonical[e, "w2", "weight"] for e in experts])
    swz2 = torch.stack([_blocked_scales_padded(canonical[e, "w2", "weight_scale"]).view(128, -1) for e in experts])
    experts_mod.w2_blockscale_swizzled = experts_mod.w2_weight_scale = swz2.view(torch.float8_e4m3fn)
    experts_mod.w2_blockscale_mma = swz2.view(len(experts), 1, -1, 32, 4, 4).permute(3, 4, 1, 5, 2, 0)
    experts_mod.w13_weight_scale_2 = torch.ones((len(experts), 2), dtype=torch.float32)
    experts_mod.w2_weight_scale_2 = torch.ones((len(experts),), dtype=torch.float32)
    experts_mod.w13_input_scale = torch.ones((len(experts),), dtype=torch.float32)
    experts_mod.w2_input_scale = torch.ones((len(experts),), dtype=torch.float32)

    mlp = torch.nn.Module()
    mlp.experts = experts_mod
    mlp._front_w = None
    mlp._front_block_w = None

    root = torch.nn.Module()
    root.add_module("language_model", torch.nn.Module())
    root.language_model.add_module("model", torch.nn.Module())
    root.language_model.model.add_module("layers", torch.nn.ModuleList([torch.nn.Module()]))
    root.language_model.model.layers[0].add_module("mlp", mlp)

    mapping = KimiK3Mapping.__new__(KimiK3Mapping)
    mapping.parameters = k3_mod.ParameterBindings(root, (), CanonicalShadows({}, create=False))
    mapping.consumers = []
    mapping.derived = []
    mapping._routing = set()
    layer = k3_mod._Layer("language_model.model.layers.0", "mla", None, mlp, moe=True, heads=None)

    # Bind and XOR-update w1/w2/w3 weights, block scales, global scales, and static input_scale for local expert 2.
    for proj, shape_w, shape_s in (
        ("w1", [rows, cols // 2], [rows, cols // 16]),
        ("w3", [rows, cols // 2], [rows, cols // 16]),
        ("w2", [cols, rows // 2], [cols, rows // 16]),
    ):
        for suffix, dtype, shape in (
            ("weight", "U8", shape_w),
            ("weight_scale", "F8_E4M3", shape_s),
            ("weight_scale_2", "F32", []),
        ):
            hf_name = f"language_model.layers.0.block_sparse_moe.experts.2.{proj}.{suffix}"
            tail = f"mlp.experts.2.{proj}.{suffix}"
            binding = mapping._bind_expert(
                hf_name, {"dtype": dtype, "shape": shape, "encoding": "xor_raw_bytes"}, layer, tail
            )
            assert binding is not None
            if suffix in ("weight", "weight_scale"):
                mask = torch.randint(256, canonical[2, proj, suffix].shape, dtype=torch.uint8)
                for view in binding.apply_bindings():
                    source = view.selected_bytes(mask.flatten())
                    for target in view.destinations:
                        target.bitwise_xor_(source.reshape(target.shape))
                canonical[2, proj, suffix] ^= mask

        # input_scale is static calibration and excluded rather than bound.
        in_name = f"language_model.layers.0.block_sparse_moe.experts.2.{proj}.input_scale"
        in_binding = mapping._bind_expert(
            in_name, {"dtype": "F32", "shape": []}, layer, f"mlp.experts.2.{proj}.input_scale"
        )
        assert in_binding is None
        assert mapping.parameters.excluded[in_name] == STATIC_CALIBRATION

    assert torch.equal(experts_mod.w13_weight, interleaved("weight"))
    assert torch.equal(experts_mod.w13_blockscale_swizzled.view(torch.uint8), swizzled_w13())
    assert torch.equal(experts_mod.w2_weight, torch.stack([canonical[e, "w2", "weight"] for e in experts]))
    expected_w2_s = torch.stack(
        [_blocked_scales_padded(canonical[e, "w2", "weight_scale"]).view(128, -1) for e in experts]
    )
    assert torch.equal(experts_mod.w2_blockscale_swizzled.view(torch.uint8), expected_w2_s)

    # No Mxfp4MoEMethod routing bias snapshot should have been registered.
    assert mapping.consumers == []
    assert "language_model.model.layers.0" in mapping._routing


def test_bind_expert_mxfp4_still_checks_routing_bias():
    """Preserve the Mxfp4MoEMethod routing-bias guard untouched."""
    classes = k3_mod._classes()
    mxfp4_cls = classes["Mxfp4MoEMethod"]
    quant_method = mxfp4_cls.__new__(mxfp4_cls)

    experts_mod = SimpleNamespace(quant_method=quant_method, _situ_routing_bias_bf16=torch.zeros(4, dtype=torch.bfloat16))
    mlp = SimpleNamespace(experts=experts_mod)
    layer = k3_mod._Layer("language_model.model.layers.0", "mla", None, mlp, moe=True, heads=None)

    mapping = KimiK3Mapping.__new__(KimiK3Mapping)
    mapping.parameters = SimpleNamespace(bind=lambda name, meta, target: object())
    mapping.consumers = []
    mapping._routing = set()

    with pytest.raises(ValueError, match="cached BF16 routing bias"):
        mapping._bind_expert(
            "language_model.layers.0.block_sparse_moe.experts.0.w1.weight_packed",
            {"dtype": "U8", "shape": [64, 32]},
            layer,
            "mlp.experts.0.w1.weight_packed",
        )


def test_kda_snapshot_accepts_f_b_proj_weight_data_alias():
    """SGLang stores ``self._bfa_f_b_w = self.f_b_proj.weight.data`` (same storage, distinct wrapper)."""
    f_b_param = torch.nn.Parameter(torch.zeros((8, 4), dtype=torch.bfloat16), requires_grad=False)
    conv_param = torch.nn.Parameter(torch.zeros((12, 1, 4), dtype=torch.bfloat16), requires_grad=False)
    attn = SimpleNamespace(
        _bfa_w=torch.zeros((16, 4), dtype=torch.bfloat16),
        _bfa_f_b_w=f_b_param.data,
        f_b_proj=SimpleNamespace(weight=f_b_param),
        qkv_conv1d=SimpleNamespace(weight=conv_param),
        attn=SimpleNamespace(bias=None, conv_weights=conv_param.squeeze(1), _k3_fused_decode_args=None),
    )
    snap = k3_mod._kda_snapshot(attn)
    assert snap.read()[1].data_ptr() == f_b_param.data_ptr()
