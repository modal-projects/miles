"""Checks of the Muse Glimmer GPU-delta mapping against SGLang's real loader.

A two-layer ``MuseGlimmerForConditionalGeneration`` (``--language-model-only``) built from real
SGLang modules on TP1, TP2, and TP4 (with KV-head replication over 2 KV heads) loads a base
checkpoint through ``load_weights``, admits a ``GpuDeltaLayout`` with ``CanonicalShadows``, applies
XOR masks into a second checkpoint, refreshes the four per-layer offset RMSNorm ``ComputedImage``s,
and verifies every served parameter matches ``load_weights(update)`` bit-for-bit.
"""

from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from safetensors.torch import save_file
from sglang.srt.configs.muse_glimmer import MuseGlimmerConfig
from sglang.srt.layers import linear as sglang_linear
from sglang.srt.layers import vocab_parallel_embedding
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models import muse_glimmer as sglang_muse_glimmer
from sglang.srt.models.muse_glimmer import MuseGlimmerForConditionalGeneration, MuseGlimmerModel

from miles_gpu_delta.receiver import layout
from miles_gpu_delta.receiver.bindings import CanonicalShadows, prepare_raw_xor
from miles_gpu_delta.receiver.byte_views import _storage_key
from miles_gpu_delta.receiver.checkpoint import CanonicalCheckpoint
from miles_gpu_delta.receiver.derived import _validate_checks
from miles_gpu_delta.receiver.models.muse_glimmer import MuseGlimmerMapping, route, served_name
from miles_gpu_delta.utils import publication

_ARCHITECTURE = "MuseGlimmerForConditionalGeneration"
# Non-128-aligned vocab (padded to 256) exercises ParallelLMHead's 128-row padding inside dense_target,
# leaving valid + pad rows on TP4 rank 3 just like Muse-Glimmer-1.5-30B's 202048 -> 202112 vocab.
_HIDDEN, _INTERMEDIATE, _HEADS, _KV_HEADS, _HEAD_DIM, _VOCAB, _LAYERS = 64, 128, 8, 2, 16, 224, 2
_TEXT = "model.language_model"
_TOWERS = (
    "model.vision_tower.layers.0.attn.qkv.weight",
    "model.vision_adapter.fc1.weight",
    "model.vision_projection.weight",
)
_TP_CASES = [
    pytest.param(1, 0, id="tp1"),
    pytest.param(2, 1, id="tp2"),
    pytest.param(4, 3, id="tp4-kv-replicas"),
]
_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _config():
    cfg = MuseGlimmerConfig(
        vocab_size=_VOCAB,
        hidden_size=_HIDDEN,
        intermediate_size=_INTERMEDIATE,
        num_hidden_layers=_LAYERS,
        num_attention_heads=_HEADS,
        num_key_value_heads=_KV_HEADS,
        head_dim=_HEAD_DIM,
        max_position_embeddings=256,
        sliding_window=32,
        layer_types=["sliding_attention", "full_attention"],
        no_rope_layers=[1, 0],
        rope_is_neox_style=True,
        architectures=[_ARCHITECTURE],
    )
    cfg.dtype = torch.bfloat16
    cfg.language_model_only = True
    return cfg


def _group(size, rank):
    return None if size == 1 else sglang_linear._LogicalGroup(rank, size)


@contextmanager
def _rank(tp_size, tp_rank, device):
    group = _group(tp_size, tp_rank)
    parallel = SimpleNamespace(tp_size=tp_size, tp_rank=tp_rank)
    with ExitStack() as stack:
        stack.enter_context(set_default_torch_dtype(torch.bfloat16))
        stack.enter_context(torch.device(device))
        for module in (sglang_linear, vocab_parallel_embedding):
            stack.enter_context(patch.object(module, "_resolve_linear_group", lambda _name: group))
        for module in (sglang_muse_glimmer, vocab_parallel_embedding):
            stack.enter_context(patch.object(module, "get_parallel", lambda: parallel))
        if device == "cpu":
            stack.enter_context(
                patch.object(sglang_muse_glimmer, "get_rope", lambda *args, **kwargs: torch.nn.Module())
            )
        yield


def _model(tp_size, tp_rank, device):
    cfg = _config()
    with _rank(tp_size, tp_rank, device):
        text = MuseGlimmerModel(cfg, quant_config=None, prefix="model")
        head = ParallelLMHead(_VOCAB, _HIDDEN, padding_size=128, quant_config=None, prefix="lm_head")
    # Build entry wrapper without LogitsProcessor (which requires a live server context).
    model = MuseGlimmerForConditionalGeneration.__new__(MuseGlimmerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.config = cfg
    model.quant_config = None
    model.checkpoint_norms_are_absolute = False
    model.language_model_only = True
    model.builds_vision_tower = False
    model.vision_tower = None
    model.vision_adapter = None
    model.vision_projection = None
    model.perception_emb_norm = None
    model.model = text
    model.lm_head = head
    model.capture_aux_hidden_states = False
    return model


def _checkpoint(seed):
    generator = torch.Generator().manual_seed(seed)

    def bf16(*shape):
        return torch.randn(*shape, generator=generator).bfloat16()

    tensors = {
        f"{_TEXT}.embed_tokens.weight": bf16(_VOCAB, _HIDDEN),
        f"{_TEXT}.norm.weight": bf16(_HIDDEN),
        "lm_head.weight": bf16(_VOCAB, _HIDDEN),
        **{name: bf16(8, 8) for name in _TOWERS},
    }
    for i in range(_LAYERS):
        layer = f"{_TEXT}.layers.{i}"
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        ):
            tensors[f"{layer}.{norm}.weight"] = bf16(_HIDDEN)
        tensors[f"{layer}.self_attn.q_proj.weight"] = bf16(_HEADS * _HEAD_DIM, _HIDDEN)
        tensors[f"{layer}.self_attn.k_proj.weight"] = bf16(_KV_HEADS * _HEAD_DIM, _HIDDEN)
        tensors[f"{layer}.self_attn.v_proj.weight"] = bf16(_KV_HEADS * _HEAD_DIM, _HIDDEN)
        tensors[f"{layer}.self_attn.gate_proj.weight"] = bf16(_HEADS * _HEAD_DIM, _HIDDEN)
        tensors[f"{layer}.self_attn.o_proj.weight"] = bf16(_HIDDEN, _HEADS * _HEAD_DIM)
        tensors[f"{layer}.mlp.gate_proj.weight"] = bf16(_INTERMEDIATE, _HIDDEN)
        tensors[f"{layer}.mlp.up_proj.weight"] = bf16(_INTERMEDIATE, _HIDDEN)
        tensors[f"{layer}.mlp.down_proj.weight"] = bf16(_HIDDEN, _INTERMEDIATE)
    return tensors


def _bits(tensor):
    return tensor.detach().contiguous().view(torch.uint8)


def _served(model):
    return {name: _bits(param).clone() for name, param in model.named_parameters()}


@torch.no_grad()
def _loaded(tp_size, tp_rank, device, tensors):
    model = _model(tp_size, tp_rank, device)
    for param in model.parameters():
        param.fill_(-7)
    model.load_weights(list(tensors.items()))
    return model


@torch.no_grad()
def _apply(bindings, masks):
    raw = [(binding, masks[binding.name]) for binding in bindings if binding.is_raw]
    for target, mask, _ in prepare_raw_xor(raw):
        target.detach().view(-1).view(torch.uint8).bitwise_xor_(mask)
    for binding in bindings:
        if binding.is_raw:
            continue
        for piece in binding.apply_bindings():
            selected = piece.selected_bytes(masks[binding.name])
            for destination in piece.destinations:
                destination.bitwise_xor_(selected.reshape(destination.shape))


def _admit(model, tmp_path, tensors):
    path = tmp_path / "model.safetensors"
    save_file(tensors, str(path))
    locations = publication.read_safetensors_headers([path])
    inventory = {name: {"shape": shape, "dtype": dtype} for name, (_, _, _, dtype, shape) in locations.items()}
    policy = publication.static_policy(
        {"architectures": [_ARCHITECTURE], "text_config": {"num_hidden_layers": _LAYERS}}
    )
    checkpoint = CanonicalCheckpoint(inventory, policy, locations, "a" * 64)
    shadows = CanonicalShadows({}, create=True)
    return layout.GpuDeltaLayout(model, checkpoint, shadows), checkpoint, shadows


_VENDOR_NAME_CASES = {
    "model.language_model.embed_tokens.weight": ("model.embed_tokens.weight", "dense"),
    "model.language_model.norm.weight": ("model.norm.weight", "dense"),
    "lm_head.weight": ("lm_head.weight", "dense"),
    "model.language_model.layers.0.input_layernorm.weight": ("model.layers.0.input_layernorm.weight", "offset_norm"),
    "model.language_model.layers.0.post_attention_layernorm.weight": (
        "model.layers.0.post_attn_norm.weight",
        "offset_norm",
    ),
    "model.language_model.layers.0.pre_feedforward_layernorm.weight": (
        "model.layers.0.post_attention_layernorm.weight",
        "offset_norm",
    ),
    "model.language_model.layers.0.post_feedforward_layernorm.weight": (
        "model.layers.0.post_ffn_norm.weight",
        "offset_norm",
    ),
    "model.language_model.layers.0.self_attn.q_proj.weight": ("model.layers.0.self_attn.q_proj.weight", "qkv"),
    "model.language_model.layers.0.self_attn.k_proj.weight": ("model.layers.0.self_attn.k_proj.weight", "qkv"),
    "model.language_model.layers.0.self_attn.v_proj.weight": ("model.layers.0.self_attn.v_proj.weight", "qkv"),
    "model.language_model.layers.0.self_attn.gate_proj.weight": (
        "model.layers.0.self_attn.output_gate_proj.weight",
        "dense",
    ),
    "model.language_model.layers.0.self_attn.o_proj.weight": ("model.layers.0.self_attn.o_proj.weight", "dense"),
    "model.language_model.layers.0.mlp.gate_proj.weight": ("model.layers.0.mlp.gate_proj.weight", "gate_up"),
    "model.language_model.layers.0.mlp.up_proj.weight": ("model.layers.0.mlp.up_proj.weight", "gate_up"),
    "model.language_model.layers.0.mlp.down_proj.weight": ("model.layers.0.mlp.down_proj.weight", "dense"),
}


def test_name_translation_routes_and_static_policy():
    for canonical, (expected_live, expected_route) in _VENDOR_NAME_CASES.items():
        live = served_name(canonical, vendor_names=True)
        assert live == expected_live
        assert route(live) == expected_route

    for arch, cfg in (
        ("MuseGlimmerForConditionalGeneration", {"architectures": [_ARCHITECTURE], "text_config": {"num_hidden_layers": 52}}),
        ("MuseGlimmerForCausalLM", {"architectures": ["MuseGlimmerForCausalLM"], "num_hidden_layers": 52}),
    ):
        policy = publication.static_policy(cfg)
        assert policy.num_hidden_layers == 52, arch
        for name in _VENDOR_NAME_CASES:
            assert publication.static_tensor_reason(name, policy) is None
        for name in _TOWERS:
            assert publication.static_tensor_reason(name, policy) == publication.FROZEN_MODULE
        assert publication.static_tensor_reason("model.language_model.rotary_emb.inv_freq", policy) == publication.COMPUTED_ROTARY
        assert publication.static_tensor_reason("model.language_model.rotary_emb.freqs", policy) == publication.COMPUTED_ROTARY


def test_unknown_tensors_are_rejected():
    for bad in (
        "model.layers.0.self_attn.qkv_proj.weight",
        "model.embed_norm.weight",
        "model.vision_tower.ln_post.weight",
        "model.layers.0.mlp.experts.0.gate_proj.weight",
    ):
        with pytest.raises(ValueError, match="unclassified Muse Glimmer canonical tensor"):
            route(bad)


@pytest.mark.parametrize("tp_size,tp_rank", _TP_CASES)
def test_gpu_delta_xor_update_matches_sglang_load_weights_bit_exact(tmp_path, tp_size, tp_rank):
    device = "cpu"
    base, update = _checkpoint(0), _checkpoint(1)
    model = _loaded(tp_size, tp_rank, device, base)
    before = _served(model)

    plan, checkpoint, shadows = _admit(model, tmp_path, base)
    mapping = plan._mapping
    assert isinstance(mapping, MuseGlimmerMapping)
    assert plan.excluded == {name: publication.FROZEN_MODULE for name in _TOWERS}
    assert sorted(b.name for b in plan.bindings) == sorted(set(base) - set(_TOWERS))

    # Alias groups cover q/k/v in qkv_proj and gate/up in gate_up_proj; output_gate_proj is separate.
    aliases = mapping.parameters.aliases
    assert aliases(f"{_TEXT}.layers.0.self_attn.q_proj.weight", f"{_TEXT}.layers.0.self_attn.k_proj.weight")
    assert aliases(f"{_TEXT}.layers.0.self_attn.q_proj.weight", f"{_TEXT}.layers.0.self_attn.v_proj.weight")
    assert not aliases(f"{_TEXT}.layers.0.self_attn.q_proj.weight", f"{_TEXT}.layers.0.self_attn.gate_proj.weight")
    assert aliases(f"{_TEXT}.layers.0.mlp.gate_proj.weight", f"{_TEXT}.layers.0.mlp.up_proj.weight")
    plan._reject_overlaps(aliases)

    # Fill shadows from checkpoint, finish computed images, verify base reproduction.
    shadows.fill(checkpoint, mapping.parameters.shadowed)
    mapping.finish()
    expected_offset_norms = {
        f"{_TEXT}.layers.{i}.{norm}.weight"
        for i in range(_LAYERS)
        for norm in (
            "input_layernorm",
            "post_attention_layernorm",
            "pre_feedforward_layernorm",
            "post_feedforward_layernorm",
        )
    }
    assert {img.name for img in mapping.derived} == expected_offset_norms
    # model.norm.weight is NOT offset — bound directly, not shadowed.
    assert f"{_TEXT}.norm.weight" not in mapping.parameters.shadowed
    bound_ptrs = {ptr for b in plan.bindings for ptr in b.storage_pointers}
    for img in mapping.derived:
        assert all(_storage_key(dst) not in bound_ptrs for dst in img.destinations)
        _validate_checks(img.verification_checks())

    # Apply XOR masks from base -> update and refresh computed images.
    masks = {
        name: (_bits(base[name]).reshape(-1) ^ _bits(update[name]).reshape(-1)).to(device)
        for name in base
        if name not in _TOWERS
    }
    _apply(plan.bindings, masks)
    for img in mapping.derived:
        with pytest.raises(ValueError, match="does not reproduce its live consumer"):
            _validate_checks(img.verification_checks())
    for img in mapping.derived:
        img.refresh(torch.tensor(True, device=device))

    expected = _served(_loaded(tp_size, tp_rank, device, update))
    actual = _served(model)
    assert actual.keys() == expected.keys()
    for name, value in expected.items():
        assert not torch.equal(before[name], value), f"update left {name} unchanged"
        assert torch.equal(actual[name], value), f"mismatch on {name}"
    for img in mapping.derived:
        _validate_checks(img.verification_checks())

    # Re-pointing a pinned offset RMSNorm weight triggers consumer identity failure.
    norm = model.model.layers[0].post_attn_norm
    original = norm.weight
    norm._parameters["weight"] = torch.nn.Parameter(original.clone())
    with pytest.raises(RuntimeError, match="identity changed|consumer storage changed"):
        plan.check_identity()
    norm._parameters["weight"] = original
    plan.check_identity()


@_CUDA
@pytest.mark.parametrize("tp_size,tp_rank", _TP_CASES)
def test_gpu_delta_full_cuda_admission(tmp_path, tp_size, tp_rank):
    base, update = _checkpoint(2), _checkpoint(3)
    model = _loaded(tp_size, tp_rank, "cuda", base)
    plan, _, _ = _admit(model, tmp_path, base)
    plan.finish()
    masks = {
        name: (_bits(base[name]).reshape(-1) ^ _bits(update[name]).reshape(-1)).cuda()
        for name in base
        if name not in _TOWERS
    }
    _apply(plan.bindings, masks)
    for img in plan.computed:
        img.refresh(torch.tensor(True, device="cuda"))
    expected = _served(_loaded(tp_size, tp_rank, "cuda", update))
    actual = _served(model)
    for name, value in expected.items():
        assert torch.equal(actual[name], value), f"CUDA mismatch on {name}"
