"""GPU-delta bindings for SGLang's Muse Glimmer model implementation (CUDA receiver only).

Mirrors ``sglang/srt/models/muse_glimmer.py`` for unquantized BF16 checkpoints served as
``MuseGlimmerForConditionalGeneration`` (vendor-named multimodal HF export, language model only or
with frozen vision tower) or ``MuseGlimmerForCausalLM``:

- canonical name translation matches ``_VENDOR_TO_SGLANG`` (``model.language_model.`` -> ``model.``,
  ``post_attention_layernorm`` -> ``post_attn_norm``, ``pre_feedforward_layernorm`` ->
  ``post_attention_layernorm``, ``post_feedforward_layernorm`` -> ``post_ffn_norm``,
  ``self_attn.gate_proj`` -> ``self_attn.output_gate_proj``);
- attention: ``q_proj``, ``k_proj``, ``v_proj`` bind as the three shards of ``self_attn.qkv_proj``
  (``QKVParallelLinear.weight_loader``, including ``num_kv_head_replicas`` when TP > 2), while
  ``self_attn.output_gate_proj`` and ``self_attn.o_proj`` bind directly as column/row linears;
- dense SwiGLU MLP: ``gate_proj`` and ``up_proj`` as the two shards of ``gate_up_proj``, and
  ``down_proj`` directly;
- token embeddings (``embed_tokens``), final standard RMSNorm (``model.norm.weight``, NOT offset),
  and ``lm_head.weight`` (with 128-row padding handled by ``dense_target``) bind directly;
- the four per-layer zero-centered (+1.0) RMSNorms (``input_layernorm``, ``post_attn_norm``,
  ``post_attention_layernorm``, ``post_ffn_norm``) bind their canonical checkpoint weight into a
  receiver-owned ``CanonicalShadows`` shadow when ``not model.checkpoint_norms_are_absolute``, pin
  the live ``RMSNorm.weight`` consumer, and refresh ``(shadow + 1.0)`` into ``RMSNorm.weight`` via a
  ``ComputedImage``.

Vision modules (``model.vision_tower.*``, ``model.vision_adapter.*``, ``model.vision_projection.*``)
are frozen by the checkpoint policy in ``miles_gpu_delta/utils/publication.py``. Live classes match
by exact type; SGLang is imported lazily. Admitted architectures are listed only in
``models/__init__.py``.
"""

from __future__ import annotations

import re
from functools import cache
from types import MappingProxyType

from miles_gpu_delta.receiver.bindings import (
    ComputedImage,
    ConsumerSnapshot,
    ParameterBindings,
    _full_slices,
    _output_dim,
    _require_unquantized,
)

_VENDOR_PREFIX = "model.language_model."
# Exact match of sglang/srt/models/muse_glimmer.py:_VENDOR_TO_SGLANG.orig_to_new_substr:
# only the first matching substring is applied (non-overlapping single pass).
_VENDOR_SUBSTRINGS = (
    ("post_attention_layernorm", "post_attn_norm"),
    ("pre_feedforward_layernorm", "post_attention_layernorm"),
    ("post_feedforward_layernorm", "post_ffn_norm"),
    ("self_attn.gate_proj", "self_attn.output_gate_proj"),
)

_LAYER = re.compile(r"model\.layers\.(\d+)\.(.+)")
_QKV_SHARDS = MappingProxyType({"q_proj": "q", "k_proj": "k", "v_proj": "v"})

_MODEL_ROUTES = MappingProxyType(
    {
        "model.embed_tokens.weight": "dense",
        "model.norm.weight": "dense",
        "lm_head.weight": "dense",
    }
)
_LAYER_ROUTES = MappingProxyType(
    {
        "input_layernorm.weight": "offset_norm",
        "post_attn_norm.weight": "offset_norm",
        "post_attention_layernorm.weight": "offset_norm",
        "post_ffn_norm.weight": "offset_norm",
        "self_attn.q_proj.weight": "qkv",
        "self_attn.k_proj.weight": "qkv",
        "self_attn.v_proj.weight": "qkv",
        "self_attn.output_gate_proj.weight": "dense",
        "self_attn.o_proj.weight": "dense",
        "mlp.gate_proj.weight": "gate_up",
        "mlp.up_proj.weight": "gate_up",
        "mlp.down_proj.weight": "dense",
    }
)


def served_name(name: str, *, vendor_names: bool = True) -> str:
    """Translate canonical checkpoint tensor ``name`` to SGLang's live parameter name."""
    if not vendor_names:
        return name
    if name.startswith(_VENDOR_PREFIX):
        name = "model." + name.removeprefix(_VENDOR_PREFIX)
    for old, new in _VENDOR_SUBSTRINGS:
        if old in name:
            name = name.replace(old, new)
            break
    return name


def route(live_name: str) -> str:
    """Classify one translated Muse Glimmer parameter name; raises for anything else. Pure."""
    match = _LAYER.fullmatch(live_name)
    if match is None:
        kind = _MODEL_ROUTES.get(live_name)
    else:
        kind = _LAYER_ROUTES.get(match[2])
    if kind is None:
        raise ValueError(f"unclassified Muse Glimmer canonical tensor: {live_name}")
    return kind


@cache
def _classes():
    """The SGLang classes the mapping admits, by exact type."""
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.linear import QKVParallelLinear
    from sglang.srt.models.muse_glimmer import (
        MuseGlimmerDecoderLayer,
        MuseGlimmerForCausalLM,
        MuseGlimmerForConditionalGeneration,
    )

    return {
        cls.__name__: cls
        for cls in (
            MuseGlimmerDecoderLayer,
            MuseGlimmerForCausalLM,
            MuseGlimmerForConditionalGeneration,
            QKVParallelLinear,
            RMSNorm,
        )
    }


def _require_muse_glimmer(model) -> None:
    classes = _classes()
    if type(model) not in (classes["MuseGlimmerForConditionalGeneration"], classes["MuseGlimmerForCausalLM"]):
        raise ValueError(f"unsupported Muse Glimmer runtime class: {type(model).__name__}")
    if model.quant_config is not None:
        raise ValueError(
            f"GPU delta maps unquantized BF16 Muse Glimmer checkpoints only, got {model.quant_config.get_name()!r}"
        )


def _add_one(weight):
    # Matches sglang/srt/models/muse_glimmer.py load_weights: loaded_weight = loaded_weight + 1.0.
    return (weight + 1.0,)


class MuseGlimmerMapping:
    """Muse Glimmer's dense BF16 text decoder, served by ``MuseGlimmerForConditionalGeneration`` or
    ``MuseGlimmerForCausalLM``."""

    stacked_params = (("gate_up_proj", "gate_proj", 0), ("gate_up_proj", "up_proj", 1))

    def __init__(self, model, shadows):
        _require_muse_glimmer(model)
        self.parameters = ParameterBindings(model, self.stacked_params, shadows)
        self.consumers = []
        self.derived = []
        self._vendor_names = bool(model.checkpoint_uses_vendor_names)
        self._checkpoint_norms_are_absolute = bool(model.checkpoint_norms_are_absolute)
        self._layers = {}  # layer index -> MuseGlimmerDecoderLayer
        self._offset_norms = {}  # canonical name -> (shadow, live RMSNorm.weight)

    def bind(self, name, meta):
        live = served_name(name, vendor_names=self._vendor_names)
        kind = route(live)
        match = _LAYER.fullmatch(live)
        layer = None if match is None else self._layer(int(match[1]))
        if kind in ("dense", "gate_up"):
            return self.parameters.bind(name, meta, live)
        elif kind == "offset_norm":
            return self._bind_offset_norm(name, meta, live)
        elif kind == "qkv":
            leaf = live.rsplit(".", 2)[-2]
            return self._bind_qkv(name, meta, layer, f"model.layers.{int(match[1])}", _QKV_SHARDS[leaf])
        else:
            raise ValueError(f"unsupported Muse Glimmer route {kind}: {name}")

    def finish(self):
        for name, (shadow, param) in self._offset_norms.items():
            self.derived.append(ComputedImage(name, (shadow,), (param,), _add_one))

    def _layer(self, index: int):
        if index not in self._layers:
            prefix = f"model.layers.{index}"
            decoder = self.parameters.module(prefix)
            if type(decoder) is not _classes()["MuseGlimmerDecoderLayer"]:
                raise ValueError(f"unsupported Muse Glimmer decoder layer {type(decoder).__name__}: {prefix}")
            self._layers[index] = decoder
        return self._layers[index]

    def _bind_offset_norm(self, name, meta, live):
        """A per-layer zero-centered RMSNorm: canonical bytes live in a shadow, and a ComputedImage
        writes ``(shadow + 1.0)`` into the pinned live ``RMSNorm.weight``."""
        if self._checkpoint_norms_are_absolute:
            return self.parameters.bind(name, meta, live)
        module_name, leaf = live.rsplit(".", 1)
        if leaf != "weight":
            raise ValueError(f"unclassified Muse Glimmer norm tensor: {name}")
        norm = self.parameters.module(module_name)
        if type(norm) is not _classes()["RMSNorm"] or norm.weight is None:
            raise ValueError(f"unsupported Muse Glimmer norm module {type(norm).__name__}: {name}")
        param = norm.weight
        slices = _full_slices(meta["shape"])
        if tuple(param.shape) != tuple(meta["shape"]):
            raise ValueError(f"Muse Glimmer norm geometry differs from its loader: {name}")
        shadow = self.parameters.shadow(name, meta, slices[0], param.device)
        if shadow.dtype != param.dtype:
            raise ValueError(
                f"Muse Glimmer offset norm dtype mismatch for {name}: shadow={shadow.dtype}, served={param.dtype}"
            )
        self.consumers.append(ConsumerSnapshot(lambda norm=norm: (norm.weight,)))
        self._offset_norms[name] = (shadow, param)
        return self.parameters.bind_view(name, meta, norm, shadow, slices)

    def _bind_qkv(self, name, meta, layer, layer_prefix, shard):
        """``QKVParallelLinear.weight_loader`` for one checkpoint shard, including KV-head replication
        when TP > ``num_key_value_heads``."""
        from sglang.srt.distributed.utils import get_group_rank_size

        attn = layer.self_attn
        if attn.unfused_qkv:
            raise ValueError(f"GPU delta maps Muse Glimmer fused qkv_proj only, not unfused q/k/v: {name}")
        module = attn.qkv_proj
        if type(module) is not _classes()["QKVParallelLinear"] or module.use_presharded_weights:
            raise ValueError(f"unsupported Muse Glimmer attention projection {type(module).__name__}: {name}")
        _require_unquantized(name, module)
        param = module.weight
        if _output_dim(param) != 0:
            raise ValueError("Muse Glimmer attention projection is not sharded along its rows")
        heads, kv_heads, head = module.num_heads, module.num_kv_heads, module.head_size
        offset, rows = {
            "q": (0, heads * head),
            "k": (heads * head, kv_heads * head),
            "v": ((heads + kv_heads) * head, kv_heads * module.v_head_size),
        }[shard]
        if shard == "q":
            rank, _ = get_group_rank_size(module.tp_group)
        else:
            kv_rank, _ = get_group_rank_size(module.kv_tp_group)
            rank = kv_rank // module.num_kv_head_replicas
        view = param.narrow(0, offset, rows)
        slices = _full_slices(meta["shape"])
        slices[0] = [rank * rows, (rank + 1) * rows]
        binding = self.parameters.bind_view(name, meta, module, view, slices)
        self.parameters.aliases.declare(name, f"{layer_prefix}.self_attn.qkv_proj.weight", binding, param)
        return binding
