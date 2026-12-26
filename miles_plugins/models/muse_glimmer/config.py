"""Validated text-decoder configuration for Muse Glimmer."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

_DEFAULT_LAYER_TYPES = (("sliding_attention",) * 3 + ("full_attention",)) * 13
_DEFAULT_LAYER_ROPE_THETA = ((500000.0,) * 3 + (0.0,)) * 13


@dataclass(frozen=True)
class MuseGlimmerConfig:
    """Validated text semantics of a Muse Glimmer checkpoint."""

    vocab_size: int = 202048
    hidden_size: int = 6656
    intermediate_size: int = 19968
    num_hidden_layers: int = 52
    num_attention_heads: int = 32
    num_key_value_heads: int = 2
    head_dim: int = 128
    max_position_embeddings: int = 16384
    rms_norm_eps: float = 1e-5
    post_norm_eps: float = 1e-8
    rope_theta: float = 500000.0
    sliding_window: int = 2048
    layer_types: tuple[str, ...] = _DEFAULT_LAYER_TYPES
    layer_rope_theta: tuple[float, ...] = _DEFAULT_LAYER_ROPE_THETA
    qk_scale_factor: float = 3.87
    output_multiplier: float = 0.19611613513818404
    final_logit_softcapping: float = 20.0
    tie_word_embeddings: bool = False
    attention_dropout: float = 0.0
    use_qk_norm: bool = True
    use_attn_output_gate: bool = True
    normalize_tok_embeddings: bool = True
    parameter_dtype: str = "bfloat16"
    hf_text_prefix: str = "model.language_model."

    def __post_init__(self) -> None:
        if self.num_hidden_layers <= 0 or self.hidden_size <= 0 or self.intermediate_size <= 0:
            raise ValueError("Muse Glimmer dimensions must be positive")
        if self.vocab_size <= 0 or self.max_position_embeddings <= 0:
            raise ValueError("Muse Glimmer vocab_size and max_position_embeddings must be positive")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0 or self.head_dim <= 0:
            raise ValueError("Muse Glimmer attention head geometry must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.head_dim % 2 != 0:
            raise ValueError("Muse Glimmer requires an even head_dim")
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError("layer_types length must equal num_hidden_layers")
        if len(self.layer_rope_theta) != self.num_hidden_layers:
            raise ValueError("layer_rope_theta length must equal num_hidden_layers")
        if any(layer not in ("sliding_attention", "full_attention") for layer in self.layer_types):
            raise ValueError(f"unsupported Muse Glimmer layer_types: {self.layer_types}")
        if any(theta < 0 for theta in self.layer_rope_theta):
            raise ValueError("layer_rope_theta values must be non-negative")
        nonzero_thetas = {float(theta) for theta in self.layer_rope_theta if theta > 0}
        if len(nonzero_thetas) > 1:
            raise ValueError(f"Muse Glimmer supports only one RoPE theta across layers, got {sorted(nonzero_thetas)}")
        if nonzero_thetas and not math.isclose(next(iter(nonzero_thetas)), self.rope_theta, rel_tol=1e-6):
            raise ValueError(
                f"layer_rope_theta {next(iter(nonzero_thetas))} differs from rope_theta {self.rope_theta}"
            )
        if self.has_sliding_attention and self.sliding_window <= 0:
            raise ValueError("Muse Glimmer requires a positive sliding_window")
        if self.tie_word_embeddings:
            raise ValueError("Muse Glimmer plugin requires untied embeddings and output weights")
        if self.parameter_dtype != "bfloat16":
            raise ValueError(f"Muse Glimmer plugin supports bfloat16 only, got {self.parameter_dtype!r}")
        if self.attention_dropout != 0.0:
            raise ValueError("Muse Glimmer plugin requires attention_dropout == 0")

    @property
    def softmax_scale(self) -> float:
        return self.qk_scale_factor / math.sqrt(self.head_dim)

    @property
    def has_sliding_attention(self) -> bool:
        return any(layer == "sliding_attention" for layer in self.layer_types)

    @property
    def use_rope(self) -> bool:
        return any(theta > 0 for theta in self.layer_rope_theta)

    @property
    def no_rope_freq(self) -> list[int]:
        return [int(theta == 0.0) for theta in self.layer_rope_theta]

    @property
    def window_size(self) -> tuple[int, int] | None:
        return (self.sliding_window - 1, 0) if self.has_sliding_attention else None

    @property
    def window_attn_skip_freq(self) -> list[int] | None:
        return [int(layer == "sliding_attention") for layer in self.layer_types] if self.has_sliding_attention else None


def parse_muse_glimmer_config(source: Mapping[str, Any]) -> MuseGlimmerConfig:
    """Parse the text semantics of a Muse Glimmer ``config.json``."""
    if not isinstance(source, Mapping):
        raise ValueError("Muse Glimmer configuration must be a mapping")
    has_nested_text = isinstance(source.get("text_config"), Mapping)
    if has_nested_text:
        model_type = source.get("model_type")
        if model_type not in (None, "muse_glimmer"):
            raise ValueError(f"expected model_type='muse_glimmer', got {model_type!r}")
        text = source["text_config"]
        text_model_type = text.get("model_type")
        if text_model_type not in (None, "muse_glimmer_text"):
            raise ValueError(f"expected text_config.model_type='muse_glimmer_text', got {text_model_type!r}")
        hf_text_prefix = "model.language_model."
    else:
        model_type = source.get("model_type")
        if model_type not in (None, "muse_glimmer", "muse_glimmer_text"):
            raise ValueError(f"expected Muse Glimmer model_type, got {model_type!r}")
        text = source
        hf_text_prefix = "model."

    hidden_act = text.get("hidden_activation", text.get("hidden_act", "silu"))
    if hidden_act != "silu":
        raise ValueError(f"Muse Glimmer supports only SiLU MLP, got {hidden_act!r}")
    if bool(text.get("attention_bias", False)):
        raise ValueError("Muse Glimmer supports only bias-free attention")

    rope_params = text.get("rope_parameters") or {}
    if not isinstance(rope_params, Mapping):
        raise ValueError("rope_parameters must be a mapping")
    rope_type = rope_params.get("rope_type", "default")
    if rope_type != "default":
        raise ValueError(f"Muse Glimmer supports default RoPE only, got {rope_type!r}")
    rope_theta = float(rope_params.get("rope_theta", text.get("rope_theta", 500000.0)))

    num_layers = int(text["num_hidden_layers"])
    layer_types = tuple(text.get("layer_types") or ("full_attention",) * num_layers)
    if "layer_rope_theta" in text and text["layer_rope_theta"] is not None:
        layer_rope_theta = tuple(float(theta) for theta in text["layer_rope_theta"])
    elif "no_rope_layers" in text and text["no_rope_layers"] is not None:
        # SGLang flat config convention: 1 means apply RoPE, 0 means NoPE.
        layer_rope_theta = tuple(rope_theta if int(flag) else 0.0 for flag in text["no_rope_layers"])
    else:
        layer_rope_theta = (rope_theta,) * num_layers

    head_dim = int(text.get("head_dim", int(text["hidden_size"]) // int(text["num_attention_heads"])))
    if "final_logit_softcapping" in text:
        softcap = float(text["final_logit_softcapping"] or 0.0)
    else:
        softcap = float(text.get("output_soft_cap_temp", 20.0) or 0.0)

    raw_dtype = source.get("dtype") or source.get("torch_dtype") or text.get("dtype") or text.get("torch_dtype") or "bfloat16"
    parameter_dtype = {"bf16": "bfloat16"}.get(str(raw_dtype), str(raw_dtype))

    tie = bool(source.get("tie_word_embeddings", text.get("tie_word_embeddings", False)))
    return MuseGlimmerConfig(
        vocab_size=int(text["vocab_size"]),
        hidden_size=int(text["hidden_size"]),
        intermediate_size=int(text["intermediate_size"]),
        num_hidden_layers=num_layers,
        num_attention_heads=int(text["num_attention_heads"]),
        num_key_value_heads=int(text["num_key_value_heads"]),
        head_dim=head_dim,
        max_position_embeddings=int(text.get("max_position_embeddings", 16384)),
        rms_norm_eps=float(text.get("rms_norm_eps", 1e-5)),
        post_norm_eps=float(text.get("post_norm_eps", 1e-8)),
        rope_theta=rope_theta,
        sliding_window=int(text.get("sliding_window", 2048)),
        layer_types=layer_types,
        layer_rope_theta=layer_rope_theta,
        qk_scale_factor=float(text.get("qk_scale_factor", 3.87)),
        output_multiplier=float(text.get("output_multiplier", 0.19611613513818404)),
        final_logit_softcapping=softcap,
        tie_word_embeddings=tie,
        attention_dropout=float(text.get("attention_dropout", 0.0)),
        use_qk_norm=bool(text.get("use_qk_norm", True)),
        use_attn_output_gate=bool(text.get("use_attn_output_gate", True)),
        normalize_tok_embeddings=bool(text.get("normalize_tok_embeddings", True)),
        parameter_dtype=parameter_dtype,
        hf_text_prefix=hf_text_prefix,
    )


def map_to_megatron_fields(config: MuseGlimmerConfig) -> dict[str, Any]:
    """Map checkpoint semantics to native Megatron Core TransformerConfig fields."""
    import torch.nn.functional as F

    return {
        "num_layers": config.num_hidden_layers,
        "hidden_size": config.hidden_size,
        "ffn_hidden_size": config.intermediate_size,
        "num_attention_heads": config.num_attention_heads,
        "num_query_groups": config.num_key_value_heads,
        "kv_channels": config.head_dim,
        "normalization": "RMSNorm",
        "layernorm_epsilon": config.rms_norm_eps,
        "add_bias_linear": False,
        "add_qkv_bias": False,
        "gated_linear_unit": True,
        "activation_func": F.silu,
        "rotary_interleaved": False,
        "no_rope_freq": config.no_rope_freq,
        "window_size": config.window_size,
        "window_attn_skip_freq": config.window_attn_skip_freq,
        "qk_layernorm": config.use_qk_norm,
        "attention_output_gate": config.use_attn_output_gate,
        "post_self_attn_layernorm": True,
        "post_mlp_layernorm": True,
        "num_moe_experts": None,
    }
