"""Megatron Core layer specification and norm/attention ops for Muse Glimmer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from megatron.core.extensions.transformer_engine import (
    TEColumnParallelLinear,
    TEDotProductAttention,
    TERowParallelLinear,
)
from megatron.core.fusions.fused_bias_dropout import get_bias_dropout_add
from megatron.core.transformer.attention import SelfAttention, SelfAttentionSubmodules
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.mlp import MLP, MLPSubmodules
from megatron.core.transformer.spec_utils import ModuleSpec
from megatron.core.transformer.transformer_block import TransformerBlockSubmodules, get_num_layers_to_build
from megatron.core.transformer.transformer_layer import (
    TransformerLayer,
    TransformerLayerSubmodules,
    get_transformer_layer_offset,
)


class MuseGlimmerRMSNorm(nn.Module):
    """RMSNorm supporting parameter-free, standard, and zero-centered (+1.0) affine modes."""

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-5,
        *,
        has_weight: bool = True,
        zero_centered: bool = False,
        config=None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.zero_centered = zero_centered
        dtype = config.params_dtype if config is not None else None
        if has_weight:
            initial = 0.0 if zero_centered else 1.0
            self.weight = nn.Parameter(torch.full((hidden_size,), initial, dtype=dtype))
            if config is not None:
                self.weight.sequence_parallel = bool(
                    getattr(config, "sequence_parallel", False)
                )  # config-access-exempt: optional MCore norm config
        else:
            self.weight = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        if x.numel() == 0:
            return x
        if x.shape[-1] != self.hidden_size:
            raise ValueError(f"expected last dimension {self.hidden_size}, got {x.shape[-1]}")
        weight = self.weight
        if weight is not None and self.zero_centered:
            # Match SGLang's checkpoint load_weights: (weight + 1.0) in weight dtype before FP32 norm.
            weight = weight + 1.0
        value = x.float()
        return F.rms_norm(
            value,
            (self.hidden_size,),
            None if weight is None else weight.to(value.dtype),
            self.eps,
        ).to(dtype)


class MuseGlimmerDotProductAttention(TEDotProductAttention):
    """TEDotProductAttention with Muse Glimmer's ``qk_scale_factor / sqrt(head_dim)`` scale."""

    def __init__(self, config, *args, **kwargs):
        scale = kwargs.pop("softmax_scale", None)
        if scale is None:
            scale = config.softmax_scale
        if scale is None:
            scale = config.glimmer.softmax_scale
        super().__init__(config, *args, softmax_scale=scale, **kwargs)


class MuseGlimmerNormFactory:
    """Use the model's epsilon and affine mode instead of the shared defaults supplied by MCore."""

    def __new__(
        cls,
        config,
        hidden_size: int,
        eps: float = 1e-5,
        *,
        norm_eps: float | None = None,
        has_weight: bool = True,
        zero_centered: bool = False,
    ) -> MuseGlimmerRMSNorm:
        return MuseGlimmerRMSNorm(
            hidden_size=hidden_size,
            eps=eps if norm_eps is None else norm_eps,
            has_weight=has_weight,
            zero_centered=zero_centered,
            config=config,
        )


def get_muse_glimmer_spec(config, pp_rank: int | None = None, vp_stage: int | None = None) -> TransformerBlockSubmodules:
    """Build the TransformerBlockSubmodules spec for Muse Glimmer's 52-layer dense decoder."""
    glimmer = config.glimmer
    # Validate layer offset/count for this pipeline stage (all layers share the same submodule spec;
    # per-layer sliding window and NoPE schedules are driven by config.window_attn_skip_freq and config.no_rope_freq).
    _ = get_transformer_layer_offset(config, vp_stage=vp_stage, pp_rank=pp_rank)
    num_layers = get_num_layers_to_build(config, vp_stage=vp_stage, pp_rank=pp_rank)

    def build_norm_spec(*, norm_eps: float | None = None, has_weight: bool = True, zero_centered: bool = False):
        return ModuleSpec(
            MuseGlimmerNormFactory,
            params={
                "norm_eps": norm_eps,
                "has_weight": has_weight,
                "zero_centered": zero_centered,
            },
        )

    qk_norm = build_norm_spec(has_weight=False, zero_centered=False) if glimmer.use_qk_norm else None
    pre_norm = build_norm_spec(norm_eps=glimmer.rms_norm_eps, zero_centered=True)
    post_norm = build_norm_spec(norm_eps=glimmer.post_norm_eps, zero_centered=True)
    # Final model.language_model.norm is standard (NOT zero-centered).
    final_norm = build_norm_spec(norm_eps=glimmer.rms_norm_eps, zero_centered=False)

    mlp_submodules = MLPSubmodules(linear_fc1=TEColumnParallelLinear, linear_fc2=TERowParallelLinear)
    mlp_spec = ModuleSpec(module=MLP, submodules=mlp_submodules)

    layer_spec = ModuleSpec(
        module=TransformerLayer,
        submodules=TransformerLayerSubmodules(
            input_layernorm=pre_norm,
            self_attention=ModuleSpec(
                module=SelfAttention,
                params={"attn_mask_type": AttnMaskType.causal},
                submodules=SelfAttentionSubmodules(
                    linear_qkv=TEColumnParallelLinear,
                    core_attention=MuseGlimmerDotProductAttention,
                    linear_proj=TERowParallelLinear,
                    q_layernorm=qk_norm,
                    k_layernorm=qk_norm,
                ),
            ),
            post_self_attn_layernorm=post_norm,
            self_attn_bda=get_bias_dropout_add,
            pre_mlp_layernorm=pre_norm,
            mlp=mlp_spec,
            post_mlp_layernorm=post_norm,
            mlp_bda=get_bias_dropout_add,
        ),
    )
    return TransformerBlockSubmodules(
        layer_specs=[layer_spec] * num_layers,
        layer_norm=final_norm,
    )
