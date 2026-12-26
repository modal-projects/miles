"""Build Muse Glimmer's text decoder directly with Megatron Core."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import torch
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.transformer.enums import AttnBackend
from megatron.core.transformer.transformer_config import TransformerConfig
from megatron.training.arguments import core_transformer_config_from_args

from miles_plugins.models.muse_glimmer.config import (
    MuseGlimmerConfig,
    map_to_megatron_fields,
    parse_muse_glimmer_config,
)
from miles_plugins.models.muse_glimmer.model import MuseGlimmerGPTModel


@dataclass
class MuseGlimmerTransformerConfig(TransformerConfig):
    glimmer: MuseGlimmerConfig = field(default_factory=MuseGlimmerConfig)


def validate_model_config(config: MuseGlimmerTransformerConfig) -> None:
    """Validate the pure MCore model contract against the checkpoint's MuseGlimmerConfig."""
    glimmer = config.glimmer
    if config.params_dtype != torch.bfloat16:
        raise ValueError("Muse Glimmer provider requires BF16 parameters")
    if config.bf16 != (config.params_dtype == torch.bfloat16):
        raise ValueError("Muse Glimmer provider BF16 flag differs from params_dtype")
    if config.attention_backend == AttnBackend.local:
        raise ValueError("Muse Glimmer attention requires a Transformer Engine backend")
    if config.context_parallel_size > 1:
        if config.attention_backend == AttnBackend.unfused:
            raise ValueError("Muse Glimmer context parallelism requires auto, fused, or flash attention")
        comm = config.cp_comm_type
        comm_types = set(comm) if isinstance(comm, (list, tuple)) else {comm}
        if not comm_types <= {"a2a"}:
            raise ValueError("Muse Glimmer context parallelism with sliding windows requires --cp-comm-type a2a")
    tp = config.tensor_model_parallel_size
    if tp > 1:
        if glimmer.num_attention_heads % tp != 0:
            raise ValueError("Muse Glimmer num_attention_heads must divide tensor parallel size")
        if glimmer.num_key_value_heads % tp != 0 and tp % glimmer.num_key_value_heads != 0:
            raise ValueError(
                f"Muse Glimmer num_key_value_heads ({glimmer.num_key_value_heads}) and TP size ({tp}) must divide"
            )
        qkv_out = (2 * glimmer.num_attention_heads + 2 * glimmer.num_key_value_heads) * glimmer.head_dim
        if qkv_out % tp != 0:
            raise ValueError(f"Muse Glimmer linear_qkv out_dim ({qkv_out}) must be divisible by TP size ({tp})")
    if config.hidden_dropout or config.attention_dropout:
        raise ValueError("Muse Glimmer provider requires dropout disabled")
    if config.softmax_scale is None or not math.isclose(config.softmax_scale, glimmer.softmax_scale, rel_tol=1e-6):
        raise ValueError(
            f"Muse Glimmer softmax_scale differs from checkpoint: got {config.softmax_scale!r}, "
            f"expected {glimmer.softmax_scale!r}"
        )
    for name, expected in map_to_megatron_fields(glimmer).items():
        value = getattr(config, name)  # config-access-exempt: checkpoint mappings enumerate MCore field names
        if value != expected:
            raise ValueError(
                f"Muse Glimmer provider field {name} differs from MuseGlimmerConfig: "
                f"got {value!r}, expected {expected!r}"
            )


def _validate_miles_args(args, glimmer: MuseGlimmerConfig) -> None:
    if (
        getattr(args, "megatron_to_hf_mode", "raw") != "raw"
    ):  # config-access-exempt: conversion callers may omit the Miles export mode
        raise ValueError("Muse Glimmer requires --megatron-to-hf-mode raw")
    for name in (
        "multi_latent_attention",
        "heterogeneous_layers_config_path",
        "rotary_seq_len_interpolation_factor",
        "use_rope_scaling",
        "enable_mtp_training",
    ):
        if getattr(
            args, name, None
        ):  # config-access-exempt: merged custom args expose backend and caller-specific optional fields
            raise ValueError(f"Muse Glimmer does not support {name}")
    for name, expected in (
        ("vocab_size", glimmer.vocab_size),
        ("rotary_base", glimmer.rope_theta),
        ("rotary_percent", 1.0),
        ("position_embedding_type", "rope" if glimmer.use_rope else "none"),
        ("untie_embeddings_and_output_weights", not glimmer.tie_word_embeddings),
    ):
        value = getattr(
            args, name, None
        )  # config-access-exempt: validate checkpoint fields present in the merged custom args
        if value is not None and value != expected:
            raise ValueError(f"Muse Glimmer argument {name} differs from checkpoint: got {value!r}, expected {expected!r}")
    padded_vocab = getattr(
        args, "padded_vocab_size", None
    )  # config-access-exempt: padded_vocab_size is set by Megatron's tokenizer/args setup
    if padded_vocab is not None and padded_vocab < glimmer.vocab_size:
        raise ValueError(f"Muse Glimmer padded_vocab_size ({padded_vocab}) < vocab_size ({glimmer.vocab_size})")


def _validate_process_groups(config: MuseGlimmerTransformerConfig, groups: ProcessGroupCollection) -> None:
    for name, field_name in (
        ("tp", "tensor_model_parallel_size"),
        ("pp", "pipeline_model_parallel_size"),
        ("cp", "context_parallel_size"),
    ):
        group = getattr(groups, name)  # config-access-exempt: process-group validation enumerates MCore group names
        if group is None or group.size() != getattr(
            config, field_name
        ):  # config-access-exempt: pair each process group with its MCore parallel-size field
            raise ValueError(f"Muse Glimmer {name} process group differs from the model config")


def muse_glimmer_model_provider(pre_process=True, post_process=True, vp_stage=None, *, args):
    """Miles custom provider for Muse Glimmer's text decoder."""
    with (Path(args.hf_checkpoint) / "config.json").open() as source:
        glimmer = parse_muse_glimmer_config(json.load(source))
    _validate_miles_args(args, glimmer)
    config = core_transformer_config_from_args(args.backend, config_class=MuseGlimmerTransformerConfig)
    config.glimmer = glimmer
    if config.softmax_scale is None:
        config.softmax_scale = glimmer.softmax_scale
    validate_model_config(config)
    groups = ProcessGroupCollection.use_mpu_process_groups()
    _validate_process_groups(config, groups)
    padded_vocab = getattr(
        args, "padded_vocab_size", None
    )  # config-access-exempt: padded_vocab_size is set by Megatron's tokenizer/args setup
    return MuseGlimmerGPTModel(
        config,
        pg_collection=groups,
        vocab_size=glimmer.vocab_size if padded_vocab is None else padded_vocab,
        pre_process=pre_process,
        post_process=post_process,
        vp_stage=vp_stage,
    )
