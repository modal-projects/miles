"""Exact Megatron <-> HF parameter mapping for Muse Glimmer's text decoder."""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

from miles_plugins.models.muse_glimmer.config import MuseGlimmerConfig


@dataclass(frozen=True)
class TensorSpec:
    shape: tuple[int, ...]
    dtype: torch.dtype


# Non-text tensors of the multimodal checkpoint; text coverage checks skip these prefixes.
NON_TEXT_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
# Computed rotary caches that checkpoints may include and loaders ignore.
IGNORED_SUFFIXES = ("rotary_emb.freqs", "rotary_emb.inv_freq")

_LAYER_NAMES = {
    "input_norm": "input_layernorm.weight",
    "post_attn_norm": "post_attention_layernorm.weight",
    "pre_mlp_norm": "pre_feedforward_layernorm.weight",
    "post_mlp_norm": "post_feedforward_layernorm.weight",
    "q": "self_attn.q_proj.weight",
    "g": "self_attn.gate_proj.weight",
    "k": "self_attn.k_proj.weight",
    "v": "self_attn.v_proj.weight",
    "o": "self_attn.o_proj.weight",
    "mlp_gate": "mlp.gate_proj.weight",
    "mlp_up": "mlp.up_proj.weight",
    "mlp_down": "mlp.down_proj.weight",
}


class MuseGlimmerParamMapping:
    """Exact checkpoint mapping with explicit local MCore shard metadata.

    Muse Glimmer uses NeoX half-split RoPE (``rotary_interleaved=False``), so ``q`` and ``k`` rows
    are packed directly per query group ``[q_group; g_group; k_group; v_group]`` with no rotary-pair
    permutation. Supports both ``tp <= num_key_value_heads`` and ``tp > num_key_value_heads``.
    """

    def __init__(
        self,
        megatron_param: str,
        hf_param: str | dict[str, str],
        glimmer: MuseGlimmerConfig,
        *,
        hf_specs: dict[str, TensorSpec],
        kind: str = "direct",
    ):
        self.megatron_param = megatron_param
        self.hf_param = hf_param
        self.glimmer = glimmer
        self.hf_specs = hf_specs
        self.kind = kind
        self.partition_dim: int | None = None
        self.partition_rank: int = 0
        self.partition_size: int = 1
        self.partition_stride: int = 1
        self.target_rows: int | None = None

    def _qgkv_group_range(self) -> tuple[int, int, int, int]:
        """Return ``(first_group, last_group, local_start, local_end)`` for this TP shard."""
        glimmer = self.glimmer
        q_per_group = glimmer.num_attention_heads // glimmer.num_key_value_heads
        heads_per_group = (2 * q_per_group if glimmer.use_attn_output_gate else q_per_group) + 2
        group_rows = heads_per_group * glimmer.head_dim
        total_rows = glimmer.num_key_value_heads * group_rows
        if total_rows % self.partition_size != 0:
            raise ValueError(f"QKV rows {total_rows} not divisible by TP size {self.partition_size}")
        local_rows = total_rows // self.partition_size
        start_row = self.partition_rank * local_rows
        end_row = start_row + local_rows
        first_group = start_row // group_rows
        last_group = (end_row - 1) // group_rows + 1
        return first_group, last_group, start_row - first_group * group_rows, end_row - first_group * group_rows

    def hf_slices_to_megatron(self, hf_weights) -> torch.Tensor:
        """Pack already selected local HF slices into this rank's MCore shard."""
        if self.kind == "gated_mlp":
            return torch.cat((hf_weights["gate"], hf_weights["up"]), dim=0).contiguous()
        if self.kind == "qgkv":
            glimmer = self.glimmer
            first_group, last_group, local_start, local_end = self._qgkv_group_range()
            num_groups = last_group - first_group
            hidden = glimmer.hidden_size
            pieces = [hf_weights["q"].reshape(num_groups, -1, hidden)]
            if glimmer.use_attn_output_gate:
                pieces.append(hf_weights["g"].reshape(num_groups, -1, hidden))
            pieces.append(hf_weights["k"].reshape(num_groups, -1, hidden))
            pieces.append(hf_weights["v"].reshape(num_groups, -1, hidden))
            packed = torch.cat(pieces, dim=1).reshape(-1, hidden)
            return packed[local_start:local_end].contiguous()
        if self.kind == "vocab" and self.target_rows is not None and hf_weights.shape[0] < self.target_rows:
            padded = torch.zeros((self.target_rows, *hf_weights.shape[1:]), dtype=hf_weights.dtype)
            padded[: hf_weights.shape[0]] = hf_weights
            return padded
        return hf_weights.contiguous()

    def megatron_to_hf(self, megatron_weights: torch.Tensor) -> dict[str, torch.Tensor]:
        """Convert a full (TP-gathered) Megatron parameter back to HF checkpoint tensor(s)."""
        if megatron_weights is None:
            raise ValueError("Muse Glimmer export requires a tensor")
        if self.kind == "gated_mlp":
            gate, up = megatron_weights.chunk(2, dim=0)
            return {self.hf_param["gate"]: gate.contiguous(), self.hf_param["up"]: up.contiguous()}
        if self.kind == "qgkv":
            glimmer = self.glimmer
            if self.partition_size != 1:
                raise ValueError("Muse Glimmer raw export expects TP-gathered linear_qkv weights")
            groups = glimmer.num_key_value_heads
            head_dim = glimmer.head_dim
            query_width = (glimmer.num_attention_heads // groups) * head_dim
            sizes = [query_width]
            keys = ["q"]
            if glimmer.use_attn_output_gate:
                sizes.append(query_width)
                keys.append("g")
            sizes.extend((head_dim, head_dim))
            keys.extend(("k", "v"))
            pieces = megatron_weights.reshape(groups, -1, glimmer.hidden_size).split(sizes, dim=1)
            return {
                self.hf_param[key]: piece.reshape(-1, glimmer.hidden_size).contiguous()
                for key, piece in zip(keys, pieces, strict=True)
            }
        return {self.hf_param: megatron_weights}

    def hf_selection(self, name: str, spec: TensorSpec) -> tuple[slice, ...]:
        selection = [slice(0, size) for size in spec.shape]
        if self.partition_size <= 1:
            return tuple(selection)
        if self.kind == "qgkv":
            first_group, last_group, _, _ = self._qgkv_group_range()
            glimmer = self.glimmer
            key = next(k for k, hf_name in self.hf_param.items() if hf_name == name)
            rows_per_group = (
                (glimmer.num_attention_heads // glimmer.num_key_value_heads) * glimmer.head_dim
                if key in ("q", "g")
                else glimmer.head_dim
            )
            selection[0] = slice(first_group * rows_per_group, last_group * rows_per_group)
            return tuple(selection)
        if self.kind == "vocab":
            if self.target_rows is None:
                raise ValueError("vocab mapping requires target_rows when TP > 1")
            start = min(self.partition_rank * self.target_rows, spec.shape[0])
            end = min((self.partition_rank + 1) * self.target_rows, spec.shape[0])
            selection[0] = slice(start, end)
            return tuple(selection)
        axis = 0 if self.kind == "gated_mlp" else self.partition_dim
        if axis is None:
            raise ValueError(f"missing partition_dim for TP mapping {self.megatron_param}")
        if spec.shape[axis] % self.partition_size != 0:
            raise ValueError(f"indivisible HF tensor {name}{spec.shape} for TP size {self.partition_size}")
        width = spec.shape[axis] // self.partition_size
        selection[axis] = slice(self.partition_rank * width, (self.partition_rank + 1) * width)
        return tuple(selection)


def build_mappings(glimmer: MuseGlimmerConfig, model=None) -> list[MuseGlimmerParamMapping]:
    prefix = glimmer.hf_text_prefix
    mappings: list[MuseGlimmerParamMapping] = []
    hidden = glimmer.hidden_size
    inter = glimmer.intermediate_size
    query = glimmer.num_attention_heads * glimmer.head_dim
    kv = glimmer.num_key_value_heads * glimmer.head_dim
    parameter_dtype = getattr(
        torch, glimmer.parameter_dtype
    )  # config-access-exempt: resolve the validated torch dtype name

    def add(megatron_name, hf_name, shape=(hidden,), *, dtype=parameter_dtype, kind="direct"):
        specs = (
            {name: TensorSpec(shape[key], dtype) for key, name in hf_name.items()}
            if isinstance(hf_name, dict)
            else {hf_name: TensorSpec(shape, dtype)}
        )
        mappings.append(MuseGlimmerParamMapping(megatron_name, hf_name, glimmer, hf_specs=specs, kind=kind))

    add("embedding.word_embeddings.weight", f"{prefix}embed_tokens.weight", (glimmer.vocab_size, hidden), kind="vocab")
    add("output_layer.weight", "lm_head.weight", (glimmer.vocab_size, hidden), kind="vocab")
    add("decoder.final_layernorm.weight", f"{prefix}norm.weight")

    for index in range(glimmer.num_hidden_layers):
        mg = f"decoder.layers.{index}."
        hf = f"{prefix}layers.{index}."
        add(mg + "input_layernorm.weight", hf + _LAYER_NAMES["input_norm"])
        add(mg + "post_self_attn_layernorm.weight", hf + _LAYER_NAMES["post_attn_norm"])
        add(mg + "pre_mlp_layernorm.weight", hf + _LAYER_NAMES["pre_mlp_norm"])
        add(mg + "post_mlp_layernorm.weight", hf + _LAYER_NAMES["post_mlp_norm"])

        projections = {key: hf + _LAYER_NAMES[key] for key in ("q", "k", "v")}
        if glimmer.use_attn_output_gate:
            projections["g"] = hf + _LAYER_NAMES["g"]
        add(
            mg + "self_attention.linear_qkv.weight",
            projections,
            {key: (query if key in ("q", "g") else kv, hidden) for key in projections},
            kind="qgkv",
        )
        add(mg + "self_attention.linear_proj.weight", hf + _LAYER_NAMES["o"], (hidden, query))
        add(
            mg + "mlp.linear_fc1.weight",
            {"gate": hf + _LAYER_NAMES["mlp_gate"], "up": hf + _LAYER_NAMES["mlp_up"]},
            {"gate": (inter, hidden), "up": (inter, hidden)},
            kind="gated_mlp",
        )
        add(mg + "mlp.linear_fc2.weight", hf + _LAYER_NAMES["mlp_down"], (hidden, inter))

    return _local_mappings(model, mappings) if model is not None else mappings


def _local_mappings(model, global_mappings: list[MuseGlimmerParamMapping]) -> list[MuseGlimmerParamMapping]:
    groups = model.pg_collection
    layers = {layer.layer_number - 1: local for local, layer in enumerate(model.decoder.layers)}
    if len(layers) != len(model.decoder.layers):
        raise ValueError("duplicate global pipeline layer number")
    result = []
    for mapping in global_mappings:
        name = mapping.megatron_param
        match = re.match(r"decoder\.layers\.(\d+)\.(.*)", name)
        if match:
            global_index = int(match[1])
            if global_index not in layers:
                continue
            name = f"decoder.layers.{layers[global_index]}.{match[2]}"
        elif name.startswith("embedding.") and not model.pre_process:
            continue
        elif name.startswith(("output_layer.", "decoder.final_layernorm.")) and not model.post_process:
            continue
        mapping.megatron_param = name
        module_name, param_name = name.rsplit(".", 1)
        module = model.get_submodule(module_name)
        parameter = getattr(module, param_name)  # config-access-exempt: resolve a mapped parameter on an MCore module
        if mapping.kind == "vocab":
            mapping.target_rows = parameter.shape[0]
        if getattr(
            parameter, "tensor_model_parallel", False
        ):  # config-access-exempt: MCore annotates only TP parameters
            mapping.partition_dim = parameter.partition_dim
            mapping.partition_stride = getattr(
                parameter, "partition_stride", 1
            )  # config-access-exempt: optional MCore TP metadata
            mapping.partition_size = groups.tp.size()
            mapping.partition_rank = groups.tp.rank()
            if mapping.partition_dim not in (0, 1) or mapping.partition_stride not in (1, 2):
                raise ValueError(f"unsupported MCore partition metadata for {name}")
            if mapping.partition_size > 1:
                expected_stride = 2 if mapping.kind == "gated_mlp" else 1
                if mapping.partition_stride != expected_stride:
                    raise ValueError(f"unexpected MCore partition stride for {name}")
        result.append(mapping)
    return result


def hf_tensor_specs(glimmer: MuseGlimmerConfig) -> dict[str, TensorSpec]:
    return {name: spec for mapping in build_mappings(glimmer) for name, spec in mapping.hf_specs.items()}
