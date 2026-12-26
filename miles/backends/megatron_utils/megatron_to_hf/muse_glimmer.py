"""Convert already TP-gathered Megatron tensors to Muse Glimmer's HF checkpoint names."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=8)
def _checkpoint_layout(hf_checkpoint: str):
    from miles_plugins.models.muse_glimmer.config import parse_muse_glimmer_config
    from miles_plugins.models.muse_glimmer.weight_mapping import build_mappings, hf_tensor_specs

    glimmer = parse_muse_glimmer_config(json.loads((Path(hf_checkpoint) / "config.json").read_text()))
    return {mapping.megatron_param: mapping for mapping in build_mappings(glimmer)}, hf_tensor_specs(glimmer)


def convert_muse_glimmer_to_hf(args, name: str, param):
    """One MCore tensor -> ``[(checkpoint_name, tensor), ...]``.

    Q/gate/K/V rows keep straight NeoX half-split ordering (no rotary pair interleaving).
    """
    mappings, specs = _checkpoint_layout(args.hf_checkpoint)
    local_name = name.removeprefix("module.module.")
    if local_name not in mappings:
        raise ValueError(f"Unknown Muse Glimmer parameter name: {name}")
    mapping = mappings[local_name]
    converted = mapping.megatron_to_hf(param)
    for hf_name, tensor in converted.items():
        spec = specs[hf_name]
        if tuple(tensor.shape) != spec.shape or tensor.dtype != spec.dtype:
            raise ValueError(
                f"Muse Glimmer raw tensor shape/dtype differs from checkpoint for {name}: "
                f"got {tuple(tensor.shape)} {tensor.dtype}, expected {spec.shape} {spec.dtype}"
            )
    return list(converted.items())
