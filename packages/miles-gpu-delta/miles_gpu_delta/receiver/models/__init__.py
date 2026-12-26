"""GPU-delta model mappings (CUDA receiver only): the one place a served SGLang model implementation plugs in.

Each module mirrors one ``sglang/srt/models/<module>.py`` implementation and is named after it;
architectures SGLang serves on that implementation share its module. To add one, write
``models/<module>.py`` with a class satisfying ``ModelMapping`` (``models/base.py``), list each
exact architecture name it serves in ``_MODEL_MAPPINGS``, the only list of admitted served
architectures, and add its checkpoints' exact config.json ``architectures[0]`` to
``_STATIC_POLICIES`` (``packages/miles-gpu-delta/miles_gpu_delta/utils/publication.py``), the only list of admitted
checkpoint architectures; admission requires both. Names match exactly, never by subclass or
substring, and an unlisted architecture is rejected: there is no generic mapping, because a
shape-compatible binding can still address the wrong bytes.
"""

from __future__ import annotations

from miles_gpu_delta.receiver.models.base import ModelMapping
from miles_gpu_delta.receiver.models.deepseek_v2 import DeepseekV2Mapping
from miles_gpu_delta.receiver.models.deepseek_v4 import DeepseekV4Mapping
from miles_gpu_delta.receiver.models.glm5_next import Glm5NextMapping
from miles_gpu_delta.receiver.models.kimi_k3 import KimiK3Mapping
from miles_gpu_delta.receiver.models.muse_glimmer import MuseGlimmerMapping
from miles_gpu_delta.receiver.models.muse_spark import MuseSparkMapping
from miles_gpu_delta.receiver.models.qwen3_5 import Qwen3_5Mapping
from miles_gpu_delta.receiver.models.qwen4_exp import Qwen4ExpMapping

_MODEL_MAPPINGS = {
    "DeepseekV2ForCausalLM": DeepseekV2Mapping,
    "DeepseekV3ForCausalLM": DeepseekV2Mapping,
    "DeepseekV32ForCausalLM": DeepseekV2Mapping,
    "GlmMoeDsaForCausalLM": DeepseekV2Mapping,
    "Glm5NextForConditionalGeneration": Glm5NextMapping,
    "KimiK3ForConditionalGeneration": KimiK3Mapping,
    "KimiK31ForConditionalGeneration": KimiK3Mapping,
    "MuseSparkForConditionalGeneration": MuseSparkMapping,
    "MuseGlimmerForConditionalGeneration": MuseGlimmerMapping,
    "MuseGlimmerForCausalLM": MuseGlimmerMapping,
    "Qwen3_5ForConditionalGeneration": Qwen3_5Mapping,
    "Qwen3_5MoeForConditionalGeneration": Qwen3_5Mapping,
    "Qwen4ExpForConditionalGeneration": Qwen4ExpMapping,
    "Qwen4MoeForConditionalGeneration": Qwen4ExpMapping,
    # SGLang serves DeepSeek-V4.1 checkpoints (DeepseekV41ForCausalLM) under this name; the mapping
    # admits model type deepseek_v41 only.
    "DeepseekV4ForCausalLM": DeepseekV4Mapping,
}


def model_mapping(model, shadows) -> ModelMapping:
    """The listed mapping of ``model``'s exact architecture, given the session's ``CanonicalShadows``."""
    architecture = _served_architecture(model)
    if architecture not in _MODEL_MAPPINGS:
        raise ValueError(f"unsupported GPU delta model mapping: {architecture}; supported: {sorted(_MODEL_MAPPINGS)}")
    return _MODEL_MAPPINGS[architecture](model, shadows)


def _served_architecture(model):
    """The architecture SGLang serves ``model`` as: its config's, or, for a model that keeps only its text model's
    config (Qwen3.5's vision-language classes), its own class's exact name, which SGLang registers it under."""
    architectures = model.config.architectures
    return architectures[0] if architectures else type(model).__name__
