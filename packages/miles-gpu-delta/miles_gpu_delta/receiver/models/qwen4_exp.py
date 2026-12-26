"""GPU-delta bindings for SGLang's Qwen4-Exp / Qwen4-MoE model implementation (CUDA receiver only).

Extends ``Qwen3_5Mapping`` for ``Qwen4ExpForConditionalGeneration`` (serving ``Qwen4MoeForConditionalGeneration``):
- inherits full attention (QKV, q/k norms), Gated DeltaNet (``in_proj_qkvz``/``in_proj_ba``,
  ``linear_attn.conv1d``, ``A_log``/``dt_bias``), routed/shared MoE MLPs, and ``GemmaRMSNorm``
  ``gemma_weight`` refreshes (including QSA ``indexer.q_layernorm`` and ``indexer.k_layernorm``);
- binds Qwen4-specific PLE projection/norm/conv1d parameters and QSA ``indexer.index_qk_proj``
  as replicated dense tensors (``ple.ple_embedding.*`` is frozen/static in ``publication.py``);
- refreshes ``GatedResidual._mix_up_weight_padded`` via a ``ComputedImage`` on SM100/SM103
  devices where the CuTe split-K hyper-connection kernel caches a permuted/padded copy of
  ``input_mix_weight_up.weight``.
"""

from __future__ import annotations

from miles_gpu_delta.receiver.bindings import ComputedImage, ConsumerSnapshot
from miles_gpu_delta.receiver.models.qwen3_5 import Qwen3_5Mapping, served_name


class Qwen4ExpMapping(Qwen3_5Mapping):
    """Qwen4-MoE / Qwen4-Exp on SGLang's ``qwen4_exp`` implementation."""

    def __init__(self, model, shadows):
        super().__init__(model, shadows)
        self._hc_mix_up = {}

    def bind(self, name, meta):
        binding = super().bind(name, meta)
        target_name = served_name(name)
        if target_name.endswith(".input_mix_weight_up.weight"):
            hc_prefix = target_name.removesuffix(".input_mix_weight_up.weight")
            hc_module = self.parameters.modules.get(hc_prefix)
            if hc_module is not None and getattr(hc_module, "_jit_mix_ok", False):
                from sglang.kernels.ops.gemm.hc_mix_splitk import permute_pad_up_weight

                if hc_module._mix_up_weight_padded is None:
                    hc_module._mix_up_weight_padded = permute_pad_up_weight(
                        hc_module.input_mix_weight_up.weight, hc_module.hc_count
                    )
                self._hc_mix_up[hc_prefix] = hc_module
                self.consumers.append(ConsumerSnapshot(lambda mod=hc_module: (mod._mix_up_weight_padded,)))
        return binding

    def finish(self):
        super().finish()
        if self._hc_mix_up:
            from sglang.kernels.ops.gemm.hc_mix_splitk import permute_pad_up_weight

            for hc_prefix, hc_module in self._hc_mix_up.items():
                hc_count = hc_module.hc_count
                self.derived.append(
                    ComputedImage(
                        f"{hc_prefix}._mix_up_weight_padded",
                        (hc_module.input_mix_weight_up.weight,),
                        (hc_module._mix_up_weight_padded,),
                        lambda w, hc=hc_count, fn=permute_pad_up_weight: (fn(w, hc),),
                    )
                )
