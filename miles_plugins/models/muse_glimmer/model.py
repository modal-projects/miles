"""Text-only Megatron Core GPTModel for Muse Glimmer."""

from __future__ import annotations

import torch
from megatron.core.models.gpt.gpt_model import GPTModel

from miles_plugins.models.muse_glimmer.spec import MuseGlimmerRMSNorm, get_muse_glimmer_spec


class MuseGlimmerGPTModel(GPTModel):
    """Dense text decoder matching Muse Glimmer's embedding norm and output logit scaling/softcap."""

    def __init__(
        self,
        config,
        *,
        pg_collection,
        vocab_size: int | None = None,
        pre_process: bool = True,
        post_process: bool = True,
        vp_stage: int | None = None,
    ):
        if pg_collection is None:
            raise ValueError("Muse Glimmer model requires explicit process groups")
        glimmer = config.glimmer
        super().__init__(
            config=config,
            transformer_layer_spec=get_muse_glimmer_spec(config, pp_rank=pg_collection.pp.rank(), vp_stage=vp_stage),
            vocab_size=glimmer.vocab_size if vocab_size is None else vocab_size,
            max_sequence_length=glimmer.max_position_embeddings,
            pre_process=pre_process,
            post_process=post_process,
            vp_stage=vp_stage,
            parallel_output=pg_collection.tp.size() > 1,
            share_embeddings_and_output_weights=glimmer.tie_word_embeddings,
            position_embedding_type="rope" if glimmer.use_rope else "none",
            rotary_base=glimmer.rope_theta,
            pg_collection=pg_collection,
        )
        self.embedding_norm = MuseGlimmerRMSNorm(
            glimmer.hidden_size,
            eps=glimmer.rms_norm_eps,
            has_weight=False,
            zero_centered=False,
        )

    def _preprocess(self, input_ids, position_ids, decoder_input=None, **kwargs):
        uses_token_embeddings = decoder_input is None
        preproc_output = list(super()._preprocess(input_ids, position_ids, decoder_input, **kwargs))
        hidden_states = preproc_output[0]
        glimmer = self.config.glimmer
        if hidden_states is not None and uses_token_embeddings and glimmer.normalize_tok_embeddings:
            preproc_output[0] = self.embedding_norm(hidden_states)
        if (
            glimmer.use_rope
            and position_ids is not None
            and kwargs.get("packed_seq_params") is None
            and self.config.context_parallel_size == 1
        ):
            positions = position_ids[0]
            preproc_output[1] = self.rotary_pos_emb.get_emb(int(positions.max()) + 1)[positions]
        return tuple(preproc_output)

    def _compute_language_model_output(
        self,
        *,
        hidden_states,
        output_layer,
        output_weight,
        labels,
        compute_language_model_loss,
        runtime_gather_output,
        **kwargs,
    ):
        glimmer = self.config.glimmer
        logits, _ = output_layer(
            hidden_states,
            weight=output_weight,
            runtime_gather_output=False if labels is not None else runtime_gather_output,
        )
        logits = logits.float() * glimmer.output_multiplier
        if glimmer.final_logit_softcapping:
            softcap = glimmer.final_logit_softcapping
            logits = softcap * torch.tanh(logits / softcap)
        if labels is not None:
            return compute_language_model_loss(labels, logits)
        return logits.transpose(0, 1).contiguous()

    def forward(
        self,
        input_ids,
        position_ids=None,
        attention_mask=None,
        decoder_input=None,
        labels=None,
        # Miles passes this hint; Muse Glimmer's logit scaling and softcap always run in FP32.
        fp32_output=True,
        **kwargs,
    ):
        del fp32_output
        if any(
            kwargs.get(name) is not None
            for name in (
                "inference_context",
                "inference_params",
                "sequence_len_offset",
                "output_processor",
            )
        ):
            raise ValueError("Muse Glimmer model supports full sequences without KV cache or custom output_processor")
        kwargs.pop("output_processor", None)
        if kwargs.get("runtime_gather_output") is None:
            kwargs["runtime_gather_output"] = False
        return super().forward(
            input_ids,
            position_ids,
            attention_mask,
            decoder_input,
            labels,
            output_processor=self._compute_language_model_output,
            **kwargs,
        )
