---
title: Inkling-2-Mini
description: Fixed-pass Mini with attention and unembedding adapter slots.
---

Inkling-2-Mini reuses the Megatron Inkling2 attention, experts, and native adapter
schema. The `inkling2-mini` model definition reads the released checkpoint's loop
configuration. Each pass visits the same core layers and adapters; cross-pass
messages remain in the training graph. Variable-pass checkpoints are rejected.

Select attention and unembedding targets with `--target-modules attn,unembed`
and keep experts frozen for multi-LoRA. TP, CP, PP, and expert TP must be one;
training and sampling use separate GPUs. The SGLang sampler must support Mini's
looped decoder and attention/unembedding LoRA (sgl-project/sglang#53710).

This ports the loop and message-gate semantics from radixark/miles#4981 into the
existing Megatron backend. It does not add the upstream TorchTitan backend or
its full-parameter recipe.
