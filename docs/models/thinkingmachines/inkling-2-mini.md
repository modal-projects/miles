---
title: Inkling-2-Mini
description: Fixed-pass Mini with attention and unembedding adapter slots.
---

Inkling-2-Mini reuses the Megatron Inkling2 attention, experts, and native adapter
schema. The `inkling2-mini` model definition reads the released checkpoint's loop
configuration. Each pass visits the same core layers and adapters; cross-pass
messages remain in the training graph. Variable-pass checkpoints are rejected.

Select attention and unembedding targets with `--target-modules attn,unembed`
and keep experts frozen for multi-LoRA. TP, PP, and expert TP must be one;
CP defaults to one and can use the packed layout described below. Training and
sampling use separate GPUs. The SGLang sampler must support Mini's
looped decoder and attention/unembedding LoRA (sgl-project/sglang#53710).

This ports the loop and message-gate semantics from radixark/miles#4981 into the
existing Megatron backend. It does not add the upstream TorchTitan backend or
its full-parameter recipe.

## Context parallelism

The Megatron Mini backend supports packed THD context shards with TP=1. It uses
Miles' existing zigzag token packing and context-parallel process group. Attention
keeps queries local and gathers projected keys and values; causal short
convolutions gather projected features so their history crosses shard boundaries.
Packed-sequence boundaries still reset convolution history and block attention.

Each rank keeps the full frozen model and its local token activations and logits.
Context parallelism reduces the per-rank sequence memory while adding feature
communication. Adapter projections run on local tokens, preserving per-slot
routing. The CP path uses PyTorch's hardware-default attention tiles to avoid
benchmarking many full-length backward kernels at startup. Small retains its
CP=1 requirement.
