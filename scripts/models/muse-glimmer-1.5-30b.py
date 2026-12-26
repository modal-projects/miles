"""52-layer dense Muse-Glimmer-1.5-30B text decoder; the launcher supplies parallelism and attention backend."""


def model_args(num_layers: int = 52, **kwargs) -> str:
    # 3:1 sliding(2048)+RoPE : full+NoPE pattern repeated across the 52-layer decoder.
    no_rope_freq = "[" + ",".join(str(int((layer + 1) % 4 == 0)) for layer in range(num_layers)) + "]"
    window_attn_skip_freq = "[" + ",".join(str(int((layer + 1) % 4 != 0)) for layer in range(num_layers)) + "]"
    return (
        "--custom-model-provider-path miles_plugins.models.muse_glimmer.muse_glimmer_model_provider "
        "--megatron-to-hf-mode raw "
        f"--num-layers {num_layers} --hidden-size 6656 --ffn-hidden-size 19968 "
        "--num-attention-heads 32 --num-query-groups 2 --kv-channels 128 "
        "--group-query-attention --qk-layernorm --attention-output-gate "
        "--normalization RMSNorm --norm-epsilon 1e-5 --disable-bias-linear --swiglu "
        "--vocab-size 202048 --make-vocab-size-divisible-by 1 --untie-embeddings-and-output-weights "
        "--position-embedding-type rope --rotary-base 500000 --rotary-percent 1.0 "
        f"--no-rope-freq {no_rope_freq} "
        f"--window-size 2047,0 --window-attn-skip-freq {window_attn_skip_freq} "
        "--post-self-attn-layernorm --post-mlp-layernorm "
        "--attention-dropout 0 --hidden-dropout 0 --attention-softmax-in-fp32"
    )
