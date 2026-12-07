from model_args_utils import load_sibling_model_args


def model_args() -> str:
    return load_sibling_model_args(
        __file__,
        "inkling2",
        num_layers=24,
        num_experts=128,
        hidden_size=2304,
        intermediate_size=1152,
        num_attention_heads=24,
    )
