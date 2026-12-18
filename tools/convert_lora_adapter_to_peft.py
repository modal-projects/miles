"""Write a 2D-per-expert bf16 PEFT adapter from a miles adapter dir, training or sampler (CPU only)."""

import argparse
import json
from pathlib import Path

from miles.backends.training_utils.checkpoint.adapter.adapter_exports import (
    portable_factors,
    write_streaming_peft_adapter,
)
from miles.backends.training_utils.checkpoint.adapter.readers import open_export_factors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    parser.add_argument("--hf-config", type=Path, required=True, help="the base model's config.json")
    parser.add_argument(
        "--lora-dropout", type=float, help="the training run's dropout; required when src holds no export of its own"
    )
    parser.add_argument("--base-model-name-or-path", help="base identifier to record in the public PEFT config")
    parser.add_argument("--revision", help="base revision to record in the PEFT config")
    parser.add_argument(
        "--adapter-parametrization", type=Path, help="trusted metadata for a compact sampler missing its sidecar"
    )
    args = parser.parse_args()
    hf_config = json.loads(args.hf_config.read_text())
    with open_export_factors(
        args.src, hf_config, scratch_parent=args.dst.parent, parametrization_file=args.adapter_parametrization
    ) as source:
        run, targets, factors, config = source
        dropout = config.get("lora_dropout", args.lora_dropout)
        assert dropout is not None, f"{args.src} records no lora_dropout; pass --lora-dropout"
        write_streaming_peft_adapter(
            args.dst,
            portable_factors(factors, run, targets, hf_config),
            run,
            lora_dropout=dropout,
            base_model_name_or_path=args.base_model_name_or_path,
            revision=args.revision,
        )


if __name__ == "__main__":
    main()
