"""Merge a compact or PEFT LoRA adapter into a new block-FP8 Hugging Face snapshot."""

import argparse
from pathlib import Path

from miles.backends.training_utils.checkpoint.adapter.block_fp8 import RECIPES
from miles.backends.training_utils.checkpoint.adapter.merged_export import merge_lora_adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "adapter", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--recipe", choices=RECIPES, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument(
        "--adapter-parametrization", type=Path, help="trusted metadata for a sampler missing its sidecar"
    )
    parser.add_argument(
        "--base-manifest-sha256",
        help=(
            "expected SHA-256 of the optional base .weights-manifest.json "
            '(JSON object with "commit" and "files": {relpath: {"size": int, "sha256": hex}})'
        ),
    )
    parser.add_argument("--base-revision", help="expected commit of the base snapshot")
    args = parser.parse_args()
    merge_lora_adapter(
        args.base,
        args.adapter,
        args.output,
        recipe=args.recipe,
        device=args.device,
        parametrization_file=args.adapter_parametrization,
        base_manifest_sha256=args.base_manifest_sha256,
        base_revision=args.base_revision,
    )


if __name__ == "__main__":
    main()
