"""Configuration contracts for score centering (arXiv:2609.20807)."""

import math
import os
from argparse import Namespace
from typing import TYPE_CHECKING

from miles.utils.rollout_topk_logprobs import requests_support_logprobs, validate_rollout_topk_logprobs_sampling

if TYPE_CHECKING:
    from miles.backends.sglang_utils.sglang_config import SglangConfig


def validate_score_centering_args(args: Namespace, *, sglang: "SglangConfig") -> None:
    if args.loss_type != "score_centering":
        return
    if args.rollout_top_logprobs_num <= 0:
        raise ValueError("Score centering requires a positive --rollout-top-logprobs-num")
    if not math.isfinite(args.score_centering_tis_clip) or args.score_centering_tis_clip <= 0:
        raise ValueError("--score-centering-tis-clip must be finite and positive")
    low, high = args.score_centering_mis_low, args.score_centering_mis_high
    if not (math.isfinite(low) and math.isfinite(high) and 0 < low <= high):
        raise ValueError("Score-centering MIS bounds must be finite with 0 < low <= high")
    kl_coef = args.score_centering_kl_coef
    if not math.isfinite(kl_coef) or kl_coef < 0:
        raise ValueError("--score-centering-kl-coef must be finite and non-negative")
    if args.score_centering_kl_age_decay != "none":
        if kl_coef == 0:
            raise ValueError("--score-centering-kl-age-decay scales --score-centering-kl-coef, which is 0")
        # A token's age is taken against the trainer's version when its batch is drained, which is the version
        # that trains the batch only if the batch is one optimizer step and the weights update after every step.
        one_step = args.num_steps_per_rollout in (None, 1) and (
            args.use_dynamic_global_batch_size
            or args.global_batch_size == args.rollout_batch_size * args.n_samples_per_prompt
        )
        if not one_step or args.update_weights_interval != 1:
            raise ValueError(
                "--score-centering-kl-age-decay requires one optimizer step per rollout and "
                "--update-weights-interval 1: token ages are taken against the trainer's version when the batch "
                "is drained"
            )
        if args.train_backend != "megatron":
            raise ValueError("--score-centering-kl-age-decay is only wired into the Megatron backend's batches")
    if kl_coef > 0 and not requests_support_logprobs(args):
        raise ValueError(
            "--score-centering-kl-coef requires --rollout-sampling-logprobs-mode support with "
            "--rollout-top-logprobs-num set: the KL is exact only when the recorded candidates are the whole "
            "sampling support"
        )
    validate_rollout_topk_logprobs_sampling(
        {"top_k": args.rollout_top_k},
        temperature=args.rollout_temperature,
        candidate_count=args.rollout_top_logprobs_num,
    )
    if args.advantage_estimator != "grpo":
        raise ValueError("Score centering currently supports --advantage-estimator grpo (group-centered rewards)")
    incompatible = {
        "use_tis": "use --score-centering-is instead",
        "custom_tis_function_path": "only the built-in score-centering TIS/MIS weights are supported",
        "use_opsm": "sequence masking changes the score-centering estimator",
        "true_on_policy_mode": "score centering uses float32 probability arithmetic",
        "recompute_logprobs_via_prefill": "sampler probabilities must be recorded at generation time",
        "custom_pg_loss_reducer_function_path": "use the standard token/sample reducer",
        "multi_lora": "per-sample Tinker losses bypass the score-centering loss",
        "use_opd": "distillation composition is not supported",
        "custom_convert_samples_to_train_data_path": "custom converters skip rollout top-k logprobs validation",
    }
    for option, reason in incompatible.items():
        if getattr(
            args, option
        ):  # config-access-exempt: option is selected from the required compatibility field names
            raise ValueError(f"Score centering is incompatible with --{option.replace('_', '-')}: {reason}")
    for settings in sglang.generating_engine_args():
        _validate_speculation(
            settings["speculative_algorithm"],
            settings["speculative_accept_threshold_single"],
            settings["speculative_accept_threshold_acc"],
        )
    if os.environ.get("SGLANG_RETURN_ORIGINAL_LOGPROB", "").lower() in ("1", "true"):
        raise ValueError("Score centering requires SGLANG_RETURN_ORIGINAL_LOGPROB=0 on rollout servers")


def _validate_speculation(speculative: str | None, single: float, acc: float) -> None:
    # FIXME: speculative decoding should not be refused; lift this once SGLang returns EAGLE's sampling support.
    if speculative and speculative.upper() != "DFLASH":
        raise ValueError(
            f"Score centering is incompatible with --sglang-speculative-algorithm {speculative}: "
            "only DFLASH's candidate log-probs are verified"
        )
    if speculative and (single != 1.0 or acc != 1.0):
        raise ValueError(
            "Score centering with DFLASH requires --sglang-speculative-accept-threshold-single and "
            "--sglang-speculative-accept-threshold-acc of 1.0: lower thresholds accept draft tokens the target would not sample"
        )
