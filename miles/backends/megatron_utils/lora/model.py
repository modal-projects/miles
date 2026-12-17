"""Multi-LoRA slot operations extending the shared Megatron model execution."""

from argparse import Namespace
from collections.abc import Sequence
from contextlib import nullcontext
from types import SimpleNamespace

from megatron.core.distributed import DistributedDataParallel as DDP

from miles.backends.megatron_utils._frontier_phase_profiler import (
    FrontierStepPhaseTracker,
    get_active_tracker,
    get_frontier_signal_probe,
    get_multi_lora_slot_recorder,
    maybe_emit_frontier_adapter_artifacts,
    maybe_load_frontier_init_adapter,
)
from miles.backends.megatron_utils.initialize import is_first_replica_megatron_main_rank
from miles.backends.megatron_utils.lora.bridge_adapter_slots import BridgeAdapterSlots
from miles.backends.megatron_utils.lora.optimizer import SlotOptimizer, accumulate_gradients, step_slot_optimizers
from miles.backends.megatron_utils.model import run_forward_backward_pass, setup_train_iteration_config
from miles.backends.training_utils.data.rollout import get_data_iterator
from miles.backends.training_utils.metrics.log_utils import aggregate_train_losses
from miles.backends.training_utils.parallel import get_parallel_state
from miles.utils.dumper_utils import DumperMegatronUtil, DumperPhase
from miles.utils.types import RolloutBatch

_LAST_MULTI_LORA_MODEL: Sequence[DDP] | None = None
_MULTI_LORA_OPTIM_STEP_COUNT = 0


def run_forward_backward(
    args: Namespace,
    batch_id: int,
    model: Sequence[DDP],
    adapter_slots: BridgeAdapterSlots,
    rollout_data: RolloutBatch,
    *,
    forward_only: bool = False,
) -> dict:
    data_iterator, num_microbatches = get_data_iterator(args, model, rollout_data)
    assert len(num_microbatches) == 1, "a work unit is a single forward/backward pass"

    for iterator in data_iterator:
        iterator.reset()
    for model_chunk in model:
        model_chunk.train()
    # disable_optimizer: bf16 loss scaling is the identity, so the pass needs no optimizer
    setup_train_iteration_config(args, model, None, disable_optimizer=True)

    global _LAST_MULTI_LORA_MODEL
    if not forward_only:
        _LAST_MULTI_LORA_MODEL = model
        if _MULTI_LORA_OPTIM_STEP_COUNT == 0:
            maybe_emit_frontier_adapter_artifacts(model, force=True)
    signal_probe = get_frontier_signal_probe()
    if signal_probe is not None and not forward_only and _MULTI_LORA_OPTIM_STEP_COUNT == 0:
        signal_probe.on_train_step_start(0, 0, model)

    dumper_phase_util = DumperMegatronUtil(args, model, DumperPhase.FWD_BWD, rollout_id=batch_id)
    phase_tracker = FrontierStepPhaseTracker(batch_id, 0, num_microbatches[0]) if not forward_only else None
    if phase_tracker is not None:
        phase_tracker.start()
    try:
        with nullcontext() if forward_only else accumulate_gradients(model):
            losses_reduced = run_forward_backward_pass(
                args,
                dumper_phase_util,
                data_iterator,
                model,
                num_microbatches[0],
                num_rollouts=None,
                forward_only=forward_only,
                adapter_slots=adapter_slots,
            )
    except BaseException:
        if phase_tracker is not None:
            phase_tracker.finish(should_log=False)
        raise
    if phase_tracker is not None:
        phase_tracker.on_fwd_bwd_end()
    per_datum_outputs = [output for microbatch in losses_reduced for output in microbatch["per_datum"]]
    dumper_phase_util.finalize(model)

    if signal_probe is not None and not forward_only and _MULTI_LORA_OPTIM_STEP_COUNT == 0 and per_datum_outputs:
        raw_sids = rollout_data.get("sample_indices")
        raw_masks = rollout_data.get("loss_masks")
        aligned_masks = None
        if raw_sids is not None and raw_masks is not None and len(raw_sids) == len(raw_masks):
            mask_by_sid = {int(sid): mask for sid, mask in zip(raw_sids, raw_masks, strict=True)}
            aligned_masks = [mask_by_sid.get(int(o["sample_index"])) for o in per_datum_outputs]
        signal_probe.on_forward_only_end(
            {"log_probs": [o["logprobs"] for o in per_datum_outputs]},
            store_prefix="",
            sample_indices=[o["sample_index"] for o in per_datum_outputs],
            loss_masks=aligned_masks,
        )

    if get_parallel_state().is_pp_last_stage:
        return {"metrics": aggregate_train_losses(losses_reduced, None), "per_datum": per_datum_outputs}
    return {"metrics": {}, "per_datum": per_datum_outputs}


def optim_step(
    slot_optimizers: dict[int, SlotOptimizer],
    adam_params_by_slot: dict[int, dict],
) -> dict[int, dict]:
    global _MULTI_LORA_OPTIM_STEP_COUNT
    stepped = {slot: slot_optimizers[slot] for slot in adam_params_by_slot}
    phase_tracker = get_active_tracker()
    signal_probe = get_frontier_signal_probe()
    slot_recorder = get_multi_lora_slot_recorder()
    step_idx = _MULTI_LORA_OPTIM_STEP_COUNT

    before_hook = None
    after_hook = None
    if signal_probe is not None or slot_recorder is not None:
        combined_opt_holder: list[SimpleNamespace | None] = [None]

        def _before_step(slots: list[int], opts: dict[int, SlotOptimizer]) -> None:
            if slot_recorder is not None:
                slot_recorder.capture_before_step(step_idx, _LAST_MULTI_LORA_MODEL, slots, opts)
            if signal_probe is not None and _LAST_MULTI_LORA_MODEL is not None:
                combined_opt = SimpleNamespace(
                    chained_optimizers=[child for slot in slots for child in opts[slot].chained_optimizers]
                )
                combined_opt_holder[0] = combined_opt
                signal_probe.on_before_optim_step(step_idx, 0, _LAST_MULTI_LORA_MODEL, combined_opt)

        def _after_step(
            slots: list[int], opts: dict[int, SlotOptimizer], outcomes: dict[int, dict]
        ) -> None:
            del slots, opts
            if slot_recorder is not None:
                slot_recorder.record_after_step(step_idx, outcomes)
            if signal_probe is not None and combined_opt_holder[0] is not None:
                signal_probe.on_after_optim_step(step_idx, 0, combined_opt_holder[0])

        before_hook = _before_step
        after_hook = _after_step

    if phase_tracker is not None:
        phase_tracker.on_optim_start()
    try:
        outcomes = step_slot_optimizers(
            stepped,
            adam_params_by_slot,
            before_step_hook=before_hook,
            after_step_hook=after_hook,
        )
    except BaseException:
        if phase_tracker is not None:
            phase_tracker.finish(should_log=False)
        raise
    _MULTI_LORA_OPTIM_STEP_COUNT += 1
    if phase_tracker is not None:
        phase_tracker.on_optim_end()
        phase_tracker.finish(
            should_log=is_first_replica_megatron_main_rank(),
            extra_payload={"slot_grad_norms": {str(s): outcomes[s] for s in sorted(outcomes)}},
        )
    return outcomes


def load_slot(
    args: Namespace, model: Sequence[DDP], adapter_slots: BridgeAdapterSlots, slot: int, rank: int, alpha: float
) -> SlotOptimizer:
    # the gateway takes no per-adapter seed
    adapter_slots.init(slot, rank, alpha, seed=None)
    # Load opt-in canonical init weights BEFORE SlotOptimizer copies BF16 params to FP32 masters.
    maybe_load_frontier_init_adapter(model, slots=[slot])
    slot_optimizer = SlotOptimizer(args, model, slot, adapter_slots.slot_parameters(slot))
    slot_optimizer.zero_grads()
    maybe_emit_frontier_adapter_artifacts(model, force=False)
    return slot_optimizer


def unload_slot(adapter_slots: BridgeAdapterSlots, slot_optimizer: SlotOptimizer) -> None:
    """The caller drops the instance afterwards; its state dies with it."""
    adapter_slots.clear(slot_optimizer.slot)
    slot_optimizer.zero_grads()
