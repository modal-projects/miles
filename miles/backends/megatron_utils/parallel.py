import functools
import logging
from argparse import Namespace
from collections.abc import Sequence
from dataclasses import dataclass, field

import torch
from megatron.core import mpu
from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.identity_op import IdentityOp
from megatron.core.transformer.transformer_layer import TransformerLayer
from megatron.core.utils import get_model_config
from megatron.training.global_vars import get_args

from miles.utils.ft_utils.process_group_utils import GroupInfo

from ..training_utils.parallel import ParallelState, get_parallel_state

logger = logging.getLogger(__name__)


def create_megatron_parallel_state(
    indep_dp: GroupInfo,
) -> ParallelState:
    vpp_size, microbatch_group_size_per_vp_stage = _compute_vpp_fields()
    args = get_args()
    tp_dp_cp_group = mpu.get_tensor_and_data_parallel_group(with_context_parallel=True)

    def _create_intra_dp(with_context_parallel: bool):
        group = mpu.get_data_parallel_group(with_context_parallel=with_context_parallel)
        gloo_group = mpu.get_data_parallel_group_gloo(
            with_context_parallel=with_context_parallel, check_initialized=False
        )
        return GroupInfo(
            rank=mpu.get_data_parallel_rank(with_context_parallel=with_context_parallel),
            size=mpu.get_data_parallel_world_size(with_context_parallel=with_context_parallel),
            group=group,
            gloo_group=gloo_group if gloo_group is not None else group,
        )

    return ParallelState(
        intra_dp=_create_intra_dp(with_context_parallel=False),
        intra_dp_cp=_create_intra_dp(with_context_parallel=True),
        cp=GroupInfo(
            rank=mpu.get_context_parallel_rank(),
            size=mpu.get_context_parallel_world_size(),
            group=mpu.get_context_parallel_group(),
        ),
        cp_comm_type=args.cp_comm_type,
        tp=GroupInfo(
            rank=mpu.get_tensor_model_parallel_rank(),
            size=mpu.get_tensor_model_parallel_world_size(),
            group=mpu.get_tensor_model_parallel_group(),
        ),
        pp=GroupInfo(
            rank=mpu.get_pipeline_model_parallel_rank(),
            size=mpu.get_pipeline_model_parallel_world_size(),
            group=mpu.get_pipeline_model_parallel_group(),
        ),
        ep=GroupInfo(
            rank=mpu.get_expert_model_parallel_rank(),
            size=mpu.get_expert_model_parallel_world_size(),
            group=mpu.get_expert_model_parallel_group(),
        ),
        etp=GroupInfo(
            rank=mpu.get_expert_tensor_parallel_rank(),
            size=mpu.get_expert_tensor_parallel_world_size(),
            group=mpu.get_expert_tensor_parallel_group(),
        ),
        edp=GroupInfo(
            rank=mpu.get_expert_data_parallel_rank(),
            size=mpu.get_expert_data_parallel_world_size(),
            group=mpu.get_expert_data_parallel_group(),
        ),
        tp_dp_cp=GroupInfo(
            rank=torch.distributed.get_rank(tp_dp_cp_group),
            size=torch.distributed.get_world_size(tp_dp_cp_group),
            group=tp_dp_cp_group,
        ),
        indep_dp=indep_dp,
        is_pp_last_stage=mpu.is_pipeline_last_stage(),
        vpp_size=vpp_size,
        microbatch_group_size_per_vp_stage=microbatch_group_size_per_vp_stage,
    )


def _compute_vpp_fields() -> tuple[int, int | None]:
    vpp_size_value = mpu.get_virtual_pipeline_model_parallel_world_size()
    if vpp_size_value is None or vpp_size_value <= 1:
        return 1, None

    args = get_args()
    group_size = vars(args).get("microbatch_group_size_per_vp_stage")
    return vpp_size_value, (group_size if group_size is not None else args.pipeline_model_parallel_size)


def verify_megatron_parallel_state(
    model: torch.nn.Module | Sequence[torch.nn.Module],
) -> None:
    """Verify that ParallelState fields match what the model config produces."""
    parallel_state = get_parallel_state()
    vpp_size_value = mpu.get_virtual_pipeline_model_parallel_world_size()
    if vpp_size_value is not None and vpp_size_value > 1:
        model_to_check = model[0] if isinstance(model, Sequence) else model
        config = get_model_config(model_to_check)
        expected = config.microbatch_group_size_per_vp_stage
        actual = parallel_state.microbatch_group_size_per_vp_stage
        assert (
            actual == expected
        ), f"microbatch_group_size_per_vp_stage mismatch: ParallelState has {actual}, model config has {expected}"


def _has_mcore_cp_layout_conversion() -> bool:
    try:
        from megatron.core.context_parallel.module import finalize_packed_seq_params, prepare_module_cp_input
    except ImportError:
        return False
    return finalize_packed_seq_params is not None and prepare_module_cp_input is not None


def _wrap_full_attn_for_zigzag_multi_lora(attention: torch.nn.Module) -> None:
    """Switch any Multi-LoRA adapters inside ``attention`` to zigzag slot counts during #9599 CP conversion."""
    if getattr(
        attention, "_miles_zigzag_multi_lora_wrapped", False
    ):  # config-access-exempt: idempotency marker attached by verify_allgather_cp_support
        return
    from miles.backends.megatron_utils.lora.native.modules.linear import NativeMultiLoRAAdapter

    adapters = [module for module in attention.modules() if isinstance(module, NativeMultiLoRAAdapter)]
    if not adapters:
        return

    original_forward = attention.forward

    @functools.wraps(original_forward)
    def forward(*args, **kwargs):
        packed_seq_params = kwargs.get("packed_seq_params")
        zigzag_counts = getattr(
            packed_seq_params, "zigzag_adapter_token_counts", None
        )  # config-access-exempt: attached to #9599 zigzag CPLayoutViews leaf for Multi-LoRA
        if zigzag_counts is None:
            return original_forward(*args, **kwargs)
        prev_counts = [adapter.token_counts_by_slot for adapter in adapters]
        for adapter in adapters:
            adapter.token_counts_by_slot = zigzag_counts
        try:
            return original_forward(*args, **kwargs)
        finally:
            for adapter, prev in zip(adapters, prev_counts, strict=True):
                adapter.token_counts_by_slot = prev

    attention.forward = forward
    attention._miles_zigzag_multi_lora_wrapped = True


def _is_layer_eligible_for_cp_layout_conversion(layer: TransformerLayer) -> tuple[bool, str]:
    config = layer.config
    sp = getattr(config, "sequence_parallel", False)  # config-access-exempt: minimal test configs may omit SP fields
    tp = getattr(
        config, "tensor_model_parallel_size", 1
    )  # config-access-exempt: minimal test configs may omit TP fields
    if sp and tp > 1 and tp % 2 != 0:
        return False, f"sequence_parallel with odd TP={tp}"
    cuda_graph_impl = getattr(
        config, "cuda_graph_impl", "none"
    )  # config-access-exempt: minimal test configs may omit cuda_graph_impl
    if cuda_graph_impl != "none":
        return False, f"cuda_graph_impl={cuda_graph_impl!r}"
    cross_attention = getattr(
        layer, "cross_attention", None
    )  # config-access-exempt: minimal test layers may omit cross_attention
    if cross_attention is not None and not isinstance(cross_attention, IdentityOp):
        return False, "cross_attention is present"
    attn_layout = getattr(
        layer.self_attention, "cp_input_layout", None
    ) or getattr(  # config-access-exempt: optional consumer CP layout
        config, "attention_cp_layout", "zigzag"
    )  # config-access-exempt: minimal test configs may omit attention_cp_layout
    if attn_layout != "zigzag":
        return False, f"attention_cp_layout={attn_layout!r}"
    return True, ""


def model_needs_cp_layout_views(model: torch.nn.Module | Sequence[torch.nn.Module]) -> bool:
    """Whether ``verify_allgather_cp_support`` enabled MCore #9599 ``CPLayoutViews`` conversion on ``model``."""
    chunks = model if isinstance(model, Sequence) else (model,)
    return any(
        getattr(
            chunk, "_allgather_cp_needs_layout_views", False
        )  # config-access-exempt: runtime flag attached by verify_allgather_cp_support
        for chunk in chunks
    )


def verify_allgather_cp_support(
    model: Sequence[torch.nn.Module],
    *,
    allgather_cp: bool,
    allow_cp_layout_conversion: bool = False,
) -> bool:
    """Reject ``--allgather-cp`` unless every context-parallel attention layer reads its token layout,
    or MCore #9599 full-attention CP conversion is explicitly active on a hybrid model.

    ``--allgather-cp`` gives each CP rank one contiguous slice of the token stream, while stock
    Megatron attention and RoPE assume the zigzag split and silently compute wrong results on it.
    Attention modules that read the contiguous layout opt in with ``supports_allgather_cp = True``.
    When ``allow_cp_layout_conversion=True`` and the model is a hybrid mixing contiguous layers
    (e.g. Qwen3.5/3.6 GDN) with zigzag full-attention layers, MCore #9599 converts only around the
    full-attention layers via producer-built ``CPLayoutViews``.

    Returns True iff MCore #9599 ``CPLayoutViews`` conversion was activated on ``model``.
    """
    if not allgather_cp:
        return False
    contiguous_layers: list[tuple[int, str, TransformerLayer]] = []
    zigzag_layers: list[tuple[int, str, TransformerLayer]] = []
    for chunk_index, chunk in enumerate(model):
        for name, layer in chunk.named_modules():
            # Layers outside the CP split (e.g. a vision tower with its own CP size of 1) never see it.
            if not isinstance(layer, TransformerLayer) or layer.config.context_parallel_size == 1:
                continue
            attention = layer.self_attention
            if isinstance(attention, IdentityOp):
                continue
            if getattr(  # config-access-exempt: only attention modules that read the layout define it
                attention, "supports_allgather_cp", False
            ):
                contiguous_layers.append((chunk_index, name, layer))
            else:
                zigzag_layers.append((chunk_index, name, layer))

    if not zigzag_layers:
        for _chunk_index, _name, layer in contiguous_layers:
            if getattr(
                layer.self_attention, "cp_input_layout", None
            ) is None:  # config-access-exempt: optional MCore #9599 consumer CP layout
                layer.self_attention.cp_input_layout = "contiguous"
        return False

    can_convert = allow_cp_layout_conversion and bool(contiguous_layers) and _has_mcore_cp_layout_conversion()
    if can_convert:
        ineligible = [
            (chunk_index, name, type(layer.self_attention).__name__, reason)
            for chunk_index, name, layer in zigzag_layers
            for ok, reason in (_is_layer_eligible_for_cp_layout_conversion(layer),)
            if not ok
        ]
        if not ineligible:
            for _chunk_index, _name, layer in contiguous_layers:
                layer.cp_boundary_layout = "contiguous"
                if getattr(
                    layer.self_attention, "cp_input_layout", None
                ) is None:  # config-access-exempt: optional MCore #9599 consumer CP layout
                    layer.self_attention.cp_input_layout = "contiguous"
            for _chunk_index, _name, layer in zigzag_layers:
                layer.cp_boundary_layout = "contiguous"
                _wrap_full_attn_for_zigzag_multi_lora(layer.self_attention)
            for chunk in model:
                chunk._allgather_cp_needs_layout_views = True
            logger.info(
                "[cp] Enabled MCore #9599 contiguous-boundary CP conversion: %d contiguous layers stay "
                "contiguous, %d full-attention layers convert via CPLayoutViews",
                len(contiguous_layers),
                len(zigzag_layers),
            )
            return True
        chunk_index, name, attn_name, reason = ineligible[0]
        raise ValueError(
            f"--allgather-cp gives each CP rank a contiguous slice of the sequence, and MCore #9599 "
            f"full-attention CP conversion cannot run on model chunk {chunk_index} layer {name} ({attn_name}): "
            f"{reason}. Remove --allgather-cp to use zigzag context parallelism."
        )

    chunk_index, name, layer = zigzag_layers[0]
    raise ValueError(
        f"--allgather-cp gives each CP rank a contiguous slice of the sequence, but "
        f"model chunk {chunk_index} layer {name} uses {type(layer.self_attention).__name__}, which assumes "
        "the zigzag CP split. Remove --allgather-cp to use zigzag context parallelism."
    )


@dataclass
class PackedSeqParamsWithHostCuSeqlens(PackedSeqParams):
    """``PackedSeqParams`` plus the host copy of ``cu_seqlens_q`` and optional Multi-LoRA host metadata."""

    cu_seqlens_host: tuple[int, ...] = field(kw_only=True)
    adapter_slots_host: tuple[int, ...] | None = field(default=None, kw_only=True)
    n_adapters: int | None = field(default=None, kw_only=True)


def _attach_mcore_cp_layout_views(
    packed_seq_params: PackedSeqParamsWithHostCuSeqlens,
    *,
    args: Namespace,
    cp_group,
    tp_group,
    tp_cp_group,
    sequence_parallel: bool,
) -> PackedSeqParamsWithHostCuSeqlens:
    from megatron.core.context_parallel.module import finalize_packed_seq_params

    from miles_plugins.models.cp_utils import zigzag_adapter_token_counts

    finalized = finalize_packed_seq_params(
        packed_seq_params,
        cp_group=cp_group,
        tp_group=tp_group,
        tp_cp_group=tp_cp_group,
        sequence_parallel=sequence_parallel,
        needs_layout_conversion=True,
    )
    packed_seq_params.cp_partition_mode = finalized.cp_partition_mode
    packed_seq_params.cp_layout_views = finalized.cp_layout_views
    packed_seq_params.pad_between_seqs = finalized.pad_between_seqs
    views = finalized.cp_layout_views
    if (
        views is not None
        and packed_seq_params.adapter_slots_host is not None
        and packed_seq_params.n_adapters is not None
    ):
        cp_size = torch.distributed.get_world_size(cp_group)
        cu_padded = (
            views.zigzag.cu_seqlens_q_padded
            if views.zigzag.cu_seqlens_q_padded is not None
            else views.zigzag.cu_seqlens_q
        )
        views.zigzag.zigzag_adapter_token_counts = zigzag_adapter_token_counts(
            cu_padded,
            packed_seq_params.adapter_slots_host,
            packed_seq_params.n_adapters,
            cp_size=cp_size,
            local_len=views.plan.zigzag_local_token_count,
        )
    return packed_seq_params


def get_packed_seq_params(
    batch: dict[str, torch.Tensor],
    args: Namespace,
    *,
    needs_cp_layout_views: bool = False,
) -> PackedSeqParams:
    if args.qkv_format == "thd":
        allgather_cp = bool(
            getattr(args, "allgather_cp", False)
        )  # config-access-exempt: minimal test Namespaces may omit allgather_cp
        packed_seq_params = PackedSeqParamsWithHostCuSeqlens(
            cu_seqlens_q=batch["cu_seqlens"],
            cu_seqlens_kv=batch["cu_seqlens"],
            max_seqlen_q=batch["max_seqlen"],
            max_seqlen_kv=batch["max_seqlen"],
            qkv_format="thd",
            cu_seqlens_host=batch["cu_seqlens_host"],
            adapter_slots_host=batch.get("adapter_slots_host"),
            n_adapters=batch.get("n_adapters"),
            total_tokens=batch["cu_seqlens_host"][-1],
            cp_partition_mode="contiguous" if allgather_cp else None,
        )
        if needs_cp_layout_views and allgather_cp:
            parallel_state = get_parallel_state()
            if parallel_state.cp.size > 1:
                backend = getattr(
                    args, "backend", args
                )  # config-access-exempt: callers pass either TrainerConfig or a flat test Namespace
                sequence_parallel = bool(
                    getattr(backend, "sequence_parallel", False)
                )  # config-access-exempt: minimal test Namespaces may omit sequence_parallel
                tp_cp_group = (
                    mpu.get_tensor_and_context_parallel_group()
                    if sequence_parallel and parallel_state.tp.size > 1
                    else None
                )
                packed_seq_params = _attach_mcore_cp_layout_views(
                    packed_seq_params,
                    args=args,
                    cp_group=parallel_state.cp.group,
                    tp_group=parallel_state.tp.group,
                    tp_cp_group=tp_cp_group,
                    sequence_parallel=sequence_parallel,
                )
        batch["packed_seq_params"] = packed_seq_params
        return packed_seq_params
    else:
        return None
