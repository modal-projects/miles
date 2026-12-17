"""CP token-layout helpers used inside model plugin ``forward`` implementations.

Distinct from ``miles.backends.training_utils.data.context_parallel``, which owns the CP
helpers the training backend applies *around* the model (slicing data, masks,
logprobs and logits). Everything here runs inside a layer.

Megatron CP stores each rank's tokens in the zigzag load-balanced order that
ring attention wants, while fla's CP operators expect a contiguous rank-local
chunk. Anything that hands a sequence to fla under CP therefore has to relayout
first and undo it afterwards.
"""

from collections.abc import Sequence
from itertools import pairwise

import torch
import torch.distributed as dist
import torch.nn as nn


try:
    from fla.ops.cp import build_cp_context as _fla_build_cp_context
except ImportError:
    _fla_build_cp_context = None


def build_fla_cp_context(cu_seqlens: torch.Tensor, cp_group, conv_kernel_size: int, device: torch.device):
    """fla CP context for a rank of ``cp_group`` from the global packed boundaries ``cu_seqlens``."""
    if _fla_build_cp_context is None:
        raise RuntimeError(
            "Hybrid CP requires fla.ops.cp (flash-linear-attention >= 0.4.2) " "but it could not be imported."
        )
    if cu_seqlens is None or cu_seqlens.numel() < 2:
        raise ValueError(f"Hybrid CP requires valid cu_seqlens (at least 2 elements) but got {cu_seqlens}")
    return _fla_build_cp_context(
        cu_seqlens=cu_seqlens.to(device=device, dtype=torch.int32),
        group=cp_group,
        conv1d_kernel_size=conv_kernel_size,
    )


def build_gdn_cp_context(module: nn.Module, cu_seqlens: torch.Tensor, device: torch.device):
    """Build fla CP context for a GatedDeltaNet module from packed sequence boundaries.

    Args:
        module: GDN module with ``cp_group`` / ``cp_world_size`` / ``conv_kernel_size``.
        cu_seqlens: Global packed sequence boundaries (e.g. ``packed_seq_params.cu_seqlens_q``).
        device: Target device.

    Returns ``None`` when CP is not configured on the module (``cp_group`` not set).
    """
    cp_group = getattr(
        module, "cp_group", None
    )  # config-access-exempt: context parallel groups are attached only to participating model modules
    if cp_group is None:
        return None
    return build_fla_cp_context(cu_seqlens, cp_group, module.conv_kernel_size, device)


def _zigzag_maps(cu_seqlens, cp_size, total):
    """Index maps between the two layouts of a ``total``-token packed stream, built on device.

    Rank ``r``'s zigzag shard holds, per sequence, chunks ``r`` and ``2 * cp_size - 1 - r`` of
    ``2 * cp_size`` equal chunks, or its contiguous ``1 / cp_size`` when the length is not a multiple of
    ``2 * cp_size`` (the final padding). Returns ``(zigzag_position, packed_position)``:
    ``zigzag_position[p]`` is the row of packed position ``p`` in the rank-concatenated zigzag shards,
    and ``packed_position`` is its inverse."""
    cu = cu_seqlens.to(torch.int64)
    lengths = cu[1:] - cu[:-1]
    torch._assert_async(cu[-1] == total)
    torch._assert_async((lengths % cp_size == 0).all())
    shard = total // cp_size
    position = torch.arange(total, device=cu.device)
    seq = torch.searchsorted(cu, position, right=True) - 1
    start = cu[seq]
    length = lengths[seq]
    offset = position - start
    zigzag = length % (2 * cp_size) == 0
    chunk = torch.where(zigzag, length // (2 * cp_size), length // cp_size)
    part = offset // chunk
    mirrored = zigzag & (part >= cp_size)
    owner = torch.where(mirrored, 2 * cp_size - 1 - part, part)
    zigzag_position = owner * shard + start // cp_size + offset % chunk + mirrored * chunk
    packed_position = torch.empty_like(zigzag_position)
    packed_position[zigzag_position] = position
    return zigzag_position, packed_position


def _relayout_indices(cu_seqlens, cp_rank, cp_size, total):
    """``(to_packed, to_zigzag)``: ``to_packed`` selects this rank's contiguous shard from the
    rank-concatenated zigzag shards, ``to_zigzag`` selects this rank's zigzag shard from the
    rank-concatenated contiguous shards (the packed stream itself)."""
    zigzag_position, packed_position = _zigzag_maps(cu_seqlens, cp_size, total)
    rows = slice(cp_rank * (total // cp_size), (cp_rank + 1) * (total // cp_size))
    return zigzag_position[rows], packed_position[rows]


def zigzag_gather_layout(cu_seqlens, cp_rank, cp_size, local_len):
    """For attention over the whole packed stream from a rank's zigzag shard of ``local_len`` rows:
    ``(gather_order, positions)``. ``gather_order`` puts the rank-concatenated zigzag shards (a CP
    all-gather) in packed order; ``positions`` are this rank's rows' packed positions."""
    zigzag_position, packed_position = _zigzag_maps(cu_seqlens, cp_size, local_len * cp_size)
    return zigzag_position, packed_position[cp_rank * local_len : (cp_rank + 1) * local_len]


def _gather_select(x, index, cp_group):
    gathered = x.new_empty((x.shape[0] * dist.get_world_size(group=cp_group), *x.shape[1:]))
    dist.all_gather_into_tensor(gathered, x.contiguous(), group=cp_group)
    return gathered.index_select(0, index)


class _Relayout(torch.autograd.Function):
    """All-gather over CP, then select this rank's rows; the gradient is the same with the inverse map."""

    @staticmethod
    def forward(ctx, x, index, inverse_index, cp_group):
        ctx.cp_group = cp_group
        ctx.save_for_backward(inverse_index)
        return _gather_select(x, index, cp_group)

    @staticmethod
    def backward(ctx, grad_output):
        (inverse_index,) = ctx.saved_tensors
        return _gather_select(grad_output, inverse_index, ctx.cp_group), None, None, None


def zigzag_to_packed_shard(hidden_states, cu_seqlens, cp_group, cp_rank, cp_size):
    to_packed, to_zigzag = _relayout_indices(cu_seqlens, cp_rank, cp_size, hidden_states.size(0) * cp_size)
    return _Relayout.apply(hidden_states, to_packed, to_zigzag, cp_group)


def packed_shard_to_zigzag(hidden_states, cu_seqlens, cp_group, cp_rank, cp_size):
    to_packed, to_zigzag = _relayout_indices(cu_seqlens, cp_rank, cp_size, hidden_states.size(0) * cp_size)
    return _Relayout.apply(hidden_states, to_zigzag, to_packed, cp_group)


def packed_shard_adapter_token_counts(
    cu_seqlens_host: Sequence[int],
    adapter_slots: Sequence[int],
    n_adapters: int,
    *,
    cp_rank: int,
    local_len: int,
) -> tuple[int, ...]:
    """Per-slot token counts for contiguous global slice ``[cp_rank * local_len, (cp_rank + 1) * local_len)``.

    Under ordinary zigzag CP, ``zigzag_to_packed_shard`` redistributes each rank's tokens from a
    per-sample zigzag slice into a contiguous slice of the packed global stream without changing row
    count. Because ``adapter_slots`` is sorted non-decreasing, the contiguous global stream — and
    therefore every rank's contiguous slice of it — remains contiguous-by-slot. Any trailing padding
    past the last real sample is attributed to ``adapter_slots[-1]``, matching ``get_batch``.
    """
    assert adapter_slots, "adapter_slots must be non-empty"
    assert len(cu_seqlens_host) >= len(adapter_slots) + 1, (
        f"cu_seqlens_host ({len(cu_seqlens_host)}) too short for {len(adapter_slots)} samples"
    )
    piece_start = cp_rank * local_len
    piece_end = piece_start + local_len
    counts = [0] * n_adapters
    for slot, (start, end) in zip(adapter_slots, pairwise(cu_seqlens_host[: len(adapter_slots) + 1]), strict=True):
        overlap = max(0, min(end, piece_end) - max(start, piece_start))
        counts[slot] += overlap
    remainder = local_len - sum(counts)
    assert remainder >= 0, (
        f"packed shard slot counts ({sum(counts)}) exceed local_len ({local_len}) on cp_rank={cp_rank}"
    )
    if remainder:
        counts[adapter_slots[-1]] += remainder
    return tuple(counts)


def zigzag_adapter_token_counts(
    cu_seqlens_padded: Sequence[int] | torch.Tensor,
    adapter_slots: Sequence[int],
    n_adapters: int,
    *,
    cp_size: int,
    local_len: int,
) -> tuple[int, ...]:
    """Per-slot token counts in MCore #9599's padded zigzag THD view on every CP rank.

    MCore's ``_build_thd_zigzag_metadata`` pads each packed sequence ``i`` to a multiple of
    ``2 * cp_size`` (plus optional TP alignment padding on the last sequence), giving every CP rank
    ``padded_len[i] // cp_size`` tokens of sequence ``i`` in sequence order. Because ``adapter_slots``
    is sorted non-decreasing, the local zigzag tokens stay contiguous-by-slot, with any trailing
    padding attributed to ``adapter_slots[-1]``.
    """
    assert adapter_slots, "adapter_slots must be non-empty"
    boundaries = cu_seqlens_padded.tolist() if isinstance(cu_seqlens_padded, torch.Tensor) else list(cu_seqlens_padded)
    assert len(boundaries) >= len(adapter_slots) + 1, (
        f"cu_seqlens_padded ({len(boundaries)}) too short for {len(adapter_slots)} samples"
    )
    counts = [0] * n_adapters
    for slot, (start, end) in zip(adapter_slots, pairwise(boundaries[: len(adapter_slots) + 1]), strict=True):
        seq_len = end - start
        assert seq_len % cp_size == 0, f"zigzag padded sequence length {seq_len} not divisible by cp_size={cp_size}"
        counts[slot] += seq_len // cp_size
    remainder = local_len - sum(counts)
    assert remainder >= 0, f"zigzag slot counts ({sum(counts)}) exceed local_len ({local_len})"
    if remainder:
        counts[adapter_slots[-1]] += remainder
    return tuple(counts)
