from argparse import Namespace

import pytest
import torch

from miles.backends.training_utils.data import context_parallel, rollout
from miles.backends.training_utils.parallel import GroupInfo, ParallelState
from miles.utils.data import get_minimum_num_micro_batch_size
from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions

# per-rank sample lengths where first-fit packs 4 bins under 8192 but the balanced 4-way partition has a 9088 bin
_LENGTHS = [4992, 7296, 3840, 2688, 4224, 2432, 2560, 2816]
# CP=4 (cap 16896 * 4 = 67584) lengths where first-fit gives 4 bins but balanced 4-way partitioning produces 74976
_CP4_LENGTHS = [41184, 60192, 31680, 22176, 34848, 20064, 21120, 23232]


def _largest(lengths, num):
    return max(sum(lengths[i] for i in p) for p in get_seqlen_balanced_partitions(lengths, num, equal_size=False))


def _patch_schedule_env(monkeypatch, *, cp_size: int = 1, vpp_size: int = 1, mb_group: int | None = None):
    trivial = GroupInfo(rank=0, size=1, group=None)
    cp_group = GroupInfo(rank=0, size=cp_size, group=None)
    state = ParallelState(
        intra_dp=trivial,
        intra_dp_cp=cp_group,
        cp=cp_group,
        tp=trivial,
        pp=trivial,
        ep=trivial,
        etp=trivial,
        indep_dp=trivial,
        vpp_size=vpp_size,
        microbatch_group_size_per_vp_stage=mb_group,
    )
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(context_parallel, "get_parallel_state", lambda: state)
    monkeypatch.setattr(rollout.current_platform, "dynamic_shapes", True)
    monkeypatch.setattr(rollout.current_platform, "current_device", lambda: torch.device("cpu"))

    class _NoopPG:
        def all_reduce(self, tensor, group, op):
            return tensor

    monkeypatch.setattr(rollout.GeneralPGUtil, "create", lambda group: _NoopPG())


def test_the_balanced_microbatches_stay_within_the_token_cap():
    """Balanced microbatches stay within --max-tokens-per-gpu on both fixed- and dynamic-shape platforms."""
    assert get_minimum_num_micro_batch_size(_LENGTHS, 8192) == 4 and _largest(_LENGTHS, 4) > 8192
    num = rollout._num_microbatches_within_cap(_LENGTHS, 8192)
    assert _largest(_LENGTHS, num) <= 8192


def test_a_sample_above_the_cap_keeps_a_microbatch_of_its_own():
    lengths = [9000, 1000, 1000]
    num = rollout._num_microbatches_within_cap(lengths, 8192)
    assert num == 2 and _largest(lengths, num) == 9000


def test_samples_that_fit_together_share_one_microbatch():
    assert rollout._num_microbatches_within_cap([8192], 8192) == 1
    assert rollout._num_microbatches_within_cap([100, 200, 300], 8192) == 1


@pytest.mark.parametrize(
    ("lengths", "max_tokens", "step", "expected"),
    [
        (_CP4_LENGTHS, 67584, 2, 6),
        (_CP4_LENGTHS, 67584, 4, 8),
        ([1000, 1000, 1000, 1000], 8192, 2, 2),
        ([1000], 8192, 2, 1),
        ([60000, 60000, 60000], 67584, 4, 3),
    ],
)
def test_vpp_step_rounds_up_without_exceeding_cap_or_sample_count(lengths, max_tokens, step, expected):
    num = rollout._num_microbatches_within_cap(lengths, max_tokens, step=step)
    assert num == expected
    assert num <= len(lengths)
    assert _largest(lengths, num) <= max(max_tokens, max(lengths))


@pytest.mark.parametrize(
    ("vpp_size", "mb_group", "expected_mbs"),
    [(1, None, 5), (2, 2, 6)],
    ids=["no_vpp", "vpp_group2"],
)
def test_dynamic_shapes_get_data_iterator_enforces_token_cap(monkeypatch, vpp_size, mb_group, expected_mbs):
    """Dynamic microbatch packing must not overshoot max_tokens_per_gpu * cp_size, including with VPP."""
    cp_size, max_tokens_per_gpu = 4, 16896
    cap = max_tokens_per_gpu * cp_size
    assert get_minimum_num_micro_batch_size(_CP4_LENGTHS, cap) == 4 and _largest(_CP4_LENGTHS, 4) == 74976

    _patch_schedule_env(monkeypatch, cp_size=cp_size, vpp_size=vpp_size, mb_group=mb_group)
    args = Namespace(
        qkv_format="thd",
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=max_tokens_per_gpu,
        prefix_tree_max_tokens_per_gpu=None,
        backend=Namespace(global_batch_size=len(_CP4_LENGTHS)),
    )
    iterators, num_microbatches = rollout.get_data_iterator(
        args, model=None, rollout_data={"total_lengths": list(_CP4_LENGTHS)}
    )
    assert len(iterators) == vpp_size
    assert num_microbatches == [expected_mbs]
    if vpp_size > 1:
        assert num_microbatches[0] % mb_group == 0
    seen = []
    for _ in range(num_microbatches[0]):
        mb_lengths = iterators[0].get_next(["total_lengths"])["total_lengths"]
        assert sum(mb_lengths) <= cap
        seen.extend(mb_lengths)
    assert sorted(seen) == sorted(_CP4_LENGTHS)


@pytest.mark.parametrize(
    ("total_lengths", "max_tokens_per_gpu", "expected_mbs", "expected_rows"),
    [
        ([8192, 1024, 1024], 8192, 3, [1, 1, 1]),
        ([8192, 1024, 1024, 1024], 16384, 2, [2, 2]),
    ],
    ids=["single_row_budget", "two_row_budget"],
)
def test_bshd_get_data_iterator_prices_padded_lengths(
    monkeypatch, total_lengths, max_tokens_per_gpu, expected_mbs, expected_rows
):
    """BSHD pads every row to max_seq_len before stacking, so scheduling must price padded rows."""
    _patch_schedule_env(monkeypatch, cp_size=1)
    max_seq_len = max(total_lengths)
    args = Namespace(
        qkv_format="bshd",
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=max_tokens_per_gpu,
        prefix_tree_max_tokens_per_gpu=None,
        backend=Namespace(global_batch_size=len(total_lengths)),
    )
    rollout_data = {
        "total_lengths": list(total_lengths),
        "max_seq_lens": [max_seq_len] * len(total_lengths),
        "tokens": [torch.zeros(length, dtype=torch.long) for length in total_lengths],
        "loss_masks": [torch.ones(length, dtype=torch.int) for length in total_lengths],
        "response_lengths": list(total_lengths),
    }
    [iterator], num_microbatches = rollout.get_data_iterator(args, model=None, rollout_data=rollout_data)
    assert num_microbatches == [expected_mbs]
    rows_per_mb = []
    for _ in range(num_microbatches[0]):
        batch = rollout.get_batch(
            iterator,
            ["tokens", "loss_masks", "total_lengths", "response_lengths", "max_seq_lens"],
            qkv_format="bshd",
        )
        assert batch["tokens"].shape[1] == max_seq_len
        assert batch["tokens"].numel() <= max_tokens_per_gpu
        rows_per_mb.append(batch["tokens"].shape[0])
    assert sorted(rows_per_mb) == expected_rows
