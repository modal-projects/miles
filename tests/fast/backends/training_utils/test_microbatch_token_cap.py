from argparse import Namespace

import torch

from miles.backends.training_utils.data import rollout
from miles.backends.training_utils.parallel import GroupInfo, ParallelState
from miles.utils.data import get_minimum_num_micro_batch_size
from miles.utils.seqlen_balancing import get_seqlen_balanced_partitions

# per-rank sample lengths where first-fit packs 4 bins under 8192 but the balanced 4-way partition has a 9088 bin
_LENGTHS = [4992, 7296, 3840, 2688, 4224, 2432, 2560, 2816]
# CP=4 (cap 16896 * 4 = 67584) lengths where first-fit gives 4 bins but balanced 4-way partitioning produces 74976
_CP4_LENGTHS = [41184, 60192, 31680, 22176, 34848, 20064, 21120, 23232]


def _largest(lengths, num):
    return max(sum(lengths[i] for i in p) for p in get_seqlen_balanced_partitions(lengths, num, equal_size=False))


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


def test_dynamic_shapes_get_data_iterator_enforces_token_cap(monkeypatch):
    """CUDA dynamic microbatch packing must not overshoot max_tokens_per_gpu * cp_size."""
    cp_size, max_tokens_per_gpu = 4, 16896
    cap = max_tokens_per_gpu * cp_size
    assert get_minimum_num_micro_batch_size(_CP4_LENGTHS, cap) == 4 and _largest(_CP4_LENGTHS, 4) == 74976

    trivial = GroupInfo(rank=0, size=1, group=None)
    state = ParallelState(
        intra_dp=trivial,
        intra_dp_cp=GroupInfo(rank=0, size=cp_size, group=None),
        cp=GroupInfo(rank=0, size=cp_size, group=None),
        tp=trivial,
        pp=trivial,
        ep=trivial,
        etp=trivial,
        indep_dp=trivial,
    )
    monkeypatch.setattr(rollout, "get_parallel_state", lambda: state)
    monkeypatch.setattr(rollout.current_platform, "dynamic_shapes", True)
    monkeypatch.setattr(rollout.current_platform, "current_device", lambda: torch.device("cpu"))

    class _NoopPG:
        def all_reduce(self, tensor, group, op):
            return tensor

    monkeypatch.setattr(rollout.GeneralPGUtil, "create", lambda group: _NoopPG())
    args = Namespace(
        qkv_format="thd",
        multimodal_token_space_processing=False,
        use_dynamic_global_batch_size=False,
        use_dynamic_batch_size=True,
        max_tokens_per_gpu=max_tokens_per_gpu,
        prefix_tree_max_tokens_per_gpu=None,
        backend=Namespace(global_batch_size=len(_CP4_LENGTHS)),
    )
    [iterator], num_microbatches = rollout.get_data_iterator(
        args, model=None, rollout_data={"total_lengths": list(_CP4_LENGTHS)}
    )
    assert num_microbatches == [5]
    seen = []
    for _ in range(num_microbatches[0]):
        mb_lengths = iterator.get_next(["total_lengths"])["total_lengths"]
        assert sum(mb_lengths) <= cap
        seen.extend(mb_lengths)
    assert sorted(seen) == sorted(_CP4_LENGTHS)
