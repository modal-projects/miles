"""Slot isolation on expert-major tokens, including empty slots and padded ranks."""

from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from tests.fast.dist_utils import init_gloo, run_multiprocess

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules import expert_slots, moe
from miles.backends.megatron_utils.lora.native.modules.expert_slots import NativeMultiLoRAExpertAdapter
from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext


def _context():
    return AttachContext(
        lora=LoRAConfig(rank=4, alpha=8, dropout=0, target_modules=None, num_slots=3),
        transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )


@pytest.mark.parametrize("projection", ["gate_up", "up", "down"])
@pytest.mark.parametrize("counts", [(3, 0, 2), (0, 0, 0)])
@pytest.mark.parametrize("shared_outer", [True, False])
def test_expert_major_forward_and_gradients_match_per_token_reference(monkeypatch, projection, counts, shared_outer):
    context = _context()
    context = replace(context, lora=replace(context.lora, experts_shared_outer_loras=shared_outer))
    common = dict(
        hf_prefix="model.layers.0.mlp.experts.",
        reference=torch.empty(()),
        context=context,
        num_local_experts=2,
        moe_intermediate=5,
        width=6,
        is_ep=False,
    )
    build = (
        (lambda: LoRAGroupedFC2(hf_leaf="down_proj", **common))
        if projection == "down"
        else (
            lambda: LoRAGroupedFC1(
                hf_leaves=("up_proj",) if projection == "up" else ("gate_proj", "up_proj"), **common
            )
        )
    )
    adapter = NativeMultiLoRAExpertAdapter([build() for _ in counts], context)
    for slot in range(3):
        adapter.init_slot(slot, slot + 1, 6)
        with torch.no_grad():
            for name, parameter in adapter.adapters[slot].named_parameters():
                if name.endswith("_B"):
                    parameter.normal_()
                    parameter[..., slot + 1 :].zero_()
    slot_ids = torch.repeat_interleave(torch.arange(3), torch.tensor(counts))
    # top-2 dispatch duplicates each token once into each expert's segment.
    permutation = torch.arange(sum(counts)).repeat(2)
    dispatched_slots = slot_ids[permutation]
    per_expert = [sum(counts), sum(counts)]
    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", lambda _d, ids, _n: ids[permutation])
    dispatcher = SimpleNamespace(hidden_shape_before_permute=(sum(counts), 6))
    adapter.routing = expert_slots.build_expert_slot_routing(dispatcher, per_expert, counts, context, "cpu")
    x = torch.randn(len(permutation), 5 if projection == "down" else 6, requires_grad=True)
    actual = adapter(x, nn.Identity())
    expected = []
    for row, slot, expert in zip(x, dispatched_slots.tolist(), [0] * sum(counts) + [1] * sum(counts), strict=True):
        single = adapter.adapters[slot]
        if projection == "down":
            b = single.w2_B if shared_outer else single.w2_B[expert]
            delta = b @ (single.w2_A[expert] @ row)
        else:
            delta = torch.cat([b[expert] @ ((a if shared_outer else a[expert]) @ row) for _, a, b in single.factors()])
        expected.append((6 / (slot + 1)) * delta)
    reference = torch.stack(expected) if expected else actual.new_empty(actual.shape)
    torch.testing.assert_close(actual, reference)
    if sum(counts):
        actual.sum().backward()
    for slot, single in enumerate(adapter.adapters):
        for name, parameter in single.named_parameters():
            if counts[slot]:
                assert parameter.grad is not None
            else:
                # an empty slot skips its per-expert GEMMs
                assert parameter.grad is None or not parameter.grad.any()
            rank = adapter.lora_ranks_by_slot[slot]
            padded = parameter[..., rank:, :] if name.endswith("_A") else parameter[..., rank:]
            assert torch.count_nonzero(padded) == 0


def test_expert_routing_narrows_the_sequence_parallel_shard(monkeypatch):
    context = _context()
    context = replace(
        context, tp_size=2, tp_rank=1, transformer_config=SimpleNamespace(hidden_size=6, sequence_parallel=True)
    )
    seen = []

    def co_permute(_dispatcher, ids, _experts):
        seen.extend(ids.tolist())
        return ids

    monkeypatch.setattr(expert_slots, "_co_permute_slot_ids", co_permute)
    routing = expert_slots.build_expert_slot_routing(
        SimpleNamespace(hidden_shape_before_permute=(3, 6)), [3], (2, 4, 0), context, "cpu"
    )
    assert seen == [1, 1, 1]
    assert routing.counts == ((0,), (3,), (0,))


@pytest.mark.parametrize("ep_rank", [0, 3])
@pytest.mark.parametrize("is_ep", [False, True])
@pytest.mark.parametrize("shared_outer", [False, True])
def test_ep_shared_outer_marks_non_zero_ep_ranks_shared(monkeypatch, ep_rank, is_ep, shared_outer):
    """Only EP rank 0 counts replicated shared-outer factors in Megatron's global grad norm."""
    if is_ep:
        monkeypatch.setattr(moe, "_ep_rank", lambda: ep_rank)
    else:
        monkeypatch.setattr(moe, "_ep_rank", lambda: pytest.fail("_ep_rank called when is_ep=False"))

    context = _context()
    context = replace(context, lora=replace(context.lora, experts_shared_outer_loras=shared_outer))
    common = dict(
        hf_prefix="model.layers.0.mlp.experts.",
        reference=torch.empty(()),
        context=context,
        num_local_experts=2,
        moe_intermediate=5,
        width=6,
        is_ep=is_ep,
    )
    fc1 = LoRAGroupedFC1(hf_leaves=("gate_proj", "up_proj"), **common)
    fc2 = LoRAGroupedFC2(hf_leaf="down_proj", **common)

    for param in (fc1.w1_A, fc1.w3_A, fc2.w2_B):
        if is_ep and shared_outer:
            assert param.allreduce is False
            assert param._lora_grad_sum_group == "ep"
            assert param.shared is (ep_rank != 0)
        else:
            assert not getattr(param, "shared", False)
            assert getattr(param, "allreduce", True) is (not is_ep)

    for param in (fc1.w1_B, fc1.w3_B, fc2.w2_A):
        assert not getattr(param, "shared", False)
        assert getattr(param, "allreduce", True) is (not is_ep)


@pytest.mark.parametrize("pre_dispatched", [False, True])
def test_expert_routing_uses_symm_nvlink_ep_slot_transport(pre_dispatched):
    """When Symm NVLink EP is active, slot routing uses explicit has_pre_dispatched_symm_slot_ids
    (require=True when True; collective symm_dispatch_slot_ids otherwise) without reading legacy A2A attrs."""
    context = _context()
    called_with = []
    # Dispatched rows arrive in expert-major order with interleaved warp-atomic slot IDs:
    # expert 0 gets rows from slots [2, 0, 2]; expert 1 gets rows from slots [0, 1].
    dispatched = torch.tensor([2, 0, 2, 0, 1], dtype=torch.int32)

    class _SymmDispatcher:
        is_symm_nvlink_ep_active = True
        has_pre_dispatched_symm_slot_ids = pre_dispatched
        hidden_shape_before_permute = (4, 6)
        # Legacy A2A attrs are intentionally None under Symm NVLink EP.
        reversed_local_input_permutation_mapping = None
        input_splits = None
        output_splits = None

        def get_symm_dispatched_slot_ids(self, *, require: bool = True):
            assert require is True
            return dispatched

        def symm_dispatch_slot_ids(self, local_slot_ids: torch.Tensor) -> torch.Tensor:
            called_with.append(local_slot_ids.tolist())
            return dispatched

    routing = expert_slots.build_expert_slot_routing(
        _SymmDispatcher(), per_expert=[3, 2], counts=(2, 1, 1), context=context, device="cpu"
    )
    if pre_dispatched:
        assert called_with == []
    else:
        assert called_with == [[0, 0, 1, 2]]
    assert routing.counts == ((1, 1), (0, 1), (2, 0))
    # Verify permutation groups by (slot, expert) and inverse restores expert-major order.
    grouped_slots = dispatched.index_select(0, routing.permutation)
    assert grouped_slots.tolist() == [0, 0, 1, 2, 2]
    assert grouped_slots.index_select(0, routing.inverse).tolist() == dispatched.tolist()


def test_expert_routing_symm_nvlink_ep_ignores_local_cache_without_explicit_flag():
    """Never make a rank-local decision from cached slot_ids unless has_pre_dispatched_symm_slot_ids is True."""
    from miles.backends.megatron_utils.lora.native.modules import cutedsl_multilora

    dispatched = torch.tensor([1, 0, 2], dtype=torch.int32)
    calls = []

    class _CachedButNotPreDispatched:
        is_symm_nvlink_ep_active = True
        has_pre_dispatched_symm_slot_ids = False

        def get_symm_dispatched_slot_ids(self, *, require: bool = True):
            raise AssertionError("must not probe cached slot_ids when has_pre_dispatched_symm_slot_ids is False")

        def symm_dispatch_slot_ids(self, local_slot_ids: torch.Tensor) -> torch.Tensor:
            calls.append(local_slot_ids.tolist())
            return dispatched

    disp = _CachedButNotPreDispatched()
    ids = torch.tensor([0, 1, 2], dtype=torch.int32)
    out_stock = expert_slots._co_permute_slot_ids(disp, ids, num_experts=2)
    out_fast = cutedsl_multilora._co_permute_slot_ids_fast(disp, ids, num_experts=2)
    assert torch.equal(out_stock, dispatched)
    assert torch.equal(out_fast, dispatched)
    assert calls == [[0, 1, 2], [0, 1, 2]]


def _run_symm_pool_unanimous_worker(rank: int, world_size: int, port: int, *, mode: str) -> None:
    init_gloo(rank, world_size, port=port)
    from megatron.core.transformer.moe import symm_nvlink_ep as sne

    sne.release_symm_nvlink_ep_pools()
    orig_have = sne.HAVE_SYMM_MEM
    orig_symm = sne.symm_mem
    orig_is_avail = torch.cuda.is_available
    orig_dev_count = torch.cuda.device_count
    orig_init = sne._SymmNVLinkEPPool.__init__
    try:
        sne.HAVE_SYMM_MEM = True
        sne.symm_mem = SimpleNamespace()
        torch.cuda.is_available = lambda: True
        if mode == "ineligible_rank1":
            torch.cuda.device_count = lambda: (world_size if rank == 0 else 1)
        else:
            torch.cuda.device_count = lambda: world_size

        def fake_init(self, ep_group, raw_group, num_experts, hidden_size):
            del ep_group, raw_group, num_experts, hidden_size
            if mode == "init_fail_rank1" and rank == 1:
                raise RuntimeError("simulated symmetric alloc failure on rank 1")
            self.dispatch_ctas = 1
            self.combine_ctas = 1
            self.dispatch_bwd_ctas = 1
            self.num_warps = 1

        sne._SymmNVLinkEPPool.__init__ = fake_init
        pool = sne._SymmNVLinkEPPool.get(dist.group.WORLD, num_experts=8, hidden_size=16)
        if mode == "all_ok":
            assert pool is not None
        else:
            assert pool is None, f"rank {rank} split from EP peers in mode={mode}"
        # Cached decision must remain unanimous on subsequent calls.
        assert sne._SymmNVLinkEPPool.get(dist.group.WORLD, num_experts=8, hidden_size=16) is pool
    finally:
        sne.HAVE_SYMM_MEM = orig_have
        sne.symm_mem = orig_symm
        torch.cuda.is_available = orig_is_avail
        torch.cuda.device_count = orig_dev_count
        sne._SymmNVLinkEPPool.__init__ = orig_init
        sne.release_symm_nvlink_ep_pools()
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("mode", ["ineligible_rank1", "init_fail_rank1", "all_ok"])
def test_symm_nvlink_ep_pool_init_is_unanimous_across_ep_ranks(mode: str):
    run_multiprocess(partial(_run_symm_pool_unanimous_worker, mode=mode), world_size=2)


def test_expert_routing_symm_nvlink_ep_empty_rank():
    """Symm NVLink EP still invokes collective symm_dispatch_slot_ids when local T == 0."""
    context = _context()
    called_with = []

    class _EmptySymmDispatcher:
        is_symm_nvlink_ep_active = True
        hidden_shape_before_permute = (0, 6)

        def symm_dispatch_slot_ids(self, local_slot_ids: torch.Tensor) -> torch.Tensor:
            called_with.append(local_slot_ids.tolist())
            return torch.empty(0, dtype=torch.int32)

    routing = expert_slots.build_expert_slot_routing(
        _EmptySymmDispatcher(), per_expert=[0, 0], counts=(0, 0, 0), context=context, device="cpu"
    )
    assert called_with == [[]]
    assert routing.counts == ((0, 0), (0, 0), (0, 0))
    assert routing.permutation.numel() == 0
    assert routing.inverse.numel() == 0
