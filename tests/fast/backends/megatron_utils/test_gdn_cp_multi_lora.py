"""CPU unit tests for Qwen3.6 GDN zigzag-CP Multi-LoRA routing and selective core_attn recompute."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from miles_plugins.models import linear_attn as linear_attn_mod
from miles_plugins.models.cp_utils import packed_shard_adapter_token_counts, zigzag_adapter_token_counts
from miles_plugins.models.linear_attn import LinearAttentionLayer


def test_packed_shard_adapter_token_counts_splits_across_cp_ranks_and_padding() -> None:
    # Global packed stream: sample 0 [0, 8) slot 0, sample 1 [8, 16) slot 2, pad [16, 20) -> slot 2.
    cu_seqlens = (0, 8, 16, 20)
    slots = (0, 2)

    rank0 = packed_shard_adapter_token_counts(cu_seqlens, slots, 3, cp_rank=0, local_len=10)
    rank1 = packed_shard_adapter_token_counts(cu_seqlens, slots, 3, cp_rank=1, local_len=10)

    assert rank0 == (8, 0, 2)
    assert rank1 == (0, 0, 10)
    assert sum(rank0) == 10 and sum(rank1) == 10


def test_packed_shard_adapter_token_counts_handles_rank_spanning_single_document() -> None:
    # 4 CP ranks, local_len=4 (total=16): sample 0 [0, 12) slot 1, sample 1 [12, 16) slot 3.
    cu_seqlens = (0, 12, 16)
    slots = (1, 3)

    got = [packed_shard_adapter_token_counts(cu_seqlens, slots, 4, cp_rank=r, local_len=4) for r in range(4)]
    assert got == [
        (0, 4, 0, 0),
        (0, 4, 0, 0),
        (0, 4, 0, 0),
        (0, 0, 0, 4),
    ]


def test_zigzag_adapter_token_counts_accounts_for_per_sequence_padding() -> None:
    # MCore #9599 padded zigzag: seq 0 padded to 8 (4 per rank, slot 0), seq 1 padded to 12 (6 per rank, slot 2),
    # trailing pad segment padded to 4 (2 per rank, attributed to slot 2).
    cu_padded = torch.tensor([0, 8, 20, 24], dtype=torch.int32)
    counts = zigzag_adapter_token_counts(cu_padded, (0, 2), 3, cp_size=2, local_len=12)
    assert counts == (4, 0, 8)


class _FakePG:
    def __init__(self, rank: int, size: int):
        self._rank = rank
        self._size = size

    def rank(self) -> int:
        return self._rank

    def size(self) -> int:
        return self._size


class _FakeLinearAttn(nn.Module):
    """Minimal GDN core stub that records the Multi-LoRA routing seen inside linear_attn vs out_proj."""

    def __init__(self, hidden: int):
        super().__init__()
        self.conv_kernel_size = 4
        self.in_proj_routing: tuple[int, ...] | None = None
        self.out_proj_routing: tuple[int, ...] | None = None
        self.seen_in_proj: list[tuple[int, ...] | None] = []
        self.seen_out_proj: list[tuple[int, ...] | None] = []
        self.weight = nn.Parameter(torch.ones(hidden))

        outer = self

        class _OutProj(nn.Module):
            def forward(self, x):
                outer.seen_out_proj.append(outer.in_proj_routing)
                return x * 2.0

        self.out_proj = _OutProj()

    def _capture_multi_lora_routing(self):
        return self.in_proj_routing

    def _restore_multi_lora_routing(self, saved):
        prev = self.in_proj_routing
        self.in_proj_routing = saved
        return prev

    def forward(self, x, cu_seqlens, cp_context):
        del cu_seqlens, cp_context
        self.seen_in_proj.append(self.in_proj_routing)
        return x * self.weight


@pytest.mark.parametrize("recompute", [False, True])
@pytest.mark.parametrize("cp_rank,expected_packed", [(0, (8, 0)), (1, (0, 8))])
def test_linear_attn_layer_zigzag_cp_swaps_and_restores_routing(
    monkeypatch: pytest.MonkeyPatch,
    recompute: bool,
    cp_rank: int,
    expected_packed: tuple[int, ...],
) -> None:
    """Under zigzag CP, LinearAttentionLayer installs contiguous packed-shard counts around linear_attn
    (including inside precision_aware_checkpoint recompute) and restores zigzag counts before out_proj."""
    monkeypatch.setattr(linear_attn_mod, "copy_to_tensor_model_parallel_region", lambda x, group=None: x)
    monkeypatch.setattr(linear_attn_mod, "reduce_from_tensor_model_parallel_region", lambda x, group=None: x)
    monkeypatch.setattr(linear_attn_mod, "zigzag_to_packed_shard", lambda x, *args: x)
    monkeypatch.setattr(linear_attn_mod, "packed_shard_to_zigzag", lambda x, *args: x)
    monkeypatch.setattr(
        linear_attn_mod,
        "build_fla_cp_context",
        lambda cu, *args: SimpleNamespace(cu_seqlens=cu),
    )

    recompute_closures = []

    def fake_precision_aware_checkpoint(fn, _config, _tp_group, inp):
        recompute_closures.append((fn, inp.detach().clone()))
        return fn(inp)

    monkeypatch.setattr(linear_attn_mod, "precision_aware_checkpoint", fake_precision_aware_checkpoint)

    config = SimpleNamespace(
        sequence_parallel=False,
        recompute_granularity="selective" if recompute else None,
        recompute_modules=["core_attn"] if recompute else None,
    )
    core = _FakeLinearAttn(hidden=4)
    # Initial zigzag routing: both CP ranks see 4 tokens from slot 0 and 4 from slot 1.
    core.in_proj_routing = (4, 4)
    pg = SimpleNamespace(tp=_FakePG(0, 1), cp=_FakePG(cp_rank, 2))
    layer = LinearAttentionLayer(config, core, nn.Identity(), pg, allgather_cp=False)
    layer.train()

    packed_seq_params = SimpleNamespace(
        cu_seqlens_q=torch.tensor([0, 8, 16], dtype=torch.int32),
        cu_seqlens_host=(0, 8, 16),
        adapter_slots_host=(0, 1),
        n_adapters=2,
    )
    x = torch.randn(8, 1, 4, requires_grad=True)
    out, bias = layer(x, packed_seq_params=packed_seq_params)

    assert bias is None
    assert out.shape == (8, 1, 4)
    assert core.seen_in_proj == [expected_packed]
    assert core.seen_out_proj == [(4, 4)]
    assert core.in_proj_routing == (4, 4)

    if recompute:
        assert len(recompute_closures) == 1
        # Simulate another microbatch mutating active routing before backward recompute runs.
        core.in_proj_routing = (1, 7)
        fn, saved_inp = recompute_closures[0]
        fn(saved_inp)
        assert core.seen_in_proj == [expected_packed, expected_packed]
        assert core.in_proj_routing == (1, 7)
