"""A packed (thd) QSA indexer batch must score each sequence as if it ran alone."""

import pytest

torch = pytest.importorskip("torch")

from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    block_causal_mask,
    compress_keys_by_mean,
    compress_keys_by_mean_packed,
    packed_block_causal_mask,
)

RATIO = 4
LENS = [37, 13, 22]  # none is a multiple of RATIO
DIM = 8


def _packed_positions(cu, total):
    idx = torch.arange(total)
    starts = cu[:-1].long()
    seg = torch.zeros(total, dtype=torch.long)
    seg[starts[1:]] = 1
    seg = seg.cumsum(0)
    return idx - starts[seg]


def _fixture():
    cu = torch.tensor([0, *LENS]).cumsum(0).to(torch.int32)
    total = int(cu[-1])
    positions = _packed_positions(cu, total)
    torch.manual_seed(0)
    token_k = torch.randn(total, DIM)
    return cu, total, positions, token_k


def test_packed_blocks_never_mix_sequences():
    cu, total, positions, token_k = _fixture()
    layout = PackedBlockLayout(cu, positions, RATIO)

    packed = compress_keys_by_mean_packed(token_k, layout)

    expected = torch.cat(
        [compress_keys_by_mean(token_k[int(cu[i]) : int(cu[i + 1])], RATIO) for i in range(len(LENS))],
        dim=0,
    )
    assert packed.shape == expected.shape
    torch.testing.assert_close(packed, expected)


def test_packed_mask_matches_per_sequence_mask():
    cu, total, positions, _ = _fixture()
    layout = PackedBlockLayout(cu, positions, RATIO)

    packed = packed_block_causal_mask(positions, layout, RATIO)
    assert packed.shape == (total, layout.num_blocks)

    block_start = 0
    for i, length in enumerate(LENS):
        lo, hi = int(cu[i]), int(cu[i + 1])
        n_blocks = -(-length // RATIO)
        alone = block_causal_mask(positions[lo:hi], n_blocks, RATIO)

        window = packed[lo:hi, block_start : block_start + n_blocks]
        torch.testing.assert_close(window, alone)

        # nothing outside the sequence's own block range may be visible
        outside = packed[lo:hi].clone()
        outside[:, block_start : block_start + n_blocks] = False
        assert not bool(outside.any()), f"sequence {i} can see blocks of another sequence"
        block_start += n_blocks


def test_global_block_grid_points_at_the_wrong_sequence():
    """Characterises the bug the packed path exists to avoid.

    A global block grid combined with per-sequence positions sends every sequence
    after the first to the blocks at the front of the buffer, and hides its own.
    """
    cu, total, positions, _ = _fixture()
    num_blocks_global = -(-total // RATIO)
    global_mask = block_causal_mask(positions, num_blocks_global, RATIO)

    lo, hi = int(cu[1]), int(cu[2])  # the second sequence
    own_lo = lo // RATIO
    row = hi - 1  # its last query, which has the most history
    visible = global_mask[row].nonzero().flatten()

    assert visible.numel() > 0
    assert int(visible.max()) < own_lo, "expected the global grid to look before the sequence start"
    assert not bool(global_mask[row, own_lo:].any()), "expected the sequence's own blocks to be hidden"


def test_layout_block_local_positions_restart_per_sequence():
    cu, total, positions, _ = _fixture()
    layout = PackedBlockLayout(cu, positions, RATIO)

    expected = torch.cat([torch.arange(-(-length // RATIO)) for length in LENS])
    torch.testing.assert_close(layout.block_local, expected)
    assert layout.num_blocks == sum(-(-length // RATIO) for length in LENS)
