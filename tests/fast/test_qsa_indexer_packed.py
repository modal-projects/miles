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


@pytest.mark.parametrize("lens", [[37, 13], [64, 64], [1, 41]])
def test_selection_equals_single_sequence_runs(lens):
    """Full indexer: packed selection == per-sequence selection + token offset."""
    if not torch.cuda.is_available():
        pytest.skip("indexer projection needs a CUDA device (TELinear)")

    from megatron.core.transformer.transformer_config import TransformerConfig

    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import Qwen38NextQSAIndexer

    hidden = 64
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    config.qwen3_8_next_indexer_n_heads = 2
    config.qwen3_8_next_indexer_kv_heads = 1
    config.qwen3_8_next_indexer_head_dim = 32
    config.qwen3_8_next_indexer_budget = 16
    config.qwen3_8_next_indexer_compress_ratio = RATIO

    indexer = Qwen38NextQSAIndexer(config, layer_number=1).cuda()
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32).cuda()
    total = int(cu[-1])
    positions = _packed_positions(cu.cpu(), total).cuda()
    torch.manual_seed(0)
    hidden_states = torch.randn(total, hidden, device="cuda", dtype=torch.bfloat16)
    rotary_dim = 8
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32, device="cuda") / rotary_dim))
    freqs = torch.outer(torch.arange(total, dtype=torch.float32, device="cuda"), inv_freq)
    rotary_pos_emb = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]

    with torch.no_grad():
        packed = indexer(hidden_states, positions, rotary_pos_emb, cu_seqlens=cu)
        for i, length in enumerate(lens):
            lo = int(cu[i])
            sub_cu = torch.tensor([0, length], dtype=torch.int32, device="cuda")
            alone = indexer(
                hidden_states[lo : lo + length].contiguous(),
                positions[lo : lo + length].contiguous(),
                rotary_pos_emb,
                cu_seqlens=sub_cu,
            )
            shifted = torch.where(alone >= 0, alone + lo, alone)
            got = packed[lo : lo + length]

            # a sequence scored alone can come back narrower, so compare token sets
            for row in range(length):
                got_set = {int(t) for t in got[row].tolist() if t >= 0}
                want_set = {int(t) for t in shifted[row].tolist() if t >= 0}
                assert got_set == want_set, (
                    f"sequence {i} row {row}: packed selection {sorted(got_set)} "
                    f"!= single-sequence {sorted(want_set)}"
                )


@pytest.mark.parametrize("raw_freqs", [False, True])
def test_mrope_selection_equals_single_sequence_runs(raw_freqs):
    """Under mRoPE every packed token has its own rotary row: a sequence must select as it does alone."""
    if not torch.cuda.is_available():
        pytest.skip("indexer projection needs a CUDA device (TELinear)")

    from megatron.core.transformer.transformer_config import TransformerConfig

    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import Qwen38NextQSAIndexer

    hidden, lens = 64, [37, 13, 22]
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
        mrope_section=[2, 1, 1],
        mrope_interleaved=True,
    )
    config.qwen3_8_next_indexer_n_heads = 2
    config.qwen3_8_next_indexer_kv_heads = 1
    config.qwen3_8_next_indexer_head_dim = 32
    config.qwen3_8_next_indexer_budget = 16
    config.qwen3_8_next_indexer_compress_ratio = RATIO

    indexer = Qwen38NextQSAIndexer(config, layer_number=1).cuda()
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32).cuda()
    total = int(cu[-1])
    positions = _packed_positions(cu.cpu(), total).cuda()
    torch.manual_seed(0)
    hidden_states = torch.randn(total, hidden, device="cuda", dtype=torch.bfloat16)
    # Image-like positions: the three axes disagree, and nothing ties a token's row to its text position.
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 8, 2, dtype=torch.float32, device="cuda") / 8))
    axis_positions = torch.randint(0, 64, (3, 1, total), device="cuda").float()
    raw = axis_positions[..., None] * inv_freq

    def rotary(lo: int, hi: int) -> torch.Tensor:
        freqs = raw[:, :, lo:hi]
        if raw_freqs:
            return freqs.contiguous()
        merged = freqs[0].clone()
        merged[..., 1:3:3] = freqs[1][..., 1:3:3]
        merged[..., 2:3:3] = freqs[2][..., 2:3:3]
        return torch.cat((merged, merged), dim=-1)[..., None, :].transpose(0, 1).contiguous()

    with torch.no_grad():
        packed = indexer(hidden_states, positions, rotary(0, total), cu_seqlens=cu)
        for i, length in enumerate(lens):
            lo = int(cu[i])
            alone = indexer(
                hidden_states[lo : lo + length].contiguous(),
                positions[lo : lo + length].contiguous(),
                rotary(lo, lo + length),
                cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
            )
            shifted = torch.where(alone >= 0, alone + lo, alone)
            for row in range(length):
                got = {int(t) for t in packed[lo + row].tolist() if t >= 0}
                want = {int(t) for t in shifted[row].tolist() if t >= 0}
                assert got == want, f"sequence {i} row {row}: packed {sorted(got)} != alone {sorted(want)}"


@pytest.mark.parametrize("raw_freqs", [False, True])
def test_mrope_projection_matches_the_hf_rotation(raw_freqs):
    """HF rotates a query by its own T/H/W position and a compressed key by its block's first token's."""
    if not torch.cuda.is_available():
        pytest.skip("indexer projection needs a CUDA device (TELinear)")

    from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
    from megatron.core.transformer.transformer_config import TransformerConfig

    from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import Qwen38NextQSAIndexer

    hidden, head_dim, rotary_dim, section = 64, 128, 64, [11, 11, 10]
    config = TransformerConfig(
        num_layers=1,
        hidden_size=hidden,
        num_attention_heads=4,
        params_dtype=torch.bfloat16,
        bf16=True,
        mrope_section=section,
        mrope_interleaved=True,
    )
    config.qwen3_8_next_indexer_n_heads = 2
    config.qwen3_8_next_indexer_kv_heads = 1
    config.qwen3_8_next_indexer_head_dim = head_dim
    config.qwen3_8_next_indexer_budget = 16
    config.qwen3_8_next_indexer_compress_ratio = RATIO
    indexer = Qwen38NextQSAIndexer(config, layer_number=1).cuda()

    # Three text tokens, a 5x7 image grid at one T, then text that resumes past the grid.
    grid_h, grid_w = torch.meshgrid(torch.arange(3, 8), torch.arange(3, 10), indexing="ij")
    text_before, text_after = torch.arange(3), torch.arange(10, 16)
    position_ids = torch.stack(
        [
            torch.cat([text_before, torch.full((35,), 3), text_after]),
            torch.cat([text_before, grid_h.flatten(), text_after]),
            torch.cat([text_before, grid_w.flatten(), text_after]),
        ]
    )[:, None, :].cuda()
    total = position_ids.shape[-1]

    mrope = MultimodalRotaryEmbedding(
        kv_channels=rotary_dim, rotary_percent=1.0, rotary_base=1e7, interleaved_mrope=True
    )
    rows = mrope(position_ids, section, return_raw_freqs=raw_freqs)

    inv_freq = 1.0 / (1e7 ** (torch.arange(0, rotary_dim, 2, dtype=torch.float, device="cuda") / rotary_dim))
    freqs = position_ids[..., None].float() * inv_freq
    merged = freqs[0].clone()
    for axis, offset in ((1, 1), (2, 2)):
        channels = slice(offset, section[axis] * 3, 3)
        merged[..., channels] = freqs[axis][..., channels]
    cos, sin = merged[0].cos(), merged[0].sin()

    def hf_rotate(x: torch.Tensor, token_rows: torch.Tensor) -> torch.Tensor:
        c, s = cos[token_rows][:, None, :].to(x.dtype), sin[token_rows][:, None, :].to(x.dtype)
        half = rotary_dim // 2
        x1, x2 = x[..., :half], x[..., half:rotary_dim]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., rotary_dim:]], dim=-1)

    torch.manual_seed(0)
    hidden_states = torch.randn(total, hidden, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(total, device="cuda")
    with torch.no_grad():
        q, block_k = indexer.project_qk(hidden_states, positions, rows)
        unrotated_q, unrotated_k = indexer.project_qk(hidden_states, positions, torch.zeros_like(rows))

    block_first_token = torch.arange(0, total, RATIO, device="cuda")[: block_k.shape[0]]
    torch.testing.assert_close(q, hf_rotate(unrotated_q, positions), rtol=0, atol=0)
    torch.testing.assert_close(block_k, hf_rotate(unrotated_k[:, None, :], block_first_token)[:, 0], rtol=0, atol=0)
    assert not torch.equal(q, unrotated_q)
