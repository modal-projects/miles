"""The Qwen3.8-Next QSA indexer must select for a packed sequence as it does alone, under RoPE and mRoPE."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=20, suite="stage-b-2-gpu-h200", labels=["miles-plugin"], hardware=["hopper", "blackwell"], num_gpus=1
)

import pytest
import torch
from megatron.core.models.common.embeddings.rotary_pos_embedding import MultimodalRotaryEmbedding
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor

from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import Qwen38NextQSAIndexer

RATIO = 4


def _indexer(head_dim: int = 32, **mrope) -> Qwen38NextQSAIndexer:
    config = TransformerConfig(
        num_layers=1, hidden_size=64, num_attention_heads=4, params_dtype=torch.bfloat16, bf16=True, **mrope
    )
    config.qwen3_8_next_indexer_n_heads = 2
    config.qwen3_8_next_indexer_kv_heads = 1
    config.qwen3_8_next_indexer_head_dim = head_dim
    config.qwen3_8_next_indexer_budget = 16
    config.qwen3_8_next_indexer_compress_ratio = RATIO
    return Qwen38NextQSAIndexer(config, layer_number=1).cuda()


def _packed(lens: list[int]) -> tuple[Tensor, Tensor, Tensor]:
    """``cu_seqlens``, positions that restart per sequence, and random hidden states."""
    cu = torch.tensor([0, *lens]).cumsum(0).to(torch.int32).cuda()
    positions = torch.cat([torch.arange(length) for length in lens]).cuda()
    torch.manual_seed(0)
    return cu, positions, torch.randn(int(cu[-1]), 64, device="cuda", dtype=torch.bfloat16)


def _assert_packed_selection_matches_alone(indexer, lens, rotary_rows) -> None:
    """``rotary_rows(lo, hi)`` is the rotary input for packed tokens ``lo:hi``, or for all positions under RoPE."""
    cu, positions, hidden_states = _packed(lens)
    with torch.no_grad():
        packed = indexer(hidden_states, positions, rotary_rows(0, int(cu[-1])), cu_seqlens=cu)
        for i, length in enumerate(lens):
            lo = int(cu[i])
            alone = indexer(
                hidden_states[lo : lo + length].contiguous(),
                positions[lo : lo + length].contiguous(),
                rotary_rows(lo, lo + length),
                cu_seqlens=torch.tensor([0, length], dtype=torch.int32, device="cuda"),
            )
            shifted = torch.where(alone >= 0, alone + lo, alone)
            # a sequence scored alone can come back narrower, so compare token sets
            for row in range(length):
                got = {int(t) for t in packed[lo + row].tolist() if t >= 0}
                want = {int(t) for t in shifted[row].tolist() if t >= 0}
                assert got == want, f"sequence {i} row {row}: packed {sorted(got)} != alone {sorted(want)}"


@pytest.mark.parametrize("lens", [[37, 13], [64, 64], [1, 41]])
def test_qsa_indexer_packed_selection_equals_single_sequence_runs(lens):
    """Full indexer: packed selection == per-sequence selection + token offset."""
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 8, 2, dtype=torch.float32, device="cuda") / 8))
    freqs = torch.outer(torch.arange(sum(lens), dtype=torch.float32, device="cuda"), inv_freq)
    table = torch.cat((freqs, freqs), dim=-1)[:, None, None, :]

    _assert_packed_selection_matches_alone(_indexer(), lens, lambda lo, hi: table)


@pytest.mark.parametrize("raw_freqs", [False, True])
def test_qsa_indexer_mrope_selection_equals_single_sequence_runs(raw_freqs):
    """Under mRoPE every packed token has its own rotary row: a sequence must select as it does alone."""
    lens = [37, 13, 22]
    # Image-like positions: the three axes disagree, and nothing ties a token's row to its text position.
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 8, 2, dtype=torch.float32, device="cuda") / 8))
    axis_positions = torch.randint(0, 64, (3, 1, sum(lens)), device="cuda").float()
    raw = axis_positions[..., None] * inv_freq

    def rotary_rows(lo: int, hi: int) -> Tensor:
        freqs = raw[:, :, lo:hi]
        if raw_freqs:
            return freqs.contiguous()
        merged = freqs[0].clone()
        merged[..., 1:3:3] = freqs[1][..., 1:3:3]
        merged[..., 2:3:3] = freqs[2][..., 2:3:3]
        return torch.cat((merged, merged), dim=-1)[..., None, :].transpose(0, 1).contiguous()

    indexer = _indexer(mrope_section=[2, 1, 1], mrope_interleaved=True)
    _assert_packed_selection_matches_alone(indexer, lens, rotary_rows)


@pytest.mark.parametrize("raw_freqs", [False, True])
def test_qsa_indexer_mrope_projection_matches_the_hf_rotation(raw_freqs):
    """A query rotates by its own T/H/W position and a compressed key by its block's first token's.

    The reference is the Hugging Face Qwen4 rotation written out here, not a call into transformers.
    """
    rotary_dim, section = 64, [11, 11, 10]
    indexer = _indexer(head_dim=128, mrope_section=section, mrope_interleaved=True)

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

    def hf_rotate(x: Tensor, token_rows: Tensor) -> Tensor:
        c, s = cos[token_rows][:, None, :].to(x.dtype), sin[token_rows][:, None, :].to(x.dtype)
        half = rotary_dim // 2
        x1, x2 = x[..., :half], x[..., half:rotary_dim]
        return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s, x[..., rotary_dim:]], dim=-1)

    torch.manual_seed(0)
    hidden_states = torch.randn(total, 64, device="cuda", dtype=torch.bfloat16)
    positions = torch.arange(total, device="cuda")
    with torch.no_grad():
        q, block_k = indexer.project_qk(hidden_states, positions, rows)
        unrotated_q, unrotated_k = indexer.project_qk(hidden_states, positions, torch.zeros_like(rows))

    block_first_token = torch.arange(0, total, RATIO, device="cuda")[: block_k.shape[0]]
    torch.testing.assert_close(q, hf_rotate(unrotated_q, positions), rtol=0, atol=0)
    torch.testing.assert_close(block_k, hf_rotate(unrotated_k[:, None, :], block_first_token)[:, 0], rtol=0, atol=0)
    assert not torch.equal(q, unrotated_q)
