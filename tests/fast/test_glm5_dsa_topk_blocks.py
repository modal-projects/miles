"""Verify GLM-5 DSA indexer top-k block sizing and score-buffer release without Megatron imports."""

import ast
import gc
import weakref
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


def _load_dsa_forward(namespace):
    path = Path(__file__).resolve().parents[2] / "miles_plugins/models/glm5/glm5.py"
    tree = ast.parse(path.read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "DSAMultiLatentAttention")
    method = next(node for node in cls.body if isinstance(node, ast.FunctionDef) and node.name == "forward")
    exec(compile(ast.Module(body=[method], type_ignores=[]), str(path), "exec"), namespace)
    return namespace["forward"]


@pytest.mark.parametrize(
    ("seq_len", "key_len", "replay_enabled", "expected_blocks"),
    [
        (16384, 16384, False, [8192, 8192]),
        (10000, 131073, False, [4096, 4096, 1808]),
        (10000, 131073, True, [10000]),
    ],
    ids=["short_kv_8192", "long_kv_4096", "replay_single_block"],
)
def test_dsa_topk_releases_prior_block_logits_before_next_allocation(
    seq_len: int, key_len: int, replay_enabled: bool, expected_blocks: list[int]
) -> None:
    live_refs: list[weakref.ref] = []
    coexisting_at_alloc: list[int] = []
    block_rows: list[int] = []

    def fake_indexer_logits(q_blk, k, w_blk, starts, ends, clean_logits=True):
        gc.collect()
        coexisting_at_alloc.append(sum(1 for ref in live_refs if ref() is not None))
        block_rows.append(q_blk.shape[0])
        buf = torch.empty((q_blk.shape[0], 4), dtype=torch.float32)
        live_refs.append(weakref.ref(buf))
        return buf

    def fake_topk_fn(logits, topk, starts, ends):
        return torch.zeros((logits.shape[0], topk), dtype=torch.int32)

    forward = _load_dsa_forward(
        {
            "torch": torch,
            "indexer_replay_manager": SimpleNamespace(
                enabled=replay_enabled, get_topk_fn=lambda fn, return_probs=False: fn
            ),
            "get_dsa_topk_fn": lambda backend: fake_topk_fn,
            "indexer_logits": fake_indexer_logits,
            "causal_ranges": lambda cu: (
                torch.zeros(seq_len, dtype=torch.int64),
                torch.arange(1, seq_len + 1, dtype=torch.int64),
            ),
            "scatter_to_sequence_parallel_region": lambda t, group=None: t,
            "parallel_state": SimpleNamespace(get_context_parallel_group=lambda: None),
            "sparse_attention": lambda q, kv, topk, scale, d_v: torch.zeros((1, q.shape[1], q.shape[2], d_v)),
        }
    )

    # Zero-stride views avoid allocating multi-hundred-MB tensors while presenting the real key_len shape.
    index_k = torch.zeros(1, 1, 2).expand(key_len, 1, 2)
    model = SimpleNamespace(
        index_share=False,
        topk_backend="torch",
        index_topk=4,
        softmax_scale=1.0,
        config=SimpleNamespace(kv_lora_rank=2),
        recompute_up_proj=False,
        linear_proj=lambda x: (x, None),
        get_absorb_query_key_value_tensors=lambda *a, **kw: (
            torch.zeros(seq_len, 1, 2),
            torch.zeros(seq_len, 1, 2),
            torch.zeros(1, 2, 2),
            torch.zeros(seq_len, 1, 2),
            index_k,
            torch.zeros(seq_len, 1),
        ),
    )
    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, seq_len]))
    forward(model, torch.zeros(seq_len, 1, 2), None, packed_seq_params=packed)

    assert block_rows == expected_blocks
    assert coexisting_at_alloc == [0] * len(expected_blocks)
