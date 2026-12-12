"""Unit tests for Blackwell CuTeDSL multi-LoRA tile scheduling and HC frozen-grad skipping."""

from __future__ import annotations

import pytest
import torch

from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import (
    _has_real_bias,
    active_generation,
)
from miles.kernels.lora.cutedsl_multilora import build_dense_tile_table


def test_build_dense_tile_table_multi_slot_and_empty_slot() -> None:
    counts = (300, 0, 128, 17)
    table = build_dense_tile_table(counts, device=torch.device("cpu"), bm=128)

    assert table.num_slots == 4
    assert table.num_experts == 1
    assert table.num_rows == sum(counts)
    assert table.num_tiles.item() == 5  # 3 (slot 0) + 0 (slot 1) + 1 (slot 2) + 1 (slot 3)

    expected_tiles = [
        [0, 128, 0, 0],
        [128, 128, 0, 0],
        [256, 44, 0, 0],
        [300, 128, 0, 2],
        [428, 17, 0, 3],
    ]
    assert table.tiles.tolist() == expected_tiles
    assert table.pair_head.tolist() == [0, -1, 3, 4]
    assert table.tile_next.tolist() == [1, 2, -1, -1, -1]


def test_build_dense_tile_table_all_empty() -> None:
    table = build_dense_tile_table((0, 0, 0, 0), device=torch.device("cpu"), bm=128)
    assert table.num_rows == 0
    assert table.num_tiles.item() == 0
    assert table.pair_head.tolist() == [-1, -1, -1, -1]


def test_has_real_bias_distinguishes_empty_te_placeholder() -> None:
    class _Mod(torch.nn.Module):
        def __init__(self, b: torch.Tensor | None) -> None:
            super().__init__()
            self.bias0 = b

    assert not _has_real_bias(_Mod(None))
    assert not _has_real_bias(_Mod(torch.empty(0)))
    assert _has_real_bias(_Mod(torch.zeros(16)))


def test_active_generation_env_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MILES_CUTEDSL_MULTILORA_GEN", raising=False)
    monkeypatch.delenv("SPINDLE_MULTILORA_KERNEL_GEN", raising=False)
    assert active_generation() is None

    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "gen5_cutedsl_qsa_cache")
    assert active_generation() == "gen5_cutedsl_qsa_cache"

    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "invalid_gen")
    with pytest.raises(ValueError, match="Unknown multi-LoRA CuTeDSL generation"):
        active_generation()
