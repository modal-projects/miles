"""Unit tests for Blackwell CuTeDSL multi-LoRA tile scheduling and HC frozen-grad skipping."""

from __future__ import annotations

import pytest
import torch

import miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora as modules
import miles.kernels.lora.cutedsl_multilora as kernels
from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import _has_real_bias, active_generation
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

    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "gen4_cutedsl_system")
    assert active_generation() == "gen4_cutedsl_system"

    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", "invalid_gen")
    with pytest.raises(ValueError, match="Unknown multi-LoRA CuTeDSL generation"):
        active_generation()


def _tile_rows(table):
    for r0, length, expert, slot in table.tiles[: int(table.num_tiles.item())].tolist():
        yield slice(r0, r0 + length), expert, slot


def _scale(scales, slot):
    return 1.0 if scales is None else float(scales[slot])


def _ref_shrink(x, w, table, *, n, k, b_major="K", scales=None, x_col_offset=0):
    S, E = table.num_slots, table.num_experts
    kernels.CuteTileGroupedShrink(k=k, n=n, num_experts=E, num_slots=S, b_major=b_major)
    w = w.view(S, E, n, k) if b_major == "K" else w.view(S, E, k, n).transpose(-1, -2)
    z = x.new_zeros((x.shape[0], n))
    for rows, e, s in _tile_rows(table):
        z[rows] = _scale(scales, s) * x[rows, x_col_offset : x_col_offset + k] @ w[s, e].T
    return z


def _ref_expand_add_(z, w, out, table, *, k, w_major="K", split_gate_up=False, scales=None):
    S, E, n_out = table.num_slots, table.num_experts, out.shape[1]
    kernels.CuteTileGroupedExpandAdd(
        k=k, n_out=n_out, num_experts=E, num_slots=S, w_major=w_major, split_gate_up=split_gate_up
    )
    w = w.view(S, E, n_out, k) if w_major == "K" else w.view(S, E, k, n_out).transpose(-1, -2)
    half = n_out // 2
    for rows, e, s in _tile_rows(table):
        if split_gate_up:
            out[rows, :half] += _scale(scales, s) * z[rows, :k] @ w[s, e, :half].T
            out[rows, half:] += _scale(scales, s) * z[rows, k : 2 * k] @ w[s, e, half:].T
        else:
            out[rows] += _scale(scales, s) * z[rows, :k] @ w[s, e].T
    return out


def _ref_wgrad(x, y, table, *, mw, nw, x_col_offset=0, y_col_offset=0, transpose_out=False, scales=None):
    S, E = table.num_slots, table.num_experts
    kernels.CuteTileGroupedWgrad(mw=mw, nw=nw, num_experts=E, num_slots=S)
    dw = x.new_zeros((S, E, mw, nw))
    for rows, e, s in _tile_rows(table):
        xs = x[rows, x_col_offset : x_col_offset + mw]
        dw[s, e] += _scale(scales, s) * xs.T @ y[rows, y_col_offset : y_col_offset + nw]
    return dw.transpose(-1, -2) if transpose_out else dw


@pytest.mark.parametrize("rank", [32, 64])
def test_dense_gate_up_lora_matches_reference(monkeypatch: pytest.MonkeyPatch, rank: int) -> None:
    """Only rank 32 takes the fused gate/up kernels; every rank must match the reference."""
    split_calls = []

    def expand_add_(*args, split_gate_up=False, **kwargs):
        split_calls.append(split_gate_up)
        return _ref_expand_add_(*args, split_gate_up=split_gate_up, **kwargs)

    monkeypatch.setattr(modules, "cute_tile_shrink", _ref_shrink)
    monkeypatch.setattr(modules, "cute_tile_expand_add_", expand_add_)
    monkeypatch.setattr(modules, "cute_tile_wgrad", _ref_wgrad)

    torch.manual_seed(0)
    counts, k_in, width = (200, 77), 128, 128
    table = build_dense_tile_table(counts, device=torch.device("cpu"), bm=128)
    f64 = torch.float64
    scales = torch.tensor([0.5, 2.0], dtype=f64)
    x = torch.randn(sum(counts), k_in, dtype=f64, requires_grad=True)
    w_base = torch.randn(2 * width, k_in, dtype=f64)
    A = [(0.1 * torch.randn(rank, k_in, dtype=f64)).requires_grad_() for _ in range(4)]
    B = [(0.1 * torch.randn(width, rank, dtype=f64)).requires_grad_() for _ in range(4)]

    out = modules._CuTeDenseAdd.apply(x @ w_base.T, x, scales, table, (width, width), None, None, None, *A, *B)
    grads = torch.autograd.grad(out.square().sum(), (x, *A, *B))

    lora = [
        scales[s] * torch.cat([xs @ A[2 * s + b].T @ B[2 * s + b].T for b in (0, 1)], dim=1)
        for s, xs in enumerate(x.split(counts))
    ]
    ref = x @ w_base.T + torch.cat(lora)
    ref_grads = torch.autograd.grad(ref.square().sum(), (x, *A, *B))

    assert any(split_calls) == (rank == 32)
    torch.testing.assert_close(out, ref)
    for got, want in zip(grads, ref_grads, strict=True):
        torch.testing.assert_close(got, want)
