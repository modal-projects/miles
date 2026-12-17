"""Tests for toggleable Frontier fused native-LoRA paths (130) and CuTeDSL (#67) non-double-wrap."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.config import LoRAConfig
from miles.backends.megatron_utils.lora.native.modules.gdn import (
    LoRAGDNInProj,
    attach_projection_delta,
    use_fused_gdn_lora,
)
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRALinear,
    LoRASplitQKV,
    attach_adapter_forward,
    build_adapter,
    use_fused_dense_lora,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout


@pytest.mark.parametrize(
    ("cutedsl_gen", "fused_env", "expected"),
    [
        (None, None, True),
        ("off", None, True),
        ("gen0_stock", None, True),
        (None, "0", False),
        (None, "false", False),
        (None, "1", True),
        ("gen1_cutedsl_moe", None, False),
        ("gen1_cutedsl_moe", "1", True),
        ("gen2_cutedsl_full", None, False),
        ("gen2_cutedsl_full", "1", False),
        ("gen3_cutedsl_hc_tf32", "1", False),
        ("gen4_cutedsl_system", "1", False),
    ],
)
def test_use_fused_dense_lora_respects_cutedsl_and_never_double_wraps(monkeypatch, cutedsl_gen, fused_env, expected):
    monkeypatch.delenv("MILES_CUTEDSL_MULTILORA_GEN", raising=False)
    monkeypatch.delenv("SPINDLE_MULTILORA_KERNEL_GEN", raising=False)
    monkeypatch.delenv("MILES_FUSED_DENSE_LORA", raising=False)
    if cutedsl_gen is not None:
        monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", cutedsl_gen)
    if fused_env is not None:
        monkeypatch.setenv("MILES_FUSED_DENSE_LORA", fused_env)
    assert use_fused_dense_lora() is expected


@pytest.mark.parametrize(("val", "expected"), [(None, True), ("1", True), ("0", False), ("off", False)])
def test_use_fused_gdn_lora_toggle(monkeypatch, val, expected):
    monkeypatch.delenv("MILES_FUSED_GDN_LORA", raising=False)
    if val is not None:
        monkeypatch.setenv("MILES_FUSED_GDN_LORA", val)
    assert use_fused_gdn_lora() is expected


def _ctx(*, num_slots: int | None = 3, rank: int = 4, hidden: int = 8, tp_size: int = 1, sp: bool = False):
    return AttachContext(
        lora=LoRAConfig(rank=rank, alpha=8, dropout=0.0, target_modules=None, num_slots=num_slots),
        transformer_config=SimpleNamespace(hidden_size=hidden, sequence_parallel=sp),
        tp_size=tp_size,
        tp_rank=0,
        naming=None,
    )


def test_dense_multi_lora_fused_and_unfused_match_and_skip_idle_slots(monkeypatch):
    """Fused dense path matches baseline forward/grads and preserves #59 idle-slot skipping."""
    torch.manual_seed(0)
    monkeypatch.delenv("MILES_CUTEDSL_MULTILORA_GEN", raising=False)
    ctx = _ctx(num_slots=3, rank=4, hidden=8)

    class _Host(nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(16, 8))

        def forward(self, x):
            return x @ self.weight.t(), None

    host = _Host()
    adapter = build_adapter(
        lambda sc: LoRASplitQKV(
            hf_prefix="model.layers.0.self_attn.",
            reference=host.weight,
            context=sc,
            projections=(
                ProjectionSpec("q_proj", "q", ShardLayout.COLUMN),
                ProjectionSpec("k_proj", "k", ShardLayout.COLUMN),
                ProjectionSpec("v_proj", "v", ShardLayout.COLUMN),
            ),
            num_q=2,
            num_kv=1,
            head_dim=4,
        ),
        ctx,
    )
    for slot in range(3):
        adapter.init_slot(slot, rank := 4, 8.0)
        with torch.no_grad():
            for name, p in adapter.adapters[slot].named_parameters():
                if name.endswith("_B"):
                    p.normal_()
    # Slot 1 is idle (0 tokens).
    adapter.token_counts_by_slot = (3, 0, 2)
    attach_adapter_forward(host, adapter)

    x_base = torch.randn(5, 1, 8)
    results = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("MILES_FUSED_DENSE_LORA", flag)
        host.zero_grad()
        adapter.zero_grad()
        x = x_base.clone().requires_grad_(True)
        out, _ = host(x)
        out.sum().backward()
        # Idle slot 1 MUST have no gradients under both paths (#59).
        for p in adapter.adapters[1].parameters():
            assert p.grad is None, f"idle slot got gradient under MILES_FUSED_DENSE_LORA={flag}"
        grads = {
            name: p.grad.clone()
            for slot in (0, 2)
            for name, p in adapter.adapters[slot].named_parameters()
            if p.grad is not None
        }
        results[flag] = (out.detach(), x.grad.clone(), grads)

    torch.testing.assert_close(results["1"][0], results["0"][0])
    torch.testing.assert_close(results["1"][1], results["0"][1])
    assert results["1"][2].keys() == results["0"][2].keys()
    for name in results["0"][2]:
        torch.testing.assert_close(results["1"][2][name], results["0"][2][name])

    # Directly exercise the grouped down + up_add path on CPU and verify exact parity + idle-slot skip.
    host.zero_grad()
    adapter.zero_grad()
    x_grp = x_base.clone().requires_grad_(True)
    base_out = x_grp @ host.weight.t()
    rows = x_grp.reshape(-1, x_grp.shape[-1])
    down = adapter._grouped_project_down(rows)
    out_grp = adapter._grouped_up_add(base_out, down, lambda a, sc: a._packed_b(scale=sc))
    out_grp.sum().backward()
    for p in adapter.adapters[1].parameters():
        assert p.grad is None, "idle slot got gradient in _grouped_project_down/_grouped_up_add"
    torch.testing.assert_close(out_grp.detach(), results["0"][0])
    torch.testing.assert_close(x_grp.grad, results["0"][1])


def test_gdn_in_proj_fused_and_unfused_match_and_disable_sp_bottleneck(monkeypatch):
    """GDN fused in_proj matches fallback forward/grads, skips idle slots, and never SP-gathers down."""
    torch.manual_seed(1)
    monkeypatch.delenv("MILES_CUTEDSL_MULTILORA_GEN", raising=False)
    ctx = _ctx(num_slots=3, rank=4, hidden=8)

    class _FakeGDN(nn.Module):
        def __init__(self):
            super().__init__()
            self.local = SimpleNamespace(
                num_k_heads=2,
                num_v_heads=2,
                head_k_dim=4,
                head_v_dim=4,
                key_dim=8,
                value_dim=8,
                qkv_dim=24,
            )
            self.in_proj_widths = (24, 8, 2, 2)
            self.in_proj_qkv = nn.Linear(8, 24, bias=False)
            self.in_proj_z = nn.Linear(8, 8, bias=False)
            self.in_proj_b = nn.Linear(8, 2, bias=False)
            self.in_proj_a = nn.Linear(8, 2, bias=False)

        def project(self, x):
            return (self.in_proj_qkv(x), self.in_proj_z(x), self.in_proj_b(x), self.in_proj_a(x))

    gdn = _FakeGDN()
    projs = (
        ProjectionSpec("in_proj_q", "q", ShardLayout.COLUMN),
        ProjectionSpec("in_proj_k", "k", ShardLayout.COLUMN),
        ProjectionSpec("in_proj_v", "v", ShardLayout.COLUMN),
        ProjectionSpec("in_proj_z", "z", ShardLayout.COLUMN),
        ProjectionSpec("in_proj_b", "b", ShardLayout.COLUMN),
        ProjectionSpec("in_proj_a", "a", ShardLayout.COLUMN),
    )
    adapter = build_adapter(
        lambda sc: LoRAGDNInProj(hf_prefix="model.layers.0.linear_attn.", gdn=gdn, context=sc, projections=projs),
        ctx,
    )
    for slot in range(3):
        adapter.init_slot(slot, 4, 8.0)
        with torch.no_grad():
            for name, p in adapter.adapters[slot].named_parameters():
                if name.endswith("_B"):
                    p.normal_()
    adapter.token_counts_by_slot = (2, 0, 3)
    attach_projection_delta(gdn, adapter)

    # Verify _use_sp_bottleneck_gather is always False on LoRAGDNInProj even with SP + TP > 1.
    sp_ctx = _ctx(num_slots=None, rank=4, hidden=8, tp_size=2, sp=True)
    sp_single = LoRAGDNInProj(hf_prefix="model.layers.0.linear_attn.", gdn=gdn, context=sp_ctx, projections=projs)
    assert sp_single._use_sp_bottleneck_gather() is False

    x_base = torch.randn(5, 1, 8)
    results = {}
    for flag in ("0", "1"):
        monkeypatch.setenv("MILES_FUSED_GDN_LORA", flag)
        gdn.zero_grad()
        adapter.zero_grad()
        x = x_base.clone().requires_grad_(True)
        outs = gdn.project(x)
        sum(o.sum() for o in outs).backward()
        for p in adapter.adapters[1].parameters():
            assert p.grad is None, f"idle slot got gradient under MILES_FUSED_GDN_LORA={flag}"
        grads = {
            f"{slot}.{name}": p.grad.clone()
            for slot in (0, 2)
            for name, p in adapter.adapters[slot].named_parameters()
            if p.grad is not None
        }
        results[flag] = (tuple(o.detach() for o in outs), x.grad.clone(), grads)

    for a, b in zip(results["1"][0], results["0"][0], strict=True):
        torch.testing.assert_close(a, b)
    torch.testing.assert_close(results["1"][1], results["0"][1])
    assert results["1"][2].keys() == results["0"][2].keys()
    for name in results["0"][2]:
        torch.testing.assert_close(results["1"][2][name], results["0"][2][name])
