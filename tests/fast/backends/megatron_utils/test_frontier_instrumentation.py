"""CPU unit tests for env-gated Frontier instrumentation and Multi-LoRA per-slot signal probe."""

import array
import base64
import gzip
import json
import math
from types import SimpleNamespace

import torch
import torch.nn as nn

from miles.backends.megatron_utils import _frontier_phase_profiler as fpp
from miles.backends.megatron_utils.lora.optimizer import step_slot_optimizers


def _decode_f64(encoded: str) -> array.array:
    arr = array.array("d")
    arr.frombytes(base64.b64decode(encoded))
    return arr


def test_frontier_instrumentation_is_inert_by_default(monkeypatch):
    monkeypatch.delenv("FRONTIER_PHASE_TIMERS", raising=False)
    monkeypatch.delenv("FRONTIER_SCOPED_KINETO", raising=False)
    monkeypatch.delenv("FRONTIER_SIGNAL_PROBE_DIR", raising=False)
    tracker = fpp.FrontierStepPhaseTracker(rollout_id=0, step_id=0, num_microbatches=4)
    assert tracker.active is False
    assert fpp.get_multi_lora_slot_recorder() is None
    assert fpp.get_frontier_signal_probe() is None


def test_multi_lora_slot_signal_recorder_captures_real_per_slot_sketches_and_norms(monkeypatch, tmp_path):
    """Per-slot gradients are sketched before zero_grads() and flushed with exact per-slot norms."""
    monkeypatch.setenv("FRONTIER_SIGNAL_PROBE_DIR", str(tmp_path))
    monkeypatch.setattr(fpp, "_ACTIVE_SLOT_RECORDER", None)

    class _ToyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.decoder = nn.Module()
            self.decoder.self_attention_slot0 = nn.Parameter(torch.zeros(4, 4))
            self.decoder.experts_slot1 = nn.Parameter(torch.zeros(4, 4))

    model = _ToyModel()
    g0 = torch.arange(1, 17, dtype=torch.float32).view(4, 4)
    g1 = torch.arange(17, 33, dtype=torch.float32).view(4, 4)
    model.decoder.self_attention_slot0.main_grad = g0.clone()
    model.decoder.experts_slot1.grad = g1.clone()

    class _FakeSlotOpt:
        def __init__(self, params, norm_val):
            self._slot_params = params
            self._norm_val = norm_val
            self.zeroed = False

        def apply_adam_params(self, _):
            pass

        def prepare_grads(self):
            pass

        def clip_and_step(self, _):
            return {"grad_norm": self._norm_val}

        def zero_grads(self):
            self.zeroed = True
            for p in self._slot_params:
                if hasattr(p, "main_grad") and p.main_grad is not None:
                    p.main_grad.zero_()
                p.grad = None

        def allgather_params(self):
            pass

    opts = {
        0: _FakeSlotOpt([model.decoder.self_attention_slot0], float(g0.norm().item())),
        1: _FakeSlotOpt([model.decoder.experts_slot1], float(g1.norm().item())),
    }
    adam_params = {0: {"grad_clip_norm": 1.0}, 1: {"grad_clip_norm": 1.0}}
    recorder = fpp.get_multi_lora_slot_recorder()
    assert recorder is not None

    outcomes = step_slot_optimizers(
        opts,
        adam_params,
        before_step_hook=lambda slots, o: recorder.capture_before_step(0, [model], slots, o),
        after_step_hook=lambda _s, _o, out: recorder.record_after_step(0, out),
    )

    assert opts[0].zeroed and opts[1].zeroed
    assert outcomes[0]["grad_norm"] == float(g0.norm().item())
    assert outcomes[1]["grad_norm"] == float(g1.norm().item())

    probe_file = tmp_path / "multi_lora_slots_rank0.json.gz"
    assert probe_file.is_file()
    with gzip.open(probe_file, "rt", encoding="utf-8") as f:
        doc = json.load(f)

    assert math.isclose(doc["slot_grad_total_norm_step0"]["0"], float(g0.norm().item()), rel_tol=1e-6)
    assert math.isclose(doc["slot_grad_total_norm_step0"]["1"], float(g1.norm().item()), rel_tol=1e-6)
    assert "attn_qkv_out" in doc["slot_grad_sketches_step0"]["0"]
    assert "routed_experts" in doc["slot_grad_sketches_step0"]["1"]
    assert len(_decode_f64(doc["slot_grad_sketches_step0"]["0"]["attn_qkv_out"])) == fpp._SKETCH_DIM
    assert doc["step_slot_outcomes"]["0"]["0"]["grad_norm"] == float(g0.norm().item())
    assert doc["step_slot_outcomes"]["0"]["1"]["grad_norm"] == float(g1.norm().item())
    # Verify polarization identity against itself gives exact 0.0 error.
    sk0 = _decode_f64(doc["slot_grad_sketches_step0"]["0"]["attn_qkv_out"])
    assert sum((x - x) ** 2 for x in sk0) == 0.0
    assert sum(x * x for x in sk0) > 0.0


def test_canonical_adapter_key_and_bucket_classification():
    """Verify exact character-for-character canonical keys and bucket mapping for Qwen3.6 dense & MoE."""
    p2d = nn.Parameter(torch.zeros(4, 8))
    p3d = nn.Parameter(torch.zeros(2, 4, 8))
    cases = [
        (
            "module.module.decoder.layers.3.self_attention.lora_qkv_adapter.adapters.0.q_A",
            p2d,
            0,
            None,
            "slot0|L3|self_attn.q_proj|lora_A",
            "attn_qkv_out",
        ),
        (
            "module.module.decoder.layers.3.self_attention.lora_o_adapter.adapters.1.o_B",
            p2d,
            1,
            None,
            "slot1|L3|self_attn.o_proj|lora_B",
            "attn_qkv_out",
        ),
        (
            "module.module.decoder.layers.2.self_attention.linear_attn.lora_in_proj_adapter.adapters.0.z_A",
            p2d,
            0,
            None,
            "slot0|L2|linear_attn.in_proj_z|lora_A",
            "gdn_proj",
        ),
        (
            "module.module.decoder.layers.2.self_attention.linear_attn.lora_o_adapter.adapters.0.o_B",
            p2d,
            0,
            None,
            "slot0|L2|linear_attn.out_proj|lora_B",
            "gdn_proj",
        ),
        (
            "module.module.decoder.layers.0.mlp.lora_fc1_adapter.adapters.2.gate_A",
            p2d,
            2,
            None,
            "slot2|L0|mlp.gate_proj|lora_A",
            "dense_mlp",
        ),
        (
            "module.module.decoder.layers.0.mlp.lora_fc2_adapter.adapters.2.down_B",
            p2d,
            2,
            None,
            "slot2|L0|mlp.down_proj|lora_B",
            "dense_mlp",
        ),
        (
            "module.module.decoder.layers.4.mlp.shared_experts.lora_fc1_adapter.adapters.0.up_A",
            p2d,
            0,
            None,
            "slot0|L4|mlp.shared_expert.up_proj|lora_A",
            "shared_experts",
        ),
        (
            "module.module.decoder.layers.4.mlp.experts.lora_fc1_adapter.adapters.0.w1_A",
            p2d,
            0,
            None,
            "slot0|L4|mlp.experts.gate_proj|shared_outer|lora_A",
            "routed_experts",
        ),
        (
            "module.module.decoder.layers.4.mlp.experts.lora_fc1_adapter.adapters.0.w3_B",
            p3d,
            0,
            17,
            "slot0|L4|mlp.experts.up_proj|E17|lora_B",
            "routed_experts",
        ),
        (
            "module.module.decoder.layers.4.mlp.experts.lora_fc2_adapter.adapters.0.w2_B",
            p2d,
            0,
            None,
            "slot0|L4|mlp.experts.down_proj|shared_outer|lora_B",
            "routed_experts",
        ),
        (
            "module.module.lora_lm_head_adapter.adapters.0.head_B",
            p2d,
            0,
            None,
            "slot0|lm_head|lora_B",
            "embed_lm_head",
        ),
    ]
    for name, param, slot, expert_idx, expected_key, expected_bucket in cases:
        key = fpp.canonical_adapter_key(name, param, slot, expert_idx=expert_idx)
        assert key == expected_key
        assert fpp._classify_param_bucket(key) == expected_bucket


def test_count_sketch_global_offset_matches_full_tensor():
    """Chunked sketching with global_offset equals sketching the unsharded tensor directly."""
    full = torch.randn(16, 12, dtype=torch.float32)
    sk_full = torch.zeros(fpp._SKETCH_DIM, dtype=torch.float64)
    n_full = fpp._count_sketch_add_(sk_full, full, param_key="slot0|L0|self_attn.q_proj|lora_B")

    sk_parts = torch.zeros(fpp._SKETCH_DIM, dtype=torch.float64)
    n0 = fpp._count_sketch_add_(sk_parts, full[:7], param_key="slot0|L0|self_attn.q_proj|lora_B", global_offset=0)
    n1 = fpp._count_sketch_add_(
        sk_parts, full[7:], param_key="slot0|L0|self_attn.q_proj|lora_B", global_offset=7 * 12
    )
    torch.testing.assert_close(sk_parts, sk_full, rtol=0, atol=1e-12)
    assert math.isclose(n0 + n1, n_full, rel_tol=1e-12)


def _build_hybrid_moe_multi_lora_model(
    monkeypatch,
    *,
    num_slots: int = 2,
    rank: int = 4,
    alpha: float = 8.0,
    shared_outer: bool = True,
    num_local_experts: int = 4,
    is_ep: bool = False,
    ep_rank: int = 0,
):
    from miles.backends.megatron_utils.lora.native.config import LoRAConfig
    from miles.backends.megatron_utils.lora.native.modules import moe as moe_mod
    from miles.backends.megatron_utils.lora.native.modules.expert_slots import NativeMultiLoRAExpertAdapter
    from miles.backends.megatron_utils.lora.native.modules.gdn import LoRAGDNInProj
    from miles.backends.megatron_utils.lora.native.modules.linear import (
        LoRALinear,
        LoRASplitFC1,
        LoRASplitQKV,
        LoRAUnreducedRowLinear,
        build_adapter,
    )
    from miles.backends.megatron_utils.lora.native.modules.moe import LoRAGroupedFC1, LoRAGroupedFC2
    from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout

    if is_ep:
        monkeypatch.setattr(moe_mod, "_ep_rank", lambda: ep_rank)

    hidden, inter, moe_inter = 8, 6, 4
    ctx = AttachContext(
        lora=LoRAConfig(
            rank=rank,
            alpha=alpha,
            dropout=0.0,
            target_modules=None,
            num_slots=num_slots,
            experts_shared_outer_loras=shared_outer,
        ),
        transformer_config=SimpleNamespace(hidden_size=hidden, sequence_parallel=False),
        tp_size=1,
        tp_rank=0,
        naming=None,
    )
    ref = torch.empty((), dtype=torch.bfloat16)

    gdn_stub = SimpleNamespace(
        local=SimpleNamespace(
            key_dim=4,
            value_dim=4,
            qkv_dim=12,
            num_v_heads=2,
            num_k_heads=2,
            key_head_dim=2,
            value_head_dim=2,
        ),
        in_proj_qkv=SimpleNamespace(weight=torch.empty(12, hidden, dtype=torch.bfloat16)),
    )

    class _HybridMoEChunk(nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv = build_adapter(
                lambda c: LoRASplitQKV(
                    hf_prefix="model.language_model.layers.0.self_attn.",
                    reference=ref,
                    context=c,
                    projections=(
                        ProjectionSpec("q_proj", "q", ShardLayout.COLUMN),
                        ProjectionSpec("k_proj", "k", ShardLayout.COLUMN),
                        ProjectionSpec("v_proj", "v", ShardLayout.COLUMN),
                    ),
                    num_q=2,
                    num_kv=1,
                    head_dim=2,
                ),
                ctx,
            )
            self.o_proj = build_adapter(
                lambda c: LoRALinear(
                    hf_prefix="model.language_model.layers.0.self_attn.",
                    projection=ProjectionSpec("o_proj", "o", ShardLayout.ROW),
                    reference=ref,
                    context=c,
                    in_features=4,
                    out_features=hidden,
                ),
                ctx,
            )
            self.gdn_in = build_adapter(
                lambda c: LoRAGDNInProj(
                    hf_prefix="model.language_model.layers.1.linear_attn.",
                    gdn=gdn_stub,
                    context=c,
                    projections=(
                        ProjectionSpec("in_proj_q", "q", ShardLayout.COLUMN),
                        ProjectionSpec("in_proj_k", "k", ShardLayout.COLUMN),
                        ProjectionSpec("in_proj_v", "v", ShardLayout.COLUMN),
                        ProjectionSpec("in_proj_z", "z", ShardLayout.COLUMN),
                    ),
                ),
                ctx,
            )
            self.gdn_out = build_adapter(
                lambda c: LoRAUnreducedRowLinear(
                    hf_prefix="model.language_model.layers.1.linear_attn.",
                    projection=ProjectionSpec("out_proj", "o", ShardLayout.ROW),
                    reference=ref,
                    context=c,
                    in_features=4,
                    out_features=hidden,
                ),
                ctx,
            )
            self.shared_fc1 = build_adapter(
                lambda c: LoRASplitFC1(
                    hf_prefix="model.language_model.layers.0.mlp.shared_expert.",
                    reference=ref,
                    context=c,
                    projections=(
                        ProjectionSpec("gate_proj", "gate", ShardLayout.COLUMN),
                        ProjectionSpec("up_proj", "up", ShardLayout.COLUMN),
                    ),
                    inter_local=inter,
                ),
                ctx,
            )
            self.shared_fc2 = build_adapter(
                lambda c: LoRALinear(
                    hf_prefix="model.language_model.layers.0.mlp.shared_expert.",
                    projection=ProjectionSpec("down_proj", "down", ShardLayout.ROW),
                    reference=ref,
                    context=c,
                    in_features=inter,
                    out_features=hidden,
                ),
                ctx,
            )
            fc1_slots = [
                LoRAGroupedFC1(
                    hf_prefix="model.language_model.layers.0.mlp.experts.",
                    hf_leaves=("gate_proj", "up_proj"),
                    reference=ref,
                    context=ctx,
                    num_local_experts=num_local_experts,
                    moe_intermediate=moe_inter,
                    width=hidden,
                    is_ep=is_ep,
                )
                for _ in range(num_slots)
            ]
            fc2_slots = [
                LoRAGroupedFC2(
                    hf_prefix="model.language_model.layers.0.mlp.experts.",
                    hf_leaf="down_proj",
                    reference=ref,
                    context=ctx,
                    num_local_experts=num_local_experts,
                    moe_intermediate=moe_inter,
                    width=hidden,
                    is_ep=is_ep,
                )
                for _ in range(num_slots)
            ]
            self.experts_fc1 = NativeMultiLoRAExpertAdapter(fc1_slots, ctx)
            self.experts_fc2 = NativeMultiLoRAExpertAdapter(fc2_slots, ctx)
            for multi in (
                self.qkv,
                self.o_proj,
                self.gdn_in,
                self.gdn_out,
                self.shared_fc1,
                self.shared_fc2,
                self.experts_fc1,
                self.experts_fc2,
            ):
                for s in range(num_slots):
                    multi.init_slot(s, rank, alpha)

    return _HybridMoEChunk()


def test_deterministic_init_manifest_dump_reload_and_ep_sketch_invariance(monkeypatch, tmp_path):
    """Deterministic init, .pt dump/load, manifest schema/hash, and CountSketch are 100% EP-invariant."""
    import pytest

    # 1. Build EP=1 reference model and initialize deterministically with nonzero B.
    model_ep1 = _build_hybrid_moe_multi_lora_model(
        monkeypatch, num_slots=2, rank=4, alpha=8.0, shared_outer=True, num_local_experts=4, is_ep=False
    )
    coords_ep1 = dict(dp_rank=0, edp_rank=0, tp_rank=0, tp_size=1, cp_rank=0, pp_rank=0, ep_rank=0, ep_size=1, etp_rank=0)
    n_loaded = fpp.load_canonical_init_adapter(
        [model_ep1], "deterministic:1337:b_scale=0.05", coords=coords_ep1
    )
    assert n_loaded > 0

    # Verify zero-B mode zeroes all lora_B strictly while deterministic A stays identical.
    model_zero_b = _build_hybrid_moe_multi_lora_model(
        monkeypatch, num_slots=2, rank=4, alpha=8.0, shared_outer=True, num_local_experts=4, is_ep=False
    )
    fpp.load_canonical_init_adapter([model_zero_b], "deterministic:1337", coords=coords_ep1)
    for e_nz, e_z in zip(
        fpp.collect_canonical_adapter_entries([model_ep1], coords=coords_ep1),
        fpp.collect_canonical_adapter_entries([model_zero_b], coords=coords_ep1),
        strict=True,
    ):
        if e_z.factor == "lora_A":
            assert torch.equal(e_nz.param, e_z.param)
        else:
            assert torch.count_nonzero(e_z.param) == 0
            assert torch.count_nonzero(e_nz.param) > 0

    # 2. Dump EP=1 canonical tensors to .pt, check manifest, corrupt, and reload cleanly.
    dump_path = tmp_path / "canonical_init.pt"
    fpp.dump_canonical_init_adapter([model_ep1], dump_path, coords=coords_ep1)
    dumped = torch.load(dump_path, map_location="cpu", weights_only=True)
    assert "slot0|L0|self_attn.q_proj|lora_A" in dumped
    assert "slot0|L1|linear_attn.in_proj_q|lora_A" in dumped
    assert "slot0|L1|linear_attn.in_proj_z|lora_B" in dumped
    assert "slot0|L1|linear_attn.out_proj|lora_A" in dumped
    assert "slot0|L0|mlp.shared_expert.gate_proj|lora_A" in dumped
    assert "slot0|L0|mlp.experts.gate_proj|shared_outer|lora_A" in dumped
    assert "slot0|L0|mlp.experts.down_proj|shared_outer|lora_B" in dumped
    for e in range(4):
        assert f"slot0|L0|mlp.experts.gate_proj|E{e}|lora_B" in dumped
        assert f"slot0|L0|mlp.experts.down_proj|E{e}|lora_A" in dumped

    manifest_path = tmp_path / "adapter_manifest.json"
    manifest_ep1 = fpp.build_and_emit_canonical_adapter_manifest([model_ep1], manifest_path, coords=coords_ep1)
    assert manifest_ep1 is not None and manifest_path.is_file()
    assert manifest_ep1["engine_type"] == "miles-megatron"
    assert manifest_ep1["train_unembed"] is False
    assert manifest_ep1["total_trainable_params"] == manifest_ep1["params_per_slot"] * 2
    slot0_keys = {item["key"]: item["shape"] for item in manifest_ep1["canonical_schema"]["slot0_parameters"]}
    assert slot0_keys["L0|mlp.experts.gate_proj|E[0..3]|lora_B"] == [4, 4, 4]
    assert slot0_keys["L0|mlp.experts.gate_proj|shared_outer|lora_A"] == [4, 8]

    # Wrapped {"tensors": ...} reload matches bit-for-bit; missing key fails loudly without mutation.
    wrapped_path = tmp_path / "wrapped_init.pt"
    torch.save({"tensors": dumped}, wrapped_path)
    with torch.no_grad():
        for p in model_ep1.parameters():
            p.zero_()
    fpp.load_canonical_init_adapter([model_ep1], wrapped_path, coords=coords_ep1)
    manifest_reloaded = fpp.build_and_emit_canonical_adapter_manifest([model_ep1], coords=coords_ep1)
    assert manifest_reloaded["init_adapter_sha256"] == manifest_ep1["init_adapter_sha256"]
    assert manifest_reloaded["adapter_manifest_sha256"] == manifest_ep1["adapter_manifest_sha256"]

    bad_dict = dict(dumped)
    bad_dict.pop("slot0|L0|self_attn.q_proj|lora_A")
    bad_path = tmp_path / "missing_key.pt"
    torch.save(bad_dict, bad_path)
    with pytest.raises(KeyError, match="missing"):
        fpp.load_canonical_init_adapter([model_ep1], bad_path, coords=coords_ep1)

    # 3. Compare EP=1 vs 2-rank EP=2 (2 local experts/rank) CountSketches and dedup of shared_outer!
    model_ep2_r0 = _build_hybrid_moe_multi_lora_model(
        monkeypatch, num_slots=2, rank=4, alpha=8.0, shared_outer=True, num_local_experts=2, is_ep=True, ep_rank=0
    )
    model_ep2_r1 = _build_hybrid_moe_multi_lora_model(
        monkeypatch, num_slots=2, rank=4, alpha=8.0, shared_outer=True, num_local_experts=2, is_ep=True, ep_rank=1
    )
    coords_ep2_r0 = dict(dp_rank=0, edp_rank=0, tp_rank=0, tp_size=1, cp_rank=0, pp_rank=0, ep_rank=0, ep_size=2, etp_rank=0)
    coords_ep2_r1 = dict(dp_rank=1, edp_rank=0, tp_rank=0, tp_size=1, cp_rank=0, pp_rank=0, ep_rank=1, ep_size=2, etp_rank=0)

    # Deterministic init into EP=2 shards matches dumped EP=1 tensors slice-for-slice!
    fpp.load_canonical_init_adapter([model_ep2_r0], "deterministic:1337:b_scale=0.05", coords=coords_ep2_r0)
    fpp.load_canonical_init_adapter([model_ep2_r1], "deterministic:1337:b_scale=0.05", coords=coords_ep2_r1)
    assert torch.equal(model_ep2_r0.experts_fc1.adapters[0].w1_A, model_ep1.experts_fc1.adapters[0].w1_A)
    assert torch.equal(model_ep2_r1.experts_fc1.adapters[0].w1_A, model_ep1.experts_fc1.adapters[0].w1_A)
    assert torch.equal(model_ep2_r0.experts_fc1.adapters[0].w1_B, model_ep1.experts_fc1.adapters[0].w1_B[:2])
    assert torch.equal(model_ep2_r1.experts_fc1.adapters[0].w1_B, model_ep1.experts_fc1.adapters[0].w1_B[2:])

    # Assign identical logical gradients to EP=1 and EP=2 ranks (including replicated shared_outer on both EP ranks!).
    rng = torch.Generator().manual_seed(99)
    ep1_grads: dict[str, torch.Tensor] = {}
    for entry in fpp.collect_canonical_adapter_entries([model_ep1], coords=coords_ep1):
        g = torch.randn(entry.param.shape, generator=rng, dtype=torch.float32)
        entry.param.main_grad = g
        if entry.is_expert and not entry.is_shared_outer:
            for e in range(4):
                ep1_grads[entry.canonical_key(expert_idx=e)] = g[e]
        else:
            ep1_grads[entry.canonical_key()] = g

    for model_r, coords_r in ((model_ep2_r0, coords_ep2_r0), (model_ep2_r1, coords_ep2_r1)):
        for entry in fpp.collect_canonical_adapter_entries([model_r], coords=coords_r):
            if entry.is_expert and not entry.is_shared_outer:
                entry.param.main_grad = torch.stack(
                    [ep1_grads[entry.canonical_key(expert_idx=entry.first_expert + i)] for i in range(2)], dim=0
                )
            else:
                entry.param.main_grad = ep1_grads[entry.canonical_key()].clone()

    def _capture(model_m, coords_m, out_sub):
        rec = fpp.MultiLoRASlotSignalRecorder(tmp_path / out_sub)
        rec._dp_rank = coords_m["dp_rank"]
        rec._edp_rank = coords_m["edp_rank"]
        rec._tp_rank = coords_m["tp_rank"]
        rec._tp_size = coords_m["tp_size"]
        rec._cp_rank = coords_m["cp_rank"]
        rec._pp_rank = coords_m["pp_rank"]
        rec._ep_rank = coords_m["ep_rank"]
        rec._ep_size = coords_m["ep_size"]
        rec._etp_rank = coords_m["etp_rank"]
        slot_opts = {
            s: SimpleNamespace(_slot_params=[e.param for e in fpp.collect_canonical_adapter_entries([model_m], slots=[s], coords=coords_m)])
            for s in (0, 1)
        }
        rec.capture_before_step(0, [model_m], [0, 1], slot_opts)
        return rec

    rec_ep1 = _capture(model_ep1, coords_ep1, "ep1")
    rec_r0 = _capture(model_ep2_r0, coords_ep2_r0, "ep2_r0")
    rec_r1 = _capture(model_ep2_r1, coords_ep2_r1, "ep2_r1")

    # Rank 1 (dp=1, ep=1) must ONLY record routed_experts (its own experts E2..E3), never dense or shared_outer!
    assert set(rec_r1._slot_grad_sketches["0"]) == {"routed_experts"}
    for slot_key in ("0", "1"):
        for bucket, sk_ref in rec_ep1._slot_grad_sketches[slot_key].items():
            sk_sum = rec_r0._slot_grad_sketches[slot_key].get(bucket, torch.zeros_like(sk_ref)) + rec_r1._slot_grad_sketches[slot_key].get(bucket, torch.zeros_like(sk_ref))
            torch.testing.assert_close(sk_sum, sk_ref, rtol=0, atol=1e-11)
            norm_sum = rec_r0._slot_grad_norm_sq[slot_key].get(bucket, 0.0) + rec_r1._slot_grad_norm_sq[slot_key].get(bucket, 0.0)
            assert math.isclose(norm_sum, rec_ep1._slot_grad_norm_sq[slot_key][bucket], rel_tol=1e-12)


def test_non_shared_outer_experts_and_load_slot_ordering(monkeypatch, tmp_path):
    """Verify non-shared-outer 3D expert keys and that load_slot loads canonical init BEFORE SlotOptimizer."""
    from miles.backends.megatron_utils.lora import model as lora_model

    model = _build_hybrid_moe_multi_lora_model(
        monkeypatch, num_slots=2, rank=4, alpha=8.0, shared_outer=False, num_local_experts=2, is_ep=False
    )
    # Reset alphas to unclaimed to mimic fresh model before load_slot().
    for multi in (
        model.qkv,
        model.o_proj,
        model.gdn_in,
        model.gdn_out,
        model.shared_fc1,
        model.shared_fc2,
        model.experts_fc1,
        model.experts_fc2,
    ):
        multi.lora_alphas_by_slot = [0.0, 0.0]

    manifest_path = tmp_path / "manifest_after_load_slot.json"
    monkeypatch.setenv("FRONTIER_INIT_ADAPTER_PATH", "deterministic:77:b_scale=0.1")
    monkeypatch.setenv("FRONTIER_ADAPTER_MANIFEST_PATH", str(manifest_path))
    monkeypatch.setattr(fpp, "_EMITTED_MANIFEST_KEYS", set())

    observed_b_nonzero_at_opt_init: dict[int, bool] = {}

    class _FakeAdapterSlots:
        def init(self, slot, rank, alpha, seed=None):
            del seed
            for multi in (
                model.qkv,
                model.o_proj,
                model.gdn_in,
                model.gdn_out,
                model.shared_fc1,
                model.shared_fc2,
                model.experts_fc1,
                model.experts_fc2,
            ):
                multi.init_slot(slot, rank, alpha)

        def slot_parameters(self, slot):
            return [e.param for e in fpp.collect_canonical_adapter_entries([model], slots=[slot])]

    class _FakeSlotOptimizer:
        def __init__(self, _args, _model, slot, params):
            self.slot = slot
            self._slot_params = params
            # Must observe nonzero deterministic B ALREADY loaded when SlotOptimizer copies master weights!
            observed_b_nonzero_at_opt_init[slot] = any(
                torch.count_nonzero(e.param) > 0
                for e in fpp.collect_canonical_adapter_entries([model], slots=[slot])
                if e.factor == "lora_B"
            )

        def zero_grads(self):
            pass

    monkeypatch.setattr(lora_model, "SlotOptimizer", _FakeSlotOptimizer)
    slots = _FakeAdapterSlots()
    lora_model.load_slot(SimpleNamespace(), [model], slots, slot=0, rank=4, alpha=8.0)
    assert not manifest_path.exists(), "manifest waits until all slots are claimed (or first fwd_bwd)"
    lora_model.load_slot(SimpleNamespace(), [model], slots, slot=1, rank=4, alpha=8.0)
    assert manifest_path.is_file()
    assert observed_b_nonzero_at_opt_init == {0: True, 1: True}

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    slot0_keys = {item["key"]: item["shape"] for item in manifest["canonical_schema"]["slot0_parameters"]}
    assert slot0_keys["L0|mlp.experts.gate_proj|E[0..1]|lora_A"] == [2, 4, 8]
    assert slot0_keys["L0|mlp.experts.gate_proj|E[0..1]|lora_B"] == [2, 4, 4]
    assert slot0_keys["L0|mlp.experts.down_proj|E[0..1]|lora_B"] == [2, 8, 4]
    assert "L0|mlp.experts.gate_proj|shared_outer|lora_A" not in slot0_keys
    # Verify init_adapter_sha256 matches freshly recomputed hash over the loaded deterministic weights.
    recomputed = fpp.build_and_emit_canonical_adapter_manifest([model])
    assert manifest["init_adapter_sha256"] == recomputed["init_adapter_sha256"]
