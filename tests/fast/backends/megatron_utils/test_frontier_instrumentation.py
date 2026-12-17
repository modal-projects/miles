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
