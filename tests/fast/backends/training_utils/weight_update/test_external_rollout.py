"""Unit tests for ExternalRollout metric aggregation across gpu-delta and LoRA updates."""

import asyncio

from miles.ray.rollout.external_rollout import ExternalRollout


def test_external_rollout_aggregates_scalar_lora_timings(monkeypatch):
    rollout = ExternalRollout("http://control.example")
    calls: list[tuple[str, dict | None]] = []

    async def fake_call(path: str, body: dict | None) -> dict:
        calls.append((path, body))
        if path == "/start":
            return {"start_id": "sid-1", "head": 0, "serving": {"0": 1}}
        if path.startswith("/status"):
            return {"head": 0, "serving": {"0": 1}}
        assert path == "/versions"
        return {
            "version": 1,
            "seconds": 2.4,
            "engines": {
                "e1": {
                    "version": 1,
                    "stats": {
                        "kind": "lora",
                        "volume_reload_s": 0.35,
                        "update_lora_s": 1.10,
                        "prepare_s": 0.95,
                        "switch_s": 0.04,
                    },
                },
                "e2": {
                    "version": 1,
                    "stats": {
                        "kind": "lora",
                        "volume_reload_s": 0.42,
                        "update_lora_s": 1.35,
                        "prepare_s": 1.18,
                        "switch_s": 0.06,
                    },
                },
            },
        }

    monkeypatch.setattr(rollout, "_call", fake_call)
    pub = {"kind": "lora", "lora_name": "miles_lora", "path": "miles_lora_v1"}

    assert asyncio.run(rollout.serve(0, pub)) == {}
    metrics = asyncio.run(rollout.serve(1, pub))
    assert metrics == {
        "perf/update_weights_external_s": 2.4,
        "perf/update_weights_external_volume_reload_s": 0.42,
        "perf/update_weights_external_update_lora_s": 1.35,
        "perf/update_weights_external_prepare_s": 1.18,
        "perf/update_weights_external_switch_s": 0.06,
    }
