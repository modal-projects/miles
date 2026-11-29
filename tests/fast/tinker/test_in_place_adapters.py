"""Tinker's in-place backend on Miles' own engines: delivery, concurrency, fault isolation, and restart catch-up."""

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx

import miles.tinker.in_place_adapters as in_place_adapters
from miles.tinker.in_place_adapters import InPlaceAdapters


class FakeEngine:
    def __init__(self, fail: Exception | None = None) -> None:
        self.calls, self.fail = [], fail

    async def update_lora_adapter(self, name, path, weight_version, pause_mode):
        if self.fail is not None:
            raise self.fail
        self.calls.append(("update", name, Path(path).name, weight_version))

    async def unload_lora_adapter(self, name):
        self.calls.append(("unload", name))


class FakeController:
    """Engine cells by id: (engine, workers hash); a new hash is a restarted cell."""

    def __init__(self, cells: dict) -> None:
        self.cells, self.failed, self.pending, self.monitoring = cells, [], False, True

    async def start_update_weights(self):
        self.monitoring = False
        ids = list(self.cells)
        return SimpleNamespace(
            rollout_engines=[self.cells[cell][0] for cell in ids],
            engine_cell_ids=ids,
            snapshot_cell_id_to_hashes={cell: self.cells[cell][1] for cell in ids},
        )

    async def serving_engines(self):
        ids = list(self.cells)
        return (
            [self.cells[cell][0] for cell in ids],
            ids,
            {cell: self.cells[cell][1] for cell in ids},
        )

    async def end_update_weights(self, hashes, failed):
        self.failed.append(sorted(failed))

    async def abort_update_weights(self):
        pass

    async def resume_health_monitoring(self):
        self.monitoring = True

    async def has_pending_weights(self):
        return self.pending


def _save(root: Path, model: str, commit: str, version: int) -> str:
    """Miles' commit: a new directory, then the model's link switched to it."""
    sampler = root / model / "sampler_weights"
    directory = sampler / f".latest.{commit}"
    directory.mkdir(parents=True)
    (directory / "version.json").write_text(json.dumps({"version": version}))
    (sampler / "staging").symlink_to(directory.name)
    os.replace(sampler / "staging", sampler / "latest")
    return str(sampler / "latest")


async def test_start_defines_every_models_latest_adapter_on_every_engine(tmp_path):
    _save(tmp_path, "m1", "c1", 1)
    _save(tmp_path, "m1", "c2", 2)
    _save(tmp_path, "m2", "c1", 1)
    engines = [FakeEngine(), FakeEngine()]
    adapters = InPlaceAdapters(FakeController({"a": (engines[0], "h"), "b": (engines[1], "h")}), str(tmp_path))

    await adapters.start()

    for engine in engines:
        assert sorted(engine.calls) == [
            ("update", "m1/sampler_weights/latest", ".latest.c2", "2"),
            ("update", "m2/sampler_weights/latest", ".latest.c1", "1"),
        ]


async def test_a_save_switches_its_adapter_and_a_restarted_cell_gets_every_adapter(tmp_path):
    old, restarted = FakeEngine(), FakeEngine()
    controller = FakeController({"a": (old, "h"), "b": (restarted, "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.start()
    await adapters.update(_save(tmp_path, "m1", "c1", 1))
    old.calls.clear()
    controller.cells["b"] = (restarted := FakeEngine(), "h2")

    assert await adapters.update(_save(tmp_path, "m2", "c1", 1)) is None

    assert old.calls == [("update", "m2/sampler_weights/latest", ".latest.c1", "1")]
    assert sorted(restarted.calls) == [
        ("update", "m1/sampler_weights/latest", ".latest.c1", "1"),
        ("update", "m2/sampler_weights/latest", ".latest.c1", "1"),
    ]


async def test_transport_failure_marks_cell_and_resyncs_on_recovery(tmp_path):
    good, bad = FakeEngine(), FakeEngine(fail=httpx.ConnectError("engine down"))
    controller = FakeController({"a": (good, "h"), "b": (bad, "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.update(_save(tmp_path, "m1", "c1", 1))
    assert controller.failed[-1] == ["b"]

    bad.fail = None
    await adapters.update(_save(tmp_path, "m2", "c1", 1))

    assert controller.failed[-1] == []
    assert sorted(call[1] for call in bad.calls) == ["m1/sampler_weights/latest", "m2/sampler_weights/latest"]


def _http_status_error(status_code: int, body: str) -> httpx.HTTPStatusError:
    req = httpx.Request("POST", "http://engine/update_lora_adapter")
    rep = httpx.Response(status_code, text=body, request=req)
    return httpx.HTTPStatusError(body, request=req, response=rep)


async def test_bad_adapter_4xx_is_isolated_and_does_not_fail_shared_engine(tmp_path):
    engine = FakeEngine()
    controller = FakeController({"a": (engine, "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.start()
    controller.failed.clear()

    engine.fail = _http_status_error(400, "rank 64 exceeds --max-lora-rank 32")
    result = await adapters.update(_save(tmp_path, "bad", "c1", 1))

    assert result is not None and "bad/sampler_weights/latest" in result["error"]
    assert controller.failed == []

    engine.fail = None
    assert await adapters.update(_save(tmp_path, "good", "c1", 1)) is None
    assert engine.calls == [("update", "good/sampler_weights/latest", ".latest.c1", "1")]


async def test_engine_5xx_marks_cell_failed(tmp_path):
    good, broken = FakeEngine(), FakeEngine()
    controller = FakeController({"a": (good, "h"), "b": (broken, "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.start()

    broken.fail = _http_status_error(500, "CUDA error")
    assert await adapters.update(_save(tmp_path, "m1", "c1", 1)) is None
    assert controller.failed[-1] == ["b"]

    broken.fail = None
    assert await adapters.update(_save(tmp_path, "m2", "c1", 1)) is None
    assert controller.failed[-1] == []
    assert sorted(call[1] for call in broken.calls) == ["m1/sampler_weights/latest", "m2/sampler_weights/latest"]


async def test_distinct_tenants_deliver_concurrently_without_blocking_each_other(tmp_path):
    m1_started, m2_started, release_m1 = asyncio.Event(), asyncio.Event(), asyncio.Event()

    class BarrierEngine:
        async def update_lora_adapter(self, name, path, weight_version, pause_mode):
            if name.startswith("m1/"):
                m1_started.set()
                await asyncio.wait_for(release_m1.wait(), timeout=2.0)
            elif name.startswith("m2/"):
                m2_started.set()
                release_m1.set()

    controller = FakeController({"a": (BarrierEngine(), "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.start()

    link1 = _save(tmp_path, "m1", "c1", 1)
    link2 = _save(tmp_path, "m2", "c1", 1)
    t1 = asyncio.create_task(adapters.update(link1))
    await asyncio.wait_for(m1_started.wait(), timeout=2.0)
    t2 = asyncio.create_task(adapters.update(link2))
    await asyncio.wait_for(m2_started.wait(), timeout=2.0)
    assert await asyncio.gather(t1, t2) == [None, None]


async def test_a_delete_unloads_the_adapter_on_every_engine(tmp_path):
    engine = FakeEngine()
    adapters = InPlaceAdapters(FakeController({"a": (engine, "h")}), str(tmp_path))
    link = _save(tmp_path, "m1", "c1", 1)
    await adapters.update(link)

    await adapters.remove(link)

    assert engine.calls[-1] == ("unload", "m1/sampler_weights/latest")
    assert adapters.latest == {}


async def test_a_cell_waiting_for_weights_gets_every_adapter_without_a_save(tmp_path, monkeypatch):
    monkeypatch.setattr(in_place_adapters, "_WAITING_CELLS_POLL_S", 0.01)
    _save(tmp_path, "m1", "c1", 1)
    engine = FakeEngine()
    controller = FakeController({"a": (engine, "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))
    await adapters.start()
    controller.cells["a"] = (restarted := FakeEngine(), "h2")
    controller.pending = True

    task = asyncio.create_task(adapters.update_waiting_cells())
    await asyncio.sleep(0.1)
    task.cancel()

    assert restarted.calls[0] == ("update", "m1/sampler_weights/latest", ".latest.c1", "1")


async def test_engines_are_health_checked_again_after_each_delivery(tmp_path):
    controller = FakeController({"a": (FakeEngine(), "h")})
    adapters = InPlaceAdapters(controller, str(tmp_path))

    await adapters.update(_save(tmp_path, "m1", "c1", 1))

    assert controller.monitoring
