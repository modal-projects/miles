import asyncio
import json

import httpx
import pytest

from miles.ray.rollout import external_rollout
from miles.ray.rollout.external_rollout import ExternalRollout
from miles.utils import http_utils

_REAL_SLEEP, _RUN_POLL = asyncio.sleep, ExternalRollout._poll_run


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch):
    """Replies scripted per path, as (status, body or Location); records each request with its body or query."""
    replies: dict[str, list] = {}
    requests: list = []

    def respond(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else dict(request.url.params) or None
        requests.append((request.method, request.url.path, body, request.headers.get("authorization")))
        status, reply = replies[request.url.path].pop(0)
        if status == 303:
            return httpx.Response(303, headers={"location": reply})
        return httpx.Response(status, json=reply)

    async def no_wait(_):
        pass

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        external_rollout.httpx,
        "AsyncClient",
        lambda *args, **kwargs: real_client(*args, **{**kwargs, "transport": httpx.MockTransport(respond)}),
    )
    monkeypatch.setattr(http_utils.asyncio, "sleep", no_wait)
    monkeypatch.setattr(external_rollout, "_STATUS_POLL_S", 0)
    monkeypatch.setattr(ExternalRollout, "_poll_run", _no_run_poll)
    return replies, requests


async def _no_run_poll(self):
    pass


def _serve(rollout: ExternalRollout, *versions: int) -> dict:
    async def serve_each():
        for version in versions:
            metrics = await rollout.serve(version)
        return metrics

    return asyncio.run(serve_each())


def test_the_first_version_starts_the_run_and_waits_naming_it_until_an_engine_serves_it(service, monkeypatch):
    replies, requests = service
    monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "key")
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {}}), (200, {"serving": {"2": 0}}), (200, {"serving": {"3": 1}})],
        }
    )

    assert _serve(ExternalRollout("https://control/"), 3) == {}

    run = {"start": "3", "start_id": "s1", "head": "3"}
    assert requests == [("POST", "/start", {"version": 3}, "Bearer key")] + [("GET", "/status", run, "Bearer key")] * 3


def test_each_later_version_names_the_start_and_reports_the_wait_and_the_slowest_gpus(service):
    replies, requests = service
    engines = {
        "e0": {"stats": {"prepare": [{"read_s": 1.0}, {"read_s": 2.0}], "apply": [{"gpu_s": 0.1}]}},
        "e1": {"stats": None},
    }
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {"3": 1}})],
            "/versions": [(200, {"seconds": 2.5, "engines": engines})],
        }
    )

    assert _serve(ExternalRollout("https://control"), 3, 4) == {
        "perf/update_weights_external_s": 2.5,
        "perf/update_weights_engine_prepare_read_s": 2.0,
        "perf/update_weights_engine_apply_gpu_s": 0.1,
    }
    assert requests[-1][:3] == ("POST", "/versions", {"version": 4, "base_version": 3, "start": 3, "start_id": "s1"})


def test_a_publication_rides_on_the_start_its_status_poll_and_each_later_version(service):
    """gpu-delta's files are not found by the version's number, so the service gets the publication with it."""
    replies, requests = service
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {"3": 1}})],
            "/versions": [(200, {"seconds": 1, "engines": {}})],
        }
    )
    first, second = {"stream_id": "a", "target_version": 1}, {"stream_id": "a", "target_version": 2}

    async def serve_both():
        rollout = ExternalRollout("https://control")
        await rollout.serve(3, first)
        await rollout.serve(4, second)

    asyncio.run(serve_both())
    assert requests[0][:3] == ("POST", "/start", {"version": 3, "publication": first})
    assert requests[1][:3] == (
        "GET",
        "/status",
        {"start": "3", "start_id": "s1", "head": "3", "publication": json.dumps(first)},
    )
    assert requests[-1][:3] == (
        "POST",
        "/versions",
        {"version": 4, "base_version": 3, "start": 3, "start_id": "s1", "publication": second},
    )


def test_a_call_the_platform_lost_is_sent_again_and_a_refusal_stops_the_run(service):
    replies, requests = service
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {"0": 1}})],
            "/versions": [(503, {}), (200, {"seconds": 1, "engines": {}}), (409, {})],
        }
    )

    with pytest.raises(httpx.HTTPStatusError, match="409"):
        _serve(ExternalRollout("https://control"), 0, 1, 2)
    assert [path for _, path, _, _ in requests] == ["/start", "/status", "/versions", "/versions", "/versions"]
    # The call sent again names the same base; the next version follows the one served.
    assert [(body["version"], body["base_version"]) for _, _, body, _ in requests[2:]] == [(1, 0), (1, 0), (2, 1)]


def test_a_reply_slower_than_its_endpoint_allows_is_followed_through_its_redirect(service):
    replies, requests = service
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {"0": 1}})],
            "/versions": [(303, "/result")],
            "/result": [(200, {"seconds": 160, "engines": {}})],
        }
    )

    assert _serve(ExternalRollout("https://control"), 0, 1)["perf/update_weights_external_s"] == 160
    assert [(method, path) for method, path, _, _ in requests][2:] == [("POST", "/versions"), ("GET", "/result")]


def test_publish_adapter_matches_unified_stitch_wire_contract(service):
    replies, requests = service
    replies.update(
        {
            "/start": [(200, {"start_id": "s1"})],
            "/status": [(200, {"serving": {"-1": 1}})],
            "/adapters": [(200, {}), (200, {}), (200, {}), (200, {})],
        }
    )

    async def run():
        rollout = ExternalRollout("https://control")
        await rollout.serve(-1, publication={"kind": "adapters"})
        # Inflight update
        await rollout.publish_adapter(
            path="/adapters/m1/sampler_weights/.1.abc",
            lora_name="m1@@inflight",
            weight_version="1",
            withdrawn=False,
        )
        # Inflight withdraw
        await rollout.publish_adapter(lora_name="m1@@inflight", withdrawn=True)
        # Snapshot stage
        await rollout.publish_adapter(path="/adapters/m1/sampler_weights/.snap.def", withdrawn=False)
        # Snapshot withdraw
        await rollout.publish_adapter(path="/adapters/m1/sampler_weights/.snap.def", withdrawn=True)

    asyncio.run(run())
    assert requests[0][:3] == ("POST", "/start", {"version": -1, "publication": {"kind": "adapters"}})
    assert requests[2][:3] == (
        "POST",
        "/adapters",
        {
            "withdrawn": False,
            "start": -1,
            "start_id": "s1",
            "path": "/adapters/m1/sampler_weights/.1.abc",
            "lora_name": "m1@@inflight",
            "weight_version": "1",
        },
    )
    assert requests[3][:3] == (
        "POST",
        "/adapters",
        {
            "withdrawn": True,
            "start": -1,
            "start_id": "s1",
            "lora_name": "m1@@inflight",
        },
    )
    assert requests[4][:3] == (
        "POST",
        "/adapters",
        {
            "withdrawn": False,
            "start": -1,
            "start_id": "s1",
            "path": "/adapters/m1/sampler_weights/.snap.def",
        },
    )
    assert requests[5][:3] == (
        "POST",
        "/adapters",
        {
            "withdrawn": True,
            "start": -1,
            "start_id": "s1",
            "path": "/adapters/m1/sampler_weights/.snap.def",
        },
    )


def test_a_training_step_goes_to_the_service(service):
    replies, requests = service
    replies["/steps"] = [(200, {})]
    step = {"seconds": 30.0, "waited": 4.0, "consumed": 2}

    asyncio.run(ExternalRollout("https://control").report_step(step))

    assert [(method, path, body) for method, path, body, _ in requests] == [("POST", "/steps", step)]


def test_a_step_the_service_refuses_is_only_logged(service, caplog):
    replies, _ = service
    replies["/steps"] = [(404, {"detail": "Not Found"})]

    asyncio.run(ExternalRollout("https://control").report_step({"seconds": 1.0}))

    assert "did not take a training step" in caplog.text


def test_the_rollouts_output_goes_to_the_service_which_replies_its_load(service, caplog):
    replies, requests = service
    replies["/load"] = [
        (200, {"capacity": 96, "running": 80, "queued": 4}),
        (200, {}),
        (404, {"detail": "Not Found"}),
    ]
    load = {"produced": 2}

    got = [asyncio.run(ExternalRollout("https://control").report_load(load)) for _ in range(3)]

    assert got == [{"capacity": 96, "running": 80, "queued": 4}, None, None]
    assert [(method, path, body) for method, path, body, _ in requests] == [("POST", "/load", load)] * 3
    assert "did not take a load report" in caplog.text


def test_a_load_report_the_service_never_answers_gives_up(monkeypatch, caplog):
    async def never(self, path, body):
        await asyncio.Event().wait()

    monkeypatch.setattr(external_rollout, "_REPORT_TIMEOUT_S", 0.05)
    monkeypatch.setattr(ExternalRollout, "_call", never)

    assert asyncio.run(ExternalRollout("https://control").report_load({})) is None
    assert "did not take a load report" in caplog.text


def test_between_versions_the_run_poll_names_the_start_the_head_and_its_publication(service, monkeypatch):
    replies, requests = service
    monkeypatch.setattr(asyncio, "sleep", _REAL_SLEEP)
    monkeypatch.setattr(ExternalRollout, "_poll_run", _RUN_POLL)
    monkeypatch.setattr(external_rollout, "_RUN_POLL_S", 0.01)
    publication = {"kind": "lora", "path": "/runs/r/v3"}
    replies.update({"/start": [(200, {"start_id": "s1"})], "/status": [(200, {"serving": {"3": 1}})] * 100})

    async def serve_then_wait():
        await ExternalRollout("https://control").serve(3, publication)
        await asyncio.sleep(0.1)

    asyncio.run(serve_then_wait())

    polls = [body for _, path, body, _ in requests if path == "/status"]
    run = {"start": "3", "start_id": "s1", "head": "3", "publication": json.dumps(publication)}
    assert len(polls) > 2 and all(poll == run for poll in polls)


def test_inference_url_discovers_via_info_and_falls_back_on_404_or_omission(service):
    replies, requests = service
    replies["/info"] = [
        (200, {"inference_url": "https://engines.example/"}),
        (200, {}),
        (404, {"detail": "Not Found"}),
    ]

    discovered = [asyncio.run(ExternalRollout("https://control/").inference_url()) for _ in range(3)]

    assert discovered == ["https://engines.example", "https://control", "https://control"]
    assert [(method, path, body) for method, path, body, _ in requests] == [("GET", "/info", None)] * 3


def test_resolve_external_inference_url_caches_on_rollout_config(service):
    from miles.utils.args.component_rollout import RolloutOnlyConfig
    from miles.utils.args.runtime_base import BaseLeafConfig

    class _Cfg(BaseLeafConfig, RolloutOnlyConfig):
        rollout_external_url: str | None = None

    replies, requests = service
    replies["/info"] = [(200, {"inference_url": "https://engines.example/"})]

    cfg = _Cfg(rollout_external_url="https://control/")
    assert asyncio.run(external_rollout.resolve_external_inference_url(cfg)) == "https://engines.example"
    assert cfg.rollout_external_inference_url == "https://engines.example"
    # Second call uses cached value without hitting /info again.
    assert asyncio.run(external_rollout.resolve_external_inference_url(cfg)) == "https://engines.example"
    assert len(requests) == 1
