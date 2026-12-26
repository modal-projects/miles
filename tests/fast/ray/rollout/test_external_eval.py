import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx

from miles.ray.rollout.eval_dispatch import EvalDispatcher
from miles.ray.rollout.external_rollout import ExternalEvalPool, _same_publication_stream
from miles.utils.http_utils import eval_external_headers


def test_same_publication_stream_handles_gpu_delta_lora_and_none():
    pub_a1 = {"manifest": "streamA/weight_v000001/manifest.json"}
    pub_a2 = {"manifest": "streamA/weight_v000002/manifest.json"}
    pub_b1 = {"manifest": "streamB/weight_v000001/manifest.json"}
    lora_1 = {"kind": "lora", "lora_name": "m", "path": "weight_v000001"}
    lora_2 = {"kind": "lora", "lora_name": "m", "path": "weight_v000002"}

    assert _same_publication_stream(pub_a1, pub_a2) is True
    assert _same_publication_stream(pub_a1, pub_b1) is False
    assert _same_publication_stream(lora_1, lora_2) is True
    assert _same_publication_stream(pub_a1, lora_1) is False
    assert _same_publication_stream(None, None) is True
    assert _same_publication_stream(None, pub_a1) is False


def test_eval_external_headers_falls_back_to_rollout_key(monkeypatch):
    monkeypatch.delenv("MILES_EVAL_EXTERNAL_API_KEY", raising=False)
    monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "wk-roll.ws-roll")
    assert eval_external_headers() == {"Authorization": "Bearer wk-roll.ws-roll"}

    monkeypatch.setenv("MILES_EVAL_EXTERNAL_API_KEY", "wk-eval.ws-eval")
    assert eval_external_headers() == {"Authorization": "Bearer wk-eval.ws-eval"}


def test_external_eval_pool_pin_advances_restarts_on_stream_change_and_wakes_health(monkeypatch):
    calls: list[tuple[str, str, dict | None]] = []
    health_attempts = {"n": 0}
    start_seq = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        body = json.loads(request.content.decode()) if request.content else None
        calls.append((request.method, url, body))
        if url.endswith("/info"):
            return httpx.Response(200, json={"inference_url": "https://eval-inf.modal.run"})
        if url.endswith("/start"):
            start_seq["n"] += 1
            return httpx.Response(200, json={"start_id": f"sid-{start_seq['n']}"})
        if url.endswith("/versions"):
            return httpx.Response(200, json={"version": body["version"], "engines": {}, "seconds": 0.0})
        if url == "https://eval-inf.modal.run/health":
            health_attempts["n"] += 1
            # Simulate a scale-to-zero cold start returning 503 once before becoming ready.
            if health_attempts["n"] == 1:
                return httpx.Response(503, text="booting")
            return httpx.Response(200, text="ok")
        return httpx.Response(404)

    monkeypatch.setattr("miles.ray.rollout.external_rollout._STATUS_POLL_S", 0.01)
    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        "miles.ray.rollout.external_rollout.httpx.AsyncClient",
        lambda **kwargs: orig_client(transport=transport, headers=kwargs.get("headers")),
    )

    pool = ExternalEvalPool("https://eval-ctrl.modal.run")
    pub_a0 = {"manifest": "streamA/weight_v000001/manifest.json"}
    pub_a2 = {"manifest": "streamA/weight_v000003/manifest.json"}
    pub_b1 = {"manifest": "streamB/weight_v000001/manifest.json"}

    async def run():
        url0, m0 = await pool.pin(0, pub_a0, wait_timeout=5.0)
        assert url0 == "https://eval-inf.modal.run"
        assert "eval/sync_seconds" in m0

        # Same stream, higher version -> /versions (not /start).
        await pool.pin(2, pub_a2, wait_timeout=5.0)

        # New stream after trainer checkpoint resume -> /start again.
        await pool.pin(3, pub_b1, wait_timeout=5.0)

    asyncio.run(run())

    control_paths = [(m, u.split(".run")[1], b) for m, u, b in calls if "eval-ctrl" in u]
    assert [p for _, p, _ in control_paths] == ["/info", "/start", "/versions", "/start"]
    assert control_paths[1][2] == {"version": 0, "publication": pub_a0}
    assert control_paths[2][2] == {
        "version": 2,
        "base_version": 0,
        "start": 0,
        "start_id": "sid-1",
        "publication": pub_a2,
    }
    assert control_paths[3][2] == {"version": 3, "publication": pub_b1}
    assert health_attempts["n"] == 4  # 2 attempts on first cold boot + 1 each on pin(2), pin(3)


def test_eval_dispatcher_dispatches_external_publication_async_without_hf_export():
    args = SimpleNamespace(
        eval_uses_snapshots=False,
        eval_external_url="https://eval-ctrl.modal.run",
        eval_max_in_flight=2,
        eval_overflow_policy="skip",
        eval_keep_snapshots=2,
    )
    actor = MagicMock()
    actor.export_hf = AsyncMock()
    rollout = MagicMock()
    gate = asyncio.Event()
    seen: list[tuple[int, object]] = []

    async def fake_eval(rollout_id, *, external_publication=None):
        seen.append((rollout_id, external_publication))
        await gate.wait()

    rollout.eval = AsyncMock(side_effect=fake_eval)
    rollout.report_eval_skip = AsyncMock()

    ic = MagicMock()
    pub0 = (0, {"manifest": "sA/v1/manifest.json"})
    pub5 = (5, {"manifest": "sA/v6/manifest.json"})
    ic.get_latest_external_publication = AsyncMock(side_effect=[pub0, pub5])

    dispatcher = EvalDispatcher(args, actor, rollout, inference_controller=ic)

    async def run():
        await dispatcher.dispatch(0, hf_dir="/base")
        await dispatcher.dispatch(5)
        # Non-blocking: both eval tasks are pending in background without exporting HF.
        assert len(dispatcher.pending) == 2
        assert actor.export_hf.call_count == 0
        # 3rd dispatch while 2 in flight skips with "busy".
        await dispatcher.dispatch(10)
        rollout.report_eval_skip.assert_awaited_once_with(10, "busy")

        gate.set()
        await dispatcher.drain()
        assert len(dispatcher.pending) == 0

    asyncio.run(run())
    assert seen == [(0, pub0), (5, pub5)]


def test_eval_external_preserves_custom_hook_args_from_agentic_tool_call(monkeypatch):
    """_eval_external merges hook-registered CLI args (e.g. --custom-agent-function-mode) via
    _compute_rollout_function_config before retarget_external_args so agentic_tool_call.generate sees them."""
    from tests.fast.ray.rollout.conftest import make_rollout_config

    import miles.ray.rollout.rollout_executor as executor_mod
    from miles.ray.rollout.rollout_executor import RolloutExecutor, _compute_rollout_function_config
    from miles.rollout.base_types import RolloutFnEvalOutput
    from miles.rollout.checkpoint_eval import retarget_external_args
    from miles.rollout.inference_rollout import inference_rollout_common
    from miles.utils.args.custom_function import CustomFunctionConfig
    from miles.utils.args.custom_view import ImmutableNamespace

    hook = CustomFunctionConfig(
        path="miles.rollout.generate_hub.agentic_tool_call.generate",
        config=ImmutableNamespace(custom_agent_function_mode="inline"),
    )
    rollout_cfg = make_rollout_config(
        eval_external_url="https://eval-ctrl.modal.run",
        custom_generate_function_path=hook,
    )
    assert not hasattr(rollout_cfg, "custom_agent_function_mode")

    # Direct retarget_external_args check on merged ImmutableNamespace
    merged = _compute_rollout_function_config(rollout_cfg, rollout_cfg.eval_function_path)
    retargeted = retarget_external_args(
        args=merged,
        eval_url="https://eval-ctrl.modal.run",
        eval_inference_url="https://eval-inf.modal.run",
        engine_count=2,
    )
    assert isinstance(retargeted, ImmutableNamespace)
    assert retargeted.custom_agent_function_mode == "inline"
    assert retargeted.rollout_external_url == "https://eval-ctrl.modal.run"
    assert retargeted.rollout_external_inference_url == "https://eval-inf.modal.run"

    # Full RolloutExecutor._eval_external check
    captured_inputs = []

    class FakeGenerateState:
        def __init__(self, args):
            self.args = args

    async def fake_eval_fn(eval_input):
        captured_inputs.append(eval_input)
        return RolloutFnEvalOutput(data={})

    monkeypatch.setattr(inference_rollout_common, "GenerateState", FakeGenerateState)
    monkeypatch.setattr(executor_mod, "report_rollout_samples", lambda *a, **kw: None)
    monkeypatch.setattr(executor_mod, "drop_conversations_not_dumped", lambda *a, **kw: None)
    monkeypatch.setattr(executor_mod, "save_debug_rollout_data", lambda *a, **kw: None)
    monkeypatch.setattr(executor_mod, "log_eval_rollout_data", lambda *a, **kw: {})

    executor = object.__new__(RolloutExecutor)
    executor.args = rollout_cfg
    executor._eval_lock = asyncio.Lock()
    executor._eval_external_pool = MagicMock()
    executor._eval_external_pool.pin = AsyncMock(return_value=("https://eval-inf.modal.run", {"eval/sync_seconds": 0.1}))
    executor._eval_external_state = None
    executor.eval_generate_rollout = fake_eval_fn
    executor.last_get_rollout_id_of_model_id = {}
    executor._metric_checker = None

    asyncio.run(executor._eval_external(0, (1, {"kind": "lora", "path": "v1"})))

    assert len(captured_inputs) == 1
    eval_args = captured_inputs[0].generate_state.args
    assert isinstance(eval_args, ImmutableNamespace)
    assert eval_args.custom_agent_function_mode == "inline"
    assert eval_args.rollout_external_url == "https://eval-ctrl.modal.run"
    assert eval_args.rollout_external_inference_url == "https://eval-inf.modal.run"
