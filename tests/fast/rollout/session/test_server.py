from __future__ import annotations

import asyncio
import json
import logging

import aiohttp
import pytest
import zstandard
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response
from tests.fast.fixtures.session_fixtures import make_session_server_config
from yarl import URL

from miles.rollout.session import server as session_server_module
from miles.rollout.session.core import ProxyRequest
from miles.rollout.session.server import SessionServer, main
from miles.utils.http_utils import find_available_port
from miles.utils.test_utils.uvicorn_thread_server import UvicornThreadServer
from miles.utils.workers.argv_utils import config_to_argv


class TestSessionServer:
    def test_proxy_client_lifecycle_without_requests(self):
        """Uvicorn creates the configured client at startup and closes it without needing a request."""
        server = SessionServer(make_session_server_config(timeout=7.5))
        http_server = UvicornThreadServer(server.app, host="127.0.0.1", port=find_available_port(32100))
        http_server.start()
        try:
            client = server.client
            assert not client.closed
            assert client.timeout == aiohttp.ClientTimeout(total=None, connect=7.5, sock_read=7.5)
        finally:
            http_server.stop()
        assert client.closed

    @pytest.mark.parametrize(("no_proxy", "expected"), [("", "http://proxy.invalid:3128"), ("backend.invalid", None)])
    def test_backend_proxy_is_read_from_the_environment(self, monkeypatch, no_proxy, expected):
        for name in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(name, "http://proxy.invalid:3128")
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.setenv(name, no_proxy)

        server = SessionServer(make_session_server_config(backend_url="http://backend.invalid:8000"))

        assert server.proxy == (URL(expected) if expected else None)


@pytest.fixture
def echo_backend():
    """An upstream that echoes the request it received, answering 201 with an extra header."""
    app = FastAPI()

    @app.post("/echo")
    async def echo(request: Request):
        received = {"headers": dict(request.headers), "body": (await request.body()).decode()}
        return JSONResponse(received, status_code=201, headers={"X-Upstream": "yes"})

    @app.post("/moved")
    async def moved():
        return Response(status_code=307, headers={"location": "/echo"})

    @app.post("/compressed")
    async def compressed(request: Request):
        """Compress the echo of the received Accept-Encoding when it lists zstd, as SGLang does."""
        accept_encoding = request.headers.get("accept-encoding", "")
        body = json.dumps({"accept-encoding": accept_encoding}).encode()
        if "zstd" not in accept_encoding:
            return Response(body, media_type="application/json")
        return Response(
            zstandard.ZstdCompressor().compress(body),
            media_type="application/json",
            headers={"content-encoding": "zstd"},
        )

    server = UvicornThreadServer(app, host="127.0.0.1", port=find_available_port(32100))
    server.start()
    try:
        yield server.url
    finally:
        server.stop()


async def _proxy(server: SessionServer, path: str, *, body: bytes = b"{}", headers: dict | None = None) -> dict:
    async with server.app.router.lifespan_context(server.app):
        return await server.do_proxy(ProxyRequest(method="POST"), path, body=body, headers=headers or {})


def _proxy_to(backend_url: str, path: str, *, resolve_external_inference_url: bool = False, **kwargs) -> dict:
    config = make_session_server_config(
        backend_url=backend_url, resolve_external_inference_url=resolve_external_inference_url
    )
    return asyncio.run(_proxy(SessionServer(config), path, **kwargs))


class TestDoProxy:
    def test_forwards_body_and_headers_without_adding_a_content_type(self, echo_backend):
        """SGLang parses a body sent without Content-Type as JSON, so the proxy must not invent one."""
        body = b'{"a": 1}'
        result = _proxy_to(echo_backend, "echo", body=body, headers={"x-trace": "abc", "content-length": "999"})

        received = json.loads(result["response_body"])
        assert received["body"] == body.decode()
        assert received["headers"]["x-trace"] == "abc"
        assert "content-type" not in received["headers"]
        assert received["headers"]["content-length"] == str(len(body))

    def test_does_not_forward_expect_100_continue(self, echo_backend):
        """httpx sent the body at once; aiohttp would first wait for the backend's 100 response."""
        result = _proxy_to(echo_backend, "echo", headers={"expect": "100-continue"})

        assert result["status_code"] == 201
        assert "expect" not in json.loads(result["response_body"])["headers"]

    def test_negotiates_the_backends_encoding_itself(self, echo_backend):
        """The agent's Accept-Encoding stays out; aiohttp asks for and decodes zstd on its own."""
        result = _proxy_to(echo_backend, "compressed", headers={"accept-encoding": "x-agent-only"})

        assert result["headers"]["content-encoding"] == "zstd"
        accept_encoding = json.loads(result["response_body"])["accept-encoding"]
        assert "zstd" in accept_encoding and "x-agent-only" not in accept_encoding

    def test_returns_the_upstream_status_and_lower_case_headers(self, echo_backend):
        result = _proxy_to(echo_backend, "echo")

        assert result["status_code"] == 201
        assert result["headers"]["x-upstream"] == "yes"
        assert result["headers"]["content-type"] == "application/json"

    def test_an_external_rollouts_api_key_replaces_the_agents_credentials(self, echo_backend, monkeypatch):
        monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "endpoint-key")

        external = _proxy_to(
            echo_backend, "echo", resolve_external_inference_url=True, headers={"Authorization": "Bearer agent-key"}
        )
        internal = _proxy_to(echo_backend, "echo", headers={"Authorization": "Bearer agent-key"})

        assert json.loads(external["response_body"])["headers"]["authorization"] == "Bearer endpoint-key"
        assert json.loads(internal["response_body"])["headers"]["authorization"] == "Bearer agent-key"

    def test_does_not_follow_redirects(self, echo_backend):
        assert _proxy_to(echo_backend, "moved")["status_code"] == 307

    def test_unreachable_backend_is_a_502(self):
        result = _proxy_to(f"http://127.0.0.1:{find_available_port(33100)}", "echo")

        assert (result["status_code"], result["transport_error"]) == (502, "connect")
        assert json.loads(result["response_body"])["error"].startswith("backend transport error: ")

    def test_header_value_with_a_line_break_is_a_502(self, echo_backend):
        """The routing key is the session id from a decoded URL path, so it can carry CR/LF."""
        result = _proxy_to(echo_backend, "echo", headers={"X-SMG-Routing-Key": "a\r\nX-Injected: 1"})

        assert (result["status_code"], result["transport_error"]) == (502, None)
        assert json.loads(result["response_body"])["error"].startswith("backend transport error: ValueError")

    def test_timeout_is_not_retried_as_a_transport_error(self, echo_backend, monkeypatch):
        def raise_timeout(*_args, **_kwargs):
            raise aiohttp.ServerTimeoutError("timed out")

        monkeypatch.setattr(aiohttp.ClientSession, "request", raise_timeout)
        result = _proxy_to(echo_backend, "echo")

        assert (result["status_code"], result["transport_error"]) == (502, None)

    def test_netrc_adds_no_credentials(self, echo_backend, monkeypatch, tmp_path):
        """httpx never read ~/.netrc; a matching entry must neither replace nor clash with the client's header."""
        netrc = tmp_path / "netrc"
        netrc.write_text("default login user password secret\n")
        netrc.chmod(0o600)
        monkeypatch.setenv("NETRC", str(netrc))

        result = _proxy_to(echo_backend, "echo", headers={"authorization": "Bearer client"})

        assert result["status_code"] == 201
        assert json.loads(result["response_body"])["headers"]["authorization"] == "Bearer client"

    def test_reply_cut_off_mid_body_is_a_502(self):
        """A failed body read is a transport error too, as when httpx read the body inside request()."""

        async def run():
            async def truncated_reply(reader, writer):
                await reader.readuntil(b"\r\n\r\n")
                writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial")
                await writer.drain()
                writer.close()

            upstream = await asyncio.start_server(truncated_reply, "127.0.0.1", 0)
            port = upstream.sockets[0].getsockname()[1]
            try:
                server = SessionServer(make_session_server_config(backend_url=f"http://127.0.0.1:{port}"))
                return await _proxy(server, "x")
            finally:
                upstream.close()

        result = asyncio.run(run())
        assert (result["status_code"], result["transport_error"]) == (502, "other")

    def test_backend_that_stops_reading_the_upload_is_a_502(self):
        async def run():
            transports = []

            class NonReadingBackend(asyncio.Protocol):
                def connection_made(self, transport):
                    transports.append(transport)
                    transport.pause_reading()

            upstream = await asyncio.get_running_loop().create_server(NonReadingBackend, "127.0.0.1", 0)
            port = upstream.sockets[0].getsockname()[1]
            server = SessionServer(make_session_server_config(backend_url=f"http://127.0.0.1:{port}", timeout=0.1))
            try:
                return await asyncio.wait_for(_proxy(server, "x", body=b"x" * (16 * 1024 * 1024)), timeout=2)
            finally:
                upstream.close()
                for transport in transports:
                    transport.abort()
                await upstream.wait_closed()

        assert asyncio.run(run())["status_code"] == 502

    def test_reply_can_exceed_one_timeout_while_each_read_makes_progress(self):
        async def run():
            tasks = set()

            async def reply(reader, writer):
                tasks.add(asyncio.current_task())
                try:
                    await reader.readuntil(b"\r\n\r\n")
                    await reader.readexactly(2)
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Length: 6\r\n\r\n")
                    for _ in range(6):
                        await asyncio.sleep(0.05)
                        writer.write(b"x")
                        await writer.drain()
                finally:
                    writer.close()
                    await writer.wait_closed()
                    tasks.remove(asyncio.current_task())

            upstream = await asyncio.start_server(reply, "127.0.0.1", 0)
            port = upstream.sockets[0].getsockname()[1]
            server = SessionServer(make_session_server_config(backend_url=f"http://127.0.0.1:{port}", timeout=0.2))
            try:
                return await asyncio.wait_for(_proxy(server, "x"), timeout=2)
            finally:
                upstream.close()
                await upstream.wait_closed()
                await asyncio.gather(*tasks)

        result = asyncio.run(run())
        assert result["status_code"] == 200
        assert result["response_body"] == b"xxxxxx"


def test_run_session_server_suppresses_routine_request_logs(monkeypatch):
    app = object()
    uvicorn_call = {}
    httpx_logger = logging.getLogger("httpx")
    httpcore_logger = logging.getLogger("httpcore")
    monkeypatch.setattr(httpx_logger, "level", logging.NOTSET)
    monkeypatch.setattr(httpcore_logger, "level", logging.NOTSET)

    class FakeSessionServer:
        def __init__(self, config):
            self.app = app

    monkeypatch.setattr(session_server_module, "configure_logger_raw", lambda *_: None)
    monkeypatch.setattr(session_server_module.setproctitle, "setproctitle", lambda *_: None)
    monkeypatch.setattr(session_server_module, "SessionServer", FakeSessionServer)

    def fake_uvicorn_run(received_app, **kwargs):
        uvicorn_call["app"] = received_app
        uvicorn_call.update(kwargs)

    monkeypatch.setattr(session_server_module.uvicorn, "run", fake_uvicorn_run)
    config = make_session_server_config(host="127.0.0.1", port=31001)

    session_server_module.run_session_server(config)

    assert httpx_logger.level == logging.WARNING
    assert httpcore_logger.level == logging.WARNING
    assert uvicorn_call == {
        "app": app,
        "host": "127.0.0.1",
        "port": 31001,
        "log_level": "info",
        "access_log": False,
        "timeout_keep_alive": 60,
    }


class TestMain:
    def test_feeds_the_parsed_config_to_the_server(self, monkeypatch):
        """The CLI parses the config payload losslessly."""
        calls = []
        monkeypatch.setattr(session_server_module, "run_session_server", lambda config: calls.append(config))
        config = make_session_server_config(port=5005, instance_id="abc", backend_url="http://127.0.0.1:3000")

        main(config_to_argv(config))

        assert calls == [config]

    def test_missing_config_is_rejected(self):
        """The config payload is mandatory for a session server."""
        with pytest.raises(SystemExit):
            main([])


class _FakeTokenizer:
    """Minimal deterministic tokenizer so HTTP SessionServer tests run offline without downloading weights."""

    name_or_path = "/fake/model"
    chat_template = "{% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}"
    eos_token = "<eos>"
    eos_token_id = 0
    pad_token_id = 0
    all_special_ids = [0]
    added_tokens_decoder: dict = {}

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False, **_kwargs):
        rendered = "".join(f"<{m['role']}>{m.get('content') or ''}</{m['role']}>" for m in messages)
        if add_generation_prompt:
            rendered += "<assistant>"
        return self.encode(rendered) if tokenize else rendered

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [b + 1 for b in text.encode("utf-8")]

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        del skip_special_tokens
        return bytes(t - 1 for t in token_ids if 1 <= t <= 256).decode("utf-8", errors="replace")


def _start_external_pool_pair(label: str, expected_reply: str, tokenizer: _FakeTokenizer):
    """Start separate mock control (/info) and inference (/v1/chat/completions, /custom_proxy) servers."""
    control_hits: list[tuple[str, str | None]] = []
    inference_hits: list[dict] = []

    inf_app = FastAPI()

    @inf_app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        inference_hits.append(
            {
                "pool": label,
                "path": "/v1/chat/completions",
                "authorization": request.headers.get("authorization"),
                "body": body,
            }
        )
        completion_text = f"{expected_reply}</assistant>"
        output_ids = tokenizer.encode(completion_text, add_special_tokens=False)
        return JSONResponse(
            {
                "id": f"{label}-{len(inference_hits)}",
                "object": "chat.completion",
                "model": body.get("model", "test"),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": expected_reply},
                        "finish_reason": "stop",
                        "meta_info": {
                            "completion_tokens": len(output_ids),
                            "output_token_logprobs": [[-0.1, tok] for tok in output_ids],
                        },
                    }
                ],
            }
        )

    @inf_app.post("/custom_proxy")
    async def custom_proxy(request: Request):
        inference_hits.append(
            {
                "pool": label,
                "path": "/custom_proxy",
                "authorization": request.headers.get("authorization"),
                "body": (await request.body()).decode(),
            }
        )
        return JSONResponse({"pool": label})

    @inf_app.get("/health")
    async def inf_health():
        inference_hits.append({"pool": label, "path": "/health"})
        return JSONResponse({"status": "ok"})

    inf_server = UvicornThreadServer(inf_app, host="127.0.0.1", port=find_available_port(33400))
    inf_server.start()

    ctrl_app = FastAPI()

    @ctrl_app.get("/info")
    async def info(request: Request):
        control_hits.append(("/info", request.headers.get("authorization")))
        return JSONResponse({"inference_url": inf_server.url})

    @ctrl_app.get("/health")
    async def ctrl_health(request: Request):
        control_hits.append(("/health", request.headers.get("authorization")))
        return JSONResponse({"status": "ok"})

    ctrl_server = UvicornThreadServer(ctrl_app, host="127.0.0.1", port=find_available_port(33600))
    ctrl_server.start()

    def stop():
        ctrl_server.stop()
        inf_server.stop()

    return ctrl_server.url, inf_server.url, control_hits, inference_hits, stop


class TestExternalEvalRouting:
    @pytest.mark.parametrize("version", ["v1", "v2"])
    def test_interleaved_train_and_eval_sessions_route_to_discovered_pools_with_matching_auth(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ):
        """Interleaved evaluation=False/True sessions (via HTTP /sessions and OpenAIEndpointTracer) route to their
        respective /info-discovered inference URLs with their respective credentials, without waking eval engines."""
        import httpx

        from miles.rollout.generate_utils.openai_endpoint_utils import OpenAIEndpointTracer
        from miles.rollout.session import sessions as sessions_module
        from miles.rollout.session.types import SessionServerInstance
        from miles.utils import http_utils

        tokenizer = _FakeTokenizer()
        monkeypatch.setattr(sessions_module, "load_tokenizer", lambda *_a, **_kw: tokenizer)
        monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "train-secret")
        monkeypatch.setenv("MILES_EVAL_EXTERNAL_API_KEY", "eval-secret")

        train_ctrl, train_inf, train_ctrl_hits, train_inf_hits, stop_train = _start_external_pool_pair(
            "train", "from-train", tokenizer
        )
        eval_ctrl, eval_inf, eval_ctrl_hits, eval_inf_hits, stop_eval = _start_external_pool_pair(
            "eval", "from-eval", tokenizer
        )
        http_server = None
        try:
            config = make_session_server_config(
                hf_checkpoint="/fake/model",
                backend_url=train_ctrl,
                resolve_external_inference_url=True,
                eval_backend_url=eval_ctrl,
                use_session_server=version,
                session_sample_picker_path="miles.rollout.session.v2.picker_hub.drop_same_prompt_retries",
                session_sample_postprocessor_path="miles.rollout.session.v2.postprocessor_hub.default_postprocess",
            )
            server = SessionServer(config)
            http_server = UvicornThreadServer(server.app, host="127.0.0.1", port=find_available_port(33800))
            http_server.start()
            # Startup discovers inference URLs via GET /info only (never wakes scale-to-zero /health).
            assert server.backend_url == train_inf
            assert server.eval_backend_url == eval_inf
            assert train_ctrl_hits == [("/info", "Bearer train-secret")]
            assert eval_ctrl_hits == [("/info", "Bearer eval-secret")]
            assert train_inf_hits == []
            assert eval_inf_hits == []

            async def exercise():
                from types import SimpleNamespace

                tracer_args = SimpleNamespace(
                    session_server_instances=[
                        SessionServerInstance(addr=f"127.0.0.1:{http_server.port}", instance_id="s-0")
                    ],
                    session_fit_max_seq_len=False,
                    use_session_server=version,
                    use_sampling_support_replay=False,
                    rollout_temperature=1.0,
                    session_server_auth=False,
                    session_server_auth_token_file=None,
                )
                async with httpx.AsyncClient() as client:
                    monkeypatch.setattr(http_utils, "_rollout_client", lambda: client)

                    # Interleave sessions via both OpenAIEndpointTracer and raw HTTP /sessions.
                    train_tracer = await OpenAIEndpointTracer.create(tracer_args, evaluation=False)
                    eval_tracer = await OpenAIEndpointTracer.create(tracer_args, evaluation=True)
                    raw_eval_sid = (await client.post(f"{http_server.url}/sessions", json={"evaluation": True})).json()[
                        "session_id"
                    ]
                    raw_train_sid = (
                        await client.post(f"{http_server.url}/sessions", json={"evaluation": False})
                    ).json()["session_id"]

                    for url, expected in [
                        (f"{train_tracer.base_url}/v1/chat/completions", "from-train"),
                        (f"{eval_tracer.base_url}/v1/chat/completions", "from-eval"),
                        (f"{http_server.url}/sessions/{raw_eval_sid}/v1/chat/completions", "from-eval"),
                        (f"{http_server.url}/sessions/{raw_train_sid}/v1/chat/completions", "from-train"),
                    ]:
                        resp = await client.post(
                            url,
                            json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                            headers={"Authorization": "Bearer caller-token"},
                        )
                        assert resp.status_code == 200, resp.text
                        assert resp.json()["choices"][0]["message"]["content"] == expected

                    # Raw proxy route (/sessions/{id}/{path:path}) also respects session.evaluation.
                    train_proxy = await client.post(
                        f"{train_tracer.base_url}/custom_proxy",
                        content=b'{"x":1}',
                        headers={"Authorization": "Bearer caller-token"},
                    )
                    eval_proxy = await client.post(
                        f"{eval_tracer.base_url}/custom_proxy",
                        content=b'{"x":2}',
                        headers={"Authorization": "Bearer caller-token"},
                    )
                    assert train_proxy.status_code == 200 and train_proxy.json() == {"pool": "train"}
                    assert eval_proxy.status_code == 200 and eval_proxy.json() == {"pool": "eval"}

            asyncio.run(exercise())

            assert [(h["path"], h["authorization"]) for h in train_inf_hits] == [
                ("/v1/chat/completions", "Bearer train-secret"),
                ("/v1/chat/completions", "Bearer train-secret"),
                ("/custom_proxy", "Bearer train-secret"),
            ]
            assert [(h["path"], h["authorization"]) for h in eval_inf_hits] == [
                ("/v1/chat/completions", "Bearer eval-secret"),
                ("/v1/chat/completions", "Bearer eval-secret"),
                ("/custom_proxy", "Bearer eval-secret"),
            ]
        finally:
            if http_server is not None:
                http_server.stop()
            stop_train()
            stop_eval()

    @pytest.mark.parametrize("version", ["v1", "v2"])
    def test_eval_sessions_fall_back_to_main_backend_when_eval_external_url_is_unset(
        self, version: str, monkeypatch: pytest.MonkeyPatch
    ):
        """When --eval-external-url is unset, evaluation=True sessions keep routing to the main backend."""
        import httpx

        from miles.rollout.session import sessions as sessions_module

        tokenizer = _FakeTokenizer()
        monkeypatch.setattr(sessions_module, "load_tokenizer", lambda *_a, **_kw: tokenizer)
        monkeypatch.setenv("MILES_ROLLOUT_EXTERNAL_API_KEY", "train-secret")
        monkeypatch.setenv("MILES_EVAL_EXTERNAL_API_KEY", "eval-secret")

        train_ctrl, train_inf, _ctrl_hits, train_inf_hits, stop_train = _start_external_pool_pair(
            "train", "from-train", tokenizer
        )
        http_server = None
        try:
            config = make_session_server_config(
                hf_checkpoint="/fake/model",
                backend_url=train_ctrl,
                resolve_external_inference_url=True,
                eval_backend_url=None,
                use_session_server=version,
                session_sample_picker_path="miles.rollout.session.v2.picker_hub.drop_same_prompt_retries",
                session_sample_postprocessor_path="miles.rollout.session.v2.postprocessor_hub.default_postprocess",
            )
            server = SessionServer(config)
            http_server = UvicornThreadServer(server.app, host="127.0.0.1", port=find_available_port(34000))
            http_server.start()
            assert server.backend_url == train_inf
            assert server.eval_backend_url is None

            async def exercise():
                async with httpx.AsyncClient() as client:
                    sid = (await client.post(f"{http_server.url}/sessions", json={"evaluation": True})).json()[
                        "session_id"
                    ]
                    resp = await client.post(
                        f"{http_server.url}/sessions/{sid}/v1/chat/completions",
                        json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    )
                    assert resp.status_code == 200, resp.text
                    assert resp.json()["choices"][0]["message"]["content"] == "from-train"

                    raw = await client.post(f"{http_server.url}/sessions/{sid}/custom_proxy", content=b"{}")
                    assert raw.status_code == 200 and raw.json() == {"pool": "train"}

            asyncio.run(exercise())
            assert [(h["path"], h["authorization"]) for h in train_inf_hits] == [
                ("/v1/chat/completions", "Bearer train-secret"),
                ("/custom_proxy", "Bearer train-secret"),
            ]
        finally:
            if http_server is not None:
                http_server.stop()
            stop_train()

    def test_eval_backend_proxy_is_read_independently_from_environment(self, monkeypatch: pytest.MonkeyPatch):
        for name in ("http_proxy", "HTTP_PROXY"):
            monkeypatch.setenv(name, "http://proxy.invalid:3128")
        for name in ("no_proxy", "NO_PROXY"):
            monkeypatch.setenv(name, "train.invalid")

        server = SessionServer(
            make_session_server_config(
                backend_url="http://train.invalid:8000",
                eval_backend_url="http://eval.invalid:8000",
            )
        )
        assert server.proxy is None
        assert server.eval_proxy == URL("http://proxy.invalid:3128")
