"""An external rollout service's API on --rollout-external-url: /info, weights, adapters, steps and load."""

import asyncio
import json
import logging
import time
from urllib.parse import urlencode

import httpx

from miles.utils.http_utils import TCP_KEEPALIVE, _post, eval_external_headers, rollout_external_headers

logger = logging.getLogger(__name__)

_STATUS_POLL_S = 5
_RUN_POLL_S = 60
_REPORT_TIMEOUT_S = 30
_ENGINE_STATS = {"prepare": ("read_s", "staging_capacity"), "apply": ("gpu_s",)}


def _engine_stat_metrics(stats: list[dict], phase: str) -> dict[str, float]:
    gpus = [gpu for entry in stats for gpu in (entry.get(phase) or ()) if gpu]
    return {
        f"perf/update_weights_engine_{phase}_{key}": max(gpu[key] for gpu in gpus if key in gpu)
        for key in _ENGINE_STATS[phase]
        if any(key in gpu for gpu in gpus)
    }


class ExternalRollout:
    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/")
        self._start: dict | None = None
        self._served: int | None = None
        self._publication: dict | None = None
        self._run_poll: asyncio.Task | None = None

    async def inference_url(self) -> str:
        """Discovers the inference base URL via GET /info; falls back to this URL on 404 or omission."""
        try:
            reply = await self._call("/info", None)
        except httpx.HTTPStatusError as error:
            if error.response.status_code == 404:
                return self._url
            raise
        return (reply.get("inference_url") or self._url).rstrip("/")

    async def serve(self, version: int, publication: dict | None = None) -> dict[str, float]:
        """The first version starts the run and waits for one engine; later ones, for every engine taking traffic.

        ``publication`` names the files of a version the service cannot find by its number alone (gpu-delta).
        """
        publication_field = {} if publication is None else {"publication": publication}
        if self._start is None:
            reply = await self._call("/start", {"version": version, **publication_field})
            self._start = {"start": version, "start_id": reply["start_id"]}
            logger.info(f"waiting for the external rollout to serve version {version}")
            status = self._status(version, publication)
            while not (await self._call(status, None))["serving"].get(str(version)):
                await asyncio.sleep(_STATUS_POLL_S)
            logger.info(f"the external rollout serves version {version}")
            self._served, self._publication = version, publication
            self._run_poll = asyncio.create_task(self._poll_run())
            return {}
        reply = await self._call(
            "/versions", {"version": version, "base_version": self._served, **self._start, **publication_field}
        )
        self._served, self._publication = version, publication
        stats = [engine["stats"] or {} for engine in reply["engines"].values()]
        scalar_keys = sorted(
            {
                key
                for s in stats
                for key, val in s.items()
                if key.endswith("_s") and isinstance(val, (int, float)) and not isinstance(val, bool)
            }
        )
        scalar_metrics = {
            f"perf/update_weights_external_{key}": max(
                s[key] for s in stats if isinstance(s.get(key), (int, float)) and not isinstance(s.get(key), bool)
            )
            for key in scalar_keys
        }
        metrics = {
            "perf/update_weights_external_s": reply["seconds"],
            **scalar_metrics,
            **_engine_stat_metrics(stats, "prepare"),
            **_engine_stat_metrics(stats, "apply"),
        }
        logger.info(f"the external rollout serves version {version}: {metrics}")
        return metrics

    async def publish_adapter(
        self,
        *,
        path: str | None = None,
        lora_name: str | None = None,
        weight_version: str | None = None,
        withdrawn: bool = False,
    ) -> None:
        """Returns once the external rollout service applies or withdraws the adapter change."""
        assert self._start is not None, "serve() must be called before publish_adapter()"
        body: dict[str, object] = {
            "withdrawn": withdrawn,
            **self._start,
        }
        if path is not None:
            body["path"] = path
        if lora_name is not None:
            body["lora_name"] = lora_name
        if weight_version is not None:
            body["weight_version"] = weight_version
        await self._call("/adapters", body)

    async def report_step(self, step: dict[str, float]) -> None:
        """Reports one closed training step for engine sizing; a failed report loses only that step."""
        try:
            async with asyncio.timeout(_REPORT_TIMEOUT_S):
                await self._call("/steps", step)
        except Exception as error:
            logger.warning(f"the external rollout did not take a training step: {error!r}")

    async def report_load(self, load: dict[str, float | None]) -> dict[str, int | None] | None:
        """Reports producer output/holds (or `{}` to only poll) and returns serving engine load."""
        try:
            async with asyncio.timeout(_REPORT_TIMEOUT_S):
                reply = await self._call("/load", load)
        except Exception as error:
            logger.warning(f"the external rollout did not take a load report: {error!r}")
            return None
        if reply.get("capacity") is None:
            return None
        return {
            "capacity": int(reply["capacity"]),
            "running": int(reply["running"]) if reply.get("running") is not None else 0,
            "queued": int(reply["queued"]) if reply.get("queued") is not None else 0,
        }

    def _status(self, head: int, publication: dict | None) -> str:
        # A control service restarted at any point learns the run from this poll, the head's publication with it.
        run = {**self._start, "head": head}
        if publication is not None:
            run["publication"] = json.dumps(publication)
        return f"/status?{urlencode(run)}"

    async def _poll_run(self) -> None:
        while True:
            await asyncio.sleep(_RUN_POLL_S)
            try:
                async with asyncio.timeout(_REPORT_TIMEOUT_S):
                    await self._call(self._status(self._served, self._publication), None)
            except Exception as error:
                logger.warning(f"the external rollout did not answer the run's status poll: {error!r}")

    async def _call(self, path: str, body: dict | None) -> dict:
        # A reply slower than its web endpoint allows may come back as a redirect to where it will appear.
        async with httpx.AsyncClient(
            headers=rollout_external_headers(),
            timeout=httpx.Timeout(None, connect=10.0),
            follow_redirects=True,
            transport=httpx.AsyncHTTPTransport(socket_options=TCP_KEEPALIVE),
        ) as client:
            if body is None:
                return await _post(client, f"{self._url}{path}", None, action="get")
            return await _post(client, f"{self._url}{path}", body)


def _publication_stream_key(publication: dict | None) -> str | None:
    if not isinstance(publication, dict):
        return None
    if publication.get("kind") == "lora":
        return "lora"
    manifest = publication.get("manifest")
    if isinstance(manifest, str) and "/" in manifest:
        return manifest.split("/", 1)[0]
    return None


def _same_publication_stream(previous: dict | None, current: dict | None) -> bool:
    if previous is None or current is None:
        return previous == current
    prev_key = _publication_stream_key(previous)
    curr_key = _publication_stream_key(current)
    return prev_key is not None and prev_key == curr_key


class ExternalEvalPool:
    """Dedicated external eval service (e.g. a scale-to-zero Stitch run) on ``--eval-external-url``."""

    def __init__(self, url: str) -> None:
        self._url = url.rstrip("/")
        self._inference_url: str | None = None
        self._start: dict | None = None
        self._served: int | None = None
        self._publication: dict | None = None

    async def inference_url(self) -> str:
        if self._inference_url is None:
            try:
                reply = await self._call("/info", None)
                self._inference_url = (reply.get("inference_url") or self._url).rstrip("/")
            except httpx.HTTPStatusError as error:
                if error.response.status_code != 404:
                    raise
                self._inference_url = self._url
        return self._inference_url

    async def pin(
        self, version: int, publication: dict | None, *, wait_timeout: float = 1800.0
    ) -> tuple[str, dict[str, float]]:
        """Advances the eval pool to ``(version, publication)`` and ensures at least one engine is awake."""
        started = time.monotonic()
        inference_url = await self.inference_url()
        publication_field = {} if publication is None else {"publication": publication}
        can_advance = (
            self._start is not None
            and self._served is not None
            and version > self._served
            and _same_publication_stream(self._publication, publication)
        )
        if not can_advance:
            reply = await self._call("/start", {"version": version, **publication_field})
            self._start = {"start": version, "start_id": reply["start_id"]}
        else:
            await self._call(
                "/versions",
                {"version": version, "base_version": self._served, **self._start, **publication_field},
            )
        self._served, self._publication = version, publication
        await self._wait_ready(inference_url, timeout=wait_timeout)
        elapsed = time.monotonic() - started
        logger.info(f"the external eval pool serves version {version} in {elapsed:.2f}s")
        return inference_url, {"eval/sync_seconds": elapsed}

    async def _wait_ready(self, inference_url: str, *, timeout: float) -> None:
        """Wakes a scale-to-zero pool via GET /health; Modal only routes once the engine synced to head."""
        deadline = time.monotonic() + timeout
        last_error: Exception | None = None
        async with httpx.AsyncClient(
            headers=eval_external_headers(),
            timeout=httpx.Timeout(60.0, connect=10.0),
            follow_redirects=True,
            transport=httpx.AsyncHTTPTransport(socket_options=TCP_KEEPALIVE),
        ) as client:
            while True:
                try:
                    response = await client.get(f"{inference_url}/health")
                    if response.status_code == 200:
                        return
                    last_error = RuntimeError(f"HTTP {response.status_code}: {response.text[:200]}")
                except httpx.HTTPError as exc:
                    last_error = exc
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"external eval pool {inference_url} not ready after {timeout:.0f}s: {last_error}"
                    ) from last_error
                await asyncio.sleep(_STATUS_POLL_S)

    async def _call(self, path: str, body: dict | None) -> dict:
        async with httpx.AsyncClient(
            headers=eval_external_headers(),
            timeout=httpx.Timeout(None, connect=10.0),
            follow_redirects=True,
            transport=httpx.AsyncHTTPTransport(socket_options=TCP_KEEPALIVE),
        ) as client:
            if body is None:
                return await _post(client, f"{self._url}{path}", None, action="get")
            return await _post(client, f"{self._url}{path}", body)


async def resolve_external_inference_url(args) -> str | None:
    """Resolves and caches `args.rollout_external_inference_url` from `args.rollout_external_url` once."""
    if args.rollout_external_url is None:
        return None
    if (
        resolved := getattr(
            args, "rollout_external_inference_url", None
        )  # config-access-exempt: populated at runtime by resolve_external_inference_url
    ) is not None:
        return resolved
    resolved = await ExternalRollout(args.rollout_external_url).inference_url()
    args.rollout_external_inference_url = resolved
    return resolved
