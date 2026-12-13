"""An external rollout service's API on --rollout-external-url: /info, /start, /versions and /status."""

import asyncio
import json
import logging
from urllib.parse import urlencode

import httpx

from miles.utils.http_utils import TCP_KEEPALIVE, _post, rollout_external_headers

logger = logging.getLogger(__name__)

_STATUS_POLL_S = 5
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
            # A control service restarted before any version learns the run from this poll, the publication with it.
            run = {**self._start, "head": version}
            if publication is not None:
                run["publication"] = json.dumps(publication)
            status = f"/status?{urlencode(run)}"
            while not (await self._call(status, None))["serving"].get(str(version)):
                await asyncio.sleep(_STATUS_POLL_S)
            logger.info(f"the external rollout serves version {version}")
            self._served = version
            return {}
        reply = await self._call(
            "/versions", {"version": version, "base_version": self._served, **self._start, **publication_field}
        )
        self._served = version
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
