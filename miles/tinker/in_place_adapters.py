"""Tinker's in-place sampler backend on Miles' own engines: every engine serves each model's latest adapter."""

import asyncio
import json
import logging
import os
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import NamedTuple

import httpx

from miles.tinker.core.utils import IN_PLACE_SAMPLER_NAME, IN_PLACE_VERSION_FILENAME

logger = logging.getLogger(__name__)

# A cell that comes up waits at most this long for the adapters; arbitrary.
_WAITING_CELLS_POLL_S = 5


class _AdapterVersion(NamedTuple):
    directory: str
    version: int


def _is_adapter_rejection(error: BaseException) -> bool:
    """True only for explicit engine-side adapter rejections (HTTP 4xx); 5xx and transport failures blame the cell."""
    return isinstance(error, httpx.HTTPStatusError) and 400 <= error.response.status_code < 500


class InPlaceAdapters:
    """Each save switches the model's adapter on every engine; a cell that comes up first gets every model's.

    Ordering is per-adapter (`_adapter_locks`) so concurrent tenants do not serialize behind each other on
    already-synced serving engines, and non-transport adapter errors stay isolated to that adapter rather than
    marking a shared engine cell errored.
    """

    def __init__(self, controller, root: str) -> None:
        self.controller, self.root = controller, os.path.abspath(root)
        # Each model's adapter name -> its latest immutable directory and version count.
        self.latest: dict[str, _AdapterVersion] = {}
        # Each engine cell's workers hash when it last held every model's latest adapter.
        self.synced: dict[str, str] = {}
        # Serializes full-fleet cell catch-up (start / newly arrived cells) only.
        self._cell_lock = asyncio.Lock()
        # Serializes updates/removes of the same adapter name without blocking other tenants.
        self._adapter_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    async def start(self) -> None:
        self.latest = await asyncio.to_thread(self._on_disk)
        failure, _ = await self._catch_up_cells()
        if failure is not None:
            raise RuntimeError(failure["error"])

    async def update(self, link: str) -> dict | None:
        name, latest = await asyncio.to_thread(self._read, link)
        async with self._adapter_locks[name]:
            self.latest[name] = latest
            return await self._deliver_adapter(name, latest)

    async def remove(self, link: str) -> dict | None:
        name = self._name(link)
        async with self._adapter_locks[name]:
            self.latest.pop(name, None)
            result = await self._deliver_adapter(name, None)
            self._adapter_locks.pop(name, None)
            return result

    async def update_waiting_cells(self) -> None:
        while True:
            await asyncio.sleep(_WAITING_CELLS_POLL_S)
            if await self.controller.has_pending_weights():
                await self._catch_up_cells()

    async def _catch_up_cells(self) -> tuple[dict | None, set[str]]:
        """Bring newly started or restarted engine cells up to `self.latest` inside start/end_update_weights."""
        caught_up: set[str] = set()
        async with self._cell_lock:
            info = await self.controller.start_update_weights()
            try:
                hashes = info.snapshot_cell_id_to_hashes
                snapshot = dict(self.latest)
                needs_sync = {cell for cell in info.engine_cell_ids if self.synced.get(cell) != hashes[cell]}
                results = await asyncio.gather(
                    *[
                        self._deliver_map(engine, snapshot if cell in needs_sync else {})
                        for engine, cell in zip(info.rollout_engines, info.engine_cell_ids, strict=True)
                    ],
                    return_exceptions=True,
                )
            except BaseException:
                await self.controller.abort_update_weights()
                raise
            failed = [
                cell
                for cell, result in zip(info.engine_cell_ids, results, strict=True)
                if isinstance(result, BaseException)
            ]
            for cell, result in zip(info.engine_cell_ids, results, strict=True):
                if isinstance(result, BaseException):
                    logger.error(f"engine cell {cell} did not take the in-place adapters: {result!r}")
            await self.controller.end_update_weights(hashes, failed)
            await self.controller.resume_health_monitoring()
            self.synced = {cell: workers for cell, workers in hashes.items() if cell not in failed}
            caught_up = needs_sync - set(failed)
        if failed and len(failed) == len(info.engine_cell_ids):
            return {"error": "no engine took the in-place adapters", "error_category": "server"}, caught_up
        return None, caught_up

    async def _deliver_adapter(self, name: str, latest: _AdapterVersion | None) -> dict | None:
        """Deliver one adapter change concurrently across already-synced serving engines."""
        engines, cell_ids, hashes = await self._serving_snapshot()
        if not engines:
            return None
        caught_up: set[str] = set()
        if any(self.synced.get(cell) != hashes[cell] for cell in cell_ids):
            failure, caught_up = await self._catch_up_cells()
            if failure is not None:
                return failure
            engines, cell_ids, hashes = await self._serving_snapshot()
            if not engines:
                return None

        # Cells just caught up already received `self.latest` (which includes `name` when not a remove).
        targets = [
            (engine, cell)
            for engine, cell in zip(engines, cell_ids, strict=True)
            if latest is None or cell not in caught_up
        ]
        if not targets:
            return None

        results = await asyncio.gather(
            *[self._deliver_one(engine, name, latest) for engine, _ in targets],
            return_exceptions=True,
        )
        errors: list[tuple[str, BaseException]] = []
        engine_failed: list[str] = []
        for (_, cell), result in zip(targets, results, strict=True):
            if isinstance(result, BaseException):
                errors.append((cell, result))
                if _is_adapter_rejection(result):
                    # Explicit HTTP 4xx rejection (e.g. rank over limit, corrupt config): isolate to this adapter.
                    logger.warning(f"engine cell {cell} rejected adapter {name!r}: {result!r}")
                else:
                    # Transport error, timeout, or HTTP 5xx: blame the engine cell so it is replaced.
                    engine_failed.append(cell)
                    self.synced.pop(cell, None)
                    logger.error(f"engine cell {cell} failed during adapter {name!r}: {result!r}")
        if engine_failed:
            await self._mark_engine_failed(hashes, engine_failed)
        if errors:
            if len(errors) == len(targets) or not engine_failed:
                return {
                    "error": f"adapter {name!r} was not applied on {len(errors)}/{len(targets)} engines: {errors[0][1]}",
                    "error_category": "server",
                }
        return None

    async def _serving_snapshot(self) -> tuple[list, list[str], dict[str, str]]:
        if hasattr(
            self.controller, "serving_engines"
        ):  # config-access-exempt: optional controller method for test doubles
            return await self.controller.serving_engines()
        # Fallback for test doubles that only implement start/end_update_weights.
        info = await self.controller.start_update_weights()
        hashes = info.snapshot_cell_id_to_hashes
        await self.controller.end_update_weights(hashes, [])
        await self.controller.resume_health_monitoring()
        return list(info.rollout_engines), list(info.engine_cell_ids), hashes

    async def _mark_engine_failed(self, hashes: dict[str, str], failed_cells: list[str]) -> None:
        async with self._cell_lock:
            info = await self.controller.start_update_weights()
            try:
                current_hashes = info.snapshot_cell_id_to_hashes
                still_matching = [c for c in failed_cells if current_hashes.get(c) == hashes.get(c)]
            except BaseException:
                await self.controller.abort_update_weights()
                raise
            await self.controller.end_update_weights(current_hashes, still_matching)
            await self.controller.resume_health_monitoring()

    @staticmethod
    async def _deliver_one(engine, name: str, latest: _AdapterVersion | None) -> None:
        if latest is None:
            await engine.unload_lora_adapter(name)
        else:
            await engine.update_lora_adapter(
                name, latest.directory, weight_version=str(latest.version), pause_mode="in_place"
            )

    @classmethod
    async def _deliver_map(cls, engine, changes: Mapping[str, _AdapterVersion | None]) -> None:
        for name, latest in changes.items():
            try:
                await cls._deliver_one(engine, name, latest)
            except Exception as error:
                if not _is_adapter_rejection(error):
                    raise
                # One bad adapter (HTTP 4xx) in a catch-up sweep must not prevent healthy tenants from opening the engine.
                logger.warning(f"skipping rejected adapter {name!r} during engine catch-up: {error!r}")

    def _on_disk(self) -> dict[str, _AdapterVersion]:
        links = Path(self.root).glob(f"*/sampler_weights/{IN_PLACE_SAMPLER_NAME}")
        return dict(self._read(str(link)) for link in links if link.is_symlink())

    def _read(self, link: str) -> tuple[str, _AdapterVersion]:
        directory = os.path.join(os.path.dirname(link), os.readlink(link))
        version = json.loads(Path(directory, IN_PLACE_VERSION_FILENAME).read_text())["version"]
        return self._name(link), _AdapterVersion(directory, version)

    def _name(self, link: str) -> str:
        return os.path.relpath(link, self.root)
