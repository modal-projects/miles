"""Fully asynchronous rollout generation.

A persistent background worker keeps up to ``rollout_batch_size`` prompt groups in
flight at all times; each training step only drains already-completed groups from the
data buffer (see ``fully_async_data_buffer.py``). Rollout production and training
consumption run in parallel, so per-iteration wall time moves from
``rollout_time + train_time`` toward ``max(rollout_time, train_time)``.

Selected by ``train_async.py --fully-async``, which requires the class-based
rollout API (the default; incompatible with ``MILES_USE_LEGACY_ROLLOUT_V1=1``).

Evaluation targets whatever ``GenerateState`` ``RolloutManager`` passes via
``RolloutFnEvalInput.generate_state`` (see ``miles/rollout/checkpoint_eval.py``
for how the dedicated-fleet state is built). When unset, eval shares the
rollout engines, pausing producer submissions for the duration of the
(blocking) eval.
"""

import asyncio
import copy
import logging
import time
from collections import deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from miles.ray.rollout.external_rollout import ExternalRollout
from miles.rollout.base_types import (
    BaseRolloutFn,
    RolloutFnConstructorInput,
    RolloutFnEvalInput,
    RolloutFnEvalOutput,
    RolloutFnInput,
    RolloutFnOutput,
    RolloutFnTrainInput,
    RolloutFnTrainOutput,
    compute_kv_cache_namespace,
    stamp_kv_cache_namespace,
)
from miles.rollout.fully_async_data_buffer import (
    DataBuffer,
    DataBufferConstructorInput,
    DataBufferInput,
    DefaultDataBuffer,
    DefaultMultiDataBuffer,
    Group,
    UnusedReason,
    add_data_buffer_arguments,
    first_sample,
)
from miles.rollout.generate_utils.sample_utils import reward_log_summary, sample_text_preview
from miles.rollout.inference_rollout.inference_rollout_common import GenerateState, generate_and_rm_group
from miles.rollout.inference_rollout.inference_rollout_eval import run_eval_datasets
from miles.rollout.inference_rollout.inference_rollout_train import get_worker_urls
from miles.rollout.submission_scheduler import make_submission_scheduler
from miles.utils.audit_utils.sample_ownership.recorder import SampleOwnershipRecorder
from miles.utils.function_registry import load_function
from miles.utils.http_utils import get
from miles.utils.output_store.dropped import record_dropped_samples
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

logger = logging.getLogger(__name__)

# Inner-loop admission control: feedforward on live engine slot capacity (F = k * capacity) with deadband AIMD
# on 60 s time-averaged (running, queued) ratios and a 45 s leaky bucket to prevent cold-start/scale-up bursts.
_POLL_INTERVAL_S = 15.0
_POLLS_PER_WINDOW = 4
_PACE_HORIZON_S = 45.0
_K_INIT = 1.0
_K_MIN = 1.0
_K_MAX = 12.0
_AIMD_UP = 1.15
_AIMD_DOWN = 0.85
_QUEUE_HIGH = 0.25
_RUN_LOW = 0.75
_QUEUE_LOW = 0.05
_HELD_THRESHOLD_S = 1.0
_LIFETIME_WINDOW_S = 600.0


class FullyAsyncRolloutFn(BaseRolloutFn):
    """Continuous rollout generation decoupled from training steps.

    The worker runs as a long-lived task on the shared rollout event loop, created
    lazily on the first train call. Which finished groups reach training is the
    data buffer's call (see ``fully_async_data_buffer.py``); this class assembles
    what it hands back into a batch.
    """

    add_arguments = staticmethod(add_data_buffer_arguments)

    def __init__(self, input: RolloutFnConstructorInput):
        super().__init__(input)
        self.args = input.args
        assert self.args.buffer_filter_path is None, "fully-async rollout does not support buffer_filter_path"
        self.data_source = input.data_source
        self.state = GenerateState(input.args)
        # default to sample level backfill for fully async rollout
        self._scheduler = make_submission_scheduler(input.args, default="sample")
        assert input.args.async_unused_samples_handler in ("retry", "drop")
        # applied to every group we do not train on; "drop" discards instead of recycling
        self._handle_unused = (
            self._recycle if input.args.async_unused_samples_handler == "retry" else self._drop_unused
        )
        self._sample_filter = load_function(input.args.rollout_sample_filter_path)
        self._worker: asyncio.Task | None = None
        self._worker_error_cancel_targets: set[asyncio.Task] = set()
        self._eval_prompt_dataset_cache: dict = {}
        self._curr_kv_cache_namespace: str | None = None
        self._producer_resumed = asyncio.Event()
        self._producer_resumed.set()
        self._admission_changed = asyncio.Event()
        default_buffer_cls = DefaultMultiDataBuffer if self.args.raw_megatron.is_multi_policy else DefaultDataBuffer
        buffer_cls = load_function(self.args.custom_async_data_buffer_path) or default_buffer_cls
        assert (
            not self.args.async_submit_within_staleness or buffer_cls.admits is not DataBuffer.admits
        ), f"--async-submit-within-staleness requires {buffer_cls.__name__} to implement admits()"
        self._output: DataBuffer = buffer_cls(
            DataBufferConstructorInput(args=self.args, unused_handler_fn=self._handle_unused)
        )
        self._retry_buffer: deque[list[Sample]] = deque()
        self._running_tasks: list[_RunningTask] = []

        external_url = self.args.rollout_external_url
        self._external_rollout = ExternalRollout(external_url) if external_url else None
        self._step_reports: set[asyncio.Task] = set()
        self._refresher: asyncio.Task | None = None
        self._admitted_groups = 0

        # Engine load & AIMD admission state
        self._request_capacity: int | None = None
        self._k_per_slot = _K_INIT
        self._load_samples: deque[tuple[float, float]] = deque(maxlen=_POLLS_PER_WINDOW)
        self._polls_since_capacity_change = 0
        self._pace_tokens = float(2 * self.args.n_samples_per_prompt)
        self._pace_last = time.monotonic()

        # Producer hold and lifetime telemetry reported to the external autoscaler
        self._held_seconds = 0.0
        self._held_since: float | None = None
        self._lifetimes: deque[tuple[float, float]] = deque()

    async def __call__(self, input: RolloutFnInput) -> RolloutFnOutput:
        if input.evaluation:
            return await self._call_eval(input)
        self._curr_kv_cache_namespace = compute_kv_cache_namespace(self.args, input)
        if self._worker is None:
            assert (
                input.weight_version is not None or self.args.debug_rollout_only or self.args.debug_skip_weight_update
            ), (
                "the orchestration publishes the restored weight version before the producer starts, or every "
                "group a checkpoint restored is filtered out as stale"
            )
            # Start from live engine slot capacity before admitting the first wave.
            await self._refresh_load(report_producer=True)
            self._refresher = asyncio.create_task(self._refresh_load_loop())
            self._worker = asyncio.create_task(self._worker_loop())
            self._worker.add_done_callback(self._on_worker_error)
            logger.info("Started fully-async rollout worker")
        return await self._drain(input)

    async def dispose(self) -> None:
        if (refresher := self._refresher) is not None:
            await _end_worker(refresher)
        if (worker := self._worker) is None:
            return
        await _end_worker(worker)

    async def _call_eval(self, input: RolloutFnEvalInput) -> RolloutFnOutput:
        if input.generate_state is not None:
            results = await run_eval_datasets(
                input.generate_state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
            return RolloutFnEvalOutput(data=results)

        logger.info("Pausing fully-async producer submissions for shared-engine eval")
        self._producer_resumed.clear()
        try:
            results = await run_eval_datasets(
                self.state,
                self._eval_prompt_dataset_cache,
                kv_cache_namespace=compute_kv_cache_namespace(self.args, input),
            )
        finally:
            self._producer_resumed.set()
            logger.info("Resumed fully-async producer submissions after eval")
        return RolloutFnEvalOutput(data=results)

    # -------------------------- producer --------------------------

    def _samples_by_args(self) -> int:
        n = self.args.n_samples_per_prompt
        if (x := self.args.async_max_concurrent_samples) is not None:
            samples = x
        else:
            samples = self.args.rollout_batch_size * n
        # Whole groups are submitted, so the budget floors to whole groups of the default size.
        return max(1, samples // n) * n

    def _samples_by_capacity(self) -> int | None:
        if self._request_capacity is None:
            return None
        if self._request_capacity <= 0:
            # 0-engine guard: hold admissions while no engine serves.
            return 0
        n = self.args.n_samples_per_prompt
        samples = int(self._k_per_slot * self._request_capacity)
        return max(1, samples // n) * n

    def _max_in_flight_samples(self) -> int:
        args_limit = self._samples_by_args()
        by_capacity = self._samples_by_capacity()
        return args_limit if by_capacity is None else min(args_limit, by_capacity)

    def _credit_pace_tokens(self, count: int) -> None:
        """Credits tokens for completed samples so pacing smooths net-new ramp without throttling steady state."""
        if count <= 0:
            return
        n = self.args.n_samples_per_prompt
        burst = float(max(n, 2 * n))
        self._pace_tokens = min(burst, self._pace_tokens + count)

    def _pace_delay(self, group_size: int) -> float:
        """Leaky-bucket admission pacer; returns 0 to admit now (consuming tokens) or seconds to wait."""
        if self._request_capacity is None or _PACE_HORIZON_S <= 0:
            return 0.0
        now = time.monotonic()
        n = self.args.n_samples_per_prompt
        budget = max(n, self._max_in_flight_samples())
        rate = budget / _PACE_HORIZON_S
        burst = float(max(group_size, 2 * n))
        self._pace_tokens = min(burst, self._pace_tokens + max(0.0, now - self._pace_last) * rate)
        self._pace_last = now
        if self._pace_tokens >= group_size:
            self._pace_tokens -= group_size
            return 0.0
        return (group_size - self._pace_tokens) / rate

    def _next_group_size(self) -> int:
        # A recycled group's size is known; the data source's next one is not drawn yet, so the default size bounds it.
        return len(self._retry_buffer[0]) if self._retry_buffer else self.args.n_samples_per_prompt

    def _submit_one_group(self) -> asyncio.Task:
        samples = [self._retry_buffer.popleft()] if self._retry_buffer else self.data_source.get_samples(1)
        stamp_kv_cache_namespace(samples, namespace=self._curr_kv_cache_namespace)
        self._scheduler.on_submit(samples)
        [prompt_group] = samples
        _check_group_size(self.args, prompt_group)
        for sample in prompt_group:
            # SGLang serves higher priority values first by default, so negate admission order so older groups win.
            sample.request_priority = -self._admitted_groups
        self._admitted_groups += 1
        task = asyncio.create_task(self._generate_group(prompt_group))
        self._running_tasks.append(_RunningTask(prompt_group=prompt_group, task=task))
        return task

    async def _generate_group(self, prompt_group: list[Sample]) -> DataBufferInput:
        began = time.monotonic()
        credited = 0
        inner_cb = self._scheduler.sample_done_callback

        def on_sample_done() -> None:
            nonlocal credited
            credited += 1
            self._credit_pace_tokens(1)
            if inner_cb is not None:
                inner_cb()

        try:
            result = await generate_and_rm_group(
                self.state,
                prompt_group,
                sampling_params=self.state.sampling_params.copy(),
                evaluation=False,
                sample_done_callback=on_sample_done if inner_cb is not None else None,
            )
        finally:
            self._credit_pace_tokens(len(prompt_group) - credited)
        now = time.monotonic()
        self._lifetimes.append((now, now - began))
        return DataBufferInput(prompt_group=prompt_group, group=result)

    async def _worker_loop(self) -> None:
        active: set[asyncio.Task] = set()
        while True:
            await self._held_while(self._producer_resumed.wait())
            self._admission_changed.clear()
            pace_wait: float | None = None
            while (admits := self._output.admits(in_flight=len(active))) and self._scheduler.has_capacity(
                pending_samples=sum(len(x.prompt_group) for x in self._running_tasks),
                group_size=(next_size := self._next_group_size()),
                sample_budget=self._max_in_flight_samples(),
            ):
                if (wait_s := self._pace_delay(next_size)) > 0:
                    pace_wait = wait_s
                    break
                active.add(self._submit_one_group())
            if not admits:
                done, active = await self._held_while(self._wait_for_admission(active))
            elif pace_wait is not None:
                done, active = await self._scheduler.wait_for_progress(
                    active, wakeup=self._admission_changed, timeout=pace_wait
                )
            elif (by_capacity := self._samples_by_capacity()) is None or self._samples_by_args() < by_capacity:
                done, active = await self._held_while(
                    self._scheduler.wait_for_progress(active, wakeup=self._admission_changed)
                )
            else:
                done, active = await self._scheduler.wait_for_progress(active, wakeup=self._admission_changed)
            for task in done:
                prompt_group = next(x.prompt_group for x in self._running_tasks if x.task is task)
                entry = self._collect_group_result(task, prompt_group)
                await self._held_while(self._output.put(entry))
                self._running_tasks = [x for x in self._running_tasks if x.task is not task]

    async def _held_while(self, awaitable):
        self._held_since = time.monotonic()
        try:
            return await awaitable
        finally:
            self._held_seconds += time.monotonic() - self._held_since
            self._held_since = None

    def _producer_report(self) -> dict[str, float | None]:
        """Cumulative output, seconds held since last report, and p90 group lifetime over the last 10 minutes."""
        now = time.monotonic()
        held, self._held_seconds = self._held_seconds, 0.0
        if self._held_since is not None:
            # A hold still running counts up to now in this report, the rest in the next.
            held, self._held_since = held + now - self._held_since, now
        while self._lifetimes and self._lifetimes[0][0] < now - _LIFETIME_WINDOW_S:
            self._lifetimes.popleft()
        spans = sorted(span for _, span in self._lifetimes)
        lifetime = spans[int(0.9 * (len(spans) - 1))] if spans else None
        return {**(self._output.output() or {}), "held": held, "lifetime": lifetime}

    async def _wait_for_admission(self, pendings: set[asyncio.Task]) -> tuple[set[asyncio.Task], set[asyncio.Task]]:
        """Wait for a drain to start, an unused group to leave, or a group to finish (its put may reject it)."""
        waiter = asyncio.create_task(self._admission_changed.wait())
        try:
            done, pending = await asyncio.wait(pendings | {waiter}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            waiter.cancel()
        return done - {waiter}, pending - {waiter}

    def _collect_group_result(self, task: asyncio.Task, prompt_group: list[Sample]) -> DataBufferInput:
        if not task.cancelled():
            return task.result()

        logger.warning(
            "Rollout group was cancelled; marking samples aborted: indices=%s",
            [sample.index for sample in prompt_group],
        )
        return DataBufferInput(
            prompt_group=prompt_group,
            group=[replace(sample, status=Sample.Status.ABORTED) for sample in prompt_group],
        )

    async def _refresh_load(self, *, report_producer: bool) -> None:
        report = self._producer_report() if report_producer else None
        if self._external_rollout is not None:
            engine_load = await self._external_rollout.report_load(report if report is not None else {})
        else:
            engine_load = await _own_engines_load(self.args)

        if engine_load is not None:
            capacity = engine_load["capacity"]
            if capacity != self._request_capacity:
                self._request_capacity = capacity
                self._polls_since_capacity_change = 0
                self._load_samples.clear()
                self._admission_changed.set()
            else:
                self._polls_since_capacity_change += 1
            if capacity and capacity > 0:
                self._load_samples.append((engine_load["running"] / capacity, engine_load["queued"] / capacity))

        if report is not None:
            self._update_aimd(held=float(report.get("held") or 0.0))

    def _update_aimd(self, *, held: float) -> None:
        avg_run = avg_q = 0.0
        if self._load_samples:
            avg_run = sum(r for r, _ in self._load_samples) / len(self._load_samples)
            avg_q = sum(q for _, q in self._load_samples) / len(self._load_samples)
        if (
            self._request_capacity
            and self._request_capacity > 0
            and self._load_samples
            and self._polls_since_capacity_change >= _POLLS_PER_WINDOW
        ):
            old_k = self._k_per_slot
            if avg_q > _QUEUE_HIGH:
                self._k_per_slot = max(_K_MIN, self._k_per_slot * _AIMD_DOWN)
            elif held < _HELD_THRESHOLD_S and avg_run < _RUN_LOW and avg_q < _QUEUE_LOW:
                self._k_per_slot = min(_K_MAX, self._k_per_slot * _AIMD_UP)
            if self._k_per_slot != old_k:
                self._admission_changed.set()
        logger.info(
            "Admission: budget=%d (k=%.2f, slots=%s, run=%.0f%%, q=%.0f%%, held=%.1fs)",
            self._max_in_flight_samples(),
            self._k_per_slot,
            self._request_capacity,
            avg_run * 100,
            avg_q * 100,
            held,
        )

    async def _refresh_load_loop(self) -> None:
        tick = 0
        while True:
            await asyncio.sleep(_POLL_INTERVAL_S)
            tick += 1
            await self._refresh_load(report_producer=(tick % _POLLS_PER_WINDOW == 0))

    # -------------------------- consumer --------------------------

    def _on_worker_error(self, worker: asyncio.Task) -> None:
        # The worker loop never returns normally, so any completion fails the waiting step.
        logger.error("fully-async rollout worker ended", exc_info=None if worker.cancelled() else worker.exception())
        for target in list(self._worker_error_cancel_targets):
            target.cancel()

    async def _drain(self, input: RolloutFnTrainInput) -> RolloutFnTrainOutput:
        args = self.args
        assert args.rollout_global_dataset

        assert not self._worker.done(), "the fully-async rollout worker has ended"
        self._worker_error_cancel_targets.add(asyncio.current_task())
        self._admission_changed.set()
        if self._external_rollout is not None and (step := self._output.take_step(input.trainer_model_id)):
            # Off the step: a slow or failed report never holds the trainer.
            report = asyncio.create_task(self._external_rollout.report_step(step))
            self._step_reports.add(report)
            report.add_done_callback(self._step_reports.discard)
        entries = await self._output.get(
            current_version=input.weight_version,
            num_groups=args.rollout_batch_size,
            trainer_model_id=input.trainer_model_id,
        )
        self._worker_error_cancel_targets.discard(asyncio.current_task())

        data: list[Group] = []
        do_print = True

        for entry in entries:
            if args.use_partial_groups_on_abort:
                assert (
                    entry.group
                    and entry.dropped_aborted_count >= 0
                    and len(entry.group) + entry.dropped_aborted_count == len(entry.prompt_group)
                )
            else:
                assert len(entry.group) == len(entry.prompt_group)

            if do_print:
                sample = first_sample(entry.group)
                logger.info(
                    "First rollout sample: text_preview=%s, label=%s, reward_summary=%s",
                    sample_text_preview(sample),
                    str(sample.label)[:100],
                    reward_log_summary(sample.reward),
                )
                do_print = False

            data.append(entry.group)

        sample = first_sample(data[-1])
        logger.info(
            "Finish rollout: text_preview=%s, label=%s, reward_summary=%s",
            sample_text_preview(sample),
            str(sample.label)[:100],
            reward_log_summary(sample.reward),
        )

        data.sort(key=lambda group: first_sample(group).index)

        before_filter = SampleOwnershipRecorder.flatten_samples(data)
        if self._sample_filter is not None:
            self._sample_filter(args, data)
        kept = {id(sample) for sample in SampleOwnershipRecorder.flatten_samples(data)}
        record_dropped_samples(sample for sample in before_filter if id(sample) not in kept)
        SampleOwnershipRecorder.log_dropped_groups(
            args=args, before=before_filter, after=data, reason="rollout_sample_filter"
        )

        return RolloutFnTrainOutput(samples=data, metrics=self._output.get_metrics(input.trainer_model_id))

    def _recycle(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        for sample in prompt_group:
            sample.reset_for_retry()
        self._retry_buffer.append(prompt_group)
        self._admission_changed.set()

    def _drop_unused(self, prompt_group: list[Sample], reason: UnusedReason) -> None:
        SampleOwnershipRecorder.log_dropped_samples(args=self.args, samples=prompt_group, reason=reason.value)
        self._admission_changed.set()

    def save(self, directory: Path) -> None:
        state = _FullyAsyncRolloutState(
            retry_buffer=list(self._retry_buffer),
            running=[_copy_and_reset_for_retry(x.prompt_group) for x in self._running_tasks],
            output=self._output.state_dict(),
        )
        save_simple_checkpoint(directory=directory, data=state)

    def load(self, directory: Path) -> None:
        assert self._worker is None, "restore the fully async rollout state before producer startup"
        state: _FullyAsyncRolloutState = load_simple_checkpoint(directory=directory)
        assert not self._retry_buffer, "restore the fully async rollout state before any group was recycled"
        self._retry_buffer = deque([*state.retry_buffer, *state.running])
        self._output.load_state_dict(state.output)

    def drop_saved_in_flight(self, directory: Path) -> None:
        state: _FullyAsyncRolloutState = load_simple_checkpoint(directory=directory)
        prompt_groups = [*state.retry_buffer, *state.running]
        record_dropped_samples(prompt_groups)
        samples = [sample for group in prompt_groups for sample in group]
        SampleOwnershipRecorder.log_dropped_samples(args=self.args, samples=samples, reason="data_reset_on_load")
        # the finished groups are in the buffer's own layout, which a custom buffer class may change
        self._output.drop_saved_state(state.output, reason="data_reset_on_load")
        logger.info(f"Dropped {len(prompt_groups)} saved queued or running prompt groups drawn from the reset data")


@dataclass(frozen=True)
class _RunningTask:
    prompt_group: list[Sample]
    task: asyncio.Task


@dataclass(frozen=True)
class _FullyAsyncRolloutState:
    retry_buffer: list[list[Sample]]
    running: list[list[Sample]]
    output: Any


def _check_group_size(args, prompt_group: list[Sample]) -> None:
    size, n = len(prompt_group), args.n_samples_per_prompt
    assert 0 < size <= n, (
        f"a prompt group holds 1 to --n-samples-per-prompt ({n}) samples, the most the in-flight budget reserves "
        f"for a group not yet drawn, but this one holds {size}"
    )
    if size == n:
        return
    assert args.use_dynamic_global_batch_size, (
        f"a prompt group of {size} samples, not --n-samples-per-prompt ({n}), varies the sample count, so it requires "
        f"--use-dynamic-global-batch-size"
    )
    assert not args.log_passrate, (
        f"--log-passrate estimates pass@k over groups of --n-samples-per-prompt ({n}) samples, so it cannot take a "
        f"prompt group of {size}"
    )


def _copy_and_reset_for_retry(prompt_group: list[Sample]) -> list[Sample]:
    copied = copy.deepcopy(prompt_group)
    for sample in copied:
        sample.reset_for_retry()
    return copied


async def _own_engines_load(args) -> dict[str, int] | None:
    try:
        async with asyncio.timeout(30):
            urls = await get_worker_urls(args)
            loads = await asyncio.gather(*(get(f"{url}/v1/loads?include=core") for url in urls))
    except Exception as error:
        logger.warning(f"could not read the engines' load: {error!r}")
        return None
    ranks = [rank for load in loads for rank in load["loads"]]
    slots = sum(int(rank["max_running_requests"]) for rank in ranks)
    if slots <= 0:
        return None
    return {
        "capacity": slots,
        "running": sum(int(rank.get("num_running_reqs", 0)) for rank in ranks),
        "queued": sum(int(rank.get("num_waiting_reqs", 0)) for rank in ranks),
    }


async def _end_worker(worker: asyncio.Task) -> None:
    worker.cancel()
    await asyncio.wait({worker})
