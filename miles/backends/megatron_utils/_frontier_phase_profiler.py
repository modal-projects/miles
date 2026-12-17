"""Zero-sync CUDA-event phase timers, 2-window microbatch-scoped Kineto profiler, and Multi-LoRA slot signal probe.

Env-gated so default Miles runs incur zero overhead:
- FRONTIER_PHASE_TIMERS=1: records CUDA events for fwd+bwd, finalize_grads, grad_norm,
  optim_step, and per-microbatch intervals; emits one JSON line at end of step.
- FRONTIER_SCOPED_KINETO=1: captures Window 1 (K synchronized middle microbatches with
  W warmup microbatches) and Window 2 (finalize_grads + grad_norm + optim_step) on the
  selected rollout step and ranks, writing raw JSON to local /tmp during the step and
  gzip-archiving to FRONTIER_KINETO_DIR after the step completes.
- FRONTIER_SIGNAL_PROBE_DIR=<dir>: captures real per-slot gradient CountSketches and exact
  L2 norms in Multi-LoRA (writing `multi_lora_slots_rank{r}.json.gz`) alongside Frontier's
  `FrontierSignalProbe` when `frontier.training.signal_probe` is importable.
"""

from __future__ import annotations

import array
import base64
import gzip
import hashlib
import json
import logging
import os
import resource
import shutil
import statistics
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_ACTIVE_TRACKER: FrontierStepPhaseTracker | None = None
_ACTIVE_SLOT_RECORDER: MultiLoRASlotSignalRecorder | None = None
_SKETCH_DIM = 4096


def get_active_tracker() -> FrontierStepPhaseTracker | None:
    return _ACTIVE_TRACKER


def _parse_rank_filter(raw: str) -> set[int] | None:
    raw = raw.strip()
    if not raw:
        return None
    ranks: set[int] = set()
    for part in raw.split(","):
        part = part.strip()
        if part:
            ranks.add(int(part))
    return ranks


def _current_rank() -> int:
    if dist.is_available() and dist.is_initialized():
        return dist.get_rank()
    return 0


def _host_rss_gib() -> float:
    # ru_maxrss is KiB on Linux.
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 3)


def _gzip_move(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_gz = dst.with_suffix(dst.suffix + ".tmp")
    with src.open("rb") as fin, gzip.open(tmp_gz, "wb", compresslevel=1) as fout:
        shutil.copyfileobj(fin, fout, length=1024 * 1024)
    os.replace(tmp_gz, dst)
    src.unlink(missing_ok=True)


def _encode_float64_array(tensor: torch.Tensor) -> str:
    arr = array.array("d", tensor.detach().cpu().reshape(-1).tolist())
    return base64.b64encode(arr.tobytes()).decode("ascii")


def _param_seed64(param_key: str) -> int:
    digest = hashlib.blake2b(param_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _count_sketch_add_(sketch: torch.Tensor, tensor: torch.Tensor, *, param_key: str) -> float:
    """Accumulate `tensor` into 1D float64 CountSketch `sketch` in O(n) and return exact ||t||_2^2.

    Matches `frontier.training.signal_probe.count_sketch_add_` bit-for-bit so polarization-identity
    cosine / SQNR comparisons work identically across runs and devices.
    """
    flat = tensor.detach().reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    dim = int(sketch.numel())
    mask = dim - 1
    assert dim > 0 and (dim & mask) == 0, "SKETCH_DIM must be a power of 2"

    seed = _param_seed64(param_key)
    norm_sq = 0.0
    chunk = 4 * 1024 * 1024
    c1 = 0x517CC1B727220A95
    c2 = 0x2545F4914F6CDD1D
    seed_i64 = (seed & 0x7FFFFFFFFFFFFFFF) ^ 0x13579BDF2468ACE0
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        vals = flat[start:end].to(dtype=torch.float64)
        norm_sq += float(torch.dot(vals, vals).item())
        idx = torch.arange(start, end, device=vals.device, dtype=torch.int64)
        h = (idx ^ seed_i64) * c1
        h = h ^ (h >> 29)
        h = h * c2
        h = h ^ (h >> 32)
        buckets = h & mask
        signs = (((h >> 16) & 1).to(dtype=torch.float64) * 2.0) - 1.0
        sketch.scatter_add_(0, buckets, vals * signs)
    return norm_sq


def _classify_param_bucket(name: str) -> str:
    try:
        from frontier.training.signal_probe import classify_param_bucket

        return classify_param_bucket(name)
    except ImportError:
        pass
    low = name.lower()
    if any(k in low for k in ("embedding", "word_embeddings", "output_layer", "lm_head")):
        return "embed_lm_head"
    if "router" in low or ".mlp.gate." in low:
        return "moe_router"
    if "shared_experts" in low:
        return "shared_experts"
    if "experts" in low:
        return "routed_experts"
    if "linear_attn" in low or "gdn" in low or "kda" in low:
        return "gdn_proj"
    if any(k in low for k in ("self_attention", "linear_qkv", "linear_proj")):
        return "attn_qkv_out"
    if any(k in low for k in ("mlp.linear_fc1", "mlp.linear_fc2")):
        return "dense_mlp"
    return "other"


def _resolve_param_grad(param: torch.nn.Parameter) -> torch.Tensor | None:
    grad = getattr(param, "main_grad", None)  # config-access-exempt: Megatron DDP optional grad buffer view
    if grad is not None and grad.numel() > 0:
        return grad
    if param.grad is not None and param.grad.numel() > 0:
        return param.grad
    main_param = getattr(param, "main_param", None)  # config-access-exempt: Megatron optimizer optional fp32 master
    if main_param is not None and main_param.grad is not None and main_param.grad.numel() > 0:
        return main_param.grad
    return None


class MultiLoRASlotSignalRecorder:
    """Captures real per-slot gradient CountSketches and per-step grad norms in Multi-LoRA."""

    def __init__(self, out_dir: Path) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._rank = _current_rank()
        self._dp_rank = 0
        self._edp_rank = 0
        self._tp_rank = 0
        self._cp_rank = 0
        self._pp_rank = 0
        self._ep_rank = 0
        cum_step_env = os.environ.get("FRONTIER_SIGNAL_PROBE_CUM_STEP", "").strip()
        self._cum_step_target: int | None = int(cum_step_env) if cum_step_env.isdigit() else None
        self._slot_grad_sketches: dict[str, dict[str, torch.Tensor]] = {}
        self._slot_grad_norm_sq: dict[str, dict[str, float]] = {}
        self._slot_grad_total_norm: dict[str, float] = {}
        self._step_slot_outcomes: dict[str, dict[str, dict[str, float]]] = {}
        self._dirty_sketch = False
        self._init_parallel_coords()

    def _init_parallel_coords(self) -> None:
        try:
            from megatron.core import mpu

            self._dp_rank = mpu.get_data_parallel_rank(with_context_parallel=False)
            self._cp_rank = mpu.get_context_parallel_rank()
            self._tp_rank = mpu.get_tensor_model_parallel_rank()
            self._pp_rank = mpu.get_pipeline_model_parallel_rank()
            self._ep_rank = mpu.get_expert_model_parallel_rank()
            self._edp_rank = mpu.get_expert_data_parallel_rank()
        except Exception:  # noqa: BLE001
            pass

    def _should_record_param(self, name: str) -> bool:
        if "experts" in name and "shared_experts" not in name:
            return self._edp_rank == 0
        return self._dp_rank == 0 and self._cp_rank == 0

    def _shard_tag(self, name: str) -> str:
        if "experts" in name and "shared_experts" not in name:
            return f"{name}|pp{self._pp_rank}|ep{self._ep_rank}|tp{self._tp_rank}"
        return f"{name}|pp{self._pp_rank}|tp{self._tp_rank}"

    def capture_before_step(
        self,
        step_idx: int,
        model_chunks: Sequence[torch.nn.Module] | None,
        slots: Sequence[int],
        slot_optimizers: dict[int, Any],
    ) -> None:
        """Sketch each slot's unclipped gradients before `clip_and_step` / `zero_grads`."""
        del step_idx
        slots_to_sketch = [slot for slot in slots if str(slot) not in self._slot_grad_norm_sq]
        if not slots_to_sketch:
            return

        param_names: dict[int, tuple[int, str]] = {}
        if model_chunks is not None:
            for chunk_idx, chunk in enumerate(model_chunks):
                for name, param in chunk.named_parameters():
                    param_names[id(param)] = (chunk_idx, name)

        for slot in slots_to_sketch:
            opt = slot_optimizers[slot]
            slot_params = getattr(opt, "_slot_params", None)  # config-access-exempt: SlotOptimizer parameter list
            if not slot_params:
                continue
            sketches: dict[str, torch.Tensor] = {}
            norms: dict[str, float] = {}
            total_sq = 0.0
            for idx, param in enumerate(slot_params):
                grad = _resolve_param_grad(param)
                if grad is None:
                    continue
                chunk_idx, name = param_names.get(id(param), (0, f"slot{slot}.param{idx}"))
                if not self._should_record_param(name):
                    continue
                bucket = _classify_param_bucket(name)
                if bucket not in sketches:
                    sketches[bucket] = torch.zeros(_SKETCH_DIM, dtype=torch.float64, device=grad.device)
                    norms[bucket] = 0.0
                key = f"slot{slot}.c{chunk_idx}.{self._shard_tag(name)}"
                val_sq = _count_sketch_add_(sketches[bucket], grad, param_key=key)
                norms[bucket] += val_sq
                total_sq += val_sq
            skey = str(slot)
            self._slot_grad_sketches[skey] = {k: v.cpu() for k, v in sketches.items()}
            self._slot_grad_norm_sq[skey] = norms
            self._slot_grad_total_norm[skey] = float(total_sq**0.5)
            self._dirty_sketch = True

    def record_after_step(self, step_idx: int, outcomes: dict[int, dict[str, float]]) -> None:
        self._step_slot_outcomes[str(step_idx)] = {str(slot): dict(outcomes[slot]) for slot in sorted(outcomes)}
        should_flush = (
            step_idx == 0
            or self._dirty_sketch
            or self._cum_step_target is None
            or step_idx == self._cum_step_target
        )
        if should_flush:
            self.flush()
            self._dirty_sketch = False

    def flush(self) -> None:
        payload = {
            "rank": self._rank,
            "dp_rank": self._dp_rank,
            "edp_rank": self._edp_rank,
            "tp_rank": self._tp_rank,
            "cp_rank": self._cp_rank,
            "pp_rank": self._pp_rank,
            "ep_rank": self._ep_rank,
            "slot_grad_norm_sq_step0": self._slot_grad_norm_sq,
            "slot_grad_total_norm_step0": self._slot_grad_total_norm,
            "slot_grad_sketches_step0": {
                slot: {bucket: _encode_float64_array(vec) for bucket, vec in buckets.items()}
                for slot, buckets in self._slot_grad_sketches.items()
            },
            "step_slot_outcomes": self._step_slot_outcomes,
        }
        tmp = self.out_dir / f".multi_lora_slots_rank{self._rank}.json.gz.tmp"
        dst = self.out_dir / f"multi_lora_slots_rank{self._rank}.json.gz"
        with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=1) as f:
            json.dump(payload, f)
        os.replace(tmp, dst)


def get_multi_lora_slot_recorder() -> MultiLoRASlotSignalRecorder | None:
    global _ACTIVE_SLOT_RECORDER
    probe_dir = os.environ.get("FRONTIER_SIGNAL_PROBE_DIR", "").strip()
    if not probe_dir:
        return None
    if _ACTIVE_SLOT_RECORDER is None or str(_ACTIVE_SLOT_RECORDER.out_dir) != probe_dir:
        _ACTIVE_SLOT_RECORDER = MultiLoRASlotSignalRecorder(Path(probe_dir))
    return _ACTIVE_SLOT_RECORDER


def get_frontier_signal_probe():
    """Return `frontier.training.signal_probe.get_signal_probe()` when FRONTIER_SIGNAL_PROBE_DIR is set."""
    if not os.environ.get("FRONTIER_SIGNAL_PROBE_DIR", "").strip():
        return None
    try:
        from frontier.training.signal_probe import get_signal_probe
    except ImportError:
        return None
    return get_signal_probe()


class FrontierStepPhaseTracker:
    """Tracks CUDA-event sub-step phases and optional 2-window Kineto traces for one step."""

    def __init__(self, rollout_id: int, step_id: int, num_microbatches: int) -> None:
        self.rollout_id = rollout_id
        self.step_id = step_id
        self.num_microbatches = num_microbatches
        self.rank = _current_rank()

        self.phase_enabled = os.environ.get("FRONTIER_PHASE_TIMERS") == "1"
        self.kineto_enabled = False
        self.profile_optim = os.environ.get("FRONTIER_KINETO_PROFILE_OPTIM", "1") == "1"
        self.kineto_dir = Path(os.environ.get("FRONTIER_KINETO_DIR", "/tmp/frontier-kineto"))
        self._tmp_dir = Path(os.environ.get("FRONTIER_KINETO_TMP_DIR", "/tmp/frontier-kineto-raw"))

        if os.environ.get("FRONTIER_SCOPED_KINETO") == "1" and step_id == 0:
            target_step = int(os.environ.get("FRONTIER_KINETO_STEP", "-1"))
            rank_filter = _parse_rank_filter(os.environ.get("FRONTIER_KINETO_RANKS", ""))
            if rollout_id == target_step and (rank_filter is None or self.rank in rank_filter):
                self.kineto_enabled = True
                # Always record phase/microbatch events on profiled steps to compute inflation ratio.
                self.phase_enabled = True

        self.active = self.phase_enabled or self.kineto_enabled
        self._mb_count = 0
        self._mb_events: list[torch.cuda.Event] = []
        self._ev_start: torch.cuda.Event | None = None
        self._ev_finalize_start: torch.cuda.Event | None = None
        self._ev_finalize_end: torch.cuda.Event | None = None
        self._ev_fwd_bwd_end: torch.cuda.Event | None = None
        self._ev_grad_norm_start: torch.cuda.Event | None = None
        self._ev_grad_norm_end: torch.cuda.Event | None = None
        self._ev_optim_start: torch.cuda.Event | None = None
        self._ev_optim_end: torch.cuda.Event | None = None
        self._ev_step_end: torch.cuda.Event | None = None

        self._mb_prof: Any = None
        self._optim_prof: Any = None
        self._mb_trace_saved = False
        self._mb_raw_paths: list[Path] = []
        self._optim_raw_path: Path | None = None
        self._dump_overhead_s = 0.0
        self._wait_mbs = 0
        self._warmup_mbs = 0
        self._active_mbs = 0
        self._mb_start = 0
        self._mb_indices: list[int] = []

    def _record_event(self) -> torch.cuda.Event:
        ev = torch.cuda.Event(enable_timing=True)
        ev.record()
        return ev

    def _compute_window(self) -> tuple[int, int, int, int]:
        req_active = max(1, int(os.environ.get("FRONTIER_KINETO_ACTIVE_MBS", "2")))
        req_warmup = max(0, int(os.environ.get("FRONTIER_KINETO_WARMUP_MBS", "1")))
        explicit_start_raw = os.environ.get("FRONTIER_KINETO_MB_START", "").strip()

        total = max(1, self.num_microbatches)
        actual_active = min(req_active, total)
        if total >= actual_active + req_warmup:
            actual_warmup = req_warmup
            default_start = max(actual_warmup, (total - actual_active) // 2)
            if explicit_start_raw:
                mb_start = max(actual_warmup, min(int(explicit_start_raw), total - actual_active))
            else:
                mb_start = default_start
            wait_mbs = mb_start - actual_warmup
        elif total > actual_active:
            actual_warmup = total - actual_active
            wait_mbs = 0
            mb_start = actual_warmup
        else:
            actual_warmup = 0
            wait_mbs = 0
            mb_start = 0
        return wait_mbs, actual_warmup, actual_active, mb_start

    def _on_mb_trace_ready(self, prof: Any) -> None:
        t0 = time.perf_counter()
        self._tmp_dir.mkdir(parents=True, exist_ok=True)
        q_idx = len(self._mb_raw_paths)
        suffix = f"q{q_idx}_" if len(self._mb_indices) > 1 and self._is_stratified() else ""
        raw_path = self._tmp_dir / f"mb_window_{suffix}step{self.rollout_id}_rank{self.rank}.json"
        prof.export_chrome_trace(str(raw_path))
        self._mb_raw_paths.append(raw_path)
        self._mb_trace_saved = True
        self._dump_overhead_s += time.perf_counter() - t0

    def _is_stratified(self) -> bool:
        return (
            os.environ.get("FRONTIER_KINETO_STRATIFIED", "0") == "1"
            and not os.environ.get("FRONTIER_KINETO_MB_START", "").strip()
            and self.num_microbatches >= 6
        )

    def _build_mb_schedule(self) -> Any:
        total = max(1, self.num_microbatches)
        if self._is_stratified():
            targets = sorted(
                {
                    max(1, round(0.2 * (total - 1))),
                    round(0.5 * (total - 1)),
                    min(total - 2, round(0.8 * (total - 1))),
                }
            )
            self._mb_indices = targets
            self._mb_start = targets[0]
            self._active_mbs = len(targets)
            self._warmup_mbs = 1
            self._wait_mbs = max(0, targets[0] - 1)
            target_set = set(targets)
            warmup_set = {t - 1 for t in targets if t >= 1 and (t - 1) not in target_set}

            def _strat_schedule(step: int) -> torch.profiler.ProfilerAction:
                if step in target_set:
                    return torch.profiler.ProfilerAction.RECORD_AND_SAVE
                if step in warmup_set:
                    return torch.profiler.ProfilerAction.WARMUP
                return torch.profiler.ProfilerAction.NONE

            return _strat_schedule

        wait_mbs, warmup_mbs, active_mbs, mb_start = self._compute_window()
        self._wait_mbs = wait_mbs
        self._warmup_mbs = warmup_mbs
        self._active_mbs = active_mbs
        self._mb_start = mb_start
        self._mb_indices = list(range(mb_start, min(total, mb_start + active_mbs)))
        return torch.profiler.schedule(wait=wait_mbs, warmup=warmup_mbs, active=active_mbs, repeat=1)

    def start(self) -> None:
        global _ACTIVE_TRACKER
        if not self.active:
            return
        _ACTIVE_TRACKER = self
        if self.phase_enabled and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            self._ev_start = self._record_event()
        if self.kineto_enabled:
            schedule = self._build_mb_schedule()
            record_shapes = os.environ.get("FRONTIER_KINETO_RECORD_SHAPES", "1") == "1"
            with_stack = os.environ.get("FRONTIER_KINETO_WITH_STACK", "0") == "1"
            self._mb_prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=schedule,
                on_trace_ready=self._on_mb_trace_ready,
                record_shapes=record_shapes,
                with_stack=with_stack,
            )
            self._mb_prof.start()

    def on_forward_step(self, is_first_chunk: bool) -> None:
        if not self.active or not is_first_chunk:
            return
        idx = self._mb_count
        self._mb_count += 1
        if self.phase_enabled and torch.cuda.is_available():
            self._mb_events.append(self._record_event())
        if self._mb_prof is not None and idx > 0:
            self._mb_prof.step()

    def _start_optim_profiler(self) -> None:
        if self._optim_prof is None and self.kineto_enabled and self.profile_optim:
            record_shapes = os.environ.get("FRONTIER_KINETO_RECORD_SHAPES", "1") == "1"
            with_stack = os.environ.get("FRONTIER_KINETO_WITH_STACK", "0") == "1"
            self._optim_prof = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=record_shapes,
                with_stack=with_stack,
            )
            self._optim_prof.start()

    def on_finalize_grads_start(self) -> None:
        if not self.active:
            return
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_finalize_start = self._record_event()
        if self._mb_prof is not None:
            if not self._mb_trace_saved:
                self._mb_prof.step()
            self._mb_prof.stop()
            self._mb_prof = None
        self._start_optim_profiler()

    def on_finalize_grads_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_finalize_end = self._record_event()

    def on_fwd_bwd_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_fwd_bwd_end = self._record_event()
        if self._mb_prof is not None:
            if not self._mb_trace_saved:
                self._mb_prof.step()
            self._mb_prof.stop()
            self._mb_prof = None

    def on_grad_norm_start(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_grad_norm_start = self._record_event()

    def on_grad_norm_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_grad_norm_end = self._record_event()

    def on_optim_start(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_optim_start = self._record_event()
        self._start_optim_profiler()

    def on_optim_end(self) -> None:
        if self.phase_enabled and torch.cuda.is_available():
            self._ev_optim_end = self._record_event()
        if self._optim_prof is not None:
            t0 = time.perf_counter()
            self._optim_prof.stop()
            self._tmp_dir.mkdir(parents=True, exist_ok=True)
            raw_path = self._tmp_dir / f"optim_window_step{self.rollout_id}_rank{self.rank}.json"
            self._optim_prof.export_chrome_trace(str(raw_path))
            self._optim_raw_path = raw_path
            self._optim_prof = None
            self._dump_overhead_s += time.perf_counter() - t0

    def finish(self, *, should_log: bool, extra_payload: dict[str, Any] | None = None) -> None:
        global _ACTIVE_TRACKER
        if not self.active:
            return
        try:
            if self._mb_prof is not None:
                self._mb_prof.stop()
                self._mb_prof = None
            if self._optim_prof is not None:
                self._optim_prof.stop()
                self._optim_prof = None

            if not (self.phase_enabled and torch.cuda.is_available() and self._ev_start is not None):
                return

            self._ev_step_end = self._record_event()
            self._ev_step_end.synchronize()

            def _elapsed_s(a: torch.cuda.Event | None, b: torch.cuda.Event | None) -> float:
                if a is None or b is None:
                    return 0.0
                return max(0.0, a.elapsed_time(b) / 1000.0)

            fwd_bwd_end_ref = self._ev_finalize_start or self._ev_fwd_bwd_end or self._ev_step_end
            fwd_bwd_compute_s = _elapsed_s(self._ev_start, fwd_bwd_end_ref)
            finalize_grads_s = _elapsed_s(self._ev_finalize_start, self._ev_finalize_end)
            grad_norm_s = _elapsed_s(self._ev_grad_norm_start, self._ev_grad_norm_end)
            optim_step_s = _elapsed_s(self._ev_optim_start, self._ev_optim_end)
            total_s = _elapsed_s(self._ev_start, self._ev_step_end)
            other_s = max(0.0, total_s - (fwd_bwd_compute_s + finalize_grads_s + grad_norm_s + optim_step_s))

            mb_ms: list[float] = []
            if self._mb_events:
                for i in range(len(self._mb_events) - 1):
                    mb_ms.append(round(max(0.0, self._mb_events[i].elapsed_time(self._mb_events[i + 1])), 3))
                mb_ms.append(round(max(0.0, self._mb_events[-1].elapsed_time(fwd_bwd_end_ref)), 3))

            median_mb_ms = round(statistics.median(mb_ms), 3) if mb_ms else None
            profiled_mb_ms: list[float] = []
            if self.kineto_enabled and mb_ms:
                profiled_mb_ms = [mb_ms[i] for i in self._mb_indices if 0 <= i < len(mb_ms)]

            trace_files: dict[str, str] = {}
            for q_idx, raw_p in enumerate(self._mb_raw_paths):
                if raw_p.is_file():
                    t0 = time.perf_counter()
                    dst = self.kineto_dir / f"{raw_p.stem}.pt.trace.json.gz"
                    _gzip_move(raw_p, dst)
                    self._dump_overhead_s += time.perf_counter() - t0
                    key = "mb_window" if len(self._mb_raw_paths) == 1 else f"mb_window_q{q_idx}"
                    trace_files[key] = str(dst)
            if self._optim_raw_path is not None and self._optim_raw_path.is_file():
                t0 = time.perf_counter()
                dst = self.kineto_dir / f"optim_window_step{self.rollout_id}_rank{self.rank}.pt.trace.json.gz"
                _gzip_move(self._optim_raw_path, dst)
                self._dump_overhead_s += time.perf_counter() - t0
                trace_files["optim_window"] = str(dst)

            log_all_ranks = os.environ.get("FRONTIER_PHASE_ALL_RANKS", "1") == "1"
            if log_all_ranks or should_log or self.rank == 0 or self.kineto_enabled:
                payload = {
                    "rank": self.rank,
                    "rollout_id": self.rollout_id,
                    "step_id": self.step_id,
                    "num_microbatches": self.num_microbatches,
                    "total_s": round(total_s, 4),
                    "fwd_bwd_compute_s": round(fwd_bwd_compute_s, 4),
                    "finalize_grads_s": round(finalize_grads_s, 4),
                    "grad_norm_s": round(grad_norm_s, 4),
                    "optim_step_s": round(optim_step_s, 4),
                    "other_s": round(other_s, 4),
                    "median_mb_ms": median_mb_ms,
                    "mb_ms": mb_ms,
                    "hbm_allocated_peak_gib": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                    "hbm_reserved_peak_gib": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                    "host_rss_peak_gib": _host_rss_gib(),
                    "profiled": self.kineto_enabled,
                }
                if extra_payload:
                    payload.update(extra_payload)
                if self.kineto_enabled:
                    payload.update(
                        {
                            "kineto_wait_mbs": self._wait_mbs,
                            "kineto_warmup_mbs": self._warmup_mbs,
                            "kineto_active_mbs": self._active_mbs,
                            "kineto_mb_start": self._mb_start,
                            "kineto_mb_indices": self._mb_indices,
                            "profiled_mb_ms": profiled_mb_ms,
                            "kineto_dump_overhead_s": round(self._dump_overhead_s, 3),
                            "trace_files": trace_files,
                        }
                    )
                logger.info("FRONTIER_PHASE_TIMING %s", json.dumps(payload, sort_keys=True))
        finally:
            if _ACTIVE_TRACKER is self:
                _ACTIVE_TRACKER = None
