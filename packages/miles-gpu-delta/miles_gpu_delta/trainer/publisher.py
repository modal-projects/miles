"""Trainer-agnostic owner-local GPU delta publisher.

Any PyTorch trainer (Miles, Loom, veRL, TorchTitan, or custom) can stream its
owned canonical HF tensors in GPU memory bucket-by-bucket into
``GpuDeltaPublisher``. Behind the scenes, each rank maintains its rolling
``PinnedHostSlab`` baseline, runs SWAR Triton XOR/count + GAP-Zstd + 3-stage
256 MiB streaming outer Zstd/D2H + NUMA-pinned SHA-256, seals owner shards and
``manifest.json``, invokes the caller's ``on_publish`` visibility hook, and
returns the publication announcement for Stitch or any ``miles-gpu-delta``
SGLang receiver.

This module has zero ``miles.*`` dependencies and works for both single-GPU
(no ``torch.distributed`` required) and multi-rank distributed trainers.
"""

from __future__ import annotations

import json
import logging
import math
import time
import uuid
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from miles_gpu_delta.trainer import metrics as gpu_delta_metrics
from miles_gpu_delta.trainer import session as gpu_delta_session
from miles_gpu_delta.utils import encoder as gpu_delta_encoder
from miles_gpu_delta.utils import publication as gpu_delta_publication
from miles_gpu_delta.utils.memory import PinnedHostSlab

logger = logging.getLogger(__name__)

_DEFAULT_BUFFER_SIZE = 512 << 20

_SAFETENSORS_DTYPE_BY_TORCH_DTYPE = {
    torch.float64: "F64",
    torch.float32: "F32",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int64: "I64",
    torch.int32: "I32",
    torch.int16: "I16",
    torch.int8: "I8",
    torch.uint8: "U8",
    torch.bool: "BOOL",
    torch.complex64: "C64",
    **{
        getattr(
            torch, torch_dtype_name
        ): safetensors_dtype  # config-access-exempt: attribute selected at runtime from torch_dtype_name
        for torch_dtype_name, safetensors_dtype in (
            ("float8_e4m3fn", "F8_E4M3"),
            ("float8_e4m3fnuz", "F8_E4M3FNUZ"),
            ("float8_e5m2", "F8_E5M2"),
            ("float8_e5m2fnuz", "F8_E5M2FNUZ"),
            ("uint64", "U64"),
            ("uint32", "U32"),
            ("uint16", "U16"),
        )
        if hasattr(
            torch, torch_dtype_name
        )  # config-access-exempt: attribute selected at runtime from torch_dtype_name
    },
}


def _safetensors_dtype(dtype: torch.dtype) -> str:
    try:
        return _SAFETENSORS_DTYPE_BY_TORCH_DTYPE[dtype]
    except KeyError as exc:
        raise ValueError(f"Unsupported safetensors dtype {dtype!r}") from exc


_PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE = {
    _safetensors_dtype(dtype): dtype for dtype in (torch.float64, torch.float32, torch.float16, torch.bfloat16)
}


def _canonical_nbytes(spec) -> int:
    return math.prod(spec["shape"]) * gpu_delta_publication.DTYPE_BYTES[spec["dtype"]]


def _allocate_snapshot_slab(ordered_names, sizes, device_index, pin: bool = True):
    """Sub-allocate 16-byte-aligned views for ``ordered_names`` inside one exact ``PinnedHostSlab``."""
    offsets = []
    total = 0
    for name in ordered_names:
        nbytes = sizes[name]
        if nbytes:
            offset = (total + 15) // 16 * 16
            total = offset + nbytes
        else:
            offset = total
        offsets.append((name, offset, nbytes))
    slab = PinnedHostSlab(total, device_index=device_index, pin=pin)
    views = {name: slab.tensor[offset : offset + nbytes] for name, offset, nbytes in offsets}
    return slab, views


def announcement(publication: dict, publication_root: str | Path) -> dict:
    """Build the receiver/control announcement with a root-relative manifest path."""
    fields = ("manifest_sha256", *gpu_delta_session.ANNOUNCEMENT_FIELDS)
    manifest = Path(publication["manifest_path"]).relative_to(Path(publication_root).resolve())
    return {key: publication[key] for key in fields} | {"manifest": manifest.as_posix()}


class _CheckpointBase:
    """Each canonical tensor's HF base, read pageably from the checkpoint as a batch asks for it."""

    def __init__(self, checkpoint, plan, locations=None):
        self._read = gpu_delta_publication.make_checkpoint_reader(checkpoint, locations=locations)
        self._plan = plan

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._read.close()
        return False

    def __getitem__(self, name):
        original = gpu_delta_publication.read_canonical_tensor(self._read, name, self._plan[name])
        return torch.from_numpy(original)


class PublishSession:
    """Active GPU-delta publication handle yielded by ``GpuDeltaPublisher.publish()``."""

    def __init__(self, publisher: GpuDeltaPublisher) -> None:
        self._publisher = publisher
        self.publication: dict | None = None
        self.announcement: dict | None = None
        self.version_dir: Path | None = None
        self.metrics: dict[str, float] | None = None

    def submit_bucket(self, bucket: Iterable[tuple[str, torch.Tensor]]) -> None:
        """Push one bucket of canonical ``(hf_name, tensor)`` pairs owned by this rank."""
        self._publisher.send_bucket(bucket)

    def submit(self, name: str, tensor: torch.Tensor) -> None:
        """Push a single canonical ``(hf_name, tensor)`` pair owned by this rank."""
        self._publisher.send_bucket(((name, tensor),))


class GpuDeltaPublisher:
    """Trainer-agnostic owner-local GPU delta producer and publication sealer.

    Each rank streams only the canonical HF tensors it owns (disjoint across
    ranks; union equals the checkpoint's mutable plan). After ``publish()``
    yields an announcement and external receivers confirm activation, call
    ``commit()`` to advance the rolling baseline slab.
    """

    def __init__(
        self,
        hf_checkpoint: str | Path,
        output_dir: str | Path,
        *,
        process_group=None,
        buffer_size: int = _DEFAULT_BUFFER_SIZE,
        codec: str | None = None,
        initial_sync_codec: str | None = None,
        frame_bytes: int | None = None,
        keep_hf_base: bool | None = None,
        on_publish: Callable[[Path], None] | None = None,
    ) -> None:
        self._hf_checkpoint = None if hf_checkpoint is None else str(hf_checkpoint)
        self._output_dir = None if output_dir is None else str(output_dir)
        self._process_group = process_group
        self._buffer_size = None if buffer_size is None else int(buffer_size)
        if self._buffer_size is not None and self._buffer_size <= 0:
            raise ValueError("GPU delta requires a positive buffer_size")
        self._on_publish = on_publish
        self._encoder_pool: ThreadPoolExecutor | None = None
        self._raw_pool: ThreadPoolExecutor | None = None

        self._update_codec = gpu_delta_publication.configured_codec() if codec is None else codec
        self._initial_sync_codec = (
            gpu_delta_publication.configured_codec(initial_sync=True)
            if initial_sync_codec is None
            else initial_sync_codec
        )
        self._frame_bytes = (
            gpu_delta_publication.configured_frame_bytes() if frame_bytes is None else int(frame_bytes)
        )
        gpu_delta_publication.validate_frame_bytes(self._frame_bytes)
        # Validate env var eagerly before baseline capture.
        gpu_delta_publication.configured_skip_payload_hash()
        configured_keep = gpu_delta_publication.configured_keep_hf_base()
        if keep_hf_base is None:
            self._keep_hf_base = bool(configured_keep) if configured_keep is not None else False
        else:
            self._keep_hf_base = bool(keep_hf_base)

        self._checkpoint_locations = None
        self.codec = self._initial_sync_codec
        self._snapshot: dict[str, torch.Tensor] = {}
        self._snapshot_slab: PinnedHostSlab | None = None
        self._next_snapshot: dict[str, torch.Tensor] = {}
        self._next_snapshot_slab: PinnedHostSlab | None = None
        self._hf_snapshot: dict[str, torch.Tensor] | None = None
        self._hf_snapshot_slab: PinnedHostSlab | None = None
        self._owned_names: list[str] = []
        self._source_step = None
        self._snapshot_step = None
        self._target_step = None
        self._recovery_step = None
        self._recovery_payload = self._recovery_publication = None
        self._raw_names: tuple[str, ...] = ()
        self._gpu_batch_names: tuple[tuple[str, ...], ...] = ()
        self._batch_by_name: dict[str, int] = {}
        self._plan: dict[str, dict] = {}
        self._plan_digest: str | None = None
        self._kimi_k3_linear_num_heads: int | None = None
        self._capturing = False
        self._baseline_captured = False
        self._stream_id: str | None = None
        self._stream_dir: Path | None = None
        self._version_dir: Path | None = None
        self._base_stream_id: str | None = None
        self._publication_version = 0
        self._reserved_version = 0
        self._reserved_step = None
        self._uncommitted = False
        self._staging_stream: torch.cuda.Stream | None = None
        self._gpu_encoder = None
        self._gpu_encoders: dict[str, gpu_delta_encoder.GpuBatchEncoder] = {}
        self._cached_catalog = None
        self._catalog_cached = False
        self._direct_gpu: dict[str, torch.Tensor] = {}
        self._direct_gpu_bytes = 0
        self._owner_canonical_bytes = 0
        self._owner_raw_bytes = 0
        self._owner_raw_mask = np.empty(0, dtype=bool)
        self._reset_sync()

    # ------------------------------------------------------------------
    # Distributed collective primitives (single-rank safe; overridable)
    # ------------------------------------------------------------------

    def _is_distributed(self) -> bool:
        return self._process_group is not None or dist.is_initialized()

    def _collective_group(self):
        return self._process_group

    def _rank(self) -> int:
        if not self._is_distributed():
            return 0
        return dist.get_rank(self._collective_group())

    def _world_size(self) -> int:
        if not self._is_distributed():
            return 1
        return dist.get_world_size(self._collective_group())

    def _gather_on_root(self, value):
        if not self._is_distributed():
            return [value]
        group = self._collective_group()
        rank = dist.get_rank(group)
        world = dist.get_world_size(group)
        gathered = [None] * world if rank == 0 else None
        dist.gather_object(value, gathered, dst=0, group=group)
        return gathered

    def _gather_all(self, value):
        if not self._is_distributed():
            return [value]
        group = self._collective_group()
        gathered = [None] * dist.get_world_size(group)
        dist.all_gather_object(gathered, value, group=group)
        return gathered

    def _collective_check(self, error, phase: str) -> None:
        errors = self._gather_all(None if error is None else f"{type(error).__name__}: {error}")
        for rank, message in enumerate(errors):
            if message is not None:
                raise RuntimeError(f"GPU-delta {phase} failed on rank {rank}: {message}") from error

    @contextmanager
    def _collective_phase(self, phase: str):
        """Report a rank-local failure to all peers before any rank advances."""
        error = None
        try:
            yield
        except Exception as caught:
            error = caught
        self._collective_check(error, phase)

    def _on_root(self, action, broadcast_value: bool = True):
        if not self._is_distributed():
            value = action()
            return value if broadcast_value else None
        group = self._collective_group()
        result = [None]
        if dist.get_rank(group) == 0:
            try:
                value = action()
                result[0] = {"value": value if broadcast_value else None}
            except Exception as error:
                result[0] = {"error": f"{type(error).__name__}: {error}"}
        dist.broadcast_object_list(result, src=0, group=group)
        if "error" in result[0]:
            raise RuntimeError(result[0]["error"])
        return result[0]["value"]

    # ------------------------------------------------------------------
    # Properties & lifecycle
    # ------------------------------------------------------------------

    @property
    def plan(self) -> dict[str, dict]:
        return self.get_export_plan()

    @property
    def plan_digest(self) -> str:
        self.get_export_plan()
        assert self._plan_digest is not None
        return self._plan_digest

    @property
    def stream_id(self) -> str | None:
        return self._stream_id

    @property
    def publication_version(self) -> int:
        return self._publication_version

    def _get_hf_checkpoint(self) -> str:
        return self._hf_checkpoint

    def _get_output_dir(self) -> str:
        return self._output_dir

    def _get_buffer_size(self) -> int:
        return self._buffer_size

    def initialize(self) -> None:
        """Load the canonical checkpoint plan and admit the initial GPU encoder."""
        with self._collective_phase("canonical plan"):
            self.get_export_plan()
        self._encoder(self._initial_sync_codec)

    def close(self) -> None:
        """Drain worker pools and CUDA streams, then release owned host slabs immediately."""
        for pool in (self._encoder_pool, self._raw_pool):
            if pool is not None:
                pool.shutdown(wait=True)
        self._encoder_pool = self._raw_pool = None
        if self._staging_stream is not None:
            self._staging_stream.synchronize()
        if self._streaming_publisher is not None:
            self._streaming_publisher.abort()
            self._streaming_publisher = None
        for encoder in self._gpu_encoders.values():
            encoder.clear_host_slab()
        if self._writer is not None:
            self._writer.close()
            self._writer = None
        self._encoding_jobs = []
        self._direct_gpu.clear()
        self._snapshot = {}
        self._next_snapshot = {}
        self._hf_snapshot = None
        self._recovery_payload = None
        for slab in (self._snapshot_slab, self._next_snapshot_slab, self._hf_snapshot_slab):
            if slab is not None:
                slab.close()
        self._snapshot_slab = self._next_snapshot_slab = self._hf_snapshot_slab = None

    def __del__(self):
        for pool in (getattr(self, "_encoder_pool", None), getattr(self, "_raw_pool", None)):
            if pool is not None:
                pool.shutdown(wait=False)

    def _reset_sync(self) -> None:
        """Reset update-local work; retain the stream, pools, snapshots and checkpoint cache."""
        self._error, self._seen = None, set()
        self._encode_wall_s = 0.0
        self._encoded_transfer_bytes = dict.fromkeys(
            ("baseline_h2d_bytes", "current_h2d_bytes", "baseline_d2h_bytes", "encoded_d2h_bytes"), 0
        )
        self._encoding_tail_wait_s = self._recovery_encode_s = 0.0
        self._export_staging_wait_s = self._bulk_encode_s = 0.0
        self._raw_tail_wait_s = self._raw_cpu_write_s = 0.0
        self._gpu_batch_count = 0
        self._host_tail_bytes = 0
        self._writer = None
        self._streaming_publisher = None
        self._encoding_jobs = []
        self._encoding_started = None
        self._direct_gpu.clear()
        self._direct_gpu_bytes = 0
        self._batch_remaining = [len(names) for names in self._gpu_batch_names]

    def get_export_plan(self) -> dict[str, dict]:
        if not self._plan:
            checkpoint = self._get_hf_checkpoint()
            plan = gpu_delta_publication.read_checkpoint_plan(checkpoint)
            self._plan = {spec["name"]: spec for spec in plan}
            self._plan_digest = gpu_delta_publication.checkpoint_plan_digest(checkpoint, plan)
            config = json.loads((Path(checkpoint) / "config.json").read_text())
            if (config.get("architectures") or [None])[0] in (
                "KimiK3ForConditionalGeneration",
                "KimiK31ForConditionalGeneration",
            ):
                linear_cfg = (config.get("text_config") or {}).get("linear_attn_config") or {}
                num_heads = linear_cfg.get("num_heads")
                self._kimi_k3_linear_num_heads = int(num_heads) if num_heads is not None else None
        return self._plan

    def _encoder(self, codec: str):
        """Create each codec's encoder once; every rank caches it only after collective admission."""
        if codec not in self._gpu_encoders:
            with self._collective_phase("nvCOMP producer admission"):
                device = torch.device("cuda", torch.cuda.current_device())
                encoder = gpu_delta_encoder.GpuBatchEncoder(device, frame_bytes=self._frame_bytes, codec=codec)
            self._gpu_encoders[codec] = encoder
        return self._gpu_encoders[codec]

    def _ordered_snapshot_names(self) -> list[str]:
        if self._gpu_batch_names or self._raw_names:
            return [name for batch in self._gpu_batch_names for name in batch] + list(self._raw_names)
        return list(self._snapshot)

    def _ensure_next_snapshot(self, device_index=None) -> None:
        """Allocate one contiguous exact-size pinned slab for ``_next_snapshot`` in batch order."""
        if len(self._next_snapshot) == len(self._snapshot):
            return
        ordered = self._ordered_snapshot_names()
        sizes = {name: self._snapshot[name].numel() for name in ordered}
        if device_index is None and torch.cuda.is_available():
            device_index = torch.cuda.current_device()
        self._next_snapshot_slab, self._next_snapshot = _allocate_snapshot_slab(ordered, sizes, device_index, pin=True)

    # ------------------------------------------------------------------
    # Baseline capture & public publish lifecycle
    # ------------------------------------------------------------------

    def _should_send_during_capture(self) -> bool:
        return True

    def _iter_capture_buckets(self, iter_buckets):
        return iter_buckets()

    def _capture_buckets(self, iter_buckets) -> None:
        """Read the HF prior of every tensor this rank owns into one contiguous pinned slab."""
        self._capturing = True
        self._owned_names = []
        try:
            with ExitStack() as cleanup:
                try:
                    self._read_baseline = gpu_delta_publication.make_checkpoint_reader(self._get_hf_checkpoint())
                    self._checkpoint_locations = getattr(self._read_baseline, "_locations", None)
                    cleanup.callback(self._read_baseline.close)
                except Exception as error:
                    # Finish any export collectives even if this owner's local setup failed.
                    self.record_export_error(error)
                for bucket in self._iter_capture_buckets(iter_buckets):
                    if self._should_send_during_capture():
                        self.send_bucket(bucket)
                if self._error is not None:
                    raise self._error
                self._prepare_gpu_schedule(self._owned_names)
                ordered = self._ordered_snapshot_names()
                sizes = {name: _canonical_nbytes(self._plan[name]) for name in ordered}
                dev_idx = torch.cuda.current_device() if torch.cuda.is_available() else None
                slab, views = _allocate_snapshot_slab(ordered, sizes, dev_idx, pin=True)
                try:
                    for name in ordered:
                        original = gpu_delta_publication.read_canonical_tensor(
                            self._read_baseline, name, self._plan[name]
                        )
                        view = views[name]
                        if original.nbytes != view.numel():
                            raise ValueError(f"Canonical tensor byte count differs for {name}")
                        if view.numel():
                            np.copyto(view.numpy(), original)
                except Exception:
                    slab.close()
                    raise
                self._snapshot_slab = slab
                self._snapshot = views
        finally:
            self._capturing = False
            self._read_baseline = None

    def _capture_baseline(self, iter_buckets) -> None:
        with self._collective_phase("baseline capture"):
            self._capture_buckets(iter_buckets)
        inventory = self._gather_all(list(self._snapshot))
        names = [name for shard in inventory for name in shard]
        if len(set(names)) != len(names) or set(names) != set(self._plan):
            if self._snapshot_slab is not None:
                self._snapshot_slab.close()
                self._snapshot_slab = None
            self._snapshot = {}
            missing = sorted(set(self._plan) - set(names))
            extra = sorted(set(names) - set(self._plan))
            duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
            raise RuntimeError(
                f"GPU-delta mutable inventory/ownership mismatch: missing={missing}, extra={extra}, duplicates={duplicates}"
            )
        self._stream_id = self._on_root(lambda: uuid.uuid4().hex)
        self._stream_dir = Path(self._get_output_dir()) / self._stream_id
        # Rolling and immutable snapshots share the startup slab until the first commit.
        self._hf_snapshot = self._snapshot if self._keep_hf_base else None
        self._hf_snapshot_slab = self._snapshot_slab if self._keep_hf_base else None
        self._baseline_captured = True
        if self._rank() == 0:
            logger.info(
                "[gpu delta] captured canonical baseline tensors=%d stream=%s",
                len(names),
                self._stream_id,
            )

    def capture_baseline(self, iter_buckets: Callable[[], Iterable[Iterable[tuple[str, torch.Tensor]]]]) -> None:
        """Validate owned canonical tensor inventory across ranks and load HF baseline into pinned RAM."""
        if not self._plan:
            self.initialize()
        if self._baseline_captured:
            return
        self._reset_sync()
        self._capture_baseline(iter_buckets)
        self._seen.clear()

    def _reserve_version(self, source_step):
        # Never hand a different snapshot an already published coordinate.
        if self._reserved_step != source_step:
            self._reserved_version += 1
            self._reserved_step = source_step
        return self._reserved_version

    def _begin_publication_writer(self, source_step) -> None:
        initial_sync = self._publication_version == 0
        self.codec = self._initial_sync_codec if initial_sync else self._update_codec
        self._gpu_encoder = self._encoder(self.codec)
        self._uncommitted = True
        self._target_version = self._reserve_version(source_step)
        self._started = time.monotonic()
        self._version_dir = self._stream_dir / f"weight_v{self._target_version:06d}"
        try:
            if self._staging_stream is None:
                self._staging_stream = torch.cuda.Stream(device=torch.cuda.current_device())
            self._writer = gpu_delta_publication.PublicationWriter(
                self._version_dir,
                stream_id=self._stream_id,
                publication_id=f"{self._stream_id}:{self._target_version}",
                base_stream_id=self._base_stream_id,
                base_version=self._publication_version,
                target_version=self._target_version,
                plan_digest=self._plan_digest,
                owner=self._rank(),
                frame_bytes=self._gpu_encoder.frame_bytes,
                codec=self.codec,
            )
            if self._gpu_batch_names and self._encoder_pool is None:
                self._encoder_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-delta-encode")
            encoder_cls = gpu_delta_encoder.GpuBatchEncoder
            if self._gpu_batch_names and isinstance(encoder_cls, type) and isinstance(self._gpu_encoder, encoder_cls):
                self._streaming_publisher = self._gpu_encoder.open_streaming_publisher(self._writer, self._plan)
            self._ensure_next_snapshot()
        except Exception as error:
            self._error = error
        try:
            self._collective_check(self._error, "publication setup")
        except Exception:
            if self._streaming_publisher is not None:
                self._streaming_publisher.abort()
                self._streaming_publisher = None
            if self._writer is not None:
                self._writer.close()
            raise

    @contextmanager
    def publish(self, source_step: int) -> Iterator[PublishSession]:
        """Publish one delta version by streaming owned ``(hf_name, tensor)`` buckets.

        Call ``capture_baseline(...)`` before the first ``publish()``. After the
        context manager exits cleanly, ``session.announcement`` holds the
        root-relative publication payload to send to Stitch / receivers. Call
        ``commit()`` once receivers confirm activation to advance the baseline.
        """
        if not self._baseline_captured:
            raise RuntimeError("Call capture_baseline() before publish()")
        if self._uncommitted:
            raise RuntimeError("Previous GPU delta did not commit; call commit() after activation or recreate publisher")
        self._reset_sync()
        self._source_step = source_step
        self._begin_publication_writer(source_step)
        session = PublishSession(self)
        try:
            yield session
        except BaseException as error:
            self.record_export_error(error)
            # Drain in-flight GPU work and close writer cleanly on caller exception.
            for _, job in self._encoding_jobs:
                try:
                    job.result()
                except Exception:
                    pass
            if self._streaming_publisher is not None:
                try:
                    self._streaming_publisher.abort()
                except Exception:
                    pass
                self._streaming_publisher = None
            if self._gpu_encoder is not None:
                try:
                    self._gpu_encoder.stream.synchronize()
                except Exception:
                    pass
            self._encoding_jobs.clear()
            if self._writer is not None:
                self._writer.close()
                self._writer = None
            raise
        self.after_base_weights()
        publication = self._publish()
        session.publication = publication
        session.announcement = announcement(publication, self._get_output_dir())
        session.version_dir = self._version_dir
        counts = publication.get("summary_counts", {})
        wire = counts.get("wire_bytes", 0)
        changed = counts.get("changed_bytes", 0)
        total = counts.get("canonical_bytes", 0)
        session.metrics = {
            **publication.get("producer_summary_metrics", {}),
            "perf/update_weights_density": changed / max(total, 1),
            "perf/update_weights_wire_bytes": wire,
            "perf/update_weights_gpu_delta_s": time.monotonic() - self._started,
        }

    def commit(self) -> None:
        """Advance the rolling baseline after receivers confirm activation."""
        if not self._uncommitted:
            raise RuntimeError("No pending GPU-delta publication to commit")
        self._commit_baseline()

    # ------------------------------------------------------------------
    # Tensor layout matching, staging, encoding, sealing
    # ------------------------------------------------------------------

    def _is_narrowed_kimi_k3_a_log(self, name, tensor, spec) -> bool:
        return (
            self._kimi_k3_linear_num_heads is not None
            and name.endswith(".self_attn.A_log")
            and len(spec["shape"]) == 1
            and list(tensor.shape) == [self._kimi_k3_linear_num_heads]
            and spec["shape"][0] > self._kimi_k3_linear_num_heads
            and spec["dtype"] in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
        )

    def _match_layout(self, name, tensor):
        spec = self._plan[name]
        if spec.get("format") == "fp8-block128-ue8m0" and name.endswith(".weight_scale_inv"):
            if tensor.dtype == torch.int32:
                # DeepGEMM expands each block to 128 rows and packs four exponents per word.
                rows, cols = spec["shape"]
                m, _ = self._plan[name.removesuffix("_scale_inv")]["shape"]
                if tensor.shape != (m, (cols + 3) // 4) or (m + 127) // 128 != rows:
                    raise ValueError(f"Invalid packed block128 scale shape for {name!r}")
                tensor = tensor[::128].clone(memory_format=torch.contiguous_format).view(torch.uint8)[:, :cols]
            elif tensor.dtype == torch.float32:
                # Preserve invalid scales as UE8M0 NaN for the raw writer to reject after the existing D2H fence.
                bits = tensor.view(torch.int32)
                exponent = bits >> 23
                exact = ((bits & 0x7FFFFF) == 0) & (exponent > 0) & (exponent < 255)
                tensor = torch.where(exact | (bits == 0x00400000), exponent, 255).to(torch.uint8)
        if list(tensor.shape) != spec["shape"] and not self._is_narrowed_kimi_k3_a_log(name, tensor, spec):
            raise ValueError(f"Exporter/checkpoint canonical shape differs for {name!r}")
        target_dtype = spec["dtype"]
        emitted = _safetensors_dtype(tensor.dtype)
        if emitted == target_dtype:
            return tensor
        if (
            emitted in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
            and target_dtype in _PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE
        ):
            # Cold inventory capture reads the HF prior and discards the export.
            if self._capturing:
                return tensor
            return tensor.to(_PLAIN_FLOAT_DTYPE_BY_SAFETENSORS_DTYPE[target_dtype])
        raise ValueError(f"Exporter/checkpoint packed dtype differs for {name!r}")

    def record_export_error(self, error) -> None:
        self._error = self._error or error

    def send_bucket(self, bucket) -> None:
        staged = {}
        for name, tensor in bucket:
            if self._error is not None:
                return
            try:
                tensor = self._match_layout(name, tensor)
                if name in self._seen:
                    raise ValueError(f"Duplicate canonical tensor owner for {name!r}")
                self._seen.add(name)
                if self._capturing:
                    self._owned_names.append(name)
                    continue
                if name not in self._snapshot:
                    raise ValueError(f"Canonical ownership changed for {name!r}")
                flat = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
                if name not in self._next_snapshot:
                    dev_idx = flat.device.index if flat.device.type == "cuda" else None
                    self._ensure_next_snapshot(device_index=dev_idx)
                staged[name] = flat
            except Exception as error:
                self._error = error
                return
        if staged:
            try:
                # All casts in this bucket were enqueued on the caller stream.
                # One dependency covers the whole bucket; no per-tensor event.
                self._staging_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self._staging_stream):
                    for name, flat in staged.items():
                        destination = self._next_snapshot[name]
                        if self._kimi_k3_linear_num_heads is not None and flat.numel() < destination.numel():
                            # _match_layout permits a shorter export only for Kimi K3 A_log.
                            # This raw vector's unused HF tail can stay entirely on the host.
                            end = flat.numel()
                            baseline = (self._hf_snapshot or {}).get(name, self._snapshot[name])
                            destination[end:].copy_(baseline[end:])
                            self._host_tail_bytes += destination.numel() - end
                            destination = destination[:end]
                        destination.copy_(flat, non_blocking=True)
                        # Keep each source allocation alive through its D2H read.
                        flat.record_stream(self._staging_stream)
                self._enqueue_ready_batches(staged)
            except Exception as error:
                self._error = error

    def _enqueue_ready_batches(self, current_tensors) -> None:
        if not self._batch_by_name:
            return
        worker_busy = bool(self._encoding_jobs) and not self._encoding_jobs[-1][1].done()
        if worker_busy:
            self._direct_gpu.clear()
            self._direct_gpu_bytes = 0
        else:
            limit = self._get_buffer_size()
            for name, flat in current_tensors.items():
                if name in self._batch_by_name and flat.device.type == "cuda":
                    if self._direct_gpu_bytes + flat.nbytes <= limit and name not in self._direct_gpu:
                        self._direct_gpu[name] = flat
                        self._direct_gpu_bytes += flat.nbytes
        complete = []
        for name in current_tensors:
            index = self._batch_by_name.get(name)
            if index is not None:
                self._batch_remaining[index] -= 1
                if self._batch_remaining[index] == 0:
                    complete.append(index)
        if complete:
            if not self._encoding_jobs:
                self._encoding_started = time.monotonic()
            staging_ready = None
            export_ready = None
            for index in complete:
                batch_names = self._gpu_batch_names[index]
                # Only the idle worker may retain current-bucket GPU inputs.
                # Queued/earlier buckets use pinned snapshots, bounding live
                # exporter storage to one batch without blocking export.
                idle = not self._encoding_jobs or self._encoding_jobs[-1][1].done()
                if not idle:
                    self._direct_gpu.clear()
                    self._direct_gpu_bytes = 0
                tensors = []
                all_cuda_direct = idle
                for name in batch_names:
                    if idle:
                        direct_tensor = self._direct_gpu.pop(name, None)
                        if direct_tensor is not None:
                            self._direct_gpu_bytes -= direct_tensor.nbytes
                            current = direct_tensor
                        else:
                            current = current_tensors.get(name, self._next_snapshot[name])
                            if current.device.type != "cuda":
                                all_cuda_direct = False
                    else:
                        current = self._next_snapshot[name]
                    tensors.append((self._snapshot[name], current))
                if all_cuda_direct:
                    if export_ready is None:
                        export_ready = torch.cuda.Event()
                        export_ready.record(torch.cuda.current_stream())
                    ready = export_ready
                else:
                    if staging_ready is None:
                        staging_ready = torch.cuda.Event()
                        staging_ready.record(self._staging_stream)
                    ready = staging_ready
                job = self._encoder_pool.submit(self._encode_ready_batch, batch_names, tensors, ready)
                self._encoding_jobs.append((batch_names, job))

    def _encode_ready_batch(self, batch_names, tensors, ready):
        # The worker never enters distributed collectives. The stream dependency
        # orders direct GPU reads and queued H2D after export preparation.
        self._gpu_encoder.stream.wait_event(ready)
        encoded = self._gpu_encoder.encode_device(tensors)
        if self._streaming_publisher is not None:
            self._streaming_publisher.submit(batch_names, encoded)
            return None
        return encoded

    def _finish_encoding(self) -> None:
        """Drain inner batches, optionally wrap with Zstd, then publish final bytes."""
        started = time.monotonic() if self._encoding_started is None else self._encoding_started
        names, encoded = [], []
        raw_job = None
        if self._raw_names and self._raw_pool is None:
            self._raw_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gpu-delta-raw")
        try:
            if self._raw_names:
                raw_job = self._raw_pool.submit(self._write_raw_tensors)
            if self._streaming_publisher is not None:
                for _, job in self._encoding_jobs:
                    job.result()
                    self._gpu_batch_count += 1
                summary = self._streaming_publisher.finish()
                self._streaming_publisher = None
                self._bulk_encode_s = time.monotonic() - started
                self._encode_wall_s += summary.encode_wall_s
                for key in self._encoded_transfer_bytes:
                    self._encoded_transfer_bytes[key] += summary.transfer_bytes[key]
            else:
                for batch_names, job in self._encoding_jobs:
                    result = job.result()
                    names.extend(batch_names)
                    encoded.extend(result)
                    self._gpu_batch_count += 1
                # Learned updates publish immediately, so the pinned slab can be reused on the next step.
                finalized = self._gpu_encoder.finish_device(encoded, reuse_host_slab=True)
                self._bulk_encode_s = time.monotonic() - started
                for result in finalized:
                    metrics = result[4]
                    self._encode_wall_s += metrics["encode_wall_s"]
                    for key in self._encoded_transfer_bytes:
                        self._encoded_transfer_bytes[key] += metrics[key]
                gpu_delta_publication.write_encoded_batch(
                    self._writer,
                    ((name, result, self._plan[name]) for name, result in zip(names, finalized, strict=True)),
                    self._gpu_encoder.take_last_slab(),
                )
        finally:
            if raw_job is not None:
                started = time.monotonic()
                try:
                    raw_job.result()
                finally:
                    self._raw_tail_wait_s += time.monotonic() - started

    def _write_raw_tensors(self) -> None:
        started = time.monotonic()
        for name in self._raw_names:
            current = self._next_snapshot[name].numpy()
            spec = self._plan[name]
            if spec.get("format") == "fp8-block128-ue8m0" and current.max(initial=0) == 255:
                raise ValueError(f"Exported scale {name!r} is not exact positive finite UE8M0")
            self._writer.add_raw_xor_tensor(name, np.bitwise_xor(self._snapshot[name].numpy(), current), spec)
        self._raw_cpu_write_s = time.monotonic() - started

    def _prepare_gpu_schedule(self, names=None) -> None:
        """Partition immutable owner geometry once, before the first update."""
        limit = self._get_buffer_size()
        if limit <= 0:
            raise ValueError("GPU delta requires a positive update_weight_buffer_size")
        owned = list(self._snapshot) if names is None else list(names)
        sizes = {
            name: (self._snapshot[name].numel() if name in self._snapshot else _canonical_nbytes(self._plan[name]))
            for name in owned
        }
        raw_names, batches, batch, size = [], [], [], 0
        for name in owned:
            encoding = self._plan[name]["encoding"]
            if encoding == "xor_raw_bytes":
                raw_names.append(name)
                continue
            if encoding != "xor_bytes":
                raise ValueError(f"Unsupported GPU delta encoding for {name!r}: {encoding!r}")
            nbytes = sizes[name]
            if batch and size + nbytes > limit:
                batches.append(tuple(batch))
                batch, size = [], 0
            batch.append(name)
            size += nbytes
        if batch:
            batches.append(tuple(batch))
        self._raw_names, self._gpu_batch_names = tuple(raw_names), tuple(batches)
        self._batch_by_name = {name: index for index, names in enumerate(batches) for name in names}
        self._batch_remaining = [len(names) for names in batches]
        sorted_names = sorted(owned)
        self._owner_canonical_bytes = sum(sizes.values())
        self._owner_raw_bytes = sum(sizes[name] for name in raw_names)
        self._owner_raw_mask = np.fromiter(
            (self._plan[name]["encoding"] == "xor_raw_bytes" for name in sorted_names),
            dtype=bool,
            count=len(sorted_names),
        )

    def after_base_weights(self) -> None:
        self._direct_gpu.clear()
        self._direct_gpu_bytes = 0
        started = time.monotonic()
        try:
            # Matrix encoding already runs on ready buckets. This final D2H
            # fence admits raw CPU readers and drains even an incomplete export.
            ready = torch.cuda.Event()
            ready.record(self._staging_stream)
            ready.synchronize()
        except Exception as error:
            self._error = self._error or error
        self._export_staging_wait_s = time.monotonic() - started
        if self._seen != self._snapshot.keys():
            self._error = self._error or ValueError("Exporter omitted original owner tensors")
        if self._error is None:
            started = time.monotonic()
            try:
                self._finish_encoding()
            except Exception as error:
                self._error = error
            self._encoding_tail_wait_s = time.monotonic() - started
        if self._error is not None:
            for _, job in self._encoding_jobs:
                try:
                    job.result()
                except Exception as error:
                    self.record_export_error(error)
            if self._streaming_publisher is not None:
                try:
                    self._streaming_publisher.abort()
                except Exception as error:
                    self.record_export_error(error)
                self._streaming_publisher = None
            try:
                self._gpu_encoder.stream.synchronize()
            except Exception as error:
                self.record_export_error(error)
        self._encoding_jobs.clear()
        try:
            self._collective_check(self._error, "encoding")
        except Exception:
            self._writer.close()
            raise
        self._target_step = self._source_step

    def _commit_baseline(self) -> None:
        """Advance the baseline only after receiver activation succeeds."""
        if self._snapshot is self._hf_snapshot:
            if self._hf_snapshot_slab is not None:
                self._hf_snapshot_slab.unpin()
            reusable, reusable_slab = {}, None
        else:
            reusable, reusable_slab = self._snapshot, self._snapshot_slab
        self._snapshot, self._next_snapshot = self._next_snapshot, reusable
        self._snapshot_slab, self._next_snapshot_slab = self._next_snapshot_slab, reusable_slab
        if self._publication_version == 0 and self._initial_sync_codec != self._update_codec:
            initial_encoder = self._gpu_encoders.get(self._initial_sync_codec)
            if initial_encoder is not None:
                initial_encoder.clear_host_slab()
        self._snapshot_step = self._source_step
        self._target_step = None
        self._base_stream_id = self._stream_id
        self._publication_version = self._target_version
        self._reserved_step = None
        if self._recovery_step != self._snapshot_step:
            self._recovery_payload = self._recovery_publication = self._recovery_step = None
        self._uncommitted = False

    def _cache_recovery_payload(self, target, source_step, collective: bool = False) -> None:
        """Compress the captured target, committing a snapshot cache only after all owners succeed."""
        if self._recovery_step == source_step:
            return
        with self._collective_phase("snapshot compression") if collective else nullcontext():
            started = time.monotonic()
            if self._keep_hf_base:
                base_ctx = nullcontext(self._hf_snapshot)
            elif self._snapshot_step is None and self._publication_version == 0:
                base_ctx = nullcontext(self._snapshot)
            else:
                base_ctx = _CheckpointBase(
                    self._get_hf_checkpoint(), self._plan, locations=self._checkpoint_locations
                )
            with base_ctx as base:
                payload = gpu_delta_encoder.RecoveryPayload.encode(
                    self._gpu_encoders[self._initial_sync_codec],
                    self._gpu_batch_names,
                    self._raw_names,
                    base,
                    target,
                )
            elapsed = time.monotonic() - started
        self._recovery_payload = payload
        self._recovery_step = source_step
        self._recovery_publication = None
        self._recovery_encode_s = elapsed

    def _publish_recovery(self, directory, target_version):
        """Persist each owner's cached bytes; gather only the manifest records."""
        metadata = dict(
            stream_id=self._stream_id,
            publication_id=self._on_root(lambda: uuid.uuid4().hex),
            base_stream_id=None,
            base_version=0,
            target_version=target_version,
            plan_digest=self._plan_digest,
        )

        def write_owner():
            shard = self._recovery_payload.write(
                directory, metadata, self._rank(), self._plan, include_tensors=not self._catalog_cached
            )
            shard["metadata"].update(base_checkpoint=str(self._get_hf_checkpoint()))
            return shard

        return self._seal_shards(directory, write_owner, "recovery publication")

    def _after_write(self, directory, readers=()) -> None:
        """Run the visibility hook on every rank once a publication is complete, before any reader."""
        if self._on_publish is None:
            return
        with self._collective_phase("publication visibility"):
            self._on_publish(Path(directory))

    def _publish(self):
        """Seal owner payloads independently of receiver activation."""

        def finish_owner():
            seal_started = time.monotonic()
            shard = self._writer.finish_shard(include_tensors=not self._catalog_cached)
            columns = shard["columns"]
            raw_bytes = columns["tensors.payload_nbytes"][self._owner_raw_mask]
            shard["producer_metrics"] = {
                "owner_rank": self._rank(),
                "codec": self.codec,
                "tensor_count": len(self._snapshot),
                "canonical_bytes": self._owner_canonical_bytes,
                "changed_bytes": int(columns["tensors.changed_bytes"].sum()),
                "raw_tensor_count": raw_bytes.size,
                "raw_changed_tensors": int(np.count_nonzero(raw_bytes)),
                "raw_bytes": int(raw_bytes.sum()),
                "wire_bytes": sum(f["nbytes"] for f in shard["files"]),
                "producer_wall_s": time.monotonic() - self._started,
                "encode_tensor_wall_sum_s": self._encode_wall_s,
                "encoding_tail_wait_s": self._encoding_tail_wait_s,
                "export_staging_wait_s": self._export_staging_wait_s,
                "bulk_encode_s": self._bulk_encode_s,
                "encoded_hash_write_s": self._writer.payload_metrics["matrix_hash_write_s"],
                "encoder_batches": self._gpu_batch_count,
                "encoding_granularity": "batch",
                "owner_seal_s": time.monotonic() - seal_started,
                **self._encoded_transfer_bytes,
                "baseline_d2h_bytes": self._encoded_transfer_bytes["baseline_d2h_bytes"]
                + self._owner_canonical_bytes
                - self._host_tail_bytes,
                "raw_cpu_write_s": self._raw_cpu_write_s,
                "raw_tail_wait_s": self._raw_tail_wait_s,
                "raw_export_d2h_bytes": self._owner_raw_bytes - self._host_tail_bytes,
                **self._writer.payload_metrics,
                **self._gpu_encoder.finalization_metrics,
            }
            return shard

        publication = self._seal_shards(self._version_dir, finish_owner, "payload sealing")
        self._after_write(self._version_dir, getattr(self, "rollout_engines", ()))
        return publication

    def _seal_shards(self, directory, finish_owner, phase: str):
        """Gather only dynamic columns after the first publication of this owner inventory."""
        try:
            payload = {"shard": finish_owner()}
        except Exception as caught:
            payload = {"error": f"{type(caught).__name__}: {caught}"}
        gathered = self._gather_on_root(payload)
        metrics = []

        def seal():
            for rank, item in enumerate(gathered):
                if "error" in item:
                    raise RuntimeError(f"GPU-delta {phase} failed on rank {rank}: {item['error']}")
            shards = [item["shard"] for item in gathered]
            if self._cached_catalog is None:
                self._cached_catalog = gpu_delta_publication.build_cached_catalog(self._plan_digest, shards)
            descriptor = gpu_delta_publication.seal_publication(directory, shards, cached_catalog=self._cached_catalog)
            if "producer_metrics" in shards[0]:
                metrics.extend(owner["producer_metrics"] for owner in shards)
                descriptor["summary_counts"] = {
                    key: sum(owner[key] for owner in metrics)
                    for key in (
                        "tensor_count",
                        "wire_bytes",
                        "changed_bytes",
                        "canonical_bytes",
                        "raw_tensor_count",
                        "raw_changed_tensors",
                        "raw_bytes",
                        "matrix_inner_arena_bytes",
                        "matrix_payload_bytes",
                    )
                }
                descriptor["producer_summary_metrics"] = gpu_delta_metrics.producer_metrics(metrics)
            return descriptor

        publication = self._on_root(seal)
        self._catalog_cached = True
        if metrics:
            publication["producer_metrics"] = metrics
        return publication
