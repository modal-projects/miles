"""Fast LoRA adapter staging and safetensors I/O.

Avoids per-tensor ``cudaHostAlloc`` churn (reused pinned ``uint8`` slab), avoids
``safetensors.torch.save``'s full-size host-RAM copy, and writes large adapters via
parallel ``os.pwritev`` chunks so network filesystems see 8 MiB positioned writes
instead of per-tensor FUSE RPCs.
"""

from __future__ import annotations

import json
import os
import struct
from collections.abc import Mapping
from pathlib import Path

import torch

_CHUNK_BYTES = 8 << 20
_MAX_IOV = min(512, os.sysconf("SC_IOV_MAX")) if hasattr(os, "sysconf") else 512
_SLAB_ALIGN = 4 << 20

_SAFETENSORS_DTYPES: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.int32: "I32",
    torch.int64: "I64",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.float32: "F32",
    torch.float64: "F64",
}
for _attr, _code in (
    ("float8_e4m3fn", "F8_E4M3"),
    ("float8_e5m2", "F8_E5M2"),
):
    if (_dt := getattr(torch, _attr, None)) is not None:
        _SAFETENSORS_DTYPES[_dt] = _code


def _alloc_host_u8(nbytes: int) -> torch.Tensor:
    try:
        return torch.empty(nbytes, dtype=torch.uint8, pin_memory=True)
    except RuntimeError:
        return torch.empty(nbytes, dtype=torch.uint8)


class PinnedStagingBuffer:
    """Reusable pinned host ``uint8`` slab for non-blocking D2H adapter staging.

    Step 1 grows geometrically in chunks; step 2 coalesces into a single pinned
    slab so steady-state syncs perform zero ``cudaHostAlloc`` calls.
    """

    def __init__(self) -> None:
        self._slab: torch.Tensor | None = None
        self._chunks: list[torch.Tensor] = []
        self._cursor = 0
        self._staged_bytes = 0
        self._needed_bytes = 0
        self._peak_bytes = 0
        self._needs_cuda_sync = False

    def reset(self) -> None:
        self._peak_bytes = max(self._peak_bytes, self._needed_bytes)
        if self._peak_bytes > 0 and (self._slab is None or self._slab.numel() < self._peak_bytes):
            cap = self._peak_bytes
            if cap >= _SLAB_ALIGN:
                cap = (cap + _SLAB_ALIGN - 1) & ~(_SLAB_ALIGN - 1)
            # Release previous chunks before allocating the coalesced slab.
            self._slab = None
            self._chunks = []
            self._slab = _alloc_host_u8(cap)
        self._chunks = [self._slab] if self._slab is not None else []
        self._cursor = 0
        self._staged_bytes = 0
        self._needed_bytes = 0
        self._needs_cuda_sync = False

    def stage(self, tensor: torch.Tensor) -> torch.Tensor:
        if not getattr(tensor, "is_cuda", False):
            return tensor.detach().clone() if hasattr(tensor, "detach") else tensor.cpu()
        src = tensor.detach()
        if hasattr(src, "is_contiguous") and not src.is_contiguous():
            src = src.contiguous()
        nbytes = src.numel() * src.element_size()
        if nbytes == 0:
            return torch.empty(src.shape, dtype=src.dtype)

        align = max(src.element_size(), 1)
        aligned = (self._cursor + align - 1) & ~(align - 1)
        if not self._chunks or aligned + nbytes > self._chunks[-1].numel():
            alloc_bytes = max(nbytes, self._staged_bytes)
            chunk = _alloc_host_u8(alloc_bytes)
            self._chunks.append(chunk)
            if self._slab is None:
                self._slab = chunk
            aligned = 0

        dst_u8 = self._chunks[-1][aligned : aligned + nbytes]
        dst = dst_u8.view(src.dtype).view(src.shape)
        dst.copy_(src, non_blocking=True)
        self._cursor = aligned + nbytes
        self._staged_bytes += nbytes
        self._needed_bytes += nbytes + (align - 1)
        self._needs_cuda_sync = True
        return dst

    def synchronize(self) -> None:
        if self._needs_cuda_sync:
            torch.cuda.current_stream().synchronize()
            self._needs_cuda_sync = False


def _write_all(fd: int, buf: memoryview) -> None:
    pos = 0
    total = len(buf)
    while pos < total:
        n = os.write(fd, buf[pos:])
        if n <= 0:
            raise OSError(f"short write ({pos}/{total} bytes written)")
        pos += n


def _writev_all(fd: int, views: list[memoryview]) -> None:
    if not hasattr(os, "writev") or len(views) == 1:
        buf = views[0] if len(views) == 1 else memoryview(b"".join(views))
        _write_all(fd, buf)
        return
    idx = 0
    cur = list(views)
    while idx < len(cur):
        n = os.writev(fd, cur[idx:])
        if n <= 0:
            raise OSError("short writev")
        while idx < len(cur) and n >= len(cur[idx]):
            n -= len(cur[idx])
            idx += 1
        if idx < len(cur) and n > 0:
            cur[idx] = cur[idx][n:]


def write_safetensors_file(
    path: Path | str,
    tensors: Mapping[str, torch.Tensor],
    *,
    mode: int = 0o644,
    chunk_bytes: int = _CHUNK_BYTES,
    preserve_order: bool = False,
) -> None:
    """Write ``tensors`` as a standard ``.safetensors`` file without an extra full-size RAM copy.

    Zero-copy views of contiguous CPU tensors (including views into a single
    ``PinnedStagingBuffer`` slab) are streamed sequentially in ``chunk_bytes``
    vectored ``os.writev`` batches so network filesystems avoid per-tensor FUSE RPCs
    and single-inode write-lock contention.
    """
    header: dict[str, dict] = {}
    keepalive: list[object] = []
    tensor_views: list[memoryview] = []
    offset = 0

    # Match safetensors' canonical ordering (largest element size first, then name) so output
    # bytes match ``safetensors.torch.save`` identically.
    ordered = (
        list(tensors.items())
        if preserve_order
        else sorted(tensors.items(), key=lambda item: (-item[1].element_size(), item[0]))
    )
    for name, raw in ordered:
        t = raw.detach()
        if type(t) is not torch.Tensor:
            t = t.as_subclass(torch.Tensor)
        if t.is_cuda:
            t = t.cpu()
        if not t.is_contiguous():
            t = t.contiguous()
        dtype_code = _SAFETENSORS_DTYPES.get(t.dtype)
        if dtype_code is None:
            raise ValueError(f"unsupported safetensors dtype for {name!r}: {t.dtype}")
        nbytes = t.numel() * t.element_size()
        header[name] = {
            "dtype": dtype_code,
            "shape": list(t.shape),
            "data_offsets": [offset, offset + nbytes],
        }
        if nbytes > 0:
            arr = t.reshape(-1).view(torch.uint8).numpy()
            keepalive.append(t)
            keepalive.append(arr)
            tensor_views.append(memoryview(arr))
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes)) + header_bytes

    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200)
    try:
        batch_views: list[memoryview] = [memoryview(prefix)]
        batch_len = len(prefix)

        def flush_batch() -> None:
            nonlocal batch_views, batch_len
            if batch_views:
                _writev_all(fd, batch_views)
                batch_views = []
                batch_len = 0

        for mv in tensor_views:
            n = len(mv)
            if n >= chunk_bytes:
                flush_batch()
                for pos in range(0, n, chunk_bytes):
                    _write_all(fd, mv[pos : pos + chunk_bytes])
                continue
            if batch_views and (batch_len + n > chunk_bytes or len(batch_views) >= _MAX_IOV):
                flush_batch()
            batch_views.append(mv)
            batch_len += n
        flush_batch()
        os.fchmod(fd, mode)
    finally:
        os.close(fd)
