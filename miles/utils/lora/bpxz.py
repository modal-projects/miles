"""Byte-plane delta + chunked zstd-1 codec (``BPXZ0002``) for LoRA safetensors shards.

LoRA weight updates are dense in element count (55-99% of ``lora_B`` changes per step),
so sparse gap coding does not apply, yet consecutive AdamW steps are small ULP deltas.
Encoding modular ``uint16`` subtraction + ZigZag into ``(hi_plane, lo_plane)`` per
chunk eliminates carry-boundary bit explosions (cutting non-zero high bytes ~2.5x vs
raw XOR on real RL steps) and compresses with zstd level 1 with zero extra GPU VRAM.

Binary layout of ``*.safetensors.bpxz``::

    [8B magic: b"BPXZ0002"]
    [4B meta_len: uint32 LE][meta_json: UTF-8 JSON]
    [safetensors_prefix: 8B header_len + padded safetensors JSON header]
    [zstd_chunk_0][zstd_chunk_1]...[zstd_chunk_{C-1}]

The embedded safetensors header lets SGLang's ``LoRAPrepareProcess.list_file_tensors``
inspect tensor names, dtypes, shapes, and offsets without decompressing any chunk.
"""

from __future__ import annotations

import atexit
import json
import os
import struct
import sys
import threading
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from miles.utils.lora.io import _SAFETENSORS_DTYPES, _writev_all

BPXZ_MAGIC_V1 = b"BPXZ0001"
BPXZ_MAGIC = b"BPXZ0002"
BPXZ_SUFFIX = ".bpxz"
_DEFAULT_CHUNK_BYTES = 16 << 20  # 16 MiB per independent zstd frame (L3-friendly, high parallelism)
_ZSTD_LEVEL = 1
_MIN_RATIO_GAIN = 0.85  # fall back to plain keyframe if compressed >= 85% of raw bytes
_DELTA_KF_CHECK_RATIO = 0.65  # compare against standalone compressed keyframe if delta >= 65% of raw

_TLS = threading.local()
_POOL_LOCK = threading.Lock()
_POOL: ThreadPoolExecutor | None = None


def _default_workers() -> int:
    cpus = os.cpu_count() or 4
    try:
        local_world = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local_world = 1
    return max(2, min(16, cpus // local_world))


def _get_pool() -> ThreadPoolExecutor:
    global _POOL
    if _POOL is None:
        with _POOL_LOCK:
            if _POOL is None:
                _POOL = ThreadPoolExecutor(max_workers=_default_workers(), thread_name_prefix="lora-bpxz")
                atexit.register(_POOL.shutdown, wait=False)
    return _POOL


def _get_zstd_compressor():
    cctx = getattr(_TLS, "cctx", None)
    if cctx is None:
        import zstandard as zstd

        cctx = zstd.ZstdCompressor(level=_ZSTD_LEVEL)
        _TLS.cctx = cctx
    return cctx


def _get_zstd_decompressor():
    dctx = getattr(_TLS, "dctx", None)
    if dctx is None:
        import zstandard as zstd

        dctx = zstd.ZstdDecompressor()
        _TLS.dctx = dctx
    return dctx


def zstd_available() -> bool:
    try:
        import zstandard  # noqa: F401
    except ImportError:
        return False
    return True


def build_safetensors_layout(
    tensors: Mapping[str, torch.Tensor],
    *,
    preserve_order: bool = False,
) -> tuple[bytes, list[np.ndarray], list[object], int]:
    """Return ``(safetensors_prefix, uint8_arrays, keepalive, total_data_bytes)``."""
    header: dict[str, dict] = {}
    keepalive: list[object] = []
    arrays: list[np.ndarray] = []
    offset = 0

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
            arrays.append(arr)
        offset += nbytes

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (-len(header_bytes)) % 8
    if pad:
        header_bytes += b" " * pad
    prefix = struct.pack("<Q", len(header_bytes)) + header_bytes
    return prefix, arrays, keepalive, offset


def _contiguous_u8_view(keepalive: list[object], arrays: list[np.ndarray], total_bytes: int) -> np.ndarray | None:
    """Return a zero-copy 1D uint8 view if ``arrays`` sit back-to-back inside one PyTorch storage."""
    if total_bytes == 0:
        return np.empty(0, dtype=np.uint8)
    if not arrays:
        return None
    if len(arrays) == 1:
        return arrays[0]
    tensors = [obj for obj in keepalive if isinstance(obj, torch.Tensor)]
    if len(tensors) != len(arrays):
        return None
    first = tensors[0]
    storage = first.untyped_storage()
    storage_ptr = storage.data_ptr()
    start_ptr = first.data_ptr()
    expected = start_ptr
    for t, arr in zip(tensors, arrays, strict=True):
        if t.untyped_storage().data_ptr() != storage_ptr or t.data_ptr() != expected:
            return None
        expected += arr.nbytes
    start_off = start_ptr - storage_ptr
    if start_off < 0 or start_off + total_bytes > storage.nbytes():
        return None
    view_t = torch.empty(0, dtype=torch.uint8).set_(storage, start_off, (total_bytes,))
    keepalive.append(view_t)
    return view_t.numpy()


def pack_flat_u8(arrays: list[np.ndarray], total_bytes: int, out: np.ndarray | None = None) -> np.ndarray:
    """Copy ``arrays`` tightly into a 1D ``uint8`` array of length ``total_bytes``."""
    dst = out if (out is not None and out.nbytes == total_bytes) else np.empty(total_bytes, dtype=np.uint8)
    if total_bytes < (32 << 20):
        pos = 0
        for arr in arrays:
            n = arr.nbytes
            dst[pos : pos + n] = arr
            pos += n
        return dst

    # Parallelize multi-hundred-MB copies across cores (avoids single-thread memcpy wall).
    slice_bytes = 16 << 20
    tasks: list[tuple[int, np.ndarray]] = []
    pos = 0
    for arr in arrays:
        n = arr.nbytes
        if n >= slice_bytes:
            for off in range(0, n, slice_bytes):
                end = min(off + slice_bytes, n)
                tasks.append((pos + off, arr[off:end]))
        else:
            tasks.append((pos, arr))
        pos += n

    def _copy(item: tuple[int, np.ndarray]) -> None:
        p, src = item
        dst[p : p + src.nbytes] = src

    list(_get_pool().map(_copy, tasks))
    return dst


def _encode_chunk_keyframe_planes(curr_u8: np.ndarray) -> bytes:
    """Split standalone ``uint16`` words into ``(hi_plane, lo_plane[, tail])``, then zstd-1."""
    n = curr_u8.nbytes
    even = n & ~1
    planes = np.empty(n, dtype=np.uint8)
    if even:
        half = even // 2
        if sys.byteorder == "little":
            planes[:half] = curr_u8[1:even:2]
            planes[half:even] = curr_u8[0:even:2]
        else:
            w = curr_u8[:even].view(np.uint16)
            planes[:half] = (w >> 8).astype(np.uint8)
            planes[half:even] = (w & 0xFF).astype(np.uint8)
    if n > even:
        planes[even] = curr_u8[even]
    return _get_zstd_compressor().compress(memoryview(planes))


def _decode_chunk_keyframe_planes(enc_buf: memoryview, raw_nbytes: int, out_u8: np.ndarray) -> None:
    """Decompress one standalone byte-plane keyframe chunk into ``out_u8``."""
    planes = np.frombuffer(_get_zstd_decompressor().decompress(enc_buf), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(f"bpxz keyframe chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}")
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        if sys.byteorder == "little":
            out_u8[0:even:2] = planes[half:even]
            out_u8[1:even:2] = planes[:half]
        else:
            w = (planes[:half].astype(np.uint16) << 8) | planes[half:even].astype(np.uint16)
            out_u8[:even].view(np.uint16)[:] = w
    if raw_nbytes > even:
        out_u8[even] = planes[even]


def _encode_chunk_delta_planes(prev_u8: np.ndarray, curr_u8: np.ndarray) -> bytes:
    """Modular ``uint16`` diff + ZigZag into ``(hi_plane, lo_plane[, tail])``, then zstd-1."""
    n = curr_u8.nbytes
    even = n & ~1
    planes = np.empty(n, dtype=np.uint8)
    if even:
        half = even // 2
        d = np.subtract(curr_u8[:even].view(np.uint16), prev_u8[:even].view(np.uint16)).view(np.int16)
        z = np.bitwise_xor(
            np.left_shift(d, np.int16(1)).view(np.uint16),
            np.right_shift(d, np.int16(15)).view(np.uint16),
        )
        planes[:half] = (z >> 8).astype(np.uint8)
        planes[half:even] = (z & 0xFF).astype(np.uint8)
    if n > even:
        planes[even] = (int(curr_u8[even]) - int(prev_u8[even])) & 0xFF
    return _get_zstd_compressor().compress(memoryview(planes))


def _apply_chunk_delta_planes(
    base_u8: np.ndarray,
    enc_buf: memoryview,
    raw_nbytes: int,
    out_u8: np.ndarray,
    *,
    is_v1_xor: bool = False,
) -> None:
    """Decompress one zstd chunk and apply ``BPXZ0002`` (SUB+ZZ) or ``BPXZ0001`` (XOR) onto ``base_u8``."""
    planes = np.frombuffer(_get_zstd_decompressor().decompress(enc_buf), dtype=np.uint8)
    if planes.nbytes != raw_nbytes:
        raise ValueError(f"bpxz chunk size mismatch: got {planes.nbytes}, expected {raw_nbytes}")
    even = raw_nbytes & ~1
    if even:
        half = even // 2
        hi = planes[:half].astype(np.uint16)
        lo = planes[half:even].astype(np.uint16)
        w = (hi << 8) | lo
        src = base_u8[:even].view(np.uint16)
        dst = out_u8[:even].view(np.uint16)
        if is_v1_xor:
            np.bitwise_xor(src, w, out=dst)
        else:
            d = np.bitwise_xor(
                np.right_shift(w, np.uint16(1)),
                (-(w & np.uint16(1)).astype(np.int16)).view(np.uint16),
            )
            np.add(src, d, out=dst)
    if raw_nbytes > even:
        if is_v1_xor:
            out_u8[even] = int(base_u8[even]) ^ int(planes[even])
        else:
            out_u8[even] = (int(base_u8[even]) + int(planes[even])) & 0xFF


def encode_bpxz_keyframe_chunks(
    curr_u8: np.ndarray,
    *,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> tuple[list[int], list[bytes]]:
    """Encode standalone ``curr_u8`` into independent parallel zstd-1 byte-plane chunks."""
    total = curr_u8.nbytes
    if total == 0:
        return [], []
    step = max(2, chunk_bytes & ~1)
    spans = [(off, min(off + step, total)) for off in range(0, total, step)]
    raw_sizes = [e - s for s, e in spans]

    def _work(span: tuple[int, int]) -> bytes:
        s, e = span
        return _encode_chunk_keyframe_planes(curr_u8[s:e])

    if len(spans) == 1:
        chunks = [_work(spans[0])]
    else:
        chunks = list(_get_pool().map(_work, spans))
    return raw_sizes, chunks


def encode_bpxz_chunks(
    prev_u8: np.ndarray,
    curr_u8: np.ndarray,
    *,
    chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
) -> tuple[list[int], list[bytes]]:
    """Encode ``curr_u8 - prev_u8`` (SUB+ZZ) into independent parallel zstd-1 byte-plane chunks.

    Also updates ``prev_u8`` in-place to ``curr_u8`` chunk-by-chunk while hot in cache.
    """
    if prev_u8.nbytes != curr_u8.nbytes:
        raise ValueError(f"bpxz baseline length mismatch: {prev_u8.nbytes} != {curr_u8.nbytes}")
    total = curr_u8.nbytes
    if total == 0:
        return [], []
    # Keep chunk boundaries 2-byte aligned so every BF16 word stays intact.
    step = max(2, chunk_bytes & ~1)
    spans = [(off, min(off + step, total)) for off in range(0, total, step)]
    raw_sizes = [e - s for s, e in spans]

    def _work(span: tuple[int, int]) -> bytes:
        s, e = span
        enc = _encode_chunk_delta_planes(prev_u8[s:e], curr_u8[s:e])
        prev_u8[s:e] = curr_u8[s:e]
        return enc

    if len(spans) == 1:
        chunks = [_work(spans[0])]
    else:
        chunks = list(_get_pool().map(_work, spans))
    return raw_sizes, chunks


def write_bpxz_file(
    path: Path | str,
    prefix: bytes,
    base_rel: str | None,
    raw_sizes: list[int],
    chunks: list[bytes],
    *,
    mode: int = 0o644,
) -> int:
    """Write a ``BPXZ0002`` delta (``base_rel`` set) or standalone keyframe (``base_rel=None``) shard."""
    meta = {
        "base_rel": base_rel,
        "header_len": len(prefix),
        "data_bytes": sum(raw_sizes),
        "chunk_raw_bytes": raw_sizes,
        "chunk_enc_bytes": [len(c) for c in chunks],
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    preamble = BPXZ_MAGIC + struct.pack("<I", len(meta_bytes)) + meta_bytes

    views = [memoryview(preamble), memoryview(prefix), *(memoryview(c) for c in chunks)]
    total_written = sum(len(v) for v in views)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode | 0o200)
    try:
        # Flush in <= 8 MiB vectored batches (same FUSE-friendly pattern as write_safetensors_file).
        batch: list[memoryview] = []
        batch_len = 0
        for mv in views:
            n = len(mv)
            if n >= (8 << 20):
                if batch:
                    _writev_all(fd, batch)
                    batch, batch_len = [], 0
                for pos in range(0, n, 8 << 20):
                    _writev_all(fd, [mv[pos : pos + (8 << 20)]])
                continue
            if batch and batch_len + n > (8 << 20):
                _writev_all(fd, batch)
                batch, batch_len = [], 0
            batch.append(mv)
            batch_len += n
        if batch:
            _writev_all(fd, batch)
        os.fchmod(fd, mode)
    finally:
        os.close(fd)
    return total_written


def parse_bpxz_header(buf: bytes | bytearray | memoryview) -> tuple[dict, bytes, int]:
    """Parse ``BPXZ0001``/``BPXZ0002`` metadata and embedded safetensors prefix."""
    mv = memoryview(buf)
    if len(mv) < 12 or bytes(mv[:8]) not in (BPXZ_MAGIC, BPXZ_MAGIC_V1):
        raise ValueError("invalid BPXZ magic")
    (meta_len,) = struct.unpack("<I", mv[8:12])
    meta_end = 12 + meta_len
    if len(mv) < meta_end:
        raise ValueError("truncated BPXZ metadata")
    meta = json.loads(bytes(mv[12:meta_end]))
    st_len = int(meta["header_len"])
    st_end = meta_end + st_len
    if len(mv) < st_end:
        raise ValueError("truncated BPXZ safetensors header")
    return meta, bytes(mv[meta_end:st_end]), st_end


def apply_bpxz_delta(
    base_u8: np.ndarray | None,
    bpxz_buf: bytes | bytearray | memoryview,
) -> np.ndarray:
    """Decode one ``BPXZ0001``/``BPXZ0002`` delta or standalone keyframe (``base_rel=None``) buffer."""
    mv = memoryview(bpxz_buf)
    is_v1_xor = len(mv) >= 8 and bytes(mv[:8]) == BPXZ_MAGIC_V1
    meta, _, chunks_off = parse_bpxz_header(mv)
    data_bytes = int(meta["data_bytes"])
    is_keyframe = meta.get("base_rel") is None
    if not is_keyframe:
        if base_u8 is None:
            raise ValueError("bpxz delta requires a base buffer")
        if base_u8.nbytes != data_bytes:
            raise ValueError(f"bpxz base length mismatch: got {base_u8.nbytes}, expected {data_bytes}")
    raw_sizes = meta["chunk_raw_bytes"]
    enc_sizes = meta["chunk_enc_bytes"]
    out = np.empty(data_bytes, dtype=np.uint8)
    if data_bytes == 0:
        return out

    tasks: list[tuple[int, int, int, int]] = []
    raw_pos = 0
    enc_pos = chunks_off
    for rsz, esz in zip(raw_sizes, enc_sizes, strict=True):
        tasks.append((raw_pos, rsz, enc_pos, esz))
        raw_pos += rsz
        enc_pos += esz

    def _work(task: tuple[int, int, int, int]) -> None:
        r_off, r_sz, e_off, e_sz = task
        if is_keyframe:
            _decode_chunk_keyframe_planes(mv[e_off : e_off + e_sz], r_sz, out[r_off : r_off + r_sz])
        else:
            assert base_u8 is not None
            _apply_chunk_delta_planes(
                base_u8[r_off : r_off + r_sz],
                mv[e_off : e_off + e_sz],
                r_sz,
                out[r_off : r_off + r_sz],
                is_v1_xor=is_v1_xor,
            )

    if len(tasks) == 1:
        _work(tasks[0])
    else:
        list(_get_pool().map(_work, tasks))
    return out


class BpxzShardEncoder:
    """Per-rank stateful delta + compressed-keyframe encoder for LoRA shards.

    Writes standalone compressed ``.safetensors.bpxz`` keyframes (``base_rel=None``) on step 1,
    every ``keyframe_interval`` steps, on layout/size changes, or whenever a compressed keyframe
    matches/beats delta compression; falls back to plain ``.safetensors`` when below ``min_bytes``
    or when compression saves less than 15%. Otherwise writes ``.safetensors.bpxz`` relative to
    the previous shard.
    """

    def __init__(
        self,
        *,
        enabled: bool = True,
        min_bytes: int = 16 << 20,
        keyframe_interval: int = 32,
        chunk_bytes: int = _DEFAULT_CHUNK_BYTES,
    ) -> None:
        self.enabled = enabled and zstd_available()
        self.min_bytes = min_bytes
        self.keyframe_interval = max(1, keyframe_interval)
        self.chunk_bytes = chunk_bytes
        self._prev_prefix: bytes | None = None
        self._prev_data: np.ndarray | None = None
        self._prev_rel_dir: str | None = None
        self._prev_filename: str | None = None
        self._steps_since_keyframe = 0
        self._curr_scratch: np.ndarray | None = None

    def write_shard(
        self,
        version_dir: str | Path,
        version_name: str,
        shard_basename: str,
        tensors: Mapping[str, torch.Tensor],
        *,
        mode: int = 0o644,
        write_fn=None,
        force_keyframe: bool = False,
        preserve_order: bool = False,
    ) -> tuple[Path, bool]:
        """Write ``tensors`` into ``version_dir``; return ``(written_path, is_keyframe)``."""
        from miles.utils.lora.io import write_safetensors_file

        writer = write_fn or write_safetensors_file

        def _write_plain(out_path: Path) -> None:
            if preserve_order and writer is write_safetensors_file:
                write_safetensors_file(out_path, tensors, mode=mode, preserve_order=True)
            else:
                writer(out_path, tensors, mode=mode)

        use_preserve_order = preserve_order and writer is write_safetensors_file
        prefix, arrays, keepalive, data_bytes = build_safetensors_layout(tensors, preserve_order=use_preserve_order)
        can_delta = (
            self.enabled
            and not force_keyframe
            and data_bytes >= self.min_bytes
            and self._prev_prefix == prefix
            and self._prev_data is not None
            and self._prev_data.nbytes == data_bytes
            and self._prev_rel_dir is not None
            and self._prev_filename is not None
            and self._prev_rel_dir != version_name
            and (Path(version_dir).parent / self._prev_rel_dir / self._prev_filename).is_file()
            and self._steps_since_keyframe < self.keyframe_interval - 1
        )

        if can_delta:
            curr_u8 = _contiguous_u8_view(keepalive, arrays, data_bytes)
            if curr_u8 is None:
                curr_u8 = pack_flat_u8(arrays, data_bytes, out=self._curr_scratch)
                self._curr_scratch = curr_u8
            raw_sizes, chunks = encode_bpxz_chunks(
                self._prev_data,
                curr_u8,
                chunk_bytes=self.chunk_bytes,
            )
            enc_total = sum(len(c) for c in chunks)
            if enc_total < int(data_bytes * _DELTA_KF_CHECK_RATIO):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                base_rel = f"../{self._prev_rel_dir}/{self._prev_filename}"
                write_bpxz_file(out_path, prefix, base_rel, raw_sizes, chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe += 1
                del keepalive
                return out_path, False

            # Delta ratio >= 65% (e.g. large LR step): check if a standalone compressed keyframe is comparable/better.
            kf_raw, kf_chunks = encode_bpxz_keyframe_chunks(self._prev_data, chunk_bytes=self.chunk_bytes)
            kf_total = sum(len(c) for c in kf_chunks)
            if kf_total < int(data_bytes * _MIN_RATIO_GAIN) and kf_total <= int(enc_total * 1.02):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                write_bpxz_file(out_path, prefix, None, kf_raw, kf_chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe = 0
                del keepalive
                return out_path, True
            if enc_total < int(data_bytes * _MIN_RATIO_GAIN):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                base_rel = f"../{self._prev_rel_dir}/{self._prev_filename}"
                write_bpxz_file(out_path, prefix, base_rel, raw_sizes, chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe += 1
                del keepalive
                return out_path, False

            # Neither delta nor compressed keyframe saved >= 15%: write plain keyframe.
            out_path = Path(version_dir, shard_basename)
            _write_plain(out_path)
            self._prev_rel_dir = version_name
            self._prev_filename = shard_basename
            self._steps_since_keyframe = 0
            del keepalive
            return out_path, True

        if self.enabled and data_bytes >= self.min_bytes:
            self._prev_prefix = prefix
            self._prev_data = pack_flat_u8(arrays, data_bytes, out=self._prev_data)
            kf_raw, kf_chunks = encode_bpxz_keyframe_chunks(self._prev_data, chunk_bytes=self.chunk_bytes)
            if sum(len(c) for c in kf_chunks) < int(data_bytes * _MIN_RATIO_GAIN):
                filename = f"{shard_basename}{BPXZ_SUFFIX}"
                out_path = Path(version_dir, filename)
                write_bpxz_file(out_path, prefix, None, kf_raw, kf_chunks, mode=mode)
                self._prev_rel_dir = version_name
                self._prev_filename = filename
                self._steps_since_keyframe = 0
                del keepalive
                return out_path, True
            out_path = Path(version_dir, shard_basename)
            _write_plain(out_path)
            self._prev_rel_dir = version_name
            self._prev_filename = shard_basename
            self._steps_since_keyframe = 0
            del keepalive
            return out_path, True

        out_path = Path(version_dir, shard_basename)
        _write_plain(out_path)
        self._prev_prefix = None
        self._prev_data = None
        self._prev_rel_dir = None
        self._prev_filename = None
        self._steps_since_keyframe = 0
        del keepalive
        return out_path, True
