import os
from types import SimpleNamespace
from unittest.mock import patch

import safetensors
import safetensors.torch
import torch

from miles.utils.lora.io import PinnedStagingBuffer, write_safetensors_file


class _FakeCuda:
    is_cuda = True

    def __init__(self, data: torch.Tensor) -> None:
        self._data = data
        self.shape = data.shape
        self.dtype = data.dtype

    def numel(self) -> int:
        return self._data.numel()

    def element_size(self) -> int:
        return self._data.element_size()

    def detach(self) -> torch.Tensor:
        return self._data


def test_write_safetensors_file_handles_all_dtypes_empty_scalar_noncontiguous_and_parallel_chunks(tmp_path):
    tensors = {
        "bf16_large": torch.randn(512, 256, dtype=torch.bfloat16),  # 256 KiB -> multi-chunk with small chunk_bytes
        "fp16_transposed": torch.randn(32, 16, dtype=torch.float16).t(),
        "fp32_odd_after_u8": torch.randn(7, 3, dtype=torch.float32),
        "u8_odd": torch.tensor([1, 2, 3], dtype=torch.uint8),
        "i64": torch.tensor([10, -20, 30], dtype=torch.int64),
        "flag": torch.tensor([True, False, True], dtype=torch.bool),
        "scalar": torch.tensor(3.25, dtype=torch.float32),
        "empty": torch.empty((0, 8), dtype=torch.bfloat16),
    }
    if hasattr(torch, "float8_e4m3fn"):
        tensors["fp8"] = torch.randn(16, 16).to(torch.float8_e4m3fn)

    out = tmp_path / "model.safetensors"
    # Force both batched small-tensor writev and sliced large-tensor writes.
    write_safetensors_file(out, tensors, chunk_bytes=32 * 1024)

    loaded = safetensors.torch.load_file(str(out))
    assert sorted(loaded) == sorted(tensors)
    for k, expected in tensors.items():
        assert loaded[k].dtype == expected.dtype
        assert loaded[k].shape == expected.shape
        assert torch.equal(
            loaded[k].reshape(-1).view(torch.uint8),
            expected.contiguous().reshape(-1).view(torch.uint8),
        )

    # Also verify safe_open mmap path (what SGLang's LoRAPrepareProcess / readers.py use).
    with safetensors.safe_open(str(out), framework="pt", device="cpu") as f:
        assert sorted(f.keys()) == sorted(tensors)
        assert torch.equal(f.get_tensor("bf16_large"), tensors["bf16_large"])


def test_write_safetensors_file_empty_dict_and_many_small_tensors(tmp_path):
    empty_path = tmp_path / "empty.safetensors"
    write_safetensors_file(empty_path, {})
    assert safetensors.torch.load_file(str(empty_path)) == {}

    # More than _MAX_IOV small tensors to exercise IOV batch splitting.
    many = {f"t{i:04d}": torch.full((2,), float(i), dtype=torch.bfloat16) for i in range(600)}
    many_path = tmp_path / "many.safetensors"
    write_safetensors_file(many_path, many, chunk_bytes=64 * 1024)
    loaded = safetensors.torch.load_file(str(many_path))
    assert len(loaded) == 600
    assert torch.equal(loaded["t0599"], many["t0599"])


def test_pinned_staging_buffer_coalesces_and_reuses_slab_across_steps(tmp_path):
    buf = PinnedStagingBuffer()
    allocs: list[int] = []
    real_empty = torch.empty

    def tracking_empty(*args, **kwargs):
        if kwargs.get("pin_memory"):
            raise RuntimeError("no cuda in cpu test")
        allocs.append(int(args[0]) if isinstance(args[0], int) else 0)
        return real_empty(*args, **kwargs)

    syncs = 0

    def record_sync():
        nonlocal syncs
        syncs += 1

    stream = SimpleNamespace(synchronize=record_sync)
    sample = {
        "u8_odd": torch.tensor([7, 8, 9], dtype=torch.uint8),
        "bf16": torch.randn(16, 8, dtype=torch.bfloat16),
        "fp32": torch.randn(4, 4, dtype=torch.float32),
        "fp64": torch.randn(2, 2, dtype=torch.float64),
    }

    with (
        patch("miles.utils.lora.io.torch.empty", side_effect=tracking_empty),
        patch("miles.utils.lora.io.torch.cuda.current_stream", return_value=stream),
    ):
        # Step 1: grows geometrically in chunks.
        buf.reset()
        staged1 = {k: buf.stage(_FakeCuda(v)) for k, v in sample.items()}
        buf.synchronize()
        assert syncs == 1
        assert len(allocs) >= 1

        # Step 2: coalesces into a single slab.
        allocs.clear()
        buf.reset()
        staged2 = {k: buf.stage(_FakeCuda(v + 1)) for k, v in sample.items()}
        buf.synchronize()
        assert syncs == 2
        assert len(allocs) <= 1

        # Step 3: steady state performs zero allocations, even with mixed alignment.
        allocs.clear()
        buf.reset()
        staged3 = {k: buf.stage(_FakeCuda(v + 2)) for k, v in sample.items()}
        buf.synchronize()
        assert syncs == 3
        assert allocs == []

    # Shared-slab tensors must serialize cleanly via write_safetensors_file without shared-storage errors.
    out = tmp_path / "staged.safetensors"
    write_safetensors_file(out, staged3)
    loaded = safetensors.torch.load_file(str(out))
    for k, v in sample.items():
        assert torch.equal(loaded[k], (v + 2).to(v.dtype))
    assert os.path.getsize(out) > 0
    del staged1, staged2
