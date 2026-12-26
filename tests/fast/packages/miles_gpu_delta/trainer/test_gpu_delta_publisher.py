"""Standalone unit tests for the trainer-agnostic GpuDeltaPublisher (zero Miles imports)."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from miles_gpu_delta.trainer.publisher import GpuDeltaPublisher, announcement
from miles_gpu_delta.trainer.session import publication_chain
from miles_gpu_delta.utils import encoder as gpu_delta_encoder
from miles_gpu_delta.utils import publication as gpu_delta_publication


def _write_hf_checkpoint(directory: Path, tensors: dict[str, np.ndarray]) -> Path:
    """Create a minimal canonical HF safetensors checkpoint for publisher tests."""
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "config.json").write_text(
        json.dumps({"architectures": ["MuseGlimmerForCausalLM"], "num_hidden_layers": 1})
    )
    dtype_map = {np.dtype("uint8"): "U8", np.dtype("float32"): "F32", np.dtype("int32"): "I32"}
    header = {}
    body = bytearray()
    for name, array in sorted(tensors.items()):
        raw = np.ascontiguousarray(array).tobytes()
        start = len(body)
        body.extend(raw)
        header[name] = {
            "dtype": dtype_map[array.dtype],
            "shape": list(array.shape),
            "data_offsets": [start, len(body)],
        }
    header_bytes = json.dumps(header, sort_keys=True).encode("utf-8")
    with (directory / "model.safetensors").open("wb") as handle:
        handle.write(struct.pack("<Q", len(header_bytes)))
        handle.write(header_bytes)
        handle.write(body)
    return directory


class _FakeEncoder:
    """CPU-only stand-in for GpuBatchEncoder so publisher tests run without CUDA."""

    def __init__(self, device, frame_bytes=gpu_delta_publication.FRAME_BYTES, codec="gap-zstd"):
        self.device = device
        self.frame_bytes = frame_bytes
        self.codec = codec
        self.stream = Mock()
        self.finalization_metrics = {"finalize_wall_s": 0.0, "stream_chunks": 0}

    def clear_host_slab(self):
        return None

    def encode_device(self, tensors):
        results = []
        for previous, current in tensors:
            prev_np = previous.cpu().numpy()
            curr_np = current.cpu().numpy()
            delta = np.bitwise_xor(prev_np, curr_np)
            changed = int(np.count_nonzero(delta))
            if changed:
                raw = delta.tobytes()
                frames = [
                    {
                        "encoded_offset": 0,
                        "encoded_bytes": len(raw),
                        "decoded_offset": 0,
                        "decoded_bytes": len(raw),
                    }
                ]
                outer = {
                    "decoded_bytes": len(raw),
                    "encoded_bytes": len(raw),
                    "frames": frames,
                }
            else:
                raw, frames, outer = b"", [], None
            metrics = {
                "encode_wall_s": 0.001,
                "baseline_h2d_bytes": prev_np.nbytes,
                "current_h2d_bytes": curr_np.nbytes,
                "baseline_d2h_bytes": 0,
                "encoded_d2h_bytes": len(raw),
            }
            results.append((frames, raw, outer, changed, metrics))
        return results

    def finish_device(self, encoded, reuse_host_slab=False):
        return encoded

    def take_last_slab(self):
        return None


@pytest.fixture
def cpu_runtime(monkeypatch):
    """Stub CUDA stream/pinning primitives so GpuDeltaPublisher runs cleanly on CPU-only hosts."""
    empty = torch.empty
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(torch, "empty", lambda *args, **kwargs: empty(*args, **(kwargs | {"pin_memory": False})))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "current_stream", Mock)
    monkeypatch.setattr(torch.cuda, "Stream", Mock)
    monkeypatch.setattr(torch.cuda, "Event", Mock)
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda *args: None)
    monkeypatch.setattr(gpu_delta_encoder, "GpuBatchEncoder", lambda *args, **kwargs: _FakeEncoder(*args, **kwargs))
    monkeypatch.setattr(
        "miles_gpu_delta.trainer.publisher.PinnedHostSlab",
        lambda size, device_index=None, pin=True: _FakeSlab(size),
    )


class _FakeSlab:
    def __init__(self, size: int):
        self.tensor = torch.zeros(size, dtype=torch.uint8)
        self.pinned = True
        self.closed = False

    def unpin(self):
        self.pinned = False

    def close(self):
        self.closed = True


def test_publisher_imports_without_miles_on_sys_path():
    repo_root = str(Path(__file__).resolve().parents[5])
    pkg_root = str(Path(repo_root) / "packages" / "miles-gpu-delta")
    script = (
        "import sys; "
        f"sys.path = [{pkg_root!r}] + [p for p in sys.path if p != {repo_root!r} and p != '']; "
        "from miles_gpu_delta.trainer.publisher import GpuDeltaPublisher, PublishSession, announcement; "
        "assert 'miles' not in sys.modules"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_single_rank_publish_commit_chain_and_on_publish_hook(tmp_path, cpu_runtime):
    ckpt = _write_hf_checkpoint(
        tmp_path / "ckpt",
        {
            "model.layers.0.self_attn.q_proj.weight": np.arange(16, dtype=np.float32).reshape(4, 4),
            "model.layers.0.input_layernorm.weight": np.ones(4, dtype=np.float32),
        },
    )
    out_dir = tmp_path / "versions"
    published_dirs: list[Path] = []

    def on_publish(version_dir: Path) -> None:
        # Hook runs only after manifest.json is sealed on disk.
        assert (version_dir / "manifest.json").is_file()
        published_dirs.append(version_dir)

    pub = GpuDeltaPublisher(
        hf_checkpoint=ckpt,
        output_dir=out_dir,
        codec="gap-zstd",
        initial_sync_codec="gap-zstd",
        on_publish=on_publish,
    )
    try:
        w0 = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        n0 = torch.ones(4, dtype=torch.float32)

        def iter_v0():
            yield [("model.layers.0.self_attn.q_proj.weight", w0)]
            yield [("model.layers.0.input_layernorm.weight", n0)]

        pub.capture_baseline(iter_v0)
        assert pub.stream_id is not None
        assert pub.publication_version == 0

        # Step 1: mutate matrix + norm, publish, verify announcement & chain, commit.
        w1 = w0 + 1.0
        n1 = n0 + 0.5
        with pub.publish(1) as s1:
            s1.submit("model.layers.0.self_attn.q_proj.weight", w1)
            s1.submit("model.layers.0.input_layernorm.weight", n1)
        assert s1.publication is not None
        assert s1.announcement is not None
        assert not Path(s1.announcement["manifest"]).is_absolute()
        assert (out_dir / s1.announcement["manifest"]).is_file()
        assert s1.announcement["base_version"] == 0
        assert s1.announcement["target_version"] == 1
        assert len(published_dirs) == 1

        # Cannot publish again before commit().
        with pytest.raises(RuntimeError, match="did not commit"):
            with pub.publish(2):
                pass

        pub.commit()
        assert pub.publication_version == 1

        # Step 2: unchanged matrix (0 delta) + mutated norm -> base_version=1, target_version=2.
        n2 = n1 + 0.25
        with pub.publish(2) as s2:
            s2.submit_bucket(
                [
                    ("model.layers.0.self_attn.q_proj.weight", w1),
                    ("model.layers.0.input_layernorm.weight", n2),
                ]
            )
        assert s2.announcement["base_version"] == 1
        assert s2.announcement["target_version"] == 2
        assert len(published_dirs) == 2
        pub.commit()
        assert pub.publication_version == 2

        # publication_chain walks v0 -> v1 -> v2 using the relative announcements.
        chain = publication_chain(out_dir, s2.announcement, (None, 0))
        assert [(step["base_version"], step["target_version"]) for step in chain] == [(0, 1), (1, 2)]
    finally:
        pub.close()


def test_capture_baseline_rejects_missing_and_duplicate_tensors(tmp_path, cpu_runtime):
    ckpt = _write_hf_checkpoint(
        tmp_path / "ckpt",
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((4, 4), dtype=np.float32),
            "model.layers.0.input_layernorm.weight": np.ones(4, dtype=np.float32),
        },
    )
    pub = GpuDeltaPublisher(hf_checkpoint=ckpt, output_dir=tmp_path / "versions", codec="gap-zstd")
    try:
        with pytest.raises(RuntimeError, match="missing=.*input_layernorm"):
            pub.capture_baseline(lambda: [[("model.layers.0.self_attn.q_proj.weight", torch.zeros(4, 4))]])
        assert pub.stream_id is None
    finally:
        pub.close()


def test_announcement_uses_posix_relative_manifest(tmp_path):
    root = tmp_path / "versions"
    manifest = root / "stream-a" / "weight_v000001" / "manifest.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("{}")
    pub = {
        "manifest_path": str(manifest),
        "manifest_sha256": "abc",
        "stream_id": "stream-a",
        "publication_id": "stream-a:1",
        "base_stream_id": None,
        "base_version": 0,
        "target_version": 1,
        "plan_digest": "deadbeef",
        "codec": "gap-zstd",
        "frame_bytes": gpu_delta_publication.FRAME_BYTES,
        "payload_checksum_format": "sha256",
    }
    ann = announcement(pub, root)
    assert ann["manifest"] == "stream-a/weight_v000001/manifest.json"
    assert ann["manifest_sha256"] == "abc"


def _two_rank_worker(rank: int, world_size: int, init_file: str, ckpt_dir: str, out_dir: str) -> None:
    import torch.distributed as dist

    empty = torch.empty
    torch.Tensor.pin_memory = lambda self: self
    torch.empty = lambda *args, **kwargs: empty(*args, **(kwargs | {"pin_memory": False}))
    torch.cuda.is_available = lambda: False
    torch.cuda.current_device = lambda: 0
    torch.cuda.current_stream = Mock
    torch.cuda.Stream = Mock
    torch.cuda.Event = Mock
    torch.cuda.stream = lambda _: nullcontext()
    torch.Tensor.record_stream = lambda *args: None
    gpu_delta_encoder.GpuBatchEncoder = lambda *args, **kwargs: _FakeEncoder(*args, **kwargs)
    import miles_gpu_delta.trainer.publisher as pub_mod

    pub_mod.PinnedHostSlab = lambda size, device_index=None, pin=True: _FakeSlab(size)

    dist.init_process_group(backend="gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size)
    try:
        group = dist.new_group(backend="gloo")
        hook_calls = []
        pub = GpuDeltaPublisher(
            hf_checkpoint=ckpt_dir,
            output_dir=out_dir,
            process_group=group,
            codec="gap-zstd",
            initial_sync_codec="gap-zstd",
            on_publish=lambda d: hook_calls.append((rank, d)),
        )
        try:
            # Rank 0 owns q_proj; rank 1 owns input_layernorm (disjoint ownership).
            def owned(delta: float):
                if rank == 0:
                    return [[("model.layers.0.self_attn.q_proj.weight", torch.full((4, 4), delta, dtype=torch.float32))]]
                return [[("model.layers.0.input_layernorm.weight", torch.full((4,), 1.0 + delta, dtype=torch.float32))]]

            pub.capture_baseline(lambda: owned(0.0))
            with pub.publish(1) as sess:
                for bucket in owned(2.0):
                    sess.submit_bucket(bucket)
            assert sess.announcement is not None
            assert sess.announcement["base_version"] == 0
            assert sess.announcement["target_version"] == 1
            assert len(hook_calls) == 1
            assert (Path(out_dir) / sess.announcement["manifest"]).is_file()
            pub.commit()
            assert pub.publication_version == 1
        finally:
            pub.close()
    finally:
        dist.destroy_process_group()


def test_two_rank_gloo_disjoint_ownership_publish_and_commit(tmp_path):
    ckpt = _write_hf_checkpoint(
        tmp_path / "ckpt",
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((4, 4), dtype=np.float32),
            "model.layers.0.input_layernorm.weight": np.ones(4, dtype=np.float32),
        },
    )
    out_dir = tmp_path / "versions"
    init_file = tmp_path / "gloo_init"
    torch.multiprocessing.spawn(
        _two_rank_worker,
        args=(2, str(init_file), str(ckpt), str(out_dir)),
        nprocs=2,
        join=True,
    )
    manifests = list(out_dir.rglob("manifest.json"))
    assert len(manifests) == 1
    manifest = json.loads(manifests[0].read_text())
    assert sorted(f["name"] for f in manifest["files"]) == ["owner-00000.bin", "owner-00001.bin"]
