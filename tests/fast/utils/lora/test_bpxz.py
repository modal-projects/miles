import json
import os
import struct

import numpy as np
import pytest
import safetensors.torch
import torch

from miles.utils.lora.bpxz import (
    BPXZ_MAGIC,
    BpxzShardEncoder,
    apply_bpxz_delta,
    build_safetensors_layout,
    pack_flat_u8,
    parse_bpxz_header,
    zstd_available,
)

pytestmark = pytest.mark.skipif(not zstd_available(), reason="zstandard not installed")


def _perturb_bf16(tensors: dict[str, torch.Tensor], seed: int, lo_prob: float = 0.6, hi_prob: float = 0.005):
    rng = np.random.default_rng(seed)
    out = {}
    for k, v in tensors.items():
        if v.dtype != torch.bfloat16:
            out[k] = v.clone()
            continue
        u16 = v.contiguous().view(torch.uint16).numpy().copy()
        flat = u16.reshape(-1)
        lo_m = rng.random(flat.size) < lo_prob
        hi_m = rng.random(flat.size) < hi_prob
        flat[lo_m] ^= rng.integers(1, 32, size=int(lo_m.sum()), dtype=np.uint16)
        flat[hi_m] ^= np.uint16(0x0100)
        out[k] = torch.from_numpy(u16).view(torch.bfloat16)
    return out


def test_bpxz_multi_step_chain_bit_exact_and_compresses(tmp_path):
    torch.manual_seed(0)
    v0 = {
        "layer0.lora_A.weight": torch.randn(32, 256, dtype=torch.bfloat16),
        "layer0.lora_B.weight": torch.randn(256, 32, dtype=torch.bfloat16),
        "layer1.experts.lora_B.weight": torch.randn(16, 128, 32, dtype=torch.bfloat16),
        "odd_bytes": torch.tensor([1, 2, 3], dtype=torch.uint8),
    }
    v1 = _perturb_bf16(v0, seed=1)
    v2 = _perturb_bf16(v1, seed=2)
    v3 = _perturb_bf16(v2, seed=3)

    enc = BpxzShardEncoder(enabled=True, min_bytes=0, keyframe_interval=3, chunk_bytes=32 * 1024)
    paths = []
    is_kf = []
    for idx, step_tensors in enumerate((v0, v1, v2, v3)):
        vname = f"lora_v{idx}"
        vdir = tmp_path / vname
        vdir.mkdir()
        p, kf = enc.write_shard(vdir, vname, "adapter_model-00000.safetensors", step_tensors)
        paths.append(p)
        is_kf.append(kf)

    # Keyframe on v0 (compressed BF16 keyframe), deltas on v1/v2, rollover keyframe on v3!
    assert is_kf == [True, False, False, True]
    assert paths[0].name == "adapter_model-00000.safetensors.bpxz"
    assert paths[1].name == "adapter_model-00000.safetensors.bpxz"
    assert paths[2].name == "adapter_model-00000.safetensors.bpxz"
    assert paths[3].name == "adapter_model-00000.safetensors.bpxz"

    # Compressed keyframes have base_rel=None and shrink standalone BF16 shards significantly;
    # delta shards must be even smaller than raw bytes.
    _, arrs0, _, data_bytes = build_safetensors_layout(v0)
    raw0 = pack_flat_u8(arrs0, data_bytes)
    assert paths[0].stat().st_size < data_bytes * 0.85
    assert paths[1].stat().st_size < data_bytes * 0.55
    assert paths[2].stat().st_size < data_bytes * 0.55
    assert paths[3].stat().st_size < data_bytes * 0.85

    b0 = paths[0].read_bytes()
    meta0, _, _ = parse_bpxz_header(b0)
    assert meta0["base_rel"] is None
    assert np.array_equal(apply_bpxz_delta(None, b0), raw0)

    # Embedded safetensors header matches plain safetensors prefix identically.
    b1 = paths[1].read_bytes()
    assert b1[:8] == BPXZ_MAGIC
    meta1, st_prefix1, _ = parse_bpxz_header(b1)
    assert meta1["base_rel"] == "../lora_v0/adapter_model-00000.safetensors.bpxz"
    (hdr_len,) = struct.unpack("<Q", st_prefix1[:8])
    hdr = json.loads(st_prefix1[8 : 8 + hdr_len])
    assert sorted(hdr) == sorted(v0)

    # Sequential reconstruction v0 -> v1 -> v2 must be 100% bit-exact.
    rec0 = apply_bpxz_delta(None, b0)
    rec1 = apply_bpxz_delta(rec0, b1)
    rec2 = apply_bpxz_delta(rec1, paths[2].read_bytes())

    _, arrs1, _, _ = build_safetensors_layout(v1)
    _, arrs2, _, _ = build_safetensors_layout(v2)
    _, arrs3, _, _ = build_safetensors_layout(v3)
    assert np.array_equal(rec0, raw0)
    assert np.array_equal(rec1, pack_flat_u8(arrs1, data_bytes))
    assert np.array_equal(rec2, pack_flat_u8(arrs2, data_bytes))
    # v3 standalone compressed keyframe decodes without any base.
    meta3, _, _ = parse_bpxz_header(paths[3].read_bytes())
    assert meta3["base_rel"] is None
    assert np.array_equal(apply_bpxz_delta(None, paths[3].read_bytes()), pack_flat_u8(arrs3, data_bytes))


def test_bpxz_falls_back_to_keyframe_when_incompressible(tmp_path):
    rng = np.random.default_rng(123)
    v0 = {"w": torch.from_numpy(rng.integers(0, 65535, size=(128, 128), dtype=np.uint16)).view(torch.bfloat16)}
    # Completely uncorrelated random weights -> XOR is pure noise -> must fall back to plain keyframe!
    v1 = {"w": torch.from_numpy(rng.integers(0, 65535, size=(128, 128), dtype=np.uint16)).view(torch.bfloat16)}

    enc = BpxzShardEncoder(enabled=True, min_bytes=0, keyframe_interval=8, chunk_bytes=16 * 1024)
    (tmp_path / "v0").mkdir()
    (tmp_path / "v1").mkdir()
    p0, kf0 = enc.write_shard(tmp_path / "v0", "v0", "adapter_model-00000.safetensors", v0)
    p1, kf1 = enc.write_shard(tmp_path / "v1", "v1", "adapter_model-00000.safetensors", v1)
    assert kf0 is True and kf1 is True
    assert p0.name == "adapter_model-00000.safetensors"
    assert p1.name == "adapter_model-00000.safetensors"
    assert torch.equal(
        safetensors.torch.load_file(str(p1))["w"].view(torch.uint16),
        v1["w"].view(torch.uint16),
    )
    assert os.path.getsize(p1) > 0


def test_bpxz_falls_back_to_keyframe_when_prev_shard_deleted_or_version_repeats(tmp_path):
    torch.manual_seed(7)
    v0 = {"w": torch.randn(64, 128, dtype=torch.bfloat16)}
    v1 = _perturb_bf16(v0, seed=1)
    v2 = _perturb_bf16(v1, seed=2)

    enc = BpxzShardEncoder(enabled=True, min_bytes=0, keyframe_interval=8, chunk_bytes=16 * 1024)
    (tmp_path / "v0").mkdir()
    (tmp_path / "v1").mkdir()
    (tmp_path / "v2").mkdir()
    p0, kf0 = enc.write_shard(tmp_path / "v0", "v0", "adapter_model-00000.safetensors", v0)
    assert kf0 is True and p0.is_file()

    # Repeating the same version_name must never produce a self-referential delta.
    p0_rep, kf0_rep = enc.write_shard(tmp_path / "v0", "v0", "adapter_model-00000.safetensors", v0)
    assert kf0_rep is True
    assert parse_bpxz_header(p0_rep.read_bytes())[0]["base_rel"] is None

    # Normal delta on v1, then simulate commit failure deleting v1's physical directory.
    p1, kf1 = enc.write_shard(tmp_path / "v1", "v1", "adapter_model-00000.safetensors", v1)
    assert kf1 is False and p1.name == "adapter_model-00000.safetensors.bpxz"
    p1.unlink()

    # Next export v2 sees missing v1 base and emits a clean self-contained keyframe.
    p2, kf2 = enc.write_shard(tmp_path / "v2", "v2", "adapter_model-00000.safetensors", v2)
    assert kf2 is True
    meta2, _, _ = parse_bpxz_header(p2.read_bytes())
    assert meta2["base_rel"] is None
    _, arrs2, _, data_bytes = build_safetensors_layout(v2)
    assert np.array_equal(apply_bpxz_delta(None, p2.read_bytes()), pack_flat_u8(arrs2, data_bytes))


def test_bpxz_step0_zeros_and_preserve_order_zero_copy_slab(tmp_path):
    torch.manual_seed(11)
    # Step 0 LoRA: lora_A is BF16 randn, lora_B is all zeros -> massive compressed keyframe win (>3x).
    slab = torch.empty((32 * 256 + 256 * 32) * 2, dtype=torch.uint8)
    a0 = slab[: 32 * 256 * 2].view(torch.bfloat16).view(32, 256)
    b0 = slab[32 * 256 * 2 :].view(torch.bfloat16).view(256, 32)
    a0.copy_(torch.randn(32, 256, dtype=torch.bfloat16))
    b0.zero_()
    v0 = {"z_lora_A": a0, "a_lora_B": b0}

    enc = BpxzShardEncoder(enabled=True, min_bytes=0, keyframe_interval=8, chunk_bytes=16 * 1024)
    (tmp_path / "v0").mkdir()
    (tmp_path / "v1").mkdir()
    p0, kf0 = enc.write_shard(tmp_path / "v0", "v0", "shard.safetensors", v0, preserve_order=True)
    assert kf0 is True and p0.name == "shard.safetensors.bpxz"
    assert p0.stat().st_size < slab.numel() * 0.45

    # Overwrite the same contiguous slab for v1 (just like PinnedStagingBuffer reuse) and verify bit-exact delta.
    b0.copy_(torch.randn(256, 32, dtype=torch.bfloat16) * 0.01)
    expected_v1 = slab.numpy().copy()
    p1, kf1 = enc.write_shard(tmp_path / "v1", "v1", "shard.safetensors", v0, preserve_order=True)
    assert kf1 is False and p1.name == "shard.safetensors.bpxz"
    rec0 = apply_bpxz_delta(None, p0.read_bytes())
    rec1 = apply_bpxz_delta(rec0, p1.read_bytes())
    assert np.array_equal(rec1, expected_v1)


def test_bpxz_noisy_step_prefers_compressed_keyframe_over_worse_delta(tmp_path):
    torch.manual_seed(42)
    # Two completely independent BF16 tensors (large step / reset): delta is ~0.72x, standalone BP keyframe is ~0.68x.
    v0 = {"w": torch.randn(256, 256, dtype=torch.bfloat16)}
    v1 = {"w": torch.randn(256, 256, dtype=torch.bfloat16)}
    enc = BpxzShardEncoder(enabled=True, min_bytes=0, keyframe_interval=32, chunk_bytes=32 * 1024)
    (tmp_path / "v0").mkdir()
    (tmp_path / "v1").mkdir()
    p0, kf0 = enc.write_shard(tmp_path / "v0", "v0", "shard.safetensors", v0)
    p1, kf1 = enc.write_shard(tmp_path / "v1", "v1", "shard.safetensors", v1)
    assert kf0 is True and kf1 is True
    assert p1.name == "shard.safetensors.bpxz"
    assert parse_bpxz_header(p1.read_bytes())[0]["base_rel"] is None
    _, arrs1, _, data_bytes = build_safetensors_layout(v1)
    assert np.array_equal(apply_bpxz_delta(None, p1.read_bytes()), pack_flat_u8(arrs1, data_bytes))
