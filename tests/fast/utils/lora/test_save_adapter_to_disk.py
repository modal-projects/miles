import pytest
import safetensors.torch
import torch

from miles.utils.lora import io as lora_io
from miles.utils.lora.utils import save_adapter_to_disk


def test_a_crash_mid_write_leaves_no_truncated_adapter(tmp_path, monkeypatch):
    # an RL --save writes its PEFT export into the committed dir, where rollout-only engines read it
    def crash(path, tensors, **kwargs):
        with open(path, "wb") as f:
            f.write(b"truncated")
        raise OSError("disk full")

    monkeypatch.setattr(lora_io, "write_safetensors_file", crash)
    with pytest.raises(OSError, match="disk full"):
        save_adapter_to_disk(tmp_path, {"r": 2}, {"w": torch.zeros(2)})
    assert not (tmp_path / "adapter_model.safetensors").exists()
    assert not (tmp_path / "adapter_model.safetensors.partial").exists()


def test_save_adapter_to_disk_round_trips_bf16_and_mixed_tensors(tmp_path):
    tensors = {
        "a.lora_A.weight": torch.randn(8, 32, dtype=torch.bfloat16),
        "a.lora_B.weight": torch.randn(32, 8, dtype=torch.bfloat16).t(),  # non-contiguous
        "b.scale": torch.tensor(1.5, dtype=torch.float32),
    }
    save_adapter_to_disk(tmp_path, {"r": 8, "lora_alpha": 16}, tensors)
    loaded = safetensors.torch.load_file(str(tmp_path / "adapter_model.safetensors"))
    assert sorted(loaded) == sorted(tensors)
    for k, expected in tensors.items():
        assert loaded[k].dtype == expected.dtype
        assert loaded[k].shape == expected.shape
        assert torch.equal(loaded[k], expected.contiguous())
