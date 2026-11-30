"""PEFT, sampler and external (official Tinker) exports, written from whole HF-keyed tensors on one process."""

import json
import math
import os
import struct
from collections.abc import Sequence
from dataclasses import replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import safetensors.torch
import torch

from miles.backends.training_utils.checkpoint.adapter.commit import _fsync, _rename_noreplace
from miles.backends.training_utils.checkpoint.adapter.key_mapping import (
    SAMPLER_EXPERT_NAMES_BY_HF,
    fuse_lora_b,
    fused_leaves,
    map_hf_keys_to_peft_export_keys,
    map_hf_keys_to_peft_keys,
    map_hf_keys_to_tinker_keys,
    shared_export_modules,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization import (
    AdapterParametrization,
    write_parametrization,
)
from miles.backends.training_utils.checkpoint.adapter.parametrization_conversion import (
    apply_parametrization_conversion,
    is_shared_expert_side,
    plan_parametrization_conversion,
)
from miles.backends.training_utils.checkpoint.adapter.readers import ExportFactor
from miles.backends.training_utils.checkpoint.adapter.source_error import AdapterSourceError
from miles.utils.lora.hf_lora_targets import HfLoraTargets
from miles.utils.lora.utils import get_adapter_target_modules, save_adapter_to_disk


def _components_without_plain_peft_form(parametrization: AdapterParametrization, targets: HfLoraTargets) -> list[str]:
    """Targeted components of an HF-fused module that do not share one A with every component of that module."""
    lonely = []
    for module in parametrization.target_modules:
        parent, _, leaf = module.rpartition(".")
        components = next((c for c in fused_leaves(parent, targets).values() if leaf in c), None)
        if components is None:
            continue
        members = {f"{parent}.{c}" for c in components}
        if not any(members <= set(group) for group in parametrization.shared_lora_a_groups):
            lonely.append(module)
    return sorted(lonely)


def has_plain_peft_form(parametrization: AdapterParametrization, targets: HfLoraTargets) -> bool:
    """Whether ``write_peft_adapter`` can name every tensor: HF has a module for a fused projection's components only
    when they share one A (e.g. canonical_lora's own A per GDN in_proj_q/k/v has none)."""
    return not _components_without_plain_peft_form(parametrization, targets)


def _expand_shared_lora_a(
    weights: dict[str, torch.Tensor], parametrization: AdapterParametrization, targets: HfLoraTargets
) -> dict:
    """Each module gets its own A, except that an HF-fused module whose components share A goes back to its name."""
    expanded = dict(weights)
    for group in parametrization.shared_lora_a_groups:
        shared_a = expanded.pop(f"{group[0]}.lora_A")
        for module, members in shared_export_modules(group, targets):
            # safetensors refuses tensors that share storage
            expanded[f"{module}.lora_A"] = shared_a.clone()
            if len(members) > 1:
                expanded[f"{module}.lora_B"] = fuse_lora_b(
                    module, [expanded.pop(f"{m}.lora_B") for m in members], targets
                )
    return expanded


def _packed_experts(expanded: dict[str, torch.Tensor]) -> set[str]:
    """The ``.experts`` modules whose gate / up went back to one packed ``gate_up_proj``; they stay stacked 3D."""
    return {
        key.removesuffix(".gate_up_proj.lora_A") for key in expanded if key.endswith(".experts.gate_up_proj.lora_A")
    }


def _stays_stacked(key: str, packed: set[str], targets: HfLoraTargets) -> bool:
    # a packed family's HF down_proj is one 3D tensor whether or not gate_up_proj is adapted
    is_packed_down = targets.packed_expert_gate_up_layout is not None and ".experts.down_proj." in f"{key}."
    return _experts_module(key) in packed or is_packed_down


def _experts_module(key: str) -> str:
    return key.rsplit(".", 2)[0]


def _adapter_config(parametrization: AdapterParametrization, tensor_names, lora_dropout: float) -> dict:
    assert parametrization.lora_alpha is not None, "lora_alpha must be resolved before an export is written"
    return {
        "peft_type": "LORA",
        "r": parametrization.lora_rank,
        "lora_alpha": parametrization.lora_alpha,
        "target_modules": get_adapter_target_modules(tensor_names),
        "lora_dropout": lora_dropout,
        "bias": "none",
        "task_type": "CAUSAL_LM",
    }


def write_peft_adapter(
    directory: Path,
    weights: dict[str, torch.Tensor],
    parametrization: AdapterParametrization,
    targets: HfLoraTargets,
    stacked_keys: frozenset[str] | None = None,
    *,
    lora_dropout: float,
) -> None:
    """bf16 PEFT with per-expert 2D tensors (experts re-packed into ``gate_up_proj`` stay stacked).

    ``stacked_keys``: the HF keys a backend's export named as one stacked tensor, which stay stacked; without it, the
    model family's packed layout decides.
    """
    # HF PEFT has no shared-outer form: every expert gets its own copy of the shared side
    per_expert = replace(parametrization, experts_shared_outer_loras=False)
    steps = plan_parametrization_conversion(parametrization, per_expert, source_dtype=torch.float32)
    weights = apply_parametrization_conversion(weights, steps)
    tensors = {}
    expanded = _expand_shared_lora_a(weights, per_expert, targets)
    lonely = _components_without_plain_peft_form(parametrization, targets)
    assert not lonely, (
        f"{lonely} are components of an HF-fused module with their own lora_A: this parametrization has no "
        "plain-PEFT form; the adapter dir is the checkpoint"
    )
    packed = _packed_experts(expanded)
    for key, value in expanded.items():
        value = value.to(torch.bfloat16).contiguous()
        stays_stacked = key in stacked_keys if stacked_keys is not None else _stays_stacked(key, packed, targets)
        if ".experts." in key and value.dim() == 3 and not stays_stacked:
            for expert_index in range(value.shape[0]):
                tensors[map_hf_keys_to_peft_export_keys(key, expert_index)] = value[expert_index].clone()
        else:
            tensors[map_hf_keys_to_peft_export_keys(key)] = value
    save_adapter_to_disk(directory, _adapter_config(parametrization, tensors, lora_dropout), tensors)


def portable_factors(
    factors: dict[str, ExportFactor], run: AdapterParametrization, targets: HfLoraTargets, hf_config: dict
) -> dict[str, ExportFactor]:
    """Plan PEFT names and dimensions. Shared expert factors reference their singleton slice."""
    if not has_plain_peft_form(run, targets):
        raise AdapterSourceError("independently adapted components of a fused module have no plain-PEFT form")
    packed = _packed_experts(factors)
    text_config = hf_config.get("text_config") or hf_config
    count = next(
        (text_config[k] for k in ("num_experts", "num_local_experts", "n_routed_experts") if text_config.get(k)), None
    )
    modules = {key.rsplit(".", 1)[0] for key in factors}
    if not modules or run.lora_alpha is None or not math.isfinite(run.lora_alpha):
        raise AdapterSourceError("expected LoRA factors with finite alpha")
    plan = {}
    for module in sorted(modules):
        a, b = (factors.get(f"{module}.lora_{side}") for side in "AB")
        if not a or not b or len(a.shape) not in (2, 3) or len(a.shape) != len(b.shape):
            raise AdapterSourceError(f"{module}: expected paired 2D factors or expert stacks")
        if min(*a.shape, *b.shape) < 1 or (a.shape[-2], b.shape[-1]) != (run.lora_rank, run.lora_rank):
            raise AdapterSourceError(f"{module}: invalid factor dimensions for rank {run.lora_rank}")
        stacked = len(a.shape) == 3
        if ".experts." in module and not stacked and not module.split(".experts.", 1)[1].split(".", 1)[0].isdecimal():
            raise AdapterSourceError(f"{module}: compact experts require 3D factors")
        experts = (count or max(a.shape[0], b.shape[0])) if stacked else 1
        for side, factor in (("A", a), ("B", b)):
            key = f"{module}.lora_{side}"
            shared = run.experts_shared_outer_loras and (
                is_shared_expert_side(key) or key.endswith(".experts.gate_up_proj.lora_A")
            )
            if stacked and (".experts." not in key or factor.shape[0] != (1 if shared else experts)):
                raise AdapterSourceError(f"{key}: wrong expert extent {factor.shape[0]}")
            if stacked and not _stays_stacked(key, packed, targets):
                for e in range(experts):
                    plan[map_hf_keys_to_peft_export_keys(key, e)] = ExportFactor(
                        factor.shape[-2:], partial(_fixed_slice, factor, 0 if shared else e)
                    )
            else:
                if stacked and shared:
                    factor = ExportFactor((experts, *factor.shape[-2:]), partial(_fixed_slice, factor, 0))
                plan[map_hf_keys_to_peft_export_keys(key)] = factor
    return plan


def _fixed_slice(factor, expert, _unused):
    return factor.read(expert)


def write_streaming_peft_adapter(
    directory: Path,
    plan: dict[str, ExportFactor],
    run: AdapterParametrization,
    *,
    lora_dropout: float,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
) -> None:
    """Write the sorted BF16 safetensors layout in two passes and atomically publish both files."""
    if os.path.lexists(directory):
        raise FileExistsError(directory)
    entries = {}
    end = 0
    for name in sorted(plan):
        shape = plan[name].shape
        start, end = end, end + 2 * math.prod(shape)
        entries[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [start, end]}
    header = json.dumps(entries, separators=(",", ":"), ensure_ascii=False).encode()
    header += b" " * (-len(header) % 8)
    config = _adapter_config(run, plan, lora_dropout)
    if base_model_name_or_path is not None:
        config["base_model_name_or_path"] = base_model_name_or_path
    if revision is not None:
        config["revision"] = revision
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent, prefix=f".{directory.name}-") as tmp:
        stage = Path(tmp) / "adapter"
        stage.mkdir()
        weights = stage / "adapter_model.safetensors"
        with weights.open("wb") as out:
            out.write(struct.pack("<Q", len(header)))
            out.write(header)
            for name in entries:
                factor = plan[name]
                for e in range(factor.shape[0] if len(factor.shape) == 3 else 1):
                    value = factor.read(e).to(torch.bfloat16).contiguous()
                    if tuple(value.shape) != factor.shape[-2:]:
                        raise AdapterSourceError(f"{name}: factor shape changed during export")
                    out.write(memoryview(value.view(torch.uint8).numpy()))
            out.flush()
            os.fsync(out.fileno())
        with safetensors.safe_open(weights, framework="pt") as handle:
            if set(handle.keys()) != plan.keys():
                raise AdapterSourceError("incomplete PEFT export")
        (stage / "adapter_config.json").write_text(json.dumps(config, indent=2))
        _fsync(stage / "adapter_config.json")
        _fsync(stage)
        _rename_noreplace(stage, directory)
        _fsync(directory.parent)


def write_sampler_adapter(
    directory: Path,
    weights: dict[str, torch.Tensor],
    parametrization: AdapterParametrization,
    targets: HfLoraTargets,
    *,
    lora_dropout: float,
) -> None:
    """bf16 adapter sglang loads from disk; experts stay stacked 3D. Carries its parametrization, so it reads back."""
    tensors = {}
    expanded = _expand_shared_lora_a(weights, parametrization, targets)
    packed = _packed_experts(expanded)
    for key, value in expanded.items():
        name = map_hf_keys_to_peft_keys(key)
        # packed experts keep their HF names, as main's export serves them
        if not _stays_stacked(key, packed, targets):
            for hf_fragment, sglang_fragment in SAMPLER_EXPERT_NAMES_BY_HF.items():
                name = name.replace(hf_fragment, sglang_fragment)
        tensors[name] = value.to(torch.bfloat16).contiguous()
    # target_modules name the HF modules the adapter applies to, not sglang's tensor names for them
    hf_names = [map_hf_keys_to_peft_keys(key) for key in expanded]
    save_adapter_to_disk(directory, _adapter_config(parametrization, hf_names, lora_dropout), tensors)
    write_parametrization(Path(directory), parametrization)


def write_external_adapter(
    directory: Path,
    weights: dict[str, torch.Tensor],
    parametrization: AdapterParametrization,
    targets: HfLoraTargets,
    *,
    lora_dropout: float,
    age_encryption_recipients: Sequence[str] = (),
) -> None:
    """The official Tinker export: F32 under Tinker names, experts stacked 3D as the parametrization has them
    (``[1, ...]`` on a shared-outer side), and every module its own copy of a shared A (no re-fusing: Tinker trains
    the components apart). With ``age_encryption_recipients`` both files are age-encrypted to them and named ``<file>.age``.
    """
    tensors = {}
    shared_copies = {member: group[0] for group in parametrization.shared_lora_a_groups for member in group[1:]}
    for module in parametrization.target_modules:
        for factor in ("lora_A", "lora_B"):
            source = f"{shared_copies.get(module, module)}.lora_A" if factor == "lora_A" else f"{module}.lora_B"
            tensor = weights[source].float()
            # safetensors refuses two names on one storage: only a shared A's later members get their own copy
            tensors[map_hf_keys_to_tinker_keys(f"{module}.{factor}", targets)] = (
                tensor.clone() if factor == "lora_A" and module in shared_copies else tensor
            )
    # as the official export: an HF leaf list would not match the Tinker-named experts
    config = _adapter_config(parametrization, (), lora_dropout) | {
        "target_modules": "all-linear",
        "modules_to_save": None,
        "target_parameters": None,
        "base_model_name_or_path": None,
    }
    if not age_encryption_recipients:
        save_adapter_to_disk(directory, config, tensors)
        return

    # lazy: every run imports this module, and prebuilt images may lack pyrage
    import pyrage

    # the SDK documents both native age (age1...) and SSH (ssh-...) public keys
    recipients = [
        (pyrage.ssh if r.startswith("ssh-") else pyrage.x25519).Recipient.from_str(r)
        for r in age_encryption_recipients
    ]
    # encrypted in memory, one file at a time: no plaintext ever reaches the disk
    Path(directory).mkdir(parents=True, exist_ok=True)
    for name, plaintext in (
        ("adapter_config.json", lambda: json.dumps(config, indent=2).encode()),
        ("adapter_model.safetensors", lambda: safetensors.torch.save(tensors)),
    ):
        (Path(directory) / f"{name}.age").write_bytes(pyrage.encrypt(plaintext(), recipients))
