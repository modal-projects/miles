"""Native LoRA on a GatedDeltaNet's input projections, which the core runs as one GEMM in ``project``."""

from __future__ import annotations

from collections.abc import Sequence
import os

import torch
import torch.nn as nn

from miles.backends.megatron_utils.lora.native.distributed import apply_lora_dropout
from miles.backends.megatron_utils.lora.native.modules.linear import (
    LoRASplitAdapter,
    NativeMultiLoRAAdapter,
    _as_token_rows,
    _fused_add_scaled_b,
    _PackSplitLoRABFn,
)
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec


def use_fused_gdn_lora() -> bool:
    """Whether the fused GDN in_proj LoRA fast path is active (MILES_FUSED_GDN_LORA, default 1)."""
    raw = os.environ.get("MILES_FUSED_GDN_LORA")
    if raw is None or raw == "":
        return True
    return raw.strip().lower() not in ("0", "false", "off", "no")


class LoRAGDNInProj(LoRASplitAdapter):
    """Independent q / k / v / z / b / a adapters over a Qwen3.5 GDN's ``in_proj_qkv`` / ``z`` / ``b`` / ``a``.

    Each TP rank's key heads are a contiguous slice of the HF rows, so every component is column parallel
    in HF row order; the q / k / v delta is then regrouped into the conv's group-major rows.
    """

    def __init__(
        self,
        *,
        hf_prefix: str,
        gdn: nn.Module,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
    ):
        # megatron_to_hf loads every converter; argument parsing imports this module (#4201)
        from miles.backends.megatron_utils.megatron_to_hf.linear_attn_layout import group_major

        local = gdn.local
        rows_by_param_prefix = {
            "q": local.key_dim,
            "k": local.key_dim,
            "v": local.value_dim,
            "z": local.value_dim,
            "b": local.num_v_heads,
            "a": local.num_v_heads,
        }
        reference = gdn.in_proj_qkv.weight
        super().__init__(
            hf_prefix=hf_prefix,
            reference=reference,
            context=context,
            projections=projections,
            rows_by_param_prefix=rows_by_param_prefix,
        )
        flat_qkv = torch.arange(local.qkv_dim, device=reference.device)
        group_major_qkv = group_major(list(flat_qkv.split([local.key_dim, local.key_dim, local.value_dim])), local)
        rest = torch.arange(local.qkv_dim, sum(rows_by_param_prefix.values()), device=reference.device)
        out_perm = torch.cat([group_major_qkv, rest])
        self.register_buffer("out_perm", out_perm, persistent=False)
        self.register_buffer("inv_perm", torch.argsort(out_perm), persistent=False)
        self.register_buffer("qkv_perm", group_major_qkv, persistent=False)
        self.register_buffer("inv_qkv_perm", torch.argsort(group_major_qkv), persistent=False)
        self._qkv_dim = local.qkv_dim
        self._qkv_names = tuple(name for name in self._active if name in ("q", "k", "v"))
        qkv_offsets = {
            "q": (0, local.key_dim),
            "k": (local.key_dim, local.key_dim),
            "v": (2 * local.key_dim, local.value_dim),
        }
        self._qkv_starts = tuple(qkv_offsets[name][0] for name in self._qkv_names)
        self._qkv_lens = tuple(qkv_offsets[name][1] for name in self._qkv_names)
        self._active_index = {name: idx for idx, name in enumerate(self._active)}

    def _use_sp_bottleneck_gather(self) -> bool:
        # GDN has already moved x into the TP region before gdn.project(x).
        return False

    def _packed_qkv_b(self, scale: float = 1.0) -> torch.Tensor:
        bs = tuple(
            getattr(self, f"{name}_B")  # config-access-exempt: active GDN qkv component selects its B parameter
            for name in self._qkv_names
        )
        return _PackSplitLoRABFn.apply(
            self._qkv_dim,
            self.context.lora.rank,
            scale,
            self.qkv_perm,
            self.inv_qkv_perm,
            self._qkv_starts,
            self._qkv_lens,
            *bs,
        )

    def _packed_single_b(self, name: str, scale: float = 1.0) -> torch.Tensor:
        b = getattr(self, f"{name}_B")  # config-access-exempt: active GDN projection selects its B parameter
        return b if scale == 1.0 else b * scale

    def apply_projections_delta(self, projections, x: torch.Tensor, gdn: nn.Module):
        """Apply LoRA deltas directly to ``(qkv, gate, beta_logits, decay)`` without concatenating or
        permuting full activation tensors."""
        qkv, gate, beta, decay = projections
        down = self.project_down(self.prepare_input(x, gdn))
        rank = self.context.lora.rank
        scale = self.context.lora.scale
        if self._qkv_names:
            qkv_down = down[..., : len(self._qkv_names) * rank]
            qkv_b = self._packed_qkv_b()
            qkv = _fused_add_scaled_b(qkv, qkv_down, qkv_b, scale)
        if "z" in self._active_index:
            idx = self._active_index["z"]
            z_down = down[..., idx * rank : (idx + 1) * rank]
            gate = _fused_add_scaled_b(gate, z_down, self._packed_single_b("z"), scale)
        if "b" in self._active_index:
            idx = self._active_index["b"]
            b_down = down[..., idx * rank : (idx + 1) * rank]
            beta = _fused_add_scaled_b(beta, b_down, self._packed_single_b("b"), scale)
        if "a" in self._active_index:
            idx = self._active_index["a"]
            a_down = down[..., idx * rank : (idx + 1) * rank]
            decay = _fused_add_scaled_b(decay, a_down, self._packed_single_b("a"), scale)
        result = (qkv, gate, beta, decay)
        return result if type(projections) is tuple else type(projections)(*result)

    def _branch_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        # the layer has already moved x into the TP region for the projection GEMM
        return apply_lora_dropout(x, self.context, base_module.training)

    def _pack(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.index_select(-1, self.out_perm)

    def weight_deltas(self):
        (gdn,) = self._hosts
        reference = gdn.in_proj_qkv.weight
        group_major_qkv = self.out_perm[: gdn.local.qkv_dim]
        slots_by_host = (
            (gdn.in_proj_qkv, ("q", "k", "v"), group_major_qkv),
            (gdn.in_proj_z, ("z",), None),
            (gdn.in_proj_b, ("b",), None),
            (gdn.in_proj_a, ("a",), None),
        )
        for host, names, rows in slots_by_host:
            yield host.weight, lambda names=names, rows=rows: self._host_weight_delta(names, rows, reference)

    def _host_weight_delta(
        self, names: tuple[str, ...], rows: torch.Tensor | None, reference: torch.Tensor
    ) -> torch.Tensor:
        """One host's slice of ``_packed_weight_delta``, without the other hosts' ``B @ A``."""
        delta = torch.cat([self._slot_weight_delta(name, reference) for name in names], dim=0)
        if rows is not None:
            delta = delta.index_select(0, rows)
        return self.context.lora.scale * delta


def _apply_multi_lora_gdn_projections(
    adapter: NativeMultiLoRAAdapter, projections, x: torch.Tensor, gdn: nn.Module
):
    """Multi-LoRA GDN in_proj: 1 grouped_mm for down, then independent per-output grouped_mm + add onto
    ``(qkv, gate, beta, decay)`` with zero full-activation cat/index_select/split."""
    a0: LoRAGDNInProj = adapter.adapters[0]
    rows = _as_token_rows(a0.prepare_input(x, gdn))
    down = adapter._grouped_project_down(rows)
    rank = a0.context.lora.rank
    qkv, gate, beta, decay = projections
    if a0._qkv_names:
        qkv_down = down[:, : len(a0._qkv_names) * rank]
        qkv = adapter._grouped_up_add(qkv, qkv_down, lambda slot_a, sc: slot_a._packed_qkv_b(scale=sc))
    if "z" in a0._active_index:
        idx = a0._active_index["z"]
        z_down = down[:, idx * rank : (idx + 1) * rank]
        gate = adapter._grouped_up_add(gate, z_down, lambda slot_a, sc: slot_a._packed_single_b("z", scale=sc))
    if "b" in a0._active_index:
        idx = a0._active_index["b"]
        b_down = down[:, idx * rank : (idx + 1) * rank]
        beta = adapter._grouped_up_add(beta, b_down, lambda slot_a, sc: slot_a._packed_single_b("b", scale=sc))
    if "a" in a0._active_index:
        idx = a0._active_index["a"]
        a_down = down[:, idx * rank : (idx + 1) * rank]
        decay = adapter._grouped_up_add(decay, a_down, lambda slot_a, sc: slot_a._packed_single_b("a", scale=sc))
    result = (qkv, gate, beta, decay)
    return result if type(projections) is tuple else type(projections)(*result)


def attach_projection_delta(gdn: nn.Module, adapter: LoRAGDNInProj | NativeMultiLoRAAdapter) -> None:
    """Add the adapter's delta to the GDN's q/k/v, z, b and a projections, which ``project`` computes."""
    original = gdn.project

    def _fallback_project(x):
        projections = original(x)
        deltas = adapter(x, gdn).split(gdn.in_proj_widths, dim=-1)
        result = tuple(
            adapter.add_delta(projection, delta) for projection, delta in zip(projections, deltas, strict=True)
        )
        return result if type(projections) is tuple else type(projections)(*result)

    if isinstance(adapter, LoRAGDNInProj):

        def project(x):
            if use_fused_gdn_lora():
                return adapter.apply_projections_delta(original(x), x, gdn)
            return _fallback_project(x)

    elif isinstance(adapter, NativeMultiLoRAAdapter) and isinstance(adapter.adapters[0], LoRAGDNInProj):

        def project(x):
            if use_fused_gdn_lora():
                return _apply_multi_lora_gdn_projections(adapter, original(x), x, gdn)
            return _fallback_project(x)

    else:
        project = _fallback_project

    gdn.project = project
    if isinstance(adapter, NativeMultiLoRAAdapter):

        def _capture_routing() -> tuple[int, ...] | None:
            saved = adapter.token_counts_by_slot
            return tuple(saved) if saved is not None else None

        def _restore_routing(saved: tuple[int, ...] | list[int] | None) -> tuple[int, ...] | None:
            prev = adapter.token_counts_by_slot
            adapter.token_counts_by_slot = tuple(saved) if saved is not None else None
            return prev

        gdn._capture_multi_lora_routing = _capture_routing
        gdn._restore_multi_lora_routing = _restore_routing
    adapter.bind_host(gdn)
