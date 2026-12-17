"""Callable linear adapter branches used by the Miles-native LoRA specs."""

from __future__ import annotations

import functools
import hashlib
import logging
import math
import os
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from miles.backends.megatron_utils.lora.native.distributed import apply_lora_dropout, branch_input, reduce_row_parallel
from miles.backends.megatron_utils.lora.native.spec.base import AttachContext, ProjectionSpec, ShardLayout
from miles_plugins.models.deepseek_v4.ops.grouped_matmul import grouped_matmul

logger = logging.getLogger(__name__)

_FUSED_DENSE_CONFLICT_WARNED = False


def _env_truthy(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() not in ("0", "false", "off", "no")


def _active_cutedsl_generation() -> str | None:
    gen = os.environ.get("MILES_CUTEDSL_MULTILORA_GEN") or os.environ.get("SPINDLE_MULTILORA_KERNEL_GEN")
    if not gen or gen in ("off", "gen0_stock"):
        return None
    return gen


def use_fused_dense_lora() -> bool:
    """Whether Frontier's grouped/fused dense native-LoRA fast path is active.

    Defaults to True unless MILES_CUTEDSL_MULTILORA_GEN is set. Always returns False
    when CuTeDSL dense wrapping (gen2+) is active so #67 is never double-wrapped.
    """
    global _FUSED_DENSE_CONFLICT_WARNED
    gen = _active_cutedsl_generation()
    if gen in ("gen2_cutedsl_full", "gen3_cutedsl_hc_tf32", "gen4_cutedsl_system"):
        if os.environ.get("MILES_FUSED_DENSE_LORA") and _env_truthy("MILES_FUSED_DENSE_LORA", False):
            if not _FUSED_DENSE_CONFLICT_WARNED:
                logger.warning(
                    "Ignoring MILES_FUSED_DENSE_LORA=1 because MILES_CUTEDSL_MULTILORA_GEN=%s owns dense multi-LoRA wrapping.",
                    gen,
                )
                _FUSED_DENSE_CONFLICT_WARNED = True
        return False
    return _env_truthy("MILES_FUSED_DENSE_LORA", default=gen is None)


@dataclass(frozen=True)
class ProjectionExport:
    """Public per-projection descriptor consumed by the exporters."""

    hf_name: str  # full name, e.g. "model.layers.3.self_attn.q_proj"
    layout: ShardLayout
    a: torch.Tensor  # local lora_A parameter
    b: torch.Tensor  # local lora_B parameter
    b_rows_full: int  # TP-gathered lora_B rows


# kaiming/normal follow Megatron-Bridge's tensor-derived inits so --lora-A-init-method means the same on both paths.
_LORA_A_INITS = {
    "xavier": nn.init.xavier_uniform_,
    "kaiming": functools.partial(nn.init.kaiming_uniform_, a=math.sqrt(5)),
    "normal": functools.partial(nn.init.normal_, std=0.2),
}


@dataclass(frozen=True)
class LoRADraw:
    """Where an A parameter sits in its logical ``[r, K]`` matrices, which are drawn whole and cut to this rank.

    ``key`` is the canonical HF projection name; a stack's matrices add their index, starting at ``first_index`` on
    this rank. ``shard`` of ``shards`` is this rank's block of K. With ``column_blocks`` a stack is instead one
    matrix whose consecutive column blocks are its entries, each sharded alike (shared sub-experts).
    """

    key: str
    first_index: int = 0
    shard: int = 0
    shards: int = 1
    column_blocks: bool = False


def derive_lora_seed(*parts: object) -> int:
    digest = hashlib.sha256("/".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


@torch.no_grad()
def draw_lora_a(parameter: nn.Parameter, *, init: str, seed: int) -> None:
    """Draw each logical matrix of ``parameter`` from a generator keyed by ``seed``, its key and its index,
    so its start does not depend on how TP and EP split it."""
    draw: LoRADraw = parameter.lora_draw
    rows, cols = parameter.shape[-2:]
    stack = parameter.view(-1, rows, cols)
    block = cols * draw.shards

    def whole(index: int, width: int) -> torch.Tensor:
        generator = torch.Generator(device=parameter.device).manual_seed(derive_lora_seed(seed, draw.key, index))
        matrix = torch.empty(rows, width, dtype=torch.float32, device=parameter.device)
        _LORA_A_INITS[init](matrix, generator=generator)
        return matrix

    if draw.column_blocks:
        matrix = whole(draw.first_index, block * len(stack))
        for offset, local in enumerate(stack):
            start = offset * block + draw.shard * cols
            local.copy_(matrix[:, start : start + cols])
        return
    for offset, local in enumerate(stack):
        local.copy_(whole(draw.first_index + offset, block)[:, draw.shard * cols : (draw.shard + 1) * cols])


def _make_lora_parameter(
    tensor: torch.Tensor,
    *,
    grad_sum_group: str | None = None,
    partition_dim: int | None = None,
) -> nn.Parameter:
    parameter = nn.Parameter(tensor)
    parameter.tensor_model_parallel = partition_dim is not None
    parameter.partition_dim = partition_dim if partition_dim is not None else -1
    parameter.partition_stride = 1
    if grad_sum_group is not None:
        parameter._lora_grad_sum_group = grad_sum_group
    return parameter


def new_lora_b_parameter(
    reference: torch.Tensor,
    shape,
    *,
    grad_sum_group: str | None = None,
    partition_dim: int | None = None,
) -> nn.Parameter:
    return _make_lora_parameter(
        torch.zeros(*shape, dtype=reference.dtype, device=reference.device),
        grad_sum_group=grad_sum_group,
        partition_dim=partition_dim,
    )


def new_lora_a_parameter(
    reference: torch.Tensor,
    shape,
    *,
    init: str,
    draw: LoRADraw,
    seed: int,
    grad_sum_group: str | None = None,
    partition_dim: int | None = None,
) -> nn.Parameter:
    parameter = _make_lora_parameter(
        torch.empty(*shape, dtype=reference.dtype, device=reference.device),
        grad_sum_group=grad_sum_group,
        partition_dim=partition_dim,
    )
    parameter.lora_draw = draw
    draw_lora_a(parameter, init=init, seed=seed)
    return parameter


class _FusedLoRAAddMMFn(torch.autograd.Function):
    """Fused ``out + scale * (down @ weight_b.T)`` via cuBLAS ``torch.addmm`` (no temp delta / mul / add)."""

    @staticmethod
    def forward(ctx, out: torch.Tensor, down: torch.Tensor, weight_b: torch.Tensor, scale: float) -> torch.Tensor:
        orig_shape = out.shape
        out_dim = orig_shape[-1]
        rank = weight_b.shape[1]
        out_2d = out.reshape(-1, out_dim)
        down_2d = down.reshape(-1, rank).contiguous()
        res = torch.addmm(out_2d, down_2d, weight_b.t(), beta=1.0, alpha=scale)
        ctx.save_for_backward(down_2d, weight_b)
        ctx.scale = scale
        ctx.down_shape = down.shape
        ctx.out_dim = out_dim
        return res.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        down_2d, weight_b = ctx.saved_tensors
        scale = ctx.scale
        d_out = grad_out if ctx.needs_input_grad[0] else None
        need_down = ctx.needs_input_grad[1]
        need_b = ctx.needs_input_grad[2]
        go_2d = grad_out.reshape(-1, ctx.out_dim).contiguous() if (need_down or need_b) else None
        d_down = None
        if need_down:
            d_down = torch.mm(go_2d, weight_b)
            if scale != 1.0:
                d_down.mul_(scale)
            d_down = d_down.view(ctx.down_shape)
        d_b = None
        if need_b:
            d_b = torch.mm(go_2d.t(), down_2d)
            if scale != 1.0:
                d_b.mul_(scale)
        return d_out, d_down, d_b, None


class _PackSplitLoRABFn(torch.autograd.Function):
    """Pack active split-projection B matrices into one ``[total_rows, n_active * rank]`` block-diagonal
    weight (applying any row permutation and scalar scale on the tiny weight instead of the full activation)."""

    @staticmethod
    def forward(
        ctx,
        total_rows: int,
        rank: int,
        scale: float,
        perm: torch.Tensor | None,
        inv_perm: torch.Tensor | None,
        starts: tuple[int, ...],
        lens: tuple[int, ...],
        *bs: torch.Tensor,
    ) -> torch.Tensor:
        n_active = len(bs)
        b_packed = bs[0].new_zeros(total_rows, n_active * rank)
        for idx, (start, length, b) in enumerate(zip(starts, lens, bs, strict=True)):
            dst = b_packed[start : start + length, idx * rank : (idx + 1) * rank]
            if scale == 1.0:
                dst.copy_(b)
            elif scale != 0.0:
                dst.copy_(b).mul_(scale)
        if perm is not None:
            b_packed = b_packed.index_select(0, perm)
        ctx.rank = rank
        ctx.scale = scale
        ctx.inv_perm = inv_perm
        ctx.starts = starts
        ctx.lens = lens
        return b_packed

    @staticmethod
    def backward(ctx, grad_b_packed: torch.Tensor):
        if ctx.inv_perm is not None:
            grad_b_packed = grad_b_packed.index_select(0, ctx.inv_perm)
        rank = ctx.rank
        scale = ctx.scale
        grads = []
        for idx, (start, length) in enumerate(zip(ctx.starts, ctx.lens, strict=True)):
            if not ctx.needs_input_grad[7 + idx]:
                grads.append(None)
                continue
            if scale == 0.0:
                grads.append(grad_b_packed.new_zeros(length, rank))
            else:
                g = grad_b_packed[start : start + length, idx * rank : (idx + 1) * rank].contiguous()
                if scale != 1.0:
                    g.mul_(scale)
                grads.append(g)
        return (None, None, None, None, None, None, None, *grads)


def _fused_add_scaled_b(
    out: torch.Tensor,
    down: torch.Tensor,
    weight_b: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Compute ``out + scale * (down @ weight_b.T)``, fusing via ``torch.addmm`` on CUDA."""
    if (
        out.is_cuda
        and down.is_cuda
        and out.is_contiguous()
        and out.dtype == down.dtype == weight_b.dtype
        and scale != 0.0
    ):
        return _FusedLoRAAddMMFn.apply(out, down, weight_b, scale)
    delta = F.linear(down, weight_b)
    if scale == 0.0:
        return out + 0.0 * delta
    return torch.add(out, delta, alpha=scale)


class NativeLoRAAdapter(nn.Module):
    """Base class for a self-describing native-LoRA delta module."""

    host_returns_bias = True

    def __init__(
        self,
        hf_prefix: str,
        projection_specs: Sequence[ProjectionSpec],
        tp_rank: int,
    ):
        super().__init__()
        projection_specs = tuple(projection_specs)
        assert (
            projection_specs or type(self).export_plan is not NativeLoRAAdapter.export_plan
        ), "a native LoRA adapter requires projections, unless it owns its IO via export_plan()"
        assert len({projection.hf_leaf for projection in projection_specs}) == len(
            projection_specs
        ), "native LoRA projection HF names must be unique"
        assert len({projection.param_prefix for projection in projection_specs}) == len(
            projection_specs
        ), "native LoRA projection parameter attributes must be unique"
        assert all(
            projection.layout in tuple(ShardLayout) for projection in projection_specs
        ), "native LoRA projection has an unknown parallel layout"
        self.hf_prefix = hf_prefix
        self.tp_rank = tp_rank
        self._projection_specs = projection_specs
        self._hosts: list[nn.Module] = []

    def bind_host(self, host: nn.Module) -> None:
        """Record a linear this adapter adds its delta to; a plain list keeps it out of the module tree."""
        self._hosts.append(host)

    @property
    def projection_specs(self) -> tuple[ProjectionSpec, ...]:
        return self._projection_specs

    def _validate_projection_parameters(self) -> None:
        for projection in self._projection_specs:
            assert hasattr(
                self, f"{projection.param_prefix}_A"
            ) and hasattr(  # config-access-exempt: validate the A and B attributes named by each projection descriptor
                self, f"{projection.param_prefix}_B"
            ), f"native LoRA projection {projection.hf_leaf!r} has no complete A/B parameter pair"

    def add_delta(self, out: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        scale = self.context.lora.scale
        if delta.is_cuda and delta.shape == out.shape and delta.dtype == out.dtype:
            if not torch.is_grad_enabled() and out._base is None:
                return out.add_(delta, alpha=scale)
            if delta._base is None and not delta.is_leaf and delta.requires_grad:
                if scale == 1.0:
                    return delta.add_(out)
                return delta.mul_(scale).add_(out)
        return torch.add(out, delta, alpha=scale)

    def apply_delta(self, out: torch.Tensor, x: torch.Tensor, base_module: nn.Module, *host_args) -> torch.Tensor:
        """Compute and add this adapter's delta directly onto ``out``; subclasses fuse to avoid temp copies."""
        return self.add_delta(out, self(x, base_module, *host_args))

    def exports(self) -> Iterator[ProjectionExport]:
        """Yield one public descriptor per logical projection; adapters owning an ``export_plan`` have none."""
        return iter(())

    def export_plan(self, gather) -> list | None:
        """Custom HF export: ``[(hf_name, tensor_or_thunk), ...]`` built against a ParallelGather.

        Return None (the default) to use the generic per-projection export
        derived from :meth:`exports`. Adapters whose tensors need expert-axis
        gathering, non-contiguous half packing, or padding trims override this.
        """
        del gather
        return None

    def load_plan(self, take) -> list | None:
        """Custom HF load: ``[(parameter, full_tensor_slice)]`` given ``take(hf_name)``.

        Return None (the default) to use the generic TP-sliced projection load.
        """
        del take
        return None

    def weight_deltas(self) -> Iterator[tuple[nn.Parameter, Callable[[], torch.Tensor]]]:
        """``(host weight, delta thunk)`` pairs whose sum merges this adapter into its hosts.

        Each delta is scaled and laid out like the host's local shard, so a merged
        export can hand ``weight + delta`` to the ordinary base-weight converters.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement weight merging")

    def _export_projections(self) -> Iterator[ProjectionExport]:
        tp = self.context.tp_size
        for projection in self.projection_specs:
            b = getattr(
                self, f"{projection.param_prefix}_B"
            )  # config-access-exempt: the projection descriptor selects its registered B parameter
            yield ProjectionExport(
                hf_name=f"{self.hf_prefix}{projection.hf_leaf}",
                layout=projection.layout,
                a=getattr(
                    self, f"{projection.param_prefix}_A"
                ),  # config-access-exempt: the projection descriptor selects its registered A parameter
                b=b,
                b_rows_full=b.shape[0] * (tp if projection.layout == ShardLayout.COLUMN else 1),
            )

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Invisible to Megatron dist-checkpointing: base checkpoints carry no adapter tensors."""
        del prefix, sharded_offsets, metadata
        return {}


class PhasedLoRAAdapter(NativeLoRAAdapter):
    """A delta in phases, so multi-LoRA slots (``NativeMultiLoRAAdapter``) share the input mapping and the one
    TP collective after A."""

    def forward(self, x: torch.Tensor, base_module: nn.Module, *_host_args) -> torch.Tensor:
        down = self.project_down(self.prepare_input(x, base_module))
        return self.project_up(self.reduce_down(down))

    def prepare_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        """The input A reads: dropout and any TP / SP input mapping."""
        raise NotImplementedError

    def project_down(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def reduce_down(self, down: torch.Tensor) -> torch.Tensor:
        """The TP collective between A and B, if the layout has one."""
        return down

    def project_up(self, down: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class LoRALinear(PhasedLoRAAdapter):
    """One logical column-parallel, row-parallel, or replicated LoRA projection."""

    def __init__(
        self,
        *,
        hf_prefix: str,
        projection: ProjectionSpec,
        reference: torch.Tensor,
        context: AttachContext,
        in_features: int,
        out_features: int,
    ):
        super().__init__(hf_prefix, (projection,), context.tp_rank)
        self.context = context
        self.param_prefix = projection.param_prefix
        self.layout = projection.layout

        a_grad_group = "tp" if self.layout == ShardLayout.COLUMN else None
        b_grad_group = (
            "tp" if self.layout in (ShardLayout.ROW, ShardLayout.REPLICATED) and context.sequence_parallel else None
        )
        if self.layout == ShardLayout.REPLICATED and context.sequence_parallel:
            a_grad_group = "tp"
        draw_key = f"{hf_prefix}{projection.hf_leaf}"
        self.register_parameter(
            f"{self.param_prefix}_A",
            new_lora_a_parameter(
                reference,
                (context.lora.rank, in_features),
                init=context.lora.a_init_method,
                draw=(
                    LoRADraw(draw_key, shard=context.tp_rank, shards=context.tp_size)
                    if self.layout == ShardLayout.ROW
                    else LoRADraw(draw_key)
                ),
                seed=context.lora.seed,
                grad_sum_group=a_grad_group,
                partition_dim=1 if self.layout == ShardLayout.ROW else None,
            ),
        )
        self.register_parameter(
            f"{self.param_prefix}_B",
            new_lora_b_parameter(
                reference,
                (out_features, context.lora.rank),
                grad_sum_group=b_grad_group,
                partition_dim=0 if self.layout == ShardLayout.COLUMN else None,
            ),
        )
        self._validate_projection_parameters()

    def _use_sp_bottleneck_gather(self) -> bool:
        return (
            use_fused_dense_lora()
            and self.layout == ShardLayout.COLUMN
            and self.context.sequence_parallel
            and self.context.tp_size > 1
            and not self.context.lora.dropout
        )

    def prepare_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        if self.layout == ShardLayout.COLUMN:
            if self._use_sp_bottleneck_gather():
                return x
            return branch_input(x, base_module, self.context)
        assert self.layout in (ShardLayout.ROW, ShardLayout.REPLICATED), f"unknown LoRA linear layout {self.layout}"
        return apply_lora_dropout(x, self.context, base_module.training)

    def project_down(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(
            x, getattr(self, f"{self.param_prefix}_A")
        )  # config-access-exempt: the projection prefix selects its registered A parameter

    def reduce_down(self, down: torch.Tensor) -> torch.Tensor:
        if self._use_sp_bottleneck_gather():
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            return gather_from_sequence_parallel_region(down)
        return reduce_row_parallel(down, self.context) if self.layout == ShardLayout.ROW else down

    def project_up(self, down: torch.Tensor) -> torch.Tensor:
        return F.linear(
            down, getattr(self, f"{self.param_prefix}_B")
        )  # config-access-exempt: the projection prefix selects its registered B parameter

    def _packed_a(self) -> torch.Tensor:
        return getattr(
            self, f"{self.param_prefix}_A"
        )  # config-access-exempt: the projection prefix selects its registered A parameter

    def _packed_b(self, scale: float = 1.0) -> torch.Tensor:
        b = getattr(
            self, f"{self.param_prefix}_B"
        )  # config-access-exempt: the projection prefix selects its registered B parameter
        return b if scale == 1.0 else b * scale

    def apply_delta(self, out: torch.Tensor, x: torch.Tensor, base_module: nn.Module, *host_args) -> torch.Tensor:
        del host_args
        down = self.reduce_down(self.project_down(self.prepare_input(x, base_module)))
        weight_b = getattr(
            self, f"{self.param_prefix}_B"
        )  # config-access-exempt: the projection prefix selects its registered B parameter
        scale = self.context.lora.scale
        if (
            use_fused_dense_lora()
            and out.is_cuda
            and down.is_cuda
            and out.is_contiguous()
            and out.dtype == down.dtype == weight_b.dtype
            and scale != 0.0
        ):
            return _FusedLoRAAddMMFn.apply(out, down, weight_b, scale)
        return self.add_delta(out, F.linear(down, weight_b))

    def exports(self) -> Iterator[ProjectionExport]:
        yield from self._export_projections()

    def weight_deltas(self):
        (host,) = self._hosts
        a = getattr(
            self, f"{self.param_prefix}_A"
        )  # config-access-exempt: the projection prefix selects its registered A parameter
        b = getattr(
            self, f"{self.param_prefix}_B"
        )  # config-access-exempt: the projection prefix selects its registered B parameter
        yield host.weight, lambda: self.context.lora.scale * (b.float() @ a.float())


class LoRAUnreducedRowLinear(LoRALinear):
    """Row-parallel adapter on a plain local ``nn.Linear`` whose caller reduces the TP partial sums.

    The delta joins the host's partial output before that reduce, so it stays a partial sum too
    and each rank's ``B`` gradient is a partial that must be summed over TP.
    """

    host_returns_bias = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.layout == ShardLayout.ROW, f"{type(self).__name__} requires a row-parallel projection"
        getattr(self, f"{self.param_prefix}_B")._lora_grad_sum_group = (
            "tp"  # config-access-exempt: the projection prefix selects its registered B parameter
        )

    def reduce_down(self, down: torch.Tensor) -> torch.Tensor:
        return down


class LoRAReplicatedPlainLinear(LoRALinear):
    """Replicated adapter on a plain local ``nn.Linear`` that every TP rank runs on the same input."""

    host_returns_bias = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.layout == ShardLayout.REPLICATED, f"{type(self).__name__} requires a replicated projection"


class LoRAGroupedColumnLinear(LoRALinear):
    """Column-parallel adapter on a grouped product: one ``A`` for every group, ``B`` split by group.

    The host multiplies group ``g`` of its input by row block ``g`` of its weight only, and so does the
    adapter, which makes its merged delta ``B @ A`` a plain LoRA on that weight. Each rank's input holds
    only that rank's groups, so unlike ``LoRALinear`` the input takes no TP copy.
    """

    host_returns_bias = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        assert self.layout == ShardLayout.COLUMN, f"{type(self).__name__} requires a column-parallel projection"
        # the host weight lives on the attention block; a list keeps it out of this adapter's parameters
        self._host_weight = [kwargs["reference"]]

    def _use_sp_bottleneck_gather(self) -> bool:
        return False

    def prepare_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        return apply_lora_dropout(x, self.context, base_module.training)

    def project_up(self, down: torch.Tensor) -> torch.Tensor:
        return grouped_matmul(
            down, getattr(self, f"{self.param_prefix}_B")
        )  # config-access-exempt: the projection prefix selects its registered B parameter

    def apply_delta(self, out: torch.Tensor, x: torch.Tensor, base_module: nn.Module, *host_args) -> torch.Tensor:
        del host_args
        down = self.reduce_down(self.project_down(self.prepare_input(x, base_module)))
        return self.add_delta(out, self.project_up(down))

    def weight_deltas(self):
        (weight,) = self._host_weight
        a = getattr(
            self, f"{self.param_prefix}_A"
        )  # config-access-exempt: the projection prefix selects its registered A parameter
        b = getattr(
            self, f"{self.param_prefix}_B"
        )  # config-access-exempt: the projection prefix selects its registered B parameter
        yield weight, lambda: self.context.lora.scale * (b.float() @ a.float())


class LoRASplitAdapter(PhasedLoRAAdapter):
    """Independent per-projection adapters whose deltas pack into one fused output.

    Shared machinery for every fused physical linear: parameter layout, the
    down/up drain, absent-slot zero-fill, and the export descriptor. Subclasses
    supply the physical slot widths (``rows_by_param_prefix``, in slot order) and an
    optional output packing.
    """

    def __init__(
        self,
        *,
        hf_prefix: str,
        reference: torch.Tensor,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
        rows_by_param_prefix: dict[str, int],
    ):
        projections = tuple(projections)
        param_prefixes = [projection.param_prefix for projection in projections]
        cls = type(self).__name__
        assert len(set(param_prefixes)) == len(param_prefixes), f"{cls} projection parameter prefixes must be unique"
        assert set(param_prefixes) <= set(
            rows_by_param_prefix
        ), f"{cls} requires projections among {sorted(rows_by_param_prefix)}"
        assert all(
            projection.layout == ShardLayout.COLUMN for projection in projections
        ), f"{cls} projections must be column parallel"
        projections_by_param_prefix = {projection.param_prefix: projection for projection in projections}
        ordered = tuple(
            projections_by_param_prefix[prefix]
            for prefix in rows_by_param_prefix
            if prefix in projections_by_param_prefix
        )
        super().__init__(hf_prefix, ordered, context.tp_rank)
        self.context = context
        self._rows_by_param_prefix = rows_by_param_prefix
        self._active = tuple(projection.param_prefix for projection in ordered)
        starts: list[int] = []
        lens: list[int] = []
        offset = 0
        for name, rows in rows_by_param_prefix.items():
            if name in self._active:
                starts.append(offset)
                lens.append(rows)
            offset += rows
        self._active_starts = tuple(starts)
        self._active_lens = tuple(lens)
        self._total_rows = offset
        for projection in ordered:
            name = projection.param_prefix
            self.register_parameter(
                f"{name}_A",
                new_lora_a_parameter(
                    reference,
                    (context.lora.rank, context.transformer_config.hidden_size),
                    init=context.lora.a_init_method,
                    draw=LoRADraw(f"{hf_prefix}{projection.hf_leaf}"),
                    seed=context.lora.seed,
                    grad_sum_group="tp",
                ),
            )
            self.register_parameter(
                f"{name}_B",
                new_lora_b_parameter(
                    reference,
                    (rows_by_param_prefix[name], context.lora.rank),
                    partition_dim=0,
                ),
            )
        self._validate_projection_parameters()

    def _pack(self, delta: torch.Tensor) -> torch.Tensor:
        return delta

    def _pack_rows(self, delta: torch.Tensor) -> torch.Tensor:
        return self._pack(delta.t()).t()

    def _packed_weight_delta(self, reference: torch.Tensor) -> torch.Tensor:
        """The scaled delta of the whole fused output, rows laid out like the fused host's local shard."""
        slots = [self._slot_weight_delta(name, reference) for name in self._rows_by_param_prefix]
        return self.context.lora.scale * self._pack_rows(torch.cat(slots, dim=0))

    def _slot_weight_delta(self, name: str, reference: torch.Tensor) -> torch.Tensor:
        """One slot's unscaled fp32 ``B @ A``, zeros when its projection is not selected."""
        if name not in self._active:
            return reference.new_zeros(self._rows_by_param_prefix[name], reference.shape[1], dtype=torch.float32)
        return (
            getattr(self, f"{name}_B").float()
            @ getattr(
                self, f"{name}_A"
            ).float()  # config-access-exempt: the registered projection name selects its A and B parameters
        )

    def weight_deltas(self):
        (host,) = self._hosts
        yield host.weight, lambda: self._packed_weight_delta(host.weight)

    def _use_sp_bottleneck_gather(self) -> bool:
        return (
            use_fused_dense_lora()
            and self.context.sequence_parallel
            and self.context.tp_size > 1
            and not self.context.lora.dropout
        )

    def _branch_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        if self._use_sp_bottleneck_gather():
            return x
        return branch_input(x, base_module, self.context)

    def prepare_input(self, x: torch.Tensor, base_module: nn.Module) -> torch.Tensor:
        return self._branch_input(x, base_module)

    def reduce_down(self, down: torch.Tensor) -> torch.Tensor:
        if self._use_sp_bottleneck_gather():
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region

            return gather_from_sequence_parallel_region(down)
        return down

    def project_down(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self._packed_a())

    def _packed_a(self) -> torch.Tensor:
        if len(self._active) == 1:
            return getattr(
                self, f"{self._active[0]}_A"
            )  # config-access-exempt: the registered projection name selects its A parameter
        return torch.cat(
            [
                getattr(
                    self, f"{name}_A"
                )  # config-access-exempt: the registered projection name selects its A parameter
                for name in self._active
            ],
            dim=0,
        )

    def _can_pack_b_in_weight_space(self) -> bool:
        return type(self)._pack is LoRASplitAdapter._pack or hasattr(
            self, "inv_perm"
        )  # config-access-exempt: subclasses overriding _pack register inv_perm to enable weight-space packing

    def _packed_b(self, scale: float = 1.0) -> torch.Tensor:
        bs = tuple(
            getattr(self, f"{name}_B")  # config-access-exempt: the registered projection name selects its B parameter
            for name in self._active
        )
        perm = getattr(
            self, "out_perm", None
        )  # config-access-exempt: optional output-row permutation buffer on split adapters
        inv_perm = getattr(
            self, "inv_perm", None
        )  # config-access-exempt: inverse of out_perm for weight-space gradient scatter
        return _PackSplitLoRABFn.apply(
            self._total_rows,
            self.context.lora.rank,
            scale,
            perm,
            inv_perm,
            self._active_starts,
            self._active_lens,
            *bs,
        )

    def project_up(self, down: torch.Tensor) -> torch.Tensor:
        if use_fused_dense_lora() and down.is_cuda and self._can_pack_b_in_weight_space():
            return F.linear(down, self._packed_b())
        rank = self.context.lora.rank
        active_delta = {
            name: F.linear(
                down[..., index * rank : (index + 1) * rank], getattr(self, f"{name}_B")
            )  # config-access-exempt: the registered projection name selects its B parameter
            for index, name in enumerate(self._active)
        }
        full_delta = [
            active_delta[name] if name in active_delta else down.new_zeros(*down.shape[:-1], rows)
            for name, rows in self._rows_by_param_prefix.items()
        ]
        return self._pack(torch.cat(full_delta, dim=-1))

    def apply_delta(self, out: torch.Tensor, x: torch.Tensor, base_module: nn.Module, *host_args) -> torch.Tensor:
        del host_args
        down = self.reduce_down(self.project_down(self.prepare_input(x, base_module)))
        scale = self.context.lora.scale
        if (
            use_fused_dense_lora()
            and out.is_cuda
            and down.is_cuda
            and out.is_contiguous()
            and out.shape[-1] == self._total_rows
            and self._can_pack_b_in_weight_space()
            and scale != 0.0
        ):
            b_packed = self._packed_b()
            if out.dtype == down.dtype == b_packed.dtype:
                return _FusedLoRAAddMMFn.apply(out, down, b_packed, scale)
        return self.add_delta(out, self.project_up(down))

    def exports(self) -> Iterator[ProjectionExport]:
        yield from self._export_projections()


class LoRASplitQKV(LoRASplitAdapter):
    """Independent Q/K/V adapters whose delta is packed into one fused QKV output."""

    def __init__(
        self,
        *,
        hf_prefix: str,
        reference: torch.Tensor,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
        num_q: int,
        num_kv: int,
        head_dim: int,
    ):
        q_rows = num_q * head_dim * (2 if context.output_gate else 1)
        super().__init__(
            hf_prefix=hf_prefix,
            reference=reference,
            context=context,
            projections=projections,
            rows_by_param_prefix={"q": q_rows, "k": num_kv * head_dim, "v": num_kv * head_dim},
        )
        out_perm = build_qkv_permutation(num_q, num_kv, head_dim, reference.device, context.output_gate)
        self.register_buffer("out_perm", out_perm, persistent=False)
        self.register_buffer("inv_perm", torch.argsort(out_perm), persistent=False)

    def _pack(self, delta: torch.Tensor) -> torch.Tensor:
        return delta.index_select(-1, self.out_perm)


class LoRASplitFC1(LoRASplitAdapter):
    """Independent gate/up adapters whose delta is packed into one fused FC1 output."""

    def __init__(
        self,
        *,
        hf_prefix: str,
        reference: torch.Tensor,
        context: AttachContext,
        projections: Sequence[ProjectionSpec],
        inter_local: int,
    ):
        super().__init__(
            hf_prefix=hf_prefix,
            reference=reference,
            context=context,
            projections=projections,
            rows_by_param_prefix={"gate": inter_local, "up": inter_local},
        )
        self.inter_local = inter_local


def attach_delta_forward(
    module: nn.Module,
    delta: Callable[..., torch.Tensor],
    add_delta: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    host_returns_bias: bool = True,
    apply_delta: Callable[..., torch.Tensor] | None = None,
) -> None:
    """Add ``delta(x, module, *host_args)`` to a host linear by ``add_delta(out, delta)``, preserving ``(out, bias)``.

    Extra host-forward positionals (e.g. grouped GEMM's ``tokens_per_expert``)
    are forwarded to the delta, which may ignore them. A TE ``LayerNormLinear`` host
    feeds the delta the norm output it computed itself.
    """
    original = module.forward

    if hasattr(
        module, "return_layernorm_output"
    ):  # config-access-exempt: only fused normalization hosts expose return_layernorm_output
        # the gathered variant drops the gradient flowing back through the returned norm output
        module.return_layernorm_output = True
        module.return_layernorm_output_gathered = False

        if apply_delta is not None:

            def forward(x, *args, **kwargs):
                if module.te_return_bias:
                    out, bias, normed = original(x, *args, **kwargs)
                else:
                    (out, normed), bias = original(x, *args, **kwargs)
                return apply_delta(out, normed, module, *args), bias

        else:

            def forward(x, *args, **kwargs):
                if module.te_return_bias:
                    out, bias, normed = original(x, *args, **kwargs)
                else:
                    (out, normed), bias = original(x, *args, **kwargs)
                return add_delta(out, delta(normed, module, *args)), bias

    elif host_returns_bias:

        if apply_delta is not None:

            def forward(x, *args, **kwargs):
                out, bias = original(x, *args, **kwargs)
                return apply_delta(out, x, module, *args), bias

        else:

            def forward(x, *args, **kwargs):
                out, bias = original(x, *args, **kwargs)
                return add_delta(out, delta(x, module, *args)), bias

    else:

        if apply_delta is not None:

            def forward(x, *args, **kwargs):
                return apply_delta(original(x, *args, **kwargs), x, module, *args)

        else:

            def forward(x, *args, **kwargs):
                return add_delta(original(x, *args, **kwargs), delta(x, module, *args))

    module.forward = forward


def attach_adapter_forward(module: nn.Module, adapter: NativeLoRAAdapter | NativeMultiLoRAAdapter) -> None:
    """Make a one-host adapter's forward the delta of ``module``."""
    attach_delta_forward(
        module,
        adapter,
        adapter.add_delta,
        host_returns_bias=adapter.host_returns_bias,
        apply_delta=adapter.apply_delta,
    )
    adapter.bind_host(module)


def build_adapter(
    build: Callable[[AttachContext], PhasedLoRAAdapter], context: AttachContext
) -> PhasedLoRAAdapter | NativeMultiLoRAAdapter:
    """One adapter for single LoRA; for multi-LoRA, ``context.lora.num_slots`` of them behind token routing."""
    if context.lora.num_slots is None:
        return build(context)
    adapters = [
        build(replace(context, lora=replace(context.lora, seed=context.lora.seed + slot)))
        for slot in range(context.lora.num_slots)
    ]
    return NativeMultiLoRAAdapter(adapters, context)


_GROUPED_OFFS_CACHE: dict[tuple[tuple[int, ...], torch.device], torch.Tensor] = {}


def _cached_grouped_offs(counts: list[int], device: torch.device) -> torch.Tensor:
    """Return a cached int32 cumulative offset tensor on ``device`` for ``F.grouped_mm`` without per-layer H2D syncs."""
    key = (tuple(counts), device)
    offs = _GROUPED_OFFS_CACHE.get(key)
    if offs is None:
        if len(_GROUPED_OFFS_CACHE) >= 256:
            _GROUPED_OFFS_CACHE.clear()
        acc = 0
        cum: list[int] = []
        for count in counts:
            acc += count
            cum.append(acc)
        offs = torch.tensor(cum, dtype=torch.int32).to(device=device, non_blocking=True)
        _GROUPED_OFFS_CACHE[key] = offs
    return offs


class NativeMultiLoRAAdapter(nn.Module):
    """The multi-LoRA slots of one host: one adapter per slot, each running on its slot's token range.

    Tokens arrive sorted by slot, identical across the TP group; slots without tokens are skipped. A slot claimed
    below the max rank keeps A's rows and B's columns past its rank at zero, and with them their gradients.
    """

    def __init__(self, adapters: Sequence[NativeLoRAAdapter], context: AttachContext):
        super().__init__()
        self._validate_adapter_types(adapters)
        self.adapters = nn.ModuleList(adapters)
        self.context = context
        self.host_returns_bias = adapters[0].host_returns_bias
        self.max_lora_rank = context.lora.rank
        self.lora_ranks_by_slot = [self.max_lora_rank] * len(adapters)
        # a free slot adds nothing to its tokens
        self.lora_alphas_by_slot = [0.0] * len(adapters)
        self.token_counts_by_slot: tuple[int, ...] | None = None

    def _validate_adapter_types(self, adapters: Sequence[NativeLoRAAdapter]) -> None:
        assert all(
            isinstance(adapter, PhasedLoRAAdapter) for adapter in adapters
        ), f"{type(adapters[0]).__name__} has no per-phase forward to route slots through"

    def bind_host(self, host: nn.Module) -> None:
        for adapter in self.adapters:
            adapter.bind_host(host)

    def _can_grouped_mm(self) -> bool:
        a0 = self.adapters[0]
        if isinstance(a0, LoRAGroupedColumnLinear):
            return False
        if isinstance(a0, LoRALinear):
            return True
        if isinstance(a0, LoRASplitAdapter):
            return a0._can_pack_b_in_weight_space()
        return False

    def _grouped_project_down(self, rows: torch.Tensor) -> torch.Tensor:
        slots = self._routed_slots()
        counts = self._routed_counts(len(rows), slots)
        a_list = [self.adapters[slot]._packed_a() for slot in slots]
        k_r, hidden = a_list[0].shape
        if (
            rows.is_cuda
            and rows.shape[0] > 0
            and rows.dtype in (torch.bfloat16, torch.float16)
            and len(a_list) > 1
            and hidden % 8 == 0
            and k_r % 8 == 0
        ):
            a_stack = torch.stack(a_list, dim=0)
            offs = _cached_grouped_offs(counts, rows.device)
            return F.grouped_mm(rows.contiguous(), a_stack.transpose(1, 2), offs=offs)
        if len(slots) == 1:
            return self.adapters[slots[0]].project_down(rows)
        return torch.cat(
            [
                self.adapters[slot].project_down(slot_rows)
                for slot, slot_rows in zip(slots, rows.split(counts), strict=True)
            ]
        )

    def _grouped_up_add(
        self,
        out: torch.Tensor,
        down: torch.Tensor,
        b_getter: Callable[[PhasedLoRAAdapter, float], torch.Tensor],
    ) -> torch.Tensor:
        out_rows = _as_token_rows(out)
        slots = self._routed_slots()
        counts = self._routed_counts(len(out_rows), slots)
        scales = [self.lora_alphas_by_slot[slot] / self.lora_ranks_by_slot[slot] for slot in slots]
        out_dim = out_rows.shape[-1]
        k_r = down.shape[-1]
        if (
            out_rows.is_cuda
            and down.is_cuda
            and out_rows.shape[0] > 0
            and len(slots) > 1
            and out_rows.dtype == down.dtype
            and out_rows.dtype in (torch.bfloat16, torch.float16)
            and out_dim % 8 == 0
            and k_r % 8 == 0
        ):
            b_stack = torch.stack(
                [b_getter(self.adapters[slot], scale) for slot, scale in zip(slots, scales, strict=True)],
                dim=0,
            )
            offs = _cached_grouped_offs(counts, out_rows.device)
            delta = F.grouped_mm(down.contiguous(), b_stack.transpose(1, 2), offs=offs)
            return delta.add_(out_rows).view(out.shape)
        if len(slots) == 1:
            b = b_getter(self.adapters[slots[0]], 1.0)
            return _fused_add_scaled_b(out_rows, down, b, scales[0]).view(out.shape)
        # Fallback for narrow outputs (e.g. GDN in_proj_a/b where out_dim % 8 != 0) or CPU.
        parts = []
        offset = 0
        for slot, count, scale in zip(slots, counts, scales, strict=True):
            slot_out = out_rows[offset : offset + count]
            slot_down = down[offset : offset + count]
            offset += count
            b = b_getter(self.adapters[slot], 1.0)
            parts.append(_fused_add_scaled_b(slot_out, slot_down, b, scale))
        return torch.cat(parts, dim=0).view(out.shape)

    def apply_delta(self, out: torch.Tensor, x: torch.Tensor, base_module: nn.Module, *host_args) -> torch.Tensor:
        if out.is_cuda and use_fused_dense_lora() and self._can_grouped_mm():
            rows = _as_token_rows(self.adapters[0].prepare_input(x, base_module))
            down = self.adapters[0].reduce_down(self._grouped_project_down(rows))
            return self._grouped_up_add(out, down, lambda adapter, scale: adapter._packed_b(scale=scale))
        return self.add_delta(out, self(x, base_module, *host_args))

    def forward(self, x: torch.Tensor, base_module: nn.Module, *_host_args) -> torch.Tensor:
        """The unscaled delta, one row per token; ``add_delta`` applies each slot's scale."""
        rows = _as_token_rows(self.adapters[0].prepare_input(x, base_module))
        slots = self._routed_slots()
        if use_fused_dense_lora() and self._can_grouped_mm():
            down = self.adapters[0].reduce_down(self._grouped_project_down(rows))
            counts = self._routed_counts(len(down), slots)
            b_list = [self.adapters[slot]._packed_b() for slot in slots]
            out_dim, k_r = b_list[0].shape
            if (
                down.is_cuda
                and down.shape[0] > 0
                and len(b_list) > 1
                and down.dtype in (torch.bfloat16, torch.float16)
                and out_dim % 8 == 0
                and k_r % 8 == 0
            ):
                b_stack = torch.stack(b_list, dim=0)
                offs = _cached_grouped_offs(counts, down.device)
                return F.grouped_mm(down.contiguous(), b_stack.transpose(1, 2), offs=offs)
            return torch.cat(
                [
                    self.adapters[slot].project_up(slot_down)
                    for slot, slot_down in zip(slots, down.split(counts), strict=True)
                ]
            )
        down = torch.cat(
            [
                self.adapters[slot].project_down(slot_rows)
                for slot, slot_rows in zip(slots, rows.split(self._routed_counts(len(rows), slots)), strict=True)
            ]
        )
        down = self.adapters[0].reduce_down(down)
        return torch.cat(
            [
                self.adapters[slot].project_up(slot_down)
                for slot, slot_down in zip(slots, down.split(self._routed_counts(len(down), slots)), strict=True)
            ]
        )

    def add_delta(self, out: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        out_rows = _as_token_rows(out)
        slots = self._routed_slots()
        counts = self._routed_counts(len(out_rows), slots)
        summed = [
            torch.add(slot_out, slot_delta, alpha=self.lora_alphas_by_slot[slot] / self.lora_ranks_by_slot[slot])
            for slot, slot_out, slot_delta in zip(slots, out_rows.split(counts), delta.split(counts), strict=True)
        ]
        return torch.cat(summed).view(out.shape)

    def _routed_slots(self) -> list[int]:
        """Slots with tokens, read from the global counts so every TP rank runs the same slots."""
        # Slot 0 stands in when no slot has tokens, so an empty pass still returns an empty delta.
        return [slot for slot, count in enumerate(self.token_counts_by_slot or ()) if count] or [0]

    def _routed_counts(self, num_rows: int, slots: list[int]) -> list[int]:
        local_counts = self._local_token_counts(num_rows)
        return [local_counts[slot] for slot in slots]

    def _local_token_counts(self, num_rows: int) -> list[int]:
        """Each slot's rows among ``num_rows``: all routed tokens, or this rank's sequence-parallel shard of them."""
        counts = self.token_counts_by_slot
        assert counts is not None, "multi-LoRA slots need AdapterSlots.route_tokens before a forward"
        assert len(counts) == len(self.adapters), f"{len(counts)} token counts for {len(self.adapters)} slots"
        total = sum(counts)
        if num_rows == total:
            return list(counts)
        assert self.context.sequence_parallel and num_rows * self.context.tp_size == total, (
            f"{num_rows} rows are neither the {total} routed tokens nor a 1/{self.context.tp_size} "
            "sequence-parallel shard of them"
        )
        start, stop = self.context.tp_rank * num_rows, (self.context.tp_rank + 1) * num_rows
        local_counts, offset = [], 0
        for count in counts:
            local_counts.append(max(0, min(offset + count, stop) - max(offset, start)))
            offset += count
        return local_counts

    @torch.no_grad()
    def init_slot(self, slot: int, lora_rank: int, lora_alpha: float) -> None:
        """Bind ``lora_rank`` / ``lora_alpha`` and zero A's rows and B's columns past ``lora_rank``."""
        self.assert_slot(slot)
        assert 0 < lora_rank <= self.max_lora_rank, f"LoRA rank {lora_rank} is not in (0, {self.max_lora_rank}]"
        # alpha 0 marks a free slot
        assert lora_alpha > 0, f"LoRA alpha {lora_alpha} must be positive"
        for name, param in self.adapters[slot].named_parameters():
            if name.endswith("_A"):
                param[..., lora_rank:, :].zero_()
            else:
                assert name.endswith("_B"), f"{name} is neither a LoRA A nor a LoRA B"
                param[..., lora_rank:].zero_()
        self.lora_ranks_by_slot[slot], self.lora_alphas_by_slot[slot] = lora_rank, float(lora_alpha)

    @torch.no_grad()
    def redraw_slot(self, slot: int, *, seed: int) -> None:
        """A drawn from ``seed`` at the max rank like a newly built adapter, B zero."""
        self.assert_slot(slot)
        for name, param in self.adapters[slot].named_parameters():
            if name.endswith("_A"):
                draw_lora_a(param, init=self.context.lora.a_init_method, seed=seed)
            else:
                assert name.endswith("_B"), f"{name} is neither a LoRA A nor a LoRA B"
                param.zero_()

    def clear_slot(self, slot: int, *, seed: int) -> None:
        """Free ``slot``; the redraw makes it a newly built adapter for the next claim."""
        self.redraw_slot(slot, seed=seed)
        self.lora_ranks_by_slot[slot], self.lora_alphas_by_slot[slot] = self.max_lora_rank, 0.0

    def assert_slot(self, slot: int) -> None:
        assert 0 <= slot < len(self.adapters), f"slot {slot} is not in [0, {len(self.adapters)})"

    def sharded_state_dict(self, prefix="", sharded_offsets=(), metadata=None):
        """Invisible to Megatron dist-checkpointing, like each slot's adapter."""
        del prefix, sharded_offsets, metadata
        return {}


def _as_token_rows(tensor: torch.Tensor) -> torch.Tensor:
    """A ``[s, 1, h]`` / ``[1, s, h]`` activation as ``[s, h]`` rows in token order."""
    assert (
        sum(dim != 1 for dim in tensor.shape[:-1]) <= 1
    ), f"multi-LoRA slots route packed (thd) tokens; got an activation of shape {tuple(tensor.shape)}"
    return tensor.reshape(-1, tensor.shape[-1])


def build_qkv_permutation(
    num_q_heads: int,
    num_groups: int,
    head_dim: int,
    device,
    output_gate: bool = False,
) -> torch.Tensor:
    """Map plain ``[q; k; v]`` rows into MCore's per-query-group layout."""
    q_per_group = num_q_heads // num_groups
    q_slices = 2 if output_gate else 1
    k_base = num_q_heads * q_slices * head_dim
    v_base = k_base + num_groups * head_dim
    index: list[int] = []
    for group in range(num_groups):
        for slice_index in range(q_slices):
            for head in range(q_per_group):
                start = ((group * q_per_group + head) * q_slices + slice_index) * head_dim
                index.extend(range(start, start + head_dim))
        index.extend(range(k_base + group * head_dim, k_base + (group + 1) * head_dim))
        index.extend(range(v_base + group * head_dim, v_base + (group + 1) * head_dim))
    return torch.tensor(index, dtype=torch.long, device=device)


def _iter_modules(model_chunks: Sequence[nn.Module]) -> Iterator[nn.Module]:
    for chunk in model_chunks:
        module = chunk
        while hasattr(module, "module"):  # config-access-exempt: wrapper modules may expose an inner module
            module = module.module
        yield from module.modules()


def iter_adapters(model_chunks: Sequence[nn.Module]) -> Iterator[NativeLoRAAdapter]:
    """Single LoRA's adapters."""
    for child in _iter_modules(model_chunks):
        assert not isinstance(
            child, NativeMultiLoRAAdapter
        ), "a multi-LoRA model is read per slot (iter_slot_adapters)"
        if isinstance(child, NativeLoRAAdapter):
            yield child


def iter_slot_adapters(model_chunks: Sequence[nn.Module], slot: int) -> Iterator[NativeLoRAAdapter]:
    for multi_adapter in iter_multi_lora_adapters(model_chunks):
        multi_adapter.assert_slot(slot)
        yield multi_adapter.adapters[slot]


def iter_multi_lora_adapters(model_chunks: Sequence[nn.Module]) -> Iterator[NativeMultiLoRAAdapter]:
    for child in _iter_modules(model_chunks):
        if isinstance(child, NativeMultiLoRAAdapter):
            yield child


def _slotted_adapter_ids(model_chunks: Sequence[nn.Module]) -> set[int]:
    return {
        id(adapter) for multi_adapter in iter_multi_lora_adapters(model_chunks) for adapter in multi_adapter.adapters
    }


def assert_every_adapter_slotted(model_chunks: Sequence[nn.Module]) -> None:
    """Under multi-LoRA an adapter outside the slots would add one tenant-blind delta to every tenant's tokens."""
    slotted = _slotted_adapter_ids(model_chunks)
    unslotted = [
        child.hf_prefix
        for child in _iter_modules(model_chunks)
        if isinstance(child, NativeLoRAAdapter) and id(child) not in slotted
    ]
    assert not unslotted, (
        f"multi-LoRA slots cover dense projections and lm_head; {len(unslotted)} adapters sit outside the slots, e.g. {unslotted[:4]}. "
        "Drop their targets, or use --megatron-to-hf-mode bridge"
    )


@contextmanager
def adapters_hidden_context(model_chunks: Sequence[nn.Module]) -> Iterator[None]:
    """Detaches every adapter from the model: a base load that maps each parameter to a checkpoint tensor finds none
    for them."""
    slotted = _slotted_adapter_ids(model_chunks)
    adapters = [
        (parent, name, child)
        for parent in list(_iter_modules(model_chunks))
        for name, child in list(parent.named_children())
        if isinstance(child, NativeMultiLoRAAdapter)
        or (isinstance(child, NativeLoRAAdapter) and id(child) not in slotted)
    ]
    for parent, name, _ in adapters:
        delattr(parent, name)
    try:
        yield
    finally:
        for parent, name, child in adapters:
            parent.add_module(name, child)
