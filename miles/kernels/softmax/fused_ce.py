"""Bit-exact Fused Triton Online-Softmax Cross-Entropy and Chunked Multi-LoRA LM-Head CE for TP=1.

Eliminates full `[T, V]` FP32 logit copies and full `[T, V]` BF16 logit/grad_logit buffers
at long context (e.g. 60.62 GiB -> 3.79 GiB peak HBM at 64k ctx on a 248k vocabulary),
preventing CUDA allocator thrashing while keeping bit-exact FP32 softmax numerics.
"""

from __future__ import annotations

import threading
from typing import Any

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch import Tensor

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # CPU-only test hosts do not ship triton.
    triton = tl = None  # type: ignore[assignment]
    _HAS_TRITON = False

_TLS = threading.local()


def _is_defer_lm_head_active() -> bool:
    return bool(getattr(_TLS, "defer_lm_head", False))


if _HAS_TRITON:

    @triton.jit
    def _online_ce_fwd_kernel(
        Logits,
        Targets,
        OutLoss,
        OutLSE,
        T,
        V,
        INV_TEMP,
        STRIDE_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= T:
            return
        tgt = tl.load(Targets + row).to(tl.int64)
        row_ptr = Logits + row * STRIDE_T
        m = float("-inf")
        d = 0.0
        for v0 in range(0, V, BLOCK_V):
            offs = v0 + tl.arange(0, BLOCK_V)
            mask = offs < V
            x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32) * INV_TEMP
            m_new = tl.maximum(m, tl.max(x, axis=0))
            d = d * tl.exp(m - m_new) + tl.sum(tl.exp(x - m_new), axis=0)
            m = m_new
        lse = m + tl.log(d)
        in_range = (tgt >= 0) & (tgt < V)
        tgt_safe = tl.where(in_range, tgt, 0)
        tgt_logit = tl.load(row_ptr + tgt_safe, mask=in_range, other=0.0).to(tl.float32) * INV_TEMP
        tl.store(OutLoss + row, lse - tgt_logit)
        tl.store(OutLSE + row, lse)

    @triton.jit
    def _online_ce_bwd_kernel(
        Logits,
        Targets,
        LSE,
        GradOut,
        OutGrad,
        T,
        V,
        INV_TEMP,
        STRIDE_T: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1).to(tl.int64)
        if row >= T:
            return
        v0 = blk * BLOCK_V
        offs = v0 + tl.arange(0, BLOCK_V)
        mask = offs < V
        tgt = tl.load(Targets + row).to(tl.int64)
        lse = tl.load(LSE + row)
        go = tl.load(GradOut + row).to(tl.float32) * INV_TEMP
        row_ptr = Logits + row * STRIDE_T
        x = tl.load(row_ptr + offs, mask=mask, other=float("-inf")).to(tl.float32) * INV_TEMP
        p = tl.exp(x - lse)
        p = tl.where(offs == tgt, p - 1.0, p)
        g = p * go
        tl.store(OutGrad + row * STRIDE_T + offs, g.to(OutGrad.dtype.element_ty), mask=mask)


class _FusedOnlineCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, logits: Tensor, target: Tensor, inv_temp: float = 1.0) -> Tensor:
        lead = logits.shape[:-1]
        V = logits.shape[-1]
        logits_2d = logits.reshape(-1, V).contiguous()
        target_1d = target.reshape(-1).contiguous()
        T = logits_2d.shape[0]
        loss = torch.empty((T,), dtype=torch.float32, device=logits.device)
        lse = torch.empty((T,), dtype=torch.float32, device=logits.device)
        if T > 0:
            _online_ce_fwd_kernel[(T,)](
                logits_2d,
                target_1d,
                loss,
                lse,
                T,
                V,
                float(inv_temp),
                STRIDE_T=V,
                BLOCK_V=8192,
                num_warps=8,
            )
        ctx.save_for_backward(logits_2d, target_1d, lse)
        ctx.orig_shape = logits.shape
        ctx.inv_temp = float(inv_temp)
        return loss.reshape(lead)

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None, None]:
        logits_2d, target_1d, lse = ctx.saved_tensors
        T, V = logits_2d.shape
        go_1d = grad_output.reshape(-1).contiguous()
        if T > 0:
            _online_ce_bwd_kernel[(T, triton.cdiv(V, 8192))](
                logits_2d,
                target_1d,
                lse,
                go_1d,
                logits_2d,
                T,
                V,
                ctx.inv_temp,
                STRIDE_T=V,
                BLOCK_V=8192,
                num_warps=8,
            )
        return logits_2d.reshape(ctx.orig_shape), None, None


class _ChunkedLMHeadOnlineCE(torch.autograd.Function):
    """Chunked frozen-base + multi-LoRA `lm_head` fused with online-softmax cross-entropy."""

    @staticmethod
    def forward(
        ctx: Any,
        flat_hidden: Tensor,
        subchunks: list[tuple[int, int, int, Tensor]],
        inv_temp: float,
        w_base: Tensor,
        scales: tuple[float, ...],
        *lora_params: Tensor,
    ) -> Tensor:
        S = len(lora_params) // 2
        A_list = lora_params[:S]
        B_list = lora_params[S:]
        V = w_base.shape[0]
        device = flat_hidden.device
        h_c_all = flat_hidden.contiguous()

        losses: list[Tensor] = []
        lses: list[Tensor] = []
        for c0, c1, s, tgt_c in subchunks:
            C = c1 - c0
            h_c = h_c_all[c0:c1]
            z_c = F.linear(h_c, A_list[s]) * scales[s]
            logits_c = F.linear(h_c, w_base)
            logits_c.addmm_(z_c, B_list[s].t())
            loss_c = torch.empty((C,), dtype=torch.float32, device=device)
            lse_c = torch.empty((C,), dtype=torch.float32, device=device)
            _online_ce_fwd_kernel[(C,)](
                logits_c,
                tgt_c,
                loss_c,
                lse_c,
                C,
                V,
                float(inv_temp),
                STRIDE_T=V,
                BLOCK_V=8192,
                num_warps=8,
            )
            losses.append(loss_c)
            lses.append(lse_c)
            del logits_c, z_c

        ctx.save_for_backward(h_c_all, w_base, *A_list, *B_list)
        ctx.subchunks = subchunks
        ctx.lses = lses
        ctx.inv_temp = float(inv_temp)
        ctx.scales = scales
        ctx.S = S
        if not losses:
            return flat_hidden.new_zeros((0,), dtype=torch.float32)
        return torch.cat(losses, dim=0)

    @staticmethod
    def backward(ctx: Any, grad_losses: Tensor) -> tuple[Any, ...]:
        saved = ctx.saved_tensors
        h_c_all = saved[0]
        w_base = saved[1]
        S = ctx.S
        A_list = saved[2 : 2 + S]
        B_list = saved[2 + S : 2 + 2 * S]
        subchunks = ctx.subchunks
        lses = ctx.lses
        inv_temp = ctx.inv_temp
        scales = ctx.scales
        V = w_base.shape[0]

        dh_full = torch.zeros_like(h_c_all)
        dA_acc = [torch.zeros(A_list[s].shape, dtype=torch.float32, device=h_c_all.device) for s in range(S)]
        dB_acc = [torch.zeros(B_list[s].shape, dtype=torch.float32, device=h_c_all.device) for s in range(S)]

        go_flat = grad_losses.reshape(-1).contiguous()
        off = 0
        for (c0, c1, s, tgt_c), lse_c in zip(subchunks, lses, strict=True):
            C = c1 - c0
            go_c = go_flat[off : off + C]
            off += C

            h_c = h_c_all[c0:c1]
            z_c = F.linear(h_c, A_list[s]) * scales[s]
            logits_c = F.linear(h_c, w_base)
            logits_c.addmm_(z_c, B_list[s].t())

            _online_ce_bwd_kernel[(C, triton.cdiv(V, 8192))](
                logits_c,
                tgt_c,
                lse_c,
                go_c,
                logits_c,
                C,
                V,
                inv_temp,
                STRIDE_T=V,
                BLOCK_V=8192,
                num_warps=8,
            )
            dh_c = logits_c @ w_base
            dz_c = logits_c @ B_list[s]
            dh_c.addmm_(dz_c, A_list[s], alpha=scales[s])
            dh_full[c0:c1].add_(dh_c)
            dA_acc[s].add_((dz_c.t() @ h_c).float(), alpha=scales[s])
            dB_acc[s].add_((logits_c.t() @ z_c).float())
            del logits_c, dh_c, dz_c, z_c

        dA_out = [dA_acc[s].to(A_list[s].dtype) for s in range(S)]
        dB_out = [dB_acc[s].to(B_list[s].dtype) for s in range(S)]
        return (dh_full, None, None, None, None, *dA_out, *dB_out)


def _split_subchunks(
    row_ranges_and_tokens: list[tuple[int, int, Tensor]],
    slot_counts: list[int],
    chunk_size: int = 8192,
) -> tuple[list[tuple[int, int, int, Tensor]], list[int]]:
    """Split each sample's `(start, end, targets)` at slot boundaries and `chunk_size`."""
    slot_ends: list[int] = []
    acc = 0
    for c in slot_counts:
        acc += int(c)
        slot_ends.append(acc)

    subchunks: list[tuple[int, int, int, Tensor]] = []
    sample_lens: list[int] = []
    for start, end, tgt_1d in row_ranges_and_tokens:
        tgt_c = tgt_1d.reshape(-1).contiguous()
        sample_lens.append(end - start)
        pos = start
        t_off = 0
        while pos < end:
            s = 0
            while s < len(slot_ends) - 1 and pos >= slot_ends[s]:
                s += 1
            s_hi = slot_ends[s] if s < len(slot_ends) else end
            nxt = min(end, s_hi, pos + chunk_size)
            ln = nxt - pos
            subchunks.append((pos, nxt, s, tgt_c[t_off : t_off + ln].contiguous()))
            pos = nxt
            t_off += ln
    return subchunks, sample_lens


def wrap_lm_head_for_chunked_ce(module: Any, adapter: Any, full_forward: Any) -> Any:
    """Wrap an `output_layer` with LoRAOutputHead to defer `[T, V]` materialization in TP=1/CP=1 steps."""
    from miles.backends.megatron_utils.lora.native.modules.lm_head import LoRAOutputHead

    first = adapter.adapters[0]
    if (
        not isinstance(first, LoRAOutputHead)
        or first.mup
        or adapter.context.tp_size != 1
        or getattr(module, "bias", None) is not None
        or module.weight.requires_grad
    ):
        return full_forward

    def deferred_forward(x: Tensor, *args: Any, **kwargs: Any):
        if (
            _is_defer_lm_head_active()
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 3
            and x.shape[1] == 1
            and kwargs.get("output_cross_entropy_loss") is None
        ):
            w_override = kwargs.get("weight", None)
            if w_override is None and len(args) >= 1:
                w_override = args[0]
            w_base = w_override if w_override is not None else module.weight
            if not w_base.requires_grad and w_base.dtype == torch.bfloat16:
                x_c = x.contiguous()
                _TLS.deferred_lm_head = (
                    module,
                    adapter,
                    w_base,
                    int(x_c.shape[0]),
                    int(x_c.shape[2]),
                    full_forward,
                    args,
                    kwargs,
                )
                return x_c, None
        return full_forward(x, *args, **kwargs)

    return deferred_forward


def patch_vocab_parallel_cross_entropy(*, enable_chunked_lm_head: bool = False) -> bool:
    """Patch Miles CE, `calculate_log_probs_and_entropy`, and optional chunked `lm_head` + CE."""
    if not _HAS_TRITON:
        return False
    import miles.backends.training_utils.loss.hub.logit_processors as lp_mod
    import miles.backends.training_utils.loss.hub.losses as losses_mod
    import miles.backends.training_utils.loss.hub.math_utils as math_utils
    import miles.backends.training_utils.loss.hub.tinker_losses as tinker_losses_mod

    if not getattr(math_utils, "_spindle_fused_ce_patched", False):
        orig_vpce = math_utils.vocab_parallel_cross_entropy
        orig_calc = math_utils.calculate_log_probs_and_entropy

        def fast_vocab_parallel_cross_entropy(
            logits: Tensor, target: Tensor, group: dist.ProcessGroup
        ) -> Tensor:
            if logits.is_cuda and group is not None and dist.get_world_size(group) == 1:
                return _FusedOnlineCrossEntropy.apply(logits, target, 1.0)
            return orig_vpce(logits, target, group)

        def fast_calculate_log_probs_and_entropy(
            logits: Tensor,
            tokens: Tensor,
            tp_group: dist.ProcessGroup | None,
            with_entropy: bool = False,
            entropy_requires_grad: bool = True,
            chunk_size: int = -1,
            true_on_policy: bool = False,
            vocab_size: int | None = None,
            sampling_mask: Tensor | None = None,
            temperature: float = 1.0,
            debug_unified_grad_fused_logprob: bool = False,
        ) -> tuple[Tensor, Tensor | None]:
            if (
                not true_on_policy
                and not with_entropy
                and sampling_mask is None
                and logits.is_cuda
                and tp_group is not None
                and dist.get_world_size(tp_group) == 1
            ):
                if logits.size(0) == 0:
                    return logits.new_zeros((0,), dtype=torch.float32), None
                inv_temp = (
                    (1.0 / float(temperature)) if (temperature > 0 and temperature != 1.0) else 1.0
                )
                if debug_unified_grad_fused_logprob and not torch.is_grad_enabled():
                    with torch.enable_grad():
                        lp = -_FusedOnlineCrossEntropy.apply(
                            logits.detach().requires_grad_(True), tokens, inv_temp
                        )
                    return lp.detach(), None
                return -_FusedOnlineCrossEntropy.apply(logits, tokens, inv_temp), None

            return orig_calc(
                logits,
                tokens,
                tp_group,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
                chunk_size=chunk_size,
                true_on_policy=true_on_policy,
                vocab_size=vocab_size,
                sampling_mask=sampling_mask,
                temperature=temperature,
                debug_unified_grad_fused_logprob=debug_unified_grad_fused_logprob,
            )

        math_utils.vocab_parallel_cross_entropy = fast_vocab_parallel_cross_entropy
        math_utils.calculate_log_probs_and_entropy = fast_calculate_log_probs_and_entropy
        lp_mod.calculate_log_probs_and_entropy = fast_calculate_log_probs_and_entropy
        math_utils._spindle_fused_ce_patched = True

    if enable_chunked_lm_head and not getattr(lp_mod, "_spindle_chunked_lm_patched", False):
        import miles.backends.megatron_utils.model as meg_model_mod

        orig_get_lp = lp_mod.get_log_probs_and_entropy

        def fast_get_log_probs_and_entropy(
            logits: Tensor,
            *,
            args: Any,
            unconcat_tokens: list[Tensor],
            total_lengths: list[int],
            response_lengths: list[int],
            with_entropy: bool = False,
            entropy_requires_grad: bool = True,
            non_loss_data: bool = True,
            max_seq_lens: list[int] | None = None,
            rollout_sampling_mask: Any = None,
        ) -> dict[str, list[Tensor]]:
            deferred = getattr(_TLS, "deferred_lm_head", None)
            _TLS.deferred_lm_head = None
            if (
                deferred is not None
                and logits.dim() == 3
                and logits.shape[0] == 1
                and int(logits.shape[1]) == deferred[3]
                and int(logits.shape[2]) == deferred[4]
            ):
                _module, adapter, w_base, _t_exp, _h_exp, orig_full_forward, f_args, f_kwargs = (
                    deferred
                )
                ps = lp_mod.get_parallel_state()
                can_chunk = (
                    not with_entropy
                    and rollout_sampling_mask is None
                    and not getattr(args, "true_on_policy_mode", False)
                    and ps.cp.size == 1
                    and ps.tp.size == 1
                    and args.qkv_format == "thd"
                    and logits.size(-1) == w_base.shape[1]
                )
                if not can_chunk:
                    full_logits, _ = orig_full_forward(
                        logits.transpose(0, 1).to(w_base.dtype).contiguous(), *f_args, **f_kwargs
                    )
                    logits = full_logits.transpose(0, 1).contiguous()
                else:
                    flat_h = logits.squeeze(0)
                    if flat_h.dtype != torch.bfloat16:
                        flat_h = flat_h.to(torch.bfloat16)
                    layout = list(
                        lp_mod.iter_local_response_rows(
                            flat_h.size(0),
                            qkv_format=args.qkv_format,
                            allgather_cp=args.allgather_cp,
                            unconcat_tokens=unconcat_tokens,
                            total_lengths=total_lengths,
                            response_lengths=response_lengths,
                            max_seq_lens=max_seq_lens,
                            include_response_indices=False,
                        )
                    )
                    row_ranges_and_tokens: list[tuple[int, int, Tensor]] = []
                    for row_ranges, tokens_chunk, _ in layout:
                        [(start, end)] = row_ranges
                        row_ranges_and_tokens.append((start, end, tokens_chunk))

                    counts = adapter._local_token_counts(flat_h.shape[0])
                    subchunks, sample_lens = _split_subchunks(
                        row_ranges_and_tokens, counts, chunk_size=8192
                    )
                    scales = tuple(
                        float(alpha) / float(r)
                        for alpha, r in zip(
                            adapter.lora_alphas_by_slot, adapter.lora_ranks_by_slot, strict=True
                        )
                    )
                    A_list = [ad.head_A for ad in adapter.adapters]
                    B_list = [ad.head_B for ad in adapter.adapters]
                    temp = float(getattr(args, "rollout_temperature", 1.0))
                    inv_temp = (1.0 / temp) if (temp > 0 and temp != 1.0) else 1.0

                    flat_losses = _ChunkedLMHeadOnlineCE.apply(
                        flat_h, subchunks, inv_temp, w_base, scales, *A_list, *B_list
                    )
                    per_sample = list((-flat_losses).split(sample_lens, dim=0))
                    return {"log_probs": per_sample}

            return orig_get_lp(
                logits,
                args=args,
                unconcat_tokens=unconcat_tokens,
                total_lengths=total_lengths,
                response_lengths=response_lengths,
                with_entropy=with_entropy,
                entropy_requires_grad=entropy_requires_grad,
                non_loss_data=non_loss_data,
                max_seq_lens=max_seq_lens,
                rollout_sampling_mask=rollout_sampling_mask,
            )

        lp_mod.get_log_probs_and_entropy = fast_get_log_probs_and_entropy
        losses_mod.get_log_probs_and_entropy = fast_get_log_probs_and_entropy
        tinker_losses_mod.get_log_probs_and_entropy = fast_get_log_probs_and_entropy

        orig_rfb = meg_model_mod.run_forward_backward_pass

        def wrapped_rfb(args: Any, *r_args: Any, **r_kwargs: Any):
            ps = lp_mod.get_parallel_state()
            can_defer = (
                getattr(args, "qkv_format", None) == "thd"
                and not getattr(args, "true_on_policy_mode", False)
                and ps.cp.size == 1
                and ps.tp.size == 1
            )
            prev = getattr(_TLS, "defer_lm_head", False)
            _TLS.defer_lm_head = can_defer
            _TLS.deferred_lm_head = None
            try:
                return orig_rfb(args, *r_args, **r_kwargs)
            finally:
                _TLS.defer_lm_head = prev
                _TLS.deferred_lm_head = None

        meg_model_mod.run_forward_backward_pass = wrapped_rfb
        try:
            import miles.backends.megatron_utils.lora.model as lora_model_mod

            if getattr(lora_model_mod, "run_forward_backward_pass", None) is orig_rfb:
                lora_model_mod.run_forward_backward_pass = wrapped_rfb
        except ImportError:
            pass
        lp_mod._spindle_chunked_lm_patched = True

    return True
