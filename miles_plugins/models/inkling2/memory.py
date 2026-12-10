"""CPU-saved layer activations and bounded output memory for long-context training."""

from contextlib import nullcontext
from functools import wraps

import torch
from torch.autograd.function import once_differentiable


def offload_saved_tensors(forward):
    @wraps(forward)
    def wrapped(self, *args, **kwargs):
        if self.config.inkling2.long_context:
            offloader = _ActivationOffloader(self.parameters())
            saved = torch.autograd.graph.saved_tensors_hooks(offloader.pack, offloader.unpack)
        else:
            saved = nullcontext()
        with saved:
            return forward(self, *args, **kwargs)

    return wrapped


class _ActivationOffloader:
    def __init__(self, parameters):
        self.parameter_storages = {(p.device, p.untyped_storage().data_ptr()) for p in parameters}

    def pack(self, tensor):
        value = tensor.detach()
        if (value.device, value.untyped_storage().data_ptr()) in self.parameter_storages:
            return value
        if value.device.type == "cuda":
            packed = torch.empty_like(value, device="cpu", pin_memory=True)
            packed.copy_(value)
        else:
            packed = value.cpu()
        return value.device, packed

    @staticmethod
    def unpack(saved):
        if isinstance(saved, torch.Tensor):
            return saved
        device, tensor = saved
        return tensor.to(device, non_blocking=tensor.is_pinned())


def residual_context(blocks, previous, *, updated):
    return torch.stack(blocks, dim=-2) if updated or previous is None else previous


def offloaded_softcap_logits(logits, cap, vocab_start, vocab_size, chunk_rows=1024):
    """Consume fresh projection logits; the fused loss may reuse them for its gradient."""
    return _OffloadedSoftcap.apply(logits, cap, vocab_start, vocab_size, chunk_rows)


class _OffloadedSoftcap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, cap, vocab_start, vocab_size, chunk_rows):
        ctx.cap = cap
        ctx.chunk_rows = chunk_rows
        ctx.valid_columns = max(0, min(logits.shape[-1], vocab_size - vocab_start))
        ctx.output_ptr = logits.data_ptr()
        if ctx.needs_input_grad[0]:
            ctx.save_for_backward(logits.detach().to("cpu", copy=True))
        ctx.mark_dirty(logits)
        logits.div_(cap).tanh_().mul_(cap)
        logits[..., ctx.valid_columns :].fill_(torch.finfo(logits.dtype).min)
        return logits

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        (saved,) = ctx.saved_tensors
        # The fused loss returns its consumed logits buffer; other gradients stay read-only.
        reuse_output = grad_output.is_contiguous() and grad_output.data_ptr() == ctx.output_ptr
        grad_input = (
            grad_output if reuse_output else torch.empty_like(grad_output, memory_format=torch.contiguous_format)
        )
        width = saved.shape[-1]
        saved_rows = saved.reshape(-1, width)
        grad_rows = grad_output.reshape(-1, width)
        result_rows = grad_input.view(-1, width)
        for start in range(0, len(saved_rows), ctx.chunk_rows):
            stop = start + ctx.chunk_rows
            values = saved_rows[start:stop].to(grad_output.device, copy=True)
            values.div_(ctx.cap).tanh_()
            gradient = torch.ops.aten.tanh_backward(grad_rows[start:stop] * ctx.cap, values)
            result_rows[start:stop].copy_(gradient.div_(ctx.cap))
        grad_input[..., ctx.valid_columns :].zero_()
        return grad_input, None, None, None, None
