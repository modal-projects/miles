"""Tile codecs for unpacked HF block FP8 and BF16 matrices."""

import re
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from miles.backends.training_utils.checkpoint.adapter.tile_codec import TensorGroup, TileCodec

RECIPES = ("checkpoint", "deepgemm-pow2-dense", "deepgemm-pow2-dense-pow2-experts", "pow2")
_FP8 = torch.float8_e4m3fn
_MAX = torch.finfo(_FP8).max


@dataclass(frozen=True)
class BlockFP8Group(TensorGroup):
    block_width: int = 128
    pow2: bool = False

    @property
    def block(self):
        return self.row_alignment, self.block_width


def _blocks(x, block):
    rows, cols = x.shape
    h, w = block
    padded = F.pad(x, (0, -cols % w, 0, -rows % h))
    return padded.reshape(padded.shape[0] // h, h, padded.shape[1] // w, w)


def _expand(grid, shape, block):
    return grid.repeat_interleave(block[0], 0).repeat_interleave(block[1], 1)[: shape[0], : shape[1]]


def quantize_block_fp8(x, block, *, pow2):
    """E4M3FN codes and unpacked FP32 multipliers for real elements of a row-aligned slab."""
    if not torch.isfinite(x).all():
        raise ValueError("nonfinite FP8 input")
    amax = _blocks(x.float(), block).abs().amax(dim=(1, 3))
    scales = amax.clamp_min(1e-4 if pow2 else 1e-10) / _MAX
    if pow2:
        mantissa, exponent = torch.frexp(scales)
        scales = torch.ldexp(torch.ones_like(scales), exponent - (mantissa == 0.5).int())
    expanded = _expand(scales, x.shape, block)
    codes = (x / expanded).clamp(-_MAX, _MAX).to(_FP8)
    if not (torch.isfinite(scales).all() and torch.isfinite(codes.float() * expanded).all()):
        raise ValueError("nonfinite FP8 output")
    return codes, scales


class BlockFP8Codec(TileCodec):
    recipes = RECIPES

    def codec_identity(self):
        if type(self) is not BlockFP8Codec:
            return None
        return {"version": 1}

    def plan_group(self, key, headers, config, recipe):
        info = headers.get(key)
        if info is None or info.dtype != "F8_E4M3":
            return None
        q = config.get("quantization_config", {})
        block = q.get("weight_block_size")
        if (
            q.get("quant_method") != "fp8"
            or q.get("fmt", "e4m3") != "e4m3"
            or not isinstance(block, list)
            or len(block) != 2
            or not all(type(x) is int and x > 0 for x in block)
        ):
            raise ValueError(f"{key}: expected E4M3 block FP8 quantization config")
        scale = key.removesuffix(".weight") + ".weight_scale_inv"
        shape = tuple((n + b - 1) // b for n, b in zip(info.shape, block, strict=True))
        companion = headers.get(scale)
        if not companion or companion.shape != shape or companion.dtype != "F32":
            raise ValueError(f"{key}: missing or invalid companion scale {scale}, expected F32 {shape}")
        routed = re.search(r"(?:^|\.)experts\.\d+\.", key)
        pow2 = recipe in ("pow2", "deepgemm-pow2-dense-pow2-experts") or (
            recipe == "deepgemm-pow2-dense" and not routed
        )
        return BlockFP8Group({key: info.shape}, (key, scale), *block, pow2=pow2)

    def _source(self, group, region, read):
        h, _ = group.block
        return read(region.key, region.start, region.stop), read(
            group.storage_keys[1], region.start // h, (region.stop + h - 1) // h
        )

    def decode_tile(self, group, region, read):
        codes, scales = self._source(group, region, read)
        if not (torch.isfinite(scales) & (scales > 0)).all():
            raise ValueError(f"{region.key}: expected positive finite FP8 scales")
        x = codes.float() * _expand(scales, codes.shape, group.block)
        if not torch.isfinite(x).all():
            raise ValueError(f"{region.key}: nonfinite decoded FP8 weight")
        if group.pow2:
            codes, scales = quantize_block_fp8(x.bfloat16().float(), group.block, pow2=True)
            x = codes.float() * _expand(scales, codes.shape, group.block)
        return x

    def encode_tile(self, group, region, merged, delta, read, stats):
        codes, scales = quantize_block_fp8(merged, group.block, pow2=group.pow2)
        original, old_scales = self._source(group, region, read)
        changed = _blocks(delta, group.block).ne(0).any(dim=(1, 3))
        # Preserve the checkpoint encoding of every zero-update block, including noncanonical scales.
        data = torch.where(
            _expand(changed, merged.shape, group.block), codes.view(torch.uint8), original.view(torch.uint8)
        )
        yield region.key, region.start * data.size(1), data
        scale_offset = (region.start // group.row_alignment) * scales.size(1) * scales.element_size()
        yield group.storage_keys[1], scale_offset, torch.where(changed, scales, old_scales)


class BF16Codec(TileCodec):
    def codec_identity(self):
        if type(self) is not BF16Codec:
            return None
        return {"version": 1}

    def plan_group(self, key, headers, config, recipe):
        if key in headers and headers[key].dtype == "BF16":
            return TensorGroup({key: headers[key].shape}, (key,))
        return None

    def decode_tile(self, group, region, read):
        return read(region.key, region.start, region.stop).float()

    def encode_tile(self, group, region, merged, delta, read, stats):
        value = torch.where(delta != 0, merged.bfloat16(), read(region.key, region.start, region.stop))
        if not torch.isfinite(value).all():
            raise ValueError(f"{region.key}: nonfinite BF16 output")
        yield region.key, region.start * value.size(1) * value.element_size(), value
