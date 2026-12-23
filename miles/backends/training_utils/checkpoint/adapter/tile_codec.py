"""Storage contract for offline row-slab LoRA merge codecs."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol

import torch


@dataclass(frozen=True)
class TensorInfo:
    shard: str
    offset: int
    size: int
    dtype: str
    shape: tuple[int, ...]


@dataclass(frozen=True)
class TensorGroup:
    """The logical matrices sharing an encoding, and every physical tensor the codec writes."""

    shapes: dict[str, tuple[int, int]]
    storage_keys: tuple[str, ...]
    row_alignment: int = 1


@dataclass(frozen=True)
class Region:
    key: str
    start: int
    stop: int


# A whole tensor (including a scalar) is read with start=stop=None.
ReadRows = Callable[[str, int | None, int | None], torch.Tensor]
# Byte offsets are relative to the start of the named tensor in its original shard.
Span = tuple[str, int, torch.Tensor]


class TileCodec(Protocol):
    recipes: tuple[str, ...] = ("checkpoint",)

    def plan_group(
        self, key: str, headers: dict[str, TensorInfo], config: dict, recipe: str
    ) -> TensorGroup | None: ...
    def decode_tile(self, group: TensorGroup, region: Region, read: ReadRows) -> torch.Tensor: ...
    def encode_tile(
        self, group: TensorGroup, region: Region, merged: torch.Tensor, delta: torch.Tensor, read: ReadRows, stats
    ) -> Iterable[Span]: ...

    def group_stats(self, group: TensorGroup, merged_tiles: Iterable[tuple[Region, torch.Tensor]]):
        """Consume the prepass only for codecs that share statistics across tiles or matrices."""
        return None

    def codec_identity(self) -> object | None:
        """Return a JSON-serializable config/version fingerprint to permit shard reuse across resumes."""
        return None
