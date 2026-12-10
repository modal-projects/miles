"""Merge an immutable LoRA adapter into the original HF shards, one row slab at a time."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import struct
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch
from safetensors import safe_open

from miles.backends.training_utils.checkpoint.adapter.adapter_exports import portable_factors
from miles.backends.training_utils.checkpoint.adapter.adapter_state import ADAPTER_STATE_DIRNAME
from miles.backends.training_utils.checkpoint.adapter.block_fp8 import BF16Codec, BlockFP8Codec
from miles.backends.training_utils.checkpoint.adapter.commit import _fsync, _rename_noreplace
from miles.backends.training_utils.checkpoint.adapter.parametrization import PARAMETRIZATION_FILENAME
from miles.backends.training_utils.checkpoint.adapter.readers import ExportFactor, open_export_factors
from miles.backends.training_utils.checkpoint.adapter.tile_codec import Region, TensorGroup, TensorInfo, TileCodec

_INDEX = "model.safetensors.index.json"
_MANIFEST = "merge_manifest.json"
_PARENT_MANIFEST = ".weights-manifest.json"
_CODECS = (BlockFP8Codec(), BF16Codec())


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    with tmp.open("x") as out:
        json.dump(obj, out, indent=2, sort_keys=True)
        out.flush()
        os.fsync(out.fileno())
    tmp.replace(path)
    _fsync(path.parent)


def _snapshot_headers(base):
    if (base / _INDEX).is_file():
        if os.path.lexists(base / "model.safetensors"):
            raise ValueError(f"ambiguous base layout: both {_INDEX} and model.safetensors exist")
        index = json.loads((base / _INDEX).read_text())["weight_map"]
    else:
        with safe_open(base / "model.safetensors", framework="pt") as handle:
            index = dict.fromkeys(handle.keys(), "model.safetensors")
    by_shard = defaultdict(set)
    for key, shard in index.items():
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError(f"invalid shard filename {shard!r}")
        by_shard[shard].add(key)
    if not by_shard:
        raise ValueError("empty base index")
    headers = {}
    for shard, keys in by_shard.items():
        with safe_open(base / shard, framework="pt") as handle:
            if set(handle.keys()) != keys:
                raise ValueError(f"{shard}: tensor names disagree with HF index")
        with (base / shard).open("rb") as src:
            (length,) = struct.unpack("<Q", src.read(8))
            entries = json.loads(src.read(length))
        for key in keys:
            entry = entries[key]
            lo, hi = entry["data_offsets"]
            headers[key] = TensorInfo(shard, 8 + length + lo, hi - lo, entry["dtype"], tuple(entry["shape"]))
    return headers


def _base_files(base):
    return {
        p.relative_to(base).as_posix(): p
        for p in base.rglob("*")
        if p.is_file()
        and not {".git", ".cache"}.intersection(p.relative_to(base).parts)
        and p.relative_to(base).as_posix() != _PARENT_MANIFEST
    }


def _verify_base(base, files, config, run, adapter_config, expected_manifest, expected_revision):
    path = base / _PARENT_MANIFEST
    manifest_hash = _sha256(path) if path.is_file() else None
    if expected_manifest and manifest_hash != expected_manifest:
        raise ValueError("base manifest SHA-256 differs from the expected base")
    manifest = json.loads(path.read_text()) if path.exists() else {}
    snapshot = base.parent.name == "snapshots"
    revision = manifest.get("commit") or (base.name if snapshot else config.get("_commit_hash"))
    pins = (expected_revision, adapter_config.get("revision"))
    for pin in pins:
        if pin and pin != revision:
            raise ValueError(f"base revision {revision!r} differs from requested {pin!r}")
    identities = {config.get("_name_or_path"), str(base)}
    if snapshot and base.parent.parent.name.startswith("models--"):
        identities.add(base.parent.parent.name.removeprefix("models--").replace("--", "/"))
    for name in (run.base_model, adapter_config.get("base_model_name_or_path")):
        if name and name not in identities and Path(name).resolve() != base and not (expected_manifest or any(pins)):
            raise ValueError(
                f"adapter base {name!r} differs from the supplied base; supply the expected manifest SHA-256 or revision for a relocated snapshot"
            )
    if not (run.base_model or adapter_config.get("base_model_name_or_path") or expected_manifest or any(pins)):
        raise ValueError("adapter records no base identity; supply an expected base manifest SHA-256 or revision")
    hashes = {name: _sha256(p) for name, p in files.items()}
    if path.exists():
        recorded = manifest.get("files")
        if not isinstance(recorded, dict):
            raise ValueError("base manifest must record file hashes")
        if recorded.keys() != hashes.keys() or any(
            entry["sha256"] != hashes[name] or entry["size"] != files[name].stat().st_size
            for name, entry in recorded.items()
        ):
            raise ValueError("base files disagree with the source manifest")
    return hashes, manifest_hash, revision


@dataclass(frozen=True)
class MergeGroup:
    codec: TileCodec
    group: TensorGroup
    factors: dict[str, tuple[ExportFactor, ExportFactor]]


def _plan_groups(plan, headers, config, recipe, codecs):
    modules = {}
    for name, factor in plan.items():
        module, side = name.removeprefix("base_model.model.").removesuffix(".weight").rsplit(".", 1)
        modules.setdefault(f"{module}.weight", {})[side] = factor
    groups = defaultdict(list)
    owned = set()
    planned = set()
    expert_ids = defaultdict(set)
    for key in modules:
        match = re.fullmatch(r"(.*\.experts\.)[0-9]+(\..+)\.weight", key)
        if match:
            expert_ids[(match[1], match[2])].add(key)
        if key in planned:
            continue
        for codec in codecs:
            group = codec.plan_group(key, headers, config, recipe)
            if group is not None:
                break
        else:
            raise ValueError(f"{key}: base weight missing or unsupported encoding")
        if key not in group.shapes or planned.intersection(group.shapes) or owned.intersection(group.storage_keys):
            raise ValueError(f"{key}: inconsistent tensor group ownership")
        factors = {}
        for member, shape in group.shapes.items():
            if member in modules:
                a, b = modules[member]["lora_A"], modules[member]["lora_B"]
                if len(a.shape) != 2 or len(b.shape) != 2 or shape != (b.shape[0], a.shape[1]):
                    raise ValueError(
                        f"{member}: base shape {shape} incompatible with LoRA factors {a.shape}, {b.shape}"
                    )
                factors[member] = (a, b)
        planned.update(group.shapes)
        owned.update(group.storage_keys)
        work = MergeGroup(codec, group, factors)
        for shard in {headers[k].shard for k in group.storage_keys}:
            groups[shard].append(work)
    if expert_ids:
        base_experts = defaultdict(set)
        for key in headers.keys() | planned:
            match = re.fullmatch(r"(.*\.experts\.)([0-9]+)(\..+)\.weight", key)
            if match:
                base_experts[(match[1], match[3])].add(key)
        for family, adapted in expert_ids.items():
            if adapted != base_experts[family] or adapted != {
                f"{family[0]}{i}{family[1]}.weight" for i in range(len(adapted))
            }:
                raise ValueError(f"incomplete expert IDs for {family}")
    return groups, owned


def _merge_group(work, handles, headers, shard, out, multiplier, device):
    group, codec = work.group, work.codec

    def tiles():
        for key, shape in group.shapes.items():
            if key in work.factors:
                a, b = (f.read(0).to(device=device, dtype=torch.float32) for f in work.factors[key])
            step = max(1, 1024 // group.row_alignment) * group.row_alignment
            for start in range(0, shape[0], step):
                region = Region(key, start, min(start + step, shape[0]))

                @cache
                def read(name, lo, hi):
                    handle = handles[headers[name].shard]
                    tensor = handle.get_tensor(name) if lo is None else handle.get_slice(name)[lo:hi]
                    return tensor.to(device)

                base = codec.decode_tile(group, region, read)
                delta = (
                    (b[start : region.stop] @ a).mul_(multiplier) if key in work.factors else torch.zeros_like(base)
                )
                merged = base + delta
                if not torch.isfinite(merged).all():
                    raise ValueError(f"{key}: nonfinite merged weight")
                yield region, merged, delta, read

    stats = codec.group_stats(group, ((region, merged) for region, merged, _, _ in tiles()))
    ends = {key: 0 for key in group.storage_keys if headers[key].shard == shard}
    for region, merged, delta, read in tiles():
        for key, offset, tensor in codec.encode_tile(group, region, merged, delta, read, stats):
            info = headers[key]
            if key not in group.storage_keys or offset < 0 or offset + tensor.nbytes > info.size:
                raise ValueError(f"{key}: encoded span outside its tensor group")
            if info.shard == shard:
                if offset != ends[key]:
                    raise ValueError(f"{key}: codec spans must be contiguous in tensor order")
                ends[key] += tensor.nbytes
                out.seek(info.offset + offset)
                out.write(memoryview(tensor.contiguous().cpu().reshape(-1).view(torch.uint8).numpy()))

    if any(end != headers[key].size for key, end in ends.items()):
        raise ValueError("codec did not fill its output tensors")


def _copy_range(src, dst, start, stop):
    src.seek(start)
    dst.seek(start)
    remaining = stop - start
    while remaining:
        chunk = src.read(min(8 << 20, remaining))
        if not chunk:
            raise EOFError("truncated base shard")
        dst.write(chunk)
        remaining -= len(chunk)


def _write_shard(base, stage, shard, entries, groups, owned, headers, multiplier, device):
    with ExitStack() as stack:
        dst = stage / shard
        dst.unlink(missing_ok=True)
        out = stack.enter_context(dst.open("xb"))
        src = stack.enter_context((base / shard).open("rb"))
        size = os.fstat(src.fileno()).st_size
        out.truncate(size)
        end = 0
        for key, info in sorted(entries, key=lambda kv: kv[1].offset):
            if key in owned:
                _copy_range(src, out, end, info.offset)
                end = info.offset + info.size
        _copy_range(src, out, end, size)
        needed = {headers[k].shard for w in groups for k in w.group.storage_keys}
        handles = {s: stack.enter_context(safe_open(base / s, framework="pt")) for s in needed}
        for work in sorted(
            groups, key=lambda w: min(headers[k].offset for k in w.group.storage_keys if headers[k].shard == shard)
        ):
            _merge_group(work, handles, headers, shard, out, multiplier, device)
        out.flush()
        os.fsync(out.fileno())
    with safe_open(stage / shard, framework="pt") as check:
        if set(check.keys()) != {k for k, _ in entries}:
            raise ValueError(f"{shard}: output validation failed")
    return _sha256(stage / shard)


def _adapter_hashes(adapter, external):
    files = [adapter / PARAMETRIZATION_FILENAME, adapter / "adapter_config.json"]
    if (adapter / ADAPTER_STATE_DIRNAME).is_dir():
        files.extend(p for p in (adapter / ADAPTER_STATE_DIRNAME).rglob("*") if p.is_file())
    else:
        files.append(adapter / "adapter_model.safetensors")
    hashes = {p.relative_to(adapter).as_posix(): _sha256(p) for p in files if p.is_file()}
    if external:
        hashes[PARAMETRIZATION_FILENAME] = _sha256(external)
    return hashes


def _device_identity(device):
    return f"cuda:{torch.cuda.get_device_name()}" if device == "cuda" else device


def _codec_identity(codec):
    cls = f"{type(codec).__module__}.{type(codec).__qualname__}"
    try:
        raw = codec.codec_identity()
    except AttributeError:
        raw = None
    if raw is None:
        return {"class": cls, "resumable": False}, False
    try:
        config = json.loads(json.dumps(raw, sort_keys=True, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{type(codec).__qualname__}.codec_identity() must return finite JSON data") from exc
    return {"class": cls, "config": config}, True


def _stage_inventory(stage):
    actual_files = set()
    actual_dirs = set()
    for entry in stage.rglob("*"):
        rel = entry.relative_to(stage).as_posix()
        if entry.is_symlink():
            raise ValueError(f"unexpected symlink in partial directory: {rel}")
        if entry.is_dir():
            actual_dirs.add(rel)
        elif entry.is_file():
            actual_files.add(rel)
        else:
            raise ValueError(f"unexpected entry in partial directory: {rel}")
    return actual_files, actual_dirs


def _publish(base, stage, output, files, headers, groups, owned, identity, multiplier, device, *, resumable=True):
    progress = stage / _MANIFEST
    tmp_manifest = progress.with_suffix(".tmp")
    expected = set(files) | {_MANIFEST}
    expected_dirs = {parent.as_posix() for name in expected for parent in Path(name).parents if parent != Path(".")}
    manifest = json.loads(progress.read_text()) if progress.exists() else None
    if manifest is None:
        if any(p != tmp_manifest for p in stage.iterdir()):
            raise ValueError(f"unrecognized partial directory {stage}")
        manifest = {"inputs": identity, "shards": {}}
        _write_json(progress, manifest)
    else:
        if not resumable or manifest["inputs"] != identity:
            raise ValueError("partial export belongs to different inputs or merge settings")
        actual_files, actual_dirs = _stage_inventory(stage)
        unexpected = (actual_files - expected - {tmp_manifest.name}) | (actual_dirs - expected_dirs)
        if unexpected:
            raise ValueError(f"unrecognized entries in partial directory {stage}: {sorted(unexpected)}")
    by_shard = defaultdict(list)
    for key, info in headers.items():
        by_shard[info.shard].append((key, info))
    for shard, entries in sorted(by_shard.items()):
        dst = stage / shard
        completed = manifest["shards"].get(shard)
        if (
            completed
            and dst.is_file()
            and not dst.is_symlink()
            and dst.stat().st_nlink == 1
            and _sha256(dst) == completed
        ):
            continue
        manifest["shards"][shard] = _write_shard(
            base, stage, shard, entries, groups[shard], owned, headers, multiplier, device
        )
        _write_json(progress, manifest)
    ancillary = files.keys() - by_shard.keys()
    extra_safetensors = sorted(name for name in ancillary if name.endswith(".safetensors"))
    if extra_safetensors:
        raise ValueError(f"ambiguous base layout: unindexed safetensors files {extra_safetensors}")
    for name in ancillary:
        dst = stage / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.unlink(missing_ok=True)
        shutil.copyfile(files[name], dst)
        if _sha256(dst) != identity["base_files"][name]:
            raise ValueError(f"{name}: copied file hash differs")
        _fsync(dst)
        _fsync(dst.parent)
    tmp_manifest.unlink(missing_ok=True)
    actual_files, actual_dirs = _stage_inventory(stage)
    if actual_files != expected or actual_dirs != expected_dirs:
        raise ValueError(
            f"partial directory inventory disagrees with expected layout: "
            f"unexpected={sorted((actual_files - expected) | (actual_dirs - expected_dirs))}, "
            f"missing={sorted((expected - actual_files) | (expected_dirs - actual_dirs))}"
        )
    _fsync(stage)
    _rename_noreplace(stage, output)
    _fsync(output.parent)


@torch.inference_mode()
def merge_lora_adapter(
    base: Path,
    adapter: Path,
    output: Path,
    *,
    recipe: str,
    device="cpu",
    parametrization_file=None,
    base_manifest_sha256=None,
    base_revision=None,
    codecs=_CODECS,
):
    """Publish a merged HF directory. A retry verifies and reuses complete shards in its sibling partial directory."""
    base, adapter, output = (Path(p).resolve() for p in (base, adapter, output))
    if os.path.lexists(output):
        raise FileExistsError(output)
    if output.is_relative_to(base) or output.is_relative_to(adapter):
        raise ValueError("output must be outside the immutable input directories")
    if not any(recipe in codec.recipes for codec in codecs) or device not in ("cpu", "cuda"):
        raise ValueError(f"unsupported recipe or device: {recipe}, {device}")
    config = json.loads((base / "config.json").read_text())
    headers = _snapshot_headers(base)
    files = _base_files(base)
    if _MANIFEST in files:
        raise ValueError(f"base already contains {_MANIFEST}")
    indexed_shards = {info.shard for info in headers.values()}
    extra_safetensors = sorted(name for name in files if name.endswith(".safetensors") and name not in indexed_shards)
    if extra_safetensors:
        raise ValueError(f"ambiguous base layout: unindexed safetensors files {extra_safetensors}")
    codec_entries = [_codec_identity(codec) for codec in codecs]
    codec_identities = [entry for entry, _ in codec_entries]
    resumable = all(ok for _, ok in codec_entries)
    with open_export_factors(
        adapter, config, scratch_parent=output.parent, parametrization_file=parametrization_file, allow_peft=True
    ) as source:
        run, targets, factors, adapter_config = source
        groups, owned = _plan_groups(portable_factors(factors, run, targets, config), headers, config, recipe, codecs)
        base_hashes, parent_manifest, revision = _verify_base(
            base, files, config, run, adapter_config, base_manifest_sha256, base_revision
        )
        identity = {
            "writer_version": 1,
            "codecs": codec_identities,
            "recipe": recipe,
            "device": _device_identity(device),
            "rank": run.lora_rank,
            "alpha": run.lora_alpha,
            "factor_dtype": "BF16" if (adapter / ADAPTER_STATE_DIRNAME).is_dir() else "native",
            "base_revision": revision,
            "base_manifest_sha256": parent_manifest,
            "base_files": base_hashes,
            "adapter_files": _adapter_hashes(adapter, parametrization_file),
        }
        stage = output.with_name(f".{output.name}.partial")
        stage.mkdir(mode=0o700, parents=True, exist_ok=True)
        fd = os.open(stage, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.path.lexists(output):
                raise FileExistsError(output)
            precision = torch.get_float32_matmul_precision()
            try:
                torch.set_float32_matmul_precision("highest")
                _publish(
                    base,
                    stage,
                    output,
                    files,
                    headers,
                    groups,
                    owned,
                    identity,
                    run.lora_alpha / run.lora_rank,
                    device,
                    resumable=resumable,
                )
            finally:
                torch.set_float32_matmul_precision(precision)
        finally:
            os.close(fd)
