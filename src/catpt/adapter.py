"""PEFT LoRA directory serialization, validation, and provenance for CAT-LoRA.

Standardizes CAT-LoRA exports on Hugging Face PEFT LoRA directories so the exact
same directory loads directly in `catpt`, patched TensorFold (`TF_DS_LORA_OVERLAY`),
Hugging Face `peft`, and vLLM's DeepSeek-V4.1 LoRA loader (`vllm#57245`):

    <adapter_dir>/
      adapter_config.json        # Standard PEFT LORA config (no custom keys)
      adapter_model.safetensors  # BF16 tensors with `format=pt` metadata
      catpt_config.json          # Optional CATPT provenance sidecar

Key mapping:
    layers.<L>.attn.<proj>.lora_{A,B}
        <-> base_model.model.layers.<L>.attn.<proj>.lora_{A,B}.weight

where `<proj>` is in `{"wq_a", "wq_b", "wkv", "wo_b"}` for serving adapters
(and additionally `"wo_a.slice.<g>"` for experimental PyTorch-only exports).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping, Sequence

if TYPE_CHECKING:
    import torch

ADAPTER_WEIGHTS_FILENAME = "adapter_model.safetensors"
ADAPTER_CONFIG_FILENAME = "adapter_config.json"
CATPT_CONFIG_FILENAME = "catpt_config.json"
CATPT_CONFIG_FORMAT = "catpt-peft-v1"
LEGACY_FORMAT = "catpt-dsv41-lora-v1"

MAX_SERVING_RANK = 256
MAX_CONFIG_BYTES = 4 * 1024 * 1024
MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_F32_MAX = 3.4028234663852886e+38
_MANAGED_ADAPTER_FILES: frozenset[str] = frozenset(
    {ADAPTER_WEIGHTS_FILENAME, ADAPTER_CONFIG_FILENAME, CATPT_CONFIG_FILENAME}
)

SERVING_PROJECTIONS: frozenset[str] = frozenset({"wq_a", "wq_b", "wkv", "wo_b"})
ALL_PROJECTIONS: frozenset[str] = frozenset({"wq_a", "wq_b", "wkv", "wo_a", "wo_b"})

_CANON_UINT = r"(?:0|[1-9][0-9]*)"
_PEFT_SERVING_KEY_RE = re.compile(
    rf"^base_model\.model\.(layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b))\.lora_(A|B)\.weight$",
    re.ASCII,
)
_PEFT_ALL_KEY_RE = re.compile(
    rf"^base_model\.model\.(layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b|wo_a\.slice\.({_CANON_UINT})))\.lora_(A|B)\.weight$",
    re.ASCII,
)
_INTERNAL_SERVING_KEY_RE = re.compile(
    rf"^(layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b))\.lora_(A|B)$",
    re.ASCII,
)
_INTERNAL_ALL_KEY_RE = re.compile(
    rf"^(layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b|wo_a\.slice\.({_CANON_UINT})))\.lora_(A|B)$",
    re.ASCII,
)
_LOGICAL_SERVING_TARGET_RE = re.compile(
    rf"^layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b)$",
    re.ASCII,
)
_LOGICAL_ALL_TARGET_RE = re.compile(
    rf"^layers\.({_CANON_UINT})\.attn\.(wq_a|wq_b|wkv|wo_b|wo_a\.slice\.({_CANON_UINT}))$",
    re.ASCII,
)

# Harmless PEFT config keys accepted when set to default/inactive values.
_UNSUPPORTED_TRUE_FLAGS = (
    "use_dora",
    "use_rslora",
    "use_qalora",
    "lora_bias",
    "megatron_config",
    "loftq_config",
    "eva_config",
    "corda_config",
)
_UNSUPPORTED_NONEMPTY_FIELDS = (
    "rank_pattern",
    "alpha_pattern",
    "modules_to_save",
    "exclude_modules",
    "target_parameters",
    "trainable_token_indices",
    "layers_to_transform",
    "alora_invocation_tokens",
    "layer_replication",
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_alpha(value: Any) -> int | float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Invalid lora_alpha: {value!r} (must be a finite number)")
    fv = float(value)
    if not math.isfinite(fv) or fv < 0.0:
        raise ValueError(f"Invalid lora_alpha: {value!r} (must be finite and >= 0)")
    if fv.is_integer():
        return int(fv)
    return fv


def _normalize_rank(value: Any, *, allow_non_serving: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Invalid LoRA rank r: {value!r} (must be a positive int)")
    if not allow_non_serving and value > MAX_SERVING_RANK:
        raise ValueError(
            f"Unsupported LoRA rank r={value} (serving adapters require 1 <= r <= {MAX_SERVING_RANK})"
        )
    return int(value)


def _parse_and_validate_safetensors_header(
    weights_raw: bytes, source: str
) -> dict[str, tuple[str, tuple[int, ...], tuple[int, int]]]:
    """Pure-stdlib strict safetensors header parser enforcing complete contiguous coverage."""
    if len(weights_raw) < 8:
        raise ValueError(f"Truncated safetensors file {source} ({len(weights_raw)} bytes)")
    hdr_len = struct.unpack_from("<Q", weights_raw, 0)[0]
    if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER_BYTES or 8 + hdr_len > len(weights_raw):
        raise ValueError(
            f"Invalid safetensors header length {hdr_len} in {source} (file size {len(weights_raw)})"
        )
    try:
        hdr = json.loads(weights_raw[8 : 8 + hdr_len].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse safetensors header in {source}: {exc}") from exc
    if not isinstance(hdr, dict):
        raise ValueError(f"Safetensors header in {source} must be a JSON object")

    data_len = len(weights_raw) - 8 - hdr_len
    entries: dict[str, tuple[str, tuple[int, ...], tuple[int, int]]] = {}
    spans: list[tuple[int, int, str]] = []
    for k, meta in hdr.items():
        if k == "__metadata__":
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid __metadata__ in {source}")
            continue
        if not isinstance(meta, dict):
            raise ValueError(f"Invalid tensor entry for {k!r} in {source}")
        dtype_str = meta.get("dtype")
        raw_shape = meta.get("shape")
        raw_offs = meta.get("data_offsets")
        if not isinstance(dtype_str, str):
            raise ValueError(f"Missing dtype for {k!r} in {source}")
        if not isinstance(raw_shape, list) or any(isinstance(d, bool) or not isinstance(d, int) or d < 0 for d in raw_shape):
            raise ValueError(f"Invalid shape {raw_shape!r} for {k!r} in {source}")
        if (
            not isinstance(raw_offs, list)
            or len(raw_offs) != 2
            or any(isinstance(o, bool) or not isinstance(o, int) or o < 0 for o in raw_offs)
        ):
            raise ValueError(f"Invalid data_offsets {raw_offs!r} for {k!r} in {source}")
        begin, end = int(raw_offs[0]), int(raw_offs[1])
        if end < begin or end > data_len:
            raise ValueError(f"Out-of-bounds data_offsets [{begin}, {end}] for {k!r} in {source} (data_len={data_len})")
        shape = tuple(int(d) for d in raw_shape)
        entries[str(k)] = (dtype_str, shape, (begin, end))
        spans.append((begin, end, str(k)))

    if not entries:
        raise ValueError(f"{source} contains no tensors")

    spans.sort(key=lambda item: (item[0], item[1]))
    cur = 0
    for begin, end, k in spans:
        if begin != cur:
            raise ValueError(
                f"Non-contiguous safetensors data layout in {source} at {k!r}: "
                f"expected offset {cur}, got {begin}"
            )
        cur = end
    if cur != data_len:
        raise ValueError(
            f"Safetensors file {source} has {data_len - cur} trailing unclaimed byte(s)"
        )
    return entries


def _is_recognized_peft_dir(path: Path) -> bool:
    """Return True iff `path` is a real directory containing ONLY recognized PEFT adapter files."""
    if path.is_symlink() or not path.is_dir():
        return False
    entries = list(path.iterdir())
    names: set[str] = set()
    for child in entries:
        if child.is_symlink() or not child.is_file():
            return False
        if child.name not in _MANAGED_ADAPTER_FILES:
            return False
        names.add(child.name)
    return ADAPTER_CONFIG_FILENAME in names and ADAPTER_WEIGHTS_FILENAME in names


def _canonical_json_bytes(obj: Mapping[str, Any]) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def _fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def internal_to_peft_key(key: str, *, allow_non_serving: bool = False) -> str:
    """Map `layers.L.attn.P.lora_A` -> `base_model.model.layers.L.attn.P.lora_A.weight`."""
    pat = _INTERNAL_ALL_KEY_RE if allow_non_serving else _INTERNAL_SERVING_KEY_RE
    m = pat.match(key)
    if not m:
        raise ValueError(
            f"Unsupported CAT-LoRA tensor key {key!r} "
            f"(allow_non_serving={allow_non_serving})"
        )
    logical = m.group(1)
    half = m.group(m.lastindex)
    return f"base_model.model.{logical}.lora_{half}.weight"


def peft_to_internal_key(key: str, *, allow_non_serving: bool = False) -> tuple[str, int, str, str]:
    """Parse a PEFT tensor key -> `(internal_key, layer_idx, proj_family, half)`.

    `proj_family` is one of `wq_a`, `wq_b`, `wkv`, `wo_b`, or `wo_a`.
    """
    pat = _PEFT_ALL_KEY_RE if allow_non_serving else _PEFT_SERVING_KEY_RE
    m = pat.match(key)
    if not m:
        raise ValueError(
            f"Unsupported PEFT LoRA tensor key {key!r} "
            f"(allow_non_serving={allow_non_serving})"
        )
    logical = m.group(1)
    layer_idx = int(m.group(2))
    proj_raw = m.group(3)
    proj_family = "wo_a" if proj_raw.startswith("wo_a.slice.") else proj_raw
    half = m.group(m.lastindex)
    return f"{logical}.lora_{half}", layer_idx, proj_family, half


def validate_peft_config(
    cfg: Mapping[str, Any],
    *,
    allow_non_serving: bool = False,
) -> dict[str, Any]:
    """Validate `adapter_config.json` and return normalized core fields."""
    if not isinstance(cfg, Mapping):
        raise ValueError("adapter_config.json must contain a JSON object")

    peft_type = cfg.get("peft_type")
    if peft_type != "LORA":
        raise ValueError(f"Unsupported peft_type={peft_type!r}; expected 'LORA'")

    r = _normalize_rank(cfg.get("r"), allow_non_serving=allow_non_serving)
    lora_alpha = _normalize_alpha(cfg.get("lora_alpha"))
    scale = float(lora_alpha) / float(r)
    if not math.isfinite(scale) or scale < 0.0 or abs(scale) > _F32_MAX:
        raise ValueError(f"Invalid LoRA scale={scale!r} from alpha={lora_alpha}, r={r}")

    bias = cfg.get("bias", "none")
    if bias not in (None, "none"):
        raise ValueError(f"Unsupported PEFT bias={bias!r}; only 'none' is supported")

    fan_in_fan_out = cfg.get("fan_in_fan_out", False)
    if fan_in_fan_out not in (None, False):
        raise ValueError("Unsupported PEFT fan_in_fan_out=True; expected False")

    lora_dropout = cfg.get("lora_dropout", 0.0)
    if lora_dropout is None:
        dropout_f = 0.0
    elif isinstance(lora_dropout, bool) or not isinstance(lora_dropout, (int, float)):
        raise ValueError(f"Invalid lora_dropout={lora_dropout!r}")
    else:
        dropout_f = float(lora_dropout)
    if not math.isfinite(dropout_f) or dropout_f < 0.0 or dropout_f >= 1.0:
        raise ValueError(f"Invalid lora_dropout={lora_dropout!r}; expected finite in [0.0, 1.0)")

    for flag in _UNSUPPORTED_TRUE_FLAGS:
        val = cfg.get(flag)
        if val not in (None, False, {}):
            raise ValueError(f"Unsupported active PEFT feature {flag}={val!r}")

    for field_name in _UNSUPPORTED_NONEMPTY_FIELDS:
        val = cfg.get(field_name)
        if val not in (None, [], {}):
            raise ValueError(f"Unsupported active PEFT field {field_name}={val!r}")

    raw_targets = cfg.get("target_modules")
    if not isinstance(raw_targets, list) or not raw_targets:
        raise ValueError(
            "adapter_config.json target_modules must be a non-empty list of logical module paths "
            "(e.g. ['layers.24.attn.wq_a', ...])"
        )
    target_pat = _LOGICAL_ALL_TARGET_RE if allow_non_serving else _LOGICAL_SERVING_TARGET_RE
    seen_targets: set[str] = set()
    target_modules: list[str] = []
    for item in raw_targets:
        if not isinstance(item, str) or not target_pat.match(item):
            raise ValueError(
                f"Unsupported target_modules entry {item!r} "
                f"(expected exact logical path like 'layers.24.attn.wq_b', allow_non_serving={allow_non_serving})"
            )
        if item in seen_targets:
            raise ValueError(f"Duplicate target_modules entry: {item!r}")
        seen_targets.add(item)
        target_modules.append(item)

    base_model = cfg.get("base_model_name_or_path")
    if base_model is not None and not isinstance(base_model, str):
        raise ValueError(f"Invalid base_model_name_or_path={base_model!r}")

    revision = cfg.get("revision")
    if revision is not None and not isinstance(revision, str):
        raise ValueError(f"Invalid revision={revision!r}")

    return {
        "peft_type": "LORA",
        "r": r,
        "lora_alpha": lora_alpha,
        "scale": scale,
        "bias": "none",
        "fan_in_fan_out": False,
        "lora_dropout": dropout_f,
        "target_modules": sorted(target_modules),
        "base_model_name_or_path": base_model,
        "revision": revision,
    }


@dataclass(frozen=True)
class PeftAdapterInfo:
    adapter_dir: Path
    weights_path: Path
    config_path: Path
    catpt_config_path: Path | None
    r: int
    lora_alpha: int | float
    scale: float
    layers: tuple[int, ...]
    cut_layer: int
    target_projections: tuple[str, ...]
    target_modules: tuple[str, ...]
    pair_count: int
    tensor_count: int
    param_count: int
    base_model_name_or_path: str | None
    revision: str | None
    weights_sha256: str
    config_sha256: str
    adapter_digest: str
    weights_size_bytes: int
    catpt_config: dict[str, Any] | None

    def to_provenance(self) -> dict[str, Any]:
        return {
            "format": CATPT_CONFIG_FORMAT,
            "adapter_digest": self.adapter_digest,
            "weights_sha256": self.weights_sha256,
            "config_sha256": self.config_sha256,
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "scale": self.scale,
            "cut_layer": self.cut_layer,
            "pair_count": self.pair_count,
            "target_projections": list(self.target_projections),
            "weights_size_bytes": self.weights_size_bytes,
        }


def _resolve_adapter_dir(adapter_path: str | Path) -> Path:
    p = Path(adapter_path)
    if p.is_file():
        raise ValueError(
            f"Expected a PEFT adapter directory, got file {p}. "
            "catpt >= 0.2.0 uses standard PEFT directories (adapter_model.safetensors + adapter_config.json). "
            "Use `python -m catpt.adapter convert <legacy.safetensors> <out_dir>` to convert a legacy v0.1 file."
        )
    if not p.is_dir():
        raise FileNotFoundError(f"PEFT adapter directory does not exist: {p}")
    return p


def _validate_and_scan_peft(
    adapter_dir: str | Path,
    *,
    allow_non_serving: bool = False,
    load_tensors: bool = False,
) -> tuple[PeftAdapterInfo, dict[str, torch.Tensor]]:
    adir = _resolve_adapter_dir(adapter_dir)
    config_path = adir / ADAPTER_CONFIG_FILENAME
    weights_path = adir / ADAPTER_WEIGHTS_FILENAME
    if not config_path.is_file():
        raise FileNotFoundError(f"Missing {ADAPTER_CONFIG_FILENAME} in PEFT adapter directory {adir}")
    if not weights_path.is_file():
        raise FileNotFoundError(f"Missing {ADAPTER_WEIGHTS_FILENAME} in PEFT adapter directory {adir}")

    # Read immutable byte snapshots once so parsing, tensor loading, and SHA-256
    # hashing operate on the exact same bytes (no TOCTOU window).
    cfg_raw = config_path.read_bytes()
    if len(cfg_raw) > MAX_CONFIG_BYTES:
        raise ValueError(f"{config_path} exceeds {MAX_CONFIG_BYTES} bytes")
    config_sha = hashlib.sha256(cfg_raw).hexdigest()
    try:
        raw_cfg = json.loads(cfg_raw.decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Failed to parse {config_path}: {exc}") from exc
    norm_cfg = validate_peft_config(raw_cfg, allow_non_serving=allow_non_serving)

    catpt_path = adir / CATPT_CONFIG_FILENAME
    catpt_cfg: dict[str, Any] | None = None
    if catpt_path.is_file():
        catpt_raw = catpt_path.read_bytes()
        if len(catpt_raw) > MAX_CONFIG_BYTES:
            raise ValueError(f"{catpt_path} exceeds {MAX_CONFIG_BYTES} bytes")
        try:
            parsed = json.loads(catpt_raw.decode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Failed to parse {catpt_path}: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{catpt_path} must contain a JSON object")
        catpt_cfg = parsed
    else:
        catpt_path = None

    weights_raw = weights_path.read_bytes()
    weights_sha = hashlib.sha256(weights_raw).hexdigest()
    weights_size_bytes = len(weights_raw)
    header_entries = _parse_and_validate_safetensors_header(weights_raw, str(weights_path))

    r = norm_cfg["r"]
    pairs_seen: dict[str, set[str]] = {}
    layers_seen: set[int] = set()
    projs_seen: set[str] = set()
    seen_internal_keys: set[str] = set()
    peft_to_internal_map: dict[str, str] = {}
    param_count = 0
    tensor_count = 0

    for key, (dtype_str, shape, (begin, end)) in header_entries.items():
        internal_key, layer_idx, proj_family, half = peft_to_internal_key(
            key, allow_non_serving=allow_non_serving
        )
        logical = internal_key.rsplit(".lora_", 1)[0]
        if internal_key in seen_internal_keys:
            raise ValueError(f"Duplicate normalized LoRA tensor key {internal_key!r} in {weights_path}")
        seen_internal_keys.add(internal_key)

        if dtype_str != "BF16":
            raise ValueError(
                f"Unsupported dtype {dtype_str!r} for {key!r} in {weights_path}; expected 'BF16'"
            )
        if len(shape) != 2 or shape[0] <= 0 or shape[1] <= 0:
            raise ValueError(f"Expected non-empty 2D LoRA tensor for {key!r}, got shape={shape}")
        if end - begin != shape[0] * shape[1] * 2:
            raise ValueError(
                f"Byte-length mismatch for {key!r} in {weights_path}: "
                f"span={end - begin}, expected {shape[0] * shape[1] * 2}"
            )
        if half == "A" and shape[0] != r:
            raise ValueError(f"LoRA A rank mismatch for {key!r}: shape={shape}, config r={r}")
        if half == "B" and shape[1] != r:
            raise ValueError(f"LoRA B rank mismatch for {key!r}: shape={shape}, config r={r}")

        halves = pairs_seen.setdefault(logical, set())
        if half in halves:
            raise ValueError(f"Duplicate half lora_{half} for {logical!r} in {weights_path}")
        halves.add(half)
        layers_seen.add(layer_idx)
        projs_seen.add(proj_family)
        peft_to_internal_map[key] = internal_key
        tensor_count += 1
        param_count += shape[0] * shape[1]

    incomplete = sorted(k for k, hs in pairs_seen.items() if hs != {"A", "B"})
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pair(s) in {weights_path}: {incomplete[:5]}")

    weight_targets = sorted(pairs_seen.keys())
    config_targets = norm_cfg["target_modules"]
    if weight_targets != config_targets:
        missing_in_cfg = sorted(set(weight_targets) - set(config_targets))
        missing_in_w = sorted(set(config_targets) - set(weight_targets))
        raise ValueError(
            f"target_modules mismatch between {ADAPTER_CONFIG_FILENAME} and {ADAPTER_WEIGHTS_FILENAME}: "
            f"missing_in_config={missing_in_cfg[:5]}, missing_in_weights={missing_in_w[:5]}"
        )

    layers_sorted = tuple(sorted(layers_seen))
    cut_layer = layers_sorted[0]
    if catpt_cfg is not None and "cut_layer" in catpt_cfg:
        raw_cut = catpt_cfg["cut_layer"]
        if isinstance(raw_cut, bool) or not isinstance(raw_cut, int) or raw_cut < 0:
            raise ValueError(f"{CATPT_CONFIG_FILENAME} cut_layer must be a non-negative int, got {raw_cut!r}")
        sidecar_cut = int(raw_cut)
        if sidecar_cut > cut_layer:
            raise ValueError(
                f"{CATPT_CONFIG_FILENAME} cut_layer={sidecar_cut} exceeds minimum adapter layer {cut_layer}"
            )
        cut_layer = sidecar_cut

    internal_tensors: dict[str, torch.Tensor] = {}
    if load_tensors:
        import torch
        from safetensors.torch import load as load_safetensors_bytes

        loaded_raw = load_safetensors_bytes(weights_raw)
        if set(loaded_raw.keys()) != set(peft_to_internal_map.keys()):
            raise ValueError(f"Safetensors payload key mismatch while loading {weights_path}")
        for pkey, ikey in peft_to_internal_map.items():
            t = loaded_raw[pkey]
            if not bool(torch.isfinite(t).all().item()):
                raise ValueError(f"Non-finite value(s) in loaded PEFT tensor {pkey!r} from {weights_path}")
            internal_tensors[ikey] = t

    proj_order = [p for p in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b") if p in projs_seen]
    # Path-independent digest binding both canonical config semantics and weights SHA-256.
    canonical_identity = {
        "format": CATPT_CONFIG_FORMAT,
        "peft_type": "LORA",
        "r": norm_cfg["r"],
        "lora_alpha": norm_cfg["lora_alpha"],
        "bias": norm_cfg["bias"],
        "fan_in_fan_out": norm_cfg["fan_in_fan_out"],
        "target_modules": config_targets,
        "weights_sha256": weights_sha,
    }
    adapter_digest = hashlib.sha256(_canonical_json_bytes(canonical_identity)).hexdigest()

    info = PeftAdapterInfo(
        adapter_dir=adir,
        weights_path=weights_path,
        config_path=config_path,
        catpt_config_path=catpt_path,
        r=r,
        lora_alpha=norm_cfg["lora_alpha"],
        scale=norm_cfg["scale"],
        layers=layers_sorted,
        cut_layer=cut_layer,
        target_projections=tuple(proj_order),
        target_modules=tuple(config_targets),
        pair_count=len(pairs_seen),
        tensor_count=tensor_count,
        param_count=param_count,
        base_model_name_or_path=norm_cfg["base_model_name_or_path"],
        revision=norm_cfg["revision"],
        weights_sha256=weights_sha,
        config_sha256=config_sha,
        adapter_digest=adapter_digest,
        weights_size_bytes=weights_size_bytes,
        catpt_config=catpt_cfg,
    )
    return info, internal_tensors


def inspect_peft_adapter(
    adapter_dir: str | Path,
    *,
    allow_non_serving: bool = False,
) -> PeftAdapterInfo:
    """Validate and inspect a PEFT adapter directory without loading tensor data."""
    info, _ = _validate_and_scan_peft(
        adapter_dir, allow_non_serving=allow_non_serving, load_tensors=False
    )
    return info


def load_peft_adapter(
    adapter_dir: str | Path,
    *,
    allow_non_serving: bool = False,
) -> tuple[PeftAdapterInfo, dict[str, torch.Tensor]]:
    """Validate and load a PEFT adapter directory into internal-keyed CPU BF16 tensors."""
    return _validate_and_scan_peft(
        adapter_dir, allow_non_serving=allow_non_serving, load_tensors=True
    )


def compute_adapter_provenance(
    adapter_dir: str | Path,
    *,
    allow_non_serving: bool = False,
) -> dict[str, Any]:
    """Return path-independent provenance dict binding config and weights hashes."""
    return inspect_peft_adapter(adapter_dir, allow_non_serving=allow_non_serving).to_provenance()


def save_peft_adapter(
    out_dir: str | Path,
    internal_tensors: Mapping[str, "torch.Tensor"],
    *,
    lora_r: int,
    lora_alpha: int | float,
    cut_layer: int | None = None,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    catpt_metadata: Mapping[str, Any] | None = None,
    allow_non_serving: bool = False,
    overwrite: bool = False,
    verify_bit_exact: bool = False,
) -> PeftAdapterInfo:
    """Atomically write a standard PEFT LoRA directory (`adapter_model.safetensors`,
    `adapter_config.json`, and optional `catpt_config.json`).

    Refuses symlink destinations, non-directory destinations, and non-empty directories
    unless `overwrite=True` AND the destination is a positively identified PEFT adapter
    directory containing only managed adapter files.
    """
    import torch
    from safetensors.torch import save_file

    out_path = Path(out_dir)
    if out_path.is_symlink():
        raise ValueError(f"Refusing to write PEFT adapter to symlink destination: {out_path}")
    if out_path.exists() and not out_path.is_dir():
        raise ValueError(f"Refusing to overwrite non-directory path: {out_path}")
    if out_path.resolve() == out_path.resolve().parent:
        raise ValueError(f"Refusing to write PEFT adapter to filesystem root: {out_path}")
    if out_path.exists():
        existing_entries = list(out_path.iterdir())
        if existing_entries:
            if not overwrite:
                raise FileExistsError(
                    f"Refusing to overwrite non-empty directory {out_path}; "
                    "pass overwrite=True only to replace an existing PEFT adapter directory"
                )
            if not _is_recognized_peft_dir(out_path):
                raise ValueError(
                    f"Refusing to overwrite directory {out_path}: contains unrecognized or "
                    "non-adapter files (expected only adapter_config.json, adapter_model.safetensors, "
                    "and optional catpt_config.json)"
                )

    r = _normalize_rank(lora_r, allow_non_serving=allow_non_serving)
    alpha = _normalize_alpha(lora_alpha)
    scale = float(alpha) / float(r)
    if not math.isfinite(scale) or scale < 0.0 or abs(scale) > _F32_MAX:
        raise ValueError(f"Invalid LoRA scale={scale!r} from alpha={alpha}, r={r}")

    if not internal_tensors:
        raise ValueError("Cannot save empty LoRA tensor dict")

    peft_tensors: dict[str, torch.Tensor] = {}
    bf16_internal: dict[str, torch.Tensor] = {}
    pairs_seen: dict[str, set[str]] = {}
    layers_seen: set[int] = set()
    projs_seen: set[str] = set()

    for key, tensor in sorted(internal_tensors.items()):
        peft_key = internal_to_peft_key(key, allow_non_serving=allow_non_serving)
        internal_norm, layer_idx, proj_family, half = peft_to_internal_key(
            peft_key, allow_non_serving=allow_non_serving
        )
        if peft_key in peft_tensors:
            raise ValueError(f"Duplicate PEFT key generated: {peft_key!r}")
        if tensor.ndim != 2 or int(tensor.shape[0]) <= 0 or int(tensor.shape[1]) <= 0:
            raise ValueError(f"Expected non-empty 2D tensor for {key!r}, got shape={tuple(tensor.shape)}")
        if half == "A" and int(tensor.shape[0]) != r:
            raise ValueError(f"Rank mismatch for {key!r}: shape={tuple(tensor.shape)}, r={r}")
        if half == "B" and int(tensor.shape[1]) != r:
            raise ValueError(f"Rank mismatch for {key!r}: shape={tuple(tensor.shape)}, r={r}")

        logical = internal_norm.rsplit(".lora_", 1)[0]
        pairs_seen.setdefault(logical, set()).add(half)
        layers_seen.add(layer_idx)
        projs_seen.add(proj_family)
        if not bool(torch.isfinite(tensor.detach()).all().item()):
            raise ValueError(f"Non-finite value(s) in LoRA tensor {key!r}; refusing to export corrupted adapter")
        t_bf16 = tensor.detach().to(torch.bfloat16).cpu().contiguous()
        if not bool(torch.isfinite(t_bf16).all().item()):
            raise ValueError(
                f"Non-finite BF16 value(s) after casting LoRA tensor {key!r}; refusing to export corrupted adapter"
            )
        peft_tensors[peft_key] = t_bf16
        if verify_bit_exact:
            bf16_internal[internal_norm] = t_bf16

    incomplete = sorted(k for k, hs in pairs_seen.items() if hs != {"A", "B"})
    if incomplete:
        raise ValueError(f"Incomplete LoRA A/B pair(s) during save: {incomplete[:5]}")

    target_modules = sorted(pairs_seen.keys())
    if cut_layer is not None and (isinstance(cut_layer, bool) or not isinstance(cut_layer, int) or cut_layer < 0):
        raise ValueError(f"Invalid cut_layer={cut_layer!r}")
    resolved_cut = int(cut_layer) if cut_layer is not None else min(layers_seen)
    if resolved_cut > min(layers_seen):
        raise ValueError(f"cut_layer={resolved_cut} exceeds minimum adapter layer {min(layers_seen)}")

    adapter_cfg: dict[str, Any] = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": False,
        "target_modules": target_modules,
    }
    if base_model_name_or_path:
        adapter_cfg["base_model_name_or_path"] = str(base_model_name_or_path)
    if revision:
        adapter_cfg["revision"] = str(revision)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".{out_path.name}.tmp.", dir=str(out_path.parent)))
    backup_dir: Path | None = None
    try:
        weights_tmp = tmp_dir / ADAPTER_WEIGHTS_FILENAME
        save_file(peft_tensors, str(weights_tmp), metadata={"format": "pt"})
        os.chmod(weights_tmp, 0o644)
        _fsync_file(weights_tmp)

        cfg_tmp = tmp_dir / ADAPTER_CONFIG_FILENAME
        cfg_tmp.write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")
        os.chmod(cfg_tmp, 0o644)
        _fsync_file(cfg_tmp)

        if catpt_metadata is not None or cut_layer is not None:
            proj_order = [p for p in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b") if p in projs_seen]
            sidecar: dict[str, Any] = {
                "format": CATPT_CONFIG_FORMAT,
                "cut_layer": resolved_cut,
                "target_projections": proj_order,
            }
            if catpt_metadata:
                for mk, mv in catpt_metadata.items():
                    if mv is not None and mk not in ("format", "cut_layer", "target_projections"):
                        sidecar[str(mk)] = mv
            sidecar_tmp = tmp_dir / CATPT_CONFIG_FILENAME
            sidecar_tmp.write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")
            os.chmod(sidecar_tmp, 0o644)
            _fsync_file(sidecar_tmp)

        os.chmod(tmp_dir, 0o755)
        _fsync_dir(tmp_dir)
        # Validate staging dir (and optional BF16 payload bit-identity) BEFORE publishing.
        if verify_bit_exact:
            _, reloaded = load_peft_adapter(tmp_dir, allow_non_serving=allow_non_serving)
            if set(reloaded.keys()) != set(bf16_internal.keys()):
                raise RuntimeError("Staged PEFT keys do not match input tensors")
            for k, orig in bf16_internal.items():
                got = reloaded[k]
                if (
                    orig.dtype != got.dtype
                    or orig.shape != got.shape
                    or not torch.equal(orig.view(torch.uint16), got.view(torch.uint16))
                ):
                    raise RuntimeError(f"Staged payload bit-identity check failed for {k!r}")
        else:
            inspect_peft_adapter(tmp_dir, allow_non_serving=allow_non_serving)

        if out_path.exists():
            # Re-verify safety right before moving the existing directory aside.
            if out_path.is_symlink() or not out_path.is_dir():
                raise ValueError(f"Destination changed to non-directory or symlink before publish: {out_path}")
            if any(out_path.iterdir()):
                if not overwrite or not _is_recognized_peft_dir(out_path):
                    raise ValueError(f"Refusing to replace non-adapter directory {out_path}")
            backup_dir = Path(
                tempfile.mkdtemp(prefix=f".{out_path.name}.old.", dir=str(out_path.parent))
            )
            os.rmdir(backup_dir)
            os.rename(out_path, backup_dir)
        os.rename(tmp_dir, out_path)
        _fsync_dir(out_path.parent)
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not out_path.exists():
            try:
                os.rename(backup_dir, out_path)
            except OSError:
                pass
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    return inspect_peft_adapter(out_path, allow_non_serving=allow_non_serving)


def convert_legacy_to_peft(
    legacy_path: str | Path,
    out_dir: str | Path,
    *,
    base_model_name_or_path: str | None = None,
    revision: str | None = None,
    extra_catpt_metadata: Mapping[str, Any] | None = None,
    allow_non_serving: bool = False,
    overwrite: bool = False,
) -> PeftAdapterInfo:
    """CPU-only one-shot converter from legacy `catpt-dsv41-lora-v1` single-file
    safetensors to a standard PEFT LoRA directory (byte-exact BF16 payloads).
    """
    import torch
    from safetensors import safe_open

    src = Path(legacy_path)
    if not src.is_file():
        raise FileNotFoundError(f"Legacy LoRA file not found: {src}")
    dst = Path(out_dir)
    if dst.is_symlink():
        raise ValueError(f"Refusing to write converted adapter to symlink destination: {dst}")
    src_real = src.resolve()
    dst_real = dst.resolve()
    if dst_real == src_real or src_real.is_relative_to(dst_real):
        raise ValueError(
            f"Output directory {dst} must not overwrite or contain the legacy source file {src}"
        )

    legacy_sha = _sha256_file(src)
    with safe_open(str(src), framework="pt", device="cpu") as f:
        meta = dict(f.metadata() or {})
        keys = list(f.keys())
        if not keys:
            raise ValueError(f"Legacy LoRA file {src} contains no tensors")
        tensors: dict[str, torch.Tensor] = {}
        inferred_r: int | None = None
        for k in keys:
            t = f.get_tensor(k)
            if t.dtype != torch.bfloat16:
                raise ValueError(f"Legacy tensor {k!r} has dtype {t.dtype}, expected torch.bfloat16")
            if t.ndim != 2:
                raise ValueError(f"Legacy tensor {k!r} must be 2D, got shape={tuple(t.shape)}")
            half = "A" if k.endswith(".lora_A") else ("B" if k.endswith(".lora_B") else None)
            if half is None:
                raise ValueError(f"Unrecognized legacy key {k!r}")
            r_k = int(t.shape[0] if half == "A" else t.shape[1])
            if inferred_r is None:
                inferred_r = r_k
            elif inferred_r != r_k:
                raise ValueError(f"Conflicting rank across legacy tensors: {inferred_r} vs {r_k} on {k!r}")
            tensors[k] = t

    fmt = meta.get("format")
    if fmt is not None and fmt != LEGACY_FORMAT:
        raise ValueError(f"Unsupported legacy format={fmt!r}; expected {LEGACY_FORMAT!r}")

    assert inferred_r is not None
    meta_r = int(meta["lora_r"]) if "lora_r" in meta else inferred_r
    if meta_r != inferred_r:
        raise ValueError(f"Legacy metadata lora_r={meta_r} disagrees with tensor rank {inferred_r}")

    meta_alpha = float(meta["lora_alpha"]) if "lora_alpha" in meta else None
    meta_scale = float(meta["lora_scale"]) if "lora_scale" in meta else None
    if meta_alpha is not None and meta_scale is not None:
        if abs((meta_alpha / meta_r) - meta_scale) > 1e-5:
            raise ValueError(
                f"Conflicting legacy metadata: lora_r={meta_r}, lora_alpha={meta_alpha}, lora_scale={meta_scale}"
            )
        resolved_alpha: int | float = _normalize_alpha(meta_alpha)
    elif meta_alpha is not None:
        resolved_alpha = _normalize_alpha(meta_alpha)
    elif meta_scale is not None:
        resolved_alpha = _normalize_alpha(meta_scale * meta_r)
    else:
        raise ValueError(f"Legacy file {src} must specify lora_alpha or lora_scale in metadata")

    cut_layer = int(meta["cut_layer"]) if "cut_layer" in meta else None
    sidecar_meta: dict[str, Any] = {
        "converted_from_format": LEGACY_FORMAT,
        "legacy_source_sha256": legacy_sha,
    }
    for passthrough in ("step", "seed", "lr", "kl_mode", "parallel_mode", "world_size", "ep_size"):
        if passthrough in meta:
            raw_v = meta[passthrough]
            if passthrough in ("step", "seed", "world_size", "ep_size"):
                try:
                    sidecar_meta[passthrough] = int(raw_v)
                    continue
                except ValueError:
                    pass
            if passthrough == "lr":
                try:
                    sidecar_meta[passthrough] = float(raw_v)
                    continue
                except ValueError:
                    pass
            sidecar_meta[passthrough] = raw_v
    if extra_catpt_metadata:
        for k, v in extra_catpt_metadata.items():
            if v is not None:
                sidecar_meta[str(k)] = v

    info = save_peft_adapter(
        dst,
        tensors,
        lora_r=meta_r,
        lora_alpha=resolved_alpha,
        cut_layer=cut_layer,
        base_model_name_or_path=base_model_name_or_path,
        revision=revision,
        catpt_metadata=sidecar_meta,
        allow_non_serving=allow_non_serving,
        overwrite=overwrite,
        verify_bit_exact=True,
    )
    return info


def _main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CAT-LoRA PEFT adapter utility.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_conv = sub.add_parser("convert", help="Convert a legacy catpt-dsv41-lora-v1 file to a PEFT directory.")
    p_conv.add_argument("legacy_file", type=Path)
    p_conv.add_argument("out_dir", type=Path)
    p_conv.add_argument("--base-model", default=None)
    p_conv.add_argument("--revision", default=None)
    p_conv.add_argument("--allow-non-serving", action="store_true")
    p_conv.add_argument("--overwrite", action="store_true")

    p_insp = sub.add_parser("inspect", help="Validate and inspect a PEFT adapter directory.")
    p_insp.add_argument("adapter_dir", type=Path)
    p_insp.add_argument("--allow-non-serving", action="store_true")

    args = ap.parse_args(argv)
    if args.cmd == "convert":
        info = convert_legacy_to_peft(
            args.legacy_file,
            args.out_dir,
            base_model_name_or_path=args.base_model,
            revision=args.revision,
            allow_non_serving=args.allow_non_serving,
            overwrite=args.overwrite,
        )
        print(json.dumps(info.to_provenance(), indent=2))
        return 0
    if args.cmd == "inspect":
        info = inspect_peft_adapter(args.adapter_dir, allow_non_serving=args.allow_non_serving)
        print(json.dumps(info.to_provenance(), indent=2))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(_main())
