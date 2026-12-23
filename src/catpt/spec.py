"""Versioned boundary specifications, typed samples, and dry-run plan reports."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any

import torch

SPEC_FORMAT = "catpt-boundary-spec-v1"

VALID_SAFETENSORS_DTYPES = frozenset(
    {"BOOL", "U8", "I8", "I16", "U16", "F16", "BF16", "I32", "U32", "F32", "F64", "I64", "U64"}
)

_TORCH_TO_ST_DTYPE: dict[torch.dtype, str] = {
    torch.bool: "BOOL",
    torch.uint8: "U8",
    torch.int8: "I8",
    torch.int16: "I16",
    torch.float16: "F16",
    torch.bfloat16: "BF16",
    torch.int32: "I32",
    torch.float32: "F32",
    torch.float64: "F64",
    torch.int64: "I64",
}

_ST_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1,
    "U8": 1,
    "I8": 1,
    "I16": 2,
    "U16": 2,
    "F16": 2,
    "BF16": 2,
    "I32": 4,
    "U32": 4,
    "F32": 4,
    "F64": 8,
    "I64": 8,
    "U64": 8,
}


def torch_dtype_to_st(dtype: torch.dtype) -> str:
    if dtype not in _TORCH_TO_ST_DTYPE:
        raise ValueError(f"Unsupported torch dtype for safetensors boundary cache: {dtype}")
    return _TORCH_TO_ST_DTYPE[dtype]


def st_dtype_nbytes(dtype_name: str) -> int:
    if dtype_name not in _ST_DTYPE_BYTES:
        raise ValueError(f"Unknown safetensors dtype {dtype_name!r}")
    return _ST_DTYPE_BYTES[dtype_name]


@dataclass(frozen=True)
class TensorSpec:
    """Declarative specification for one named tensor crossing a CAT boundary."""

    dtype: str
    ndim: int
    shape_hint: tuple[int | str, ...] | None = None
    encoding: str = "raw"
    optional: bool = False

    def __post_init__(self) -> None:
        if self.dtype not in VALID_SAFETENSORS_DTYPES:
            raise ValueError(f"Invalid safetensors dtype {self.dtype!r}")
        if isinstance(self.ndim, bool) or self.ndim < 0:
            raise ValueError(f"TensorSpec.ndim must be >= 0, got {self.ndim!r}")
        if self.shape_hint is not None and len(self.shape_hint) != self.ndim:
            raise ValueError(
                f"TensorSpec.shape_hint {self.shape_hint!r} length does not match ndim={self.ndim}"
            )

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "dtype": self.dtype,
            "ndim": int(self.ndim),
            "encoding": self.encoding,
            "optional": bool(self.optional),
        }
        if self.shape_hint is not None:
            out["shape_hint"] = list(self.shape_hint)
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TensorSpec:
        hint = raw.get("shape_hint")
        return cls(
            dtype=str(raw["dtype"]),
            ndim=int(raw["ndim"]),
            shape_hint=tuple(hint) if hint is not None else None,
            encoding=str(raw.get("encoding", "raw")),
            optional=bool(raw.get("optional", False)),
        )


@dataclass(frozen=True)
class BoundarySpec:
    """Versioned semantic contract describing everything crossing a CAT boundary.

    Fundamental CAT invariant: every tensor declared in ``tensors`` must represent
    the complete live state needed to resume execution at ``execution_site`` and must
    be strictly invariant under all permitted updates to trainable tail parameters.
    """

    schema_id: str
    model_family: str
    cut_layer: int
    execution_site: str
    numerical_profile: dict[str, Any]
    tensors: dict[str, TensorSpec]
    schema_version: int = 1
    prefix_invariant: bool = True
    extra: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.schema_id or not isinstance(self.schema_id, str):
            raise ValueError("BoundarySpec.schema_id must be a non-empty string")
        if not self.model_family or not isinstance(self.model_family, str):
            raise ValueError("BoundarySpec.model_family must be a non-empty string")
        if isinstance(self.cut_layer, bool) or not isinstance(self.cut_layer, int) or self.cut_layer < 0:
            raise ValueError(f"BoundarySpec.cut_layer must be a non-negative int, got {self.cut_layer!r}")
        if not self.execution_site:
            raise ValueError("BoundarySpec.execution_site must be non-empty")
        if not isinstance(self.numerical_profile, dict) or not self.numerical_profile:
            raise ValueError("BoundarySpec.numerical_profile must be a non-empty mapping")
        if "input_ids" not in self.tensors:
            raise ValueError("BoundarySpec.tensors must declare 'input_ids'")
        if not self.prefix_invariant:
            raise ValueError(
                f"BoundarySpec {self.schema_id!r} at {self.execution_site!r} violates prefix invariance: "
                "trainable parameters would mutate the cached prefix"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": SPEC_FORMAT,
            "schema_id": self.schema_id,
            "schema_version": int(self.schema_version),
            "model_family": self.model_family,
            "cut_layer": int(self.cut_layer),
            "execution_site": self.execution_site,
            "numerical_profile": dict(self.numerical_profile),
            "prefix_invariant": bool(self.prefix_invariant),
            "tensors": {k: v.to_dict() for k, v in sorted(self.tensors.items())},
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BoundarySpec:
        if not isinstance(raw, dict):
            raise ValueError("BoundarySpec JSON must be an object")
        fmt = raw.get("format")
        if fmt is not None and fmt != SPEC_FORMAT:
            raise ValueError(f"Unsupported BoundarySpec format {fmt!r} (expected {SPEC_FORMAT!r})")
        raw_tensors = raw.get("tensors")
        if not isinstance(raw_tensors, dict):
            raise ValueError("BoundarySpec.tensors must be a mapping")
        return cls(
            schema_id=str(raw["schema_id"]),
            schema_version=int(raw.get("schema_version", 1)),
            model_family=str(raw["model_family"]),
            cut_layer=int(raw["cut_layer"]),
            execution_site=str(raw["execution_site"]),
            numerical_profile=dict(raw["numerical_profile"]),
            prefix_invariant=bool(raw.get("prefix_invariant", True)),
            tensors={str(k): TensorSpec.from_dict(v) for k, v in raw_tensors.items()},
            extra=dict(raw.get("extra") or {}),
        )

    def spec_sha256(self) -> str:
        blob = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(blob).hexdigest()

    def validate_tensors(self, tensors: dict[str, torch.Tensor], *, source: str = "<memory>") -> None:
        """Validate that ``tensors`` satisfies this spec's required keys, dtypes, and ranks."""
        for name, tspec in self.tensors.items():
            if name not in tensors:
                if tspec.optional:
                    continue
                raise ValueError(
                    f"Missing required boundary tensor {name!r} in {source} "
                    f"(schema={self.schema_id!r}, cut_layer={self.cut_layer})"
                )
            t = tensors[name]
            if not isinstance(t, torch.Tensor):
                raise TypeError(f"Boundary tensor {name!r} in {source} must be a torch.Tensor")
            got_dtype = torch_dtype_to_st(t.dtype)
            if got_dtype != tspec.dtype:
                raise ValueError(
                    f"Boundary tensor {name!r} dtype mismatch in {source}: "
                    f"got {got_dtype}, expected {tspec.dtype} (schema={self.schema_id!r})"
                )
            if t.ndim != tspec.ndim:
                raise ValueError(
                    f"Boundary tensor {name!r} rank mismatch in {source}: "
                    f"got ndim={t.ndim} (shape={tuple(t.shape)}), expected ndim={tspec.ndim}"
                )
            if tspec.shape_hint is not None:
                for axis, (got_dim, hint) in enumerate(zip(t.shape, tspec.shape_hint)):
                    if isinstance(hint, int) and int(got_dim) != hint:
                        raise ValueError(
                            f"Boundary tensor {name!r} axis {axis} mismatch in {source}: "
                            f"got {got_dim}, expected {hint} (shape={tuple(t.shape)})"
                        )
        unknown = sorted(set(tensors.keys()) - set(self.tensors.keys()))
        if unknown:
            raise ValueError(
                f"Unexpected boundary tensor(s) {unknown} in {source} for schema {self.schema_id!r}"
            )


def assert_prefix_invariant(
    *,
    prefix_modules: set[str] | set[int],
    trainable_modules: set[str] | set[int],
    context: str = "",
) -> None:
    """Reject any split where a trainable physical module also executes in the cached prefix."""
    overlap = sorted(prefix_modules & trainable_modules, key=str)
    if overlap:
        prefix = f"{context}: " if context else ""
        raise ValueError(
            f"{prefix}Prefix invariance violated — trainable physical module(s) {overlap} "
            "also execute before the cut. Move cut_layer before their first invocation or freeze them."
        )


def standard_hidden_spec(
    *,
    cut_layer: int,
    hidden_size: int,
    dtype: str = "BF16",
    model_family: str = "hf_causal_lm",
    quantization: str = "none",
    extra_numerical: dict[str, Any] | None = None,
) -> BoundarySpec:
    """Canonical BoundarySpec for sequential Transformer/hybrid models carrying ``hidden_states``."""
    num_prof: dict[str, Any] = {"dtype": dtype, "quantization": quantization}
    if extra_numerical:
        num_prof.update(extra_numerical)
    return BoundarySpec(
        schema_id="catpt.standard.hidden.v1",
        schema_version=1,
        model_family=model_family,
        cut_layer=int(cut_layer),
        execution_site=f"layer:{int(cut_layer)}:input",
        numerical_profile=num_prof,
        tensors={
            "input_ids": TensorSpec(dtype="I32", ndim=1, shape_hint=("T",)),
            "hidden_states": TensorSpec(dtype=dtype, ndim=2, shape_hint=("T", int(hidden_size))),
        },
        prefix_invariant=True,
    )


@dataclass
class BoundarySample:
    """Opaque typed boundary state returned by ``BoundaryCache.load_sample``."""

    sample_id: str
    input_ids: torch.Tensor
    tensors: dict[str, torch.Tensor]
    spec: BoundarySpec | None = None
    reference_logits: torch.Tensor | None = None
    reference_positions: torch.Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.numel())

    def all_boundary_tensors(self) -> dict[str, torch.Tensor]:
        out = {"input_ids": self.input_ids}
        out.update(self.tensors)
        return out

    def to(self, device: str | torch.device, *, non_blocking: bool = False) -> BoundarySample:
        return BoundarySample(
            sample_id=self.sample_id,
            input_ids=self.input_ids.to(device=device, non_blocking=non_blocking),
            tensors={k: v.to(device=device, non_blocking=non_blocking) for k, v in self.tensors.items()},
            spec=self.spec,
            reference_logits=(
                self.reference_logits.to(device=device, non_blocking=non_blocking)
                if self.reference_logits is not None
                else None
            ),
            reference_positions=(
                self.reference_positions.to(device=device, non_blocking=non_blocking)
                if self.reference_positions is not None
                else None
            ),
            metadata=dict(self.metadata),
        )


@dataclass
class PlanReport:
    """Dry-run feasibility, VRAM, and disk estimate returned by ``catpt.plan``."""

    model_dir: str
    model_family: str
    cut_layer: int
    valid: bool
    valid_cut_layers: list[int]
    reason: str | None = None
    boundary_spec: BoundarySpec | None = None
    estimated_tail_weights_gib: float = 0.0
    estimated_bytes_per_token: int = 0
    estimated_cache_gib: float = 0.0
    num_tokens: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_dir": self.model_dir,
            "model_family": self.model_family,
            "cut_layer": int(self.cut_layer),
            "valid": bool(self.valid),
            "valid_cut_layers": list(self.valid_cut_layers),
            "reason": self.reason,
            "boundary_spec": self.boundary_spec.to_dict() if self.boundary_spec is not None else None,
            "estimated_tail_weights_gib": round(float(self.estimated_tail_weights_gib), 3),
            "estimated_bytes_per_token": int(self.estimated_bytes_per_token),
            "estimated_cache_gib": round(float(self.estimated_cache_gib), 3),
            "num_tokens": int(self.num_tokens),
            "extra": dict(self.extra),
        }
