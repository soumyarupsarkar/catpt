"""Structural protocols for pluggable harvesters, tail models, and PEFT adapter profiles.

External engines and custom architectures implement these protocols in their own
packages without subclassing or modifying ``catpt`` core.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import torch

from .spec import BoundarySample, BoundarySpec, PlanReport


@runtime_checkable
class AdapterProfile(Protocol):
    """Defines PEFT LoRA key naming and engine-specific compatibility policy."""

    name: str
    allowed_dtypes: tuple[str, ...]

    def internal_to_peft_key(self, internal_key: str, *, allow_non_serving: bool = False) -> str:
        """Map an internal tail LoRA key (e.g. ``layers.24.attn.wq_a.lora_A``) to its PEFT safetensors key."""
        ...

    def peft_to_internal_key(
        self, peft_key: str, *, allow_non_serving: bool = False
    ) -> tuple[str, int, str, str]:
        """Parse a PEFT safetensors key into ``(internal_key, layer_idx, projection_family, 'A'|'B')``.

        ``layer_idx`` is ``-1`` if the target module does not belong to a numbered layer.
        """
        ...

    def validate_config(
        self, cfg: Mapping[str, Any], *, allow_non_serving: bool = False
    ) -> dict[str, Any]:
        """Validate ``adapter_config.json`` and return normalized core fields."""
        ...

    def normalize_rank(self, value: Any, *, allow_non_serving: bool = False) -> int:
        """Validate and normalize LoRA rank ``r`` according to engine/model policy."""
        ...

    def format_key(self, layer_idx: int, projection: str, ab: str) -> str:
        """Return canonical PEFT tensor name for ``(layer_idx, projection, 'A'|'B')``."""
        ...

    def parse_key(self, key: str) -> tuple[int, str, str]:
        """Parse a PEFT tensor name into ``(layer_idx, projection, 'A'|'B')`` or raise ``ValueError``."""
        ...


@runtime_checkable
class TailModel(Protocol):
    """Differentiable continuation consuming validated ``BoundarySample`` instances."""

    spec: BoundarySpec
    supports_ep: bool
    adapter_profile: AdapterProfile

    def forward_sample(
        self,
        sample: BoundarySample,
        *,
        logit_indices: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Run the differentiable tail on ``sample`` and return logits ``[T, V]`` or ``[K, V]``."""
        ...

    def set_adapter_enabled(self, enabled: bool) -> None:
        """Toggle trainable LoRA adapters on/off for reference or delta-parity passes."""
        ...

    def trainable_parameters(self) -> Iterator[torch.nn.Parameter] | Sequence[torch.nn.Parameter]:
        """Return trainable adapter parameters."""
        ...

    def save_peft(self, out_dir: str | Path, **kwargs: Any) -> Any:
        """Atomically export a standard PEFT LoRA directory."""
        ...

    def load_peft(self, adapter_dir: str | Path, **kwargs: Any) -> Any:
        """Load a standard PEFT LoRA directory into the tail."""
        ...


@runtime_checkable
class TailPlugin(Protocol):
    """Factory/planner plugin registered under ``catpt.tails``."""

    name: str
    version: str

    def supports_config(self, config: dict[str, Any]) -> bool:
        """Return True if this plugin handles checkpoints with the given ``config.json``."""
        ...

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        **kwargs: Any,
    ) -> PlanReport:
        """Inspect config/shards without allocating GPU memory and return a ``PlanReport``."""
        ...

    def validate_spec(self, spec: BoundarySpec, config: dict[str, Any]) -> None:
        """Validate ``spec`` against checkpoint config before allocating tail weights."""
        ...

    def load_tail(
        self,
        model_dir: str | Path,
        *,
        spec: BoundarySpec,
        **kwargs: Any,
    ) -> TailModel:
        """Materialize ONLY the suffix continuation matching ``spec``."""
        ...


@runtime_checkable
class BoundaryHarvester(Protocol):
    """Trunk activation harvester plugin registered under ``catpt.harvesters``."""

    name: str
    version: str

    def supports_config(self, config: dict[str, Any]) -> bool:
        """Return True if this harvester can harvest checkpoints with the given ``config.json``."""
        ...

    def plan(
        self,
        model_dir: str | Path,
        *,
        cut_layer: int,
        num_tokens: int = 0,
        **kwargs: Any,
    ) -> PlanReport:
        """Return dry-run boundary plan & disk estimate."""
        ...

    def harvest(
        self,
        model_dir: str | Path,
        sequences: Iterable[dict[str, Any]],
        out_dir: str | Path,
        *,
        cut_layer: int,
        **kwargs: Any,
    ) -> Any:
        """Harvest frozen trunk boundary state into a canonical `.safetensors` ``BoundaryCache``."""
        ...
