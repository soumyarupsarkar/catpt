"""Cached-Activation Tail (CAT) post-training runtime.

Builds on embedding recycling (Saad-Falcon et al., EACL Findings 2023,
arXiv:2207.04993) to decouple frozen quantized trunk inference from
differentiable tail optimization.
"""

from __future__ import annotations

from typing import Any

_LAZY_ADAPTER_EXPORTS = frozenset(
    {
        "ADAPTER_CONFIG_FILENAME",
        "ADAPTER_WEIGHTS_FILENAME",
        "CATPT_CONFIG_FILENAME",
        "CATPT_CONFIG_FORMAT",
        "PeftAdapterInfo",
        "compute_adapter_provenance",
        "convert_legacy_to_peft",
        "inspect_peft_adapter",
        "load_peft_adapter",
        "save_peft_adapter",
    }
)

__version__ = "0.2.3"

_LAZY_CACHE_EXPORTS = frozenset(
    {
        "PRODUCER_FILENAME",
        "PRODUCER_FORMAT",
        "BoundaryCache",
        "BoundarySample",
        "compute_run_fingerprint",
        "sequence_ids_hash",
    }
)
_LAZY_PARITY_EXPORTS = frozenset(
    {"DeltaParityReport", "ParityReport", "verify_adapter_delta_parity", "verify_logit_parity"}
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_ADAPTER_EXPORTS:
        from . import adapter

        return getattr(adapter, name)
    if name in _LAZY_CACHE_EXPORTS:
        from . import cache

        return getattr(cache, name)
    if name in _LAZY_PARITY_EXPORTS:
        from . import parity

        return getattr(parity, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ADAPTER_CONFIG_FILENAME",
    "ADAPTER_WEIGHTS_FILENAME",
    "CATPT_CONFIG_FILENAME",
    "CATPT_CONFIG_FORMAT",
    "PRODUCER_FILENAME",
    "PRODUCER_FORMAT",
    "BoundaryCache",
    "BoundarySample",
    "DeltaParityReport",
    "ParityReport",
    "PeftAdapterInfo",
    "__version__",
    "compute_adapter_provenance",
    "compute_run_fingerprint",
    "convert_legacy_to_peft",
    "inspect_peft_adapter",
    "load_peft_adapter",
    "save_peft_adapter",
    "sequence_ids_hash",
    "verify_adapter_delta_parity",
    "verify_logit_parity",
]
