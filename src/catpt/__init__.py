"""Cached-Activation Tail (CAT) post-training runtime.

Builds on embedding recycling (Saad-Falcon et al., EACL Findings 2023,
arXiv:2207.04993) to decouple frozen quantized trunk inference from
differentiable tail optimization.
"""

from __future__ import annotations

from .cache import (
    PRODUCER_FILENAME,
    PRODUCER_FORMAT,
    BoundaryCache,
    BoundarySample,
    compute_run_fingerprint,
    sequence_ids_hash,
)
from .parity import ParityReport, verify_logit_parity

__version__ = "0.1.0"

__all__ = [
    "PRODUCER_FILENAME",
    "PRODUCER_FORMAT",
    "BoundaryCache",
    "BoundarySample",
    "ParityReport",
    "__version__",
    "compute_run_fingerprint",
    "sequence_ids_hash",
    "verify_logit_parity",
]
