"""Cached-Activation Tail (CAT) post-training runtime.

Builds on embedding recycling (Saad-Falcon et al., EACL Findings 2023,
arXiv:2207.04993) to decouple frozen quantized trunk inference from
differentiable tail optimization.
"""

from __future__ import annotations

from .cache import BoundaryCache, BoundarySample
from .parity import ParityReport, verify_logit_parity

__all__ = [
    "BoundaryCache",
    "BoundarySample",
    "ParityReport",
    "verify_logit_parity",
]
