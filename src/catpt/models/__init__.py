"""Differentiable tail model implementations for CAT post-training."""

from .dsv41_tail import (
    CATLoRALinear,
    DeepSeekV41Config,
    DeepSeekV41Tail,
    DeepSeekV41TailPlugin,
    build_dsv41_boundary_spec,
    decode_dsv41_sample,
    dsv41_valid_cut_layers,
    validate_dsv41_boundary_tensors,
)
from .hf_tail import HFLoRALinear, HFTransformerTail, HFTransformerTailPlugin

__all__ = [
    "CATLoRALinear",
    "DeepSeekV41Config",
    "DeepSeekV41Tail",
    "DeepSeekV41TailPlugin",
    "HFLoRALinear",
    "HFTransformerTail",
    "HFTransformerTailPlugin",
    "build_dsv41_boundary_spec",
    "decode_dsv41_sample",
    "dsv41_valid_cut_layers",
    "validate_dsv41_boundary_tensors",
]
