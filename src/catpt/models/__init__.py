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
from .hf_tail import (
    HFArchitectureSpec,
    HFLoRALinear,
    HFTransformerTail,
    HFTransformerTailPlugin,
    get_hf_architecture,
    list_hf_architectures,
    register_hf_architecture,
    unregister_hf_architecture,
)

__all__ = [
    "CATLoRALinear",
    "DeepSeekV41Config",
    "DeepSeekV41Tail",
    "DeepSeekV41TailPlugin",
    "HFArchitectureSpec",
    "HFLoRALinear",
    "HFTransformerTail",
    "HFTransformerTailPlugin",
    "build_dsv41_boundary_spec",
    "decode_dsv41_sample",
    "dsv41_valid_cut_layers",
    "get_hf_architecture",
    "list_hf_architectures",
    "register_hf_architecture",
    "unregister_hf_architecture",
    "validate_dsv41_boundary_tensors",
]
