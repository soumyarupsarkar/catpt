"""Differentiable tail model implementations for CAT post-training."""

from .dsv41_tail import CATLoRALinear, DeepSeekV41Config, DeepSeekV41Tail

__all__ = ["CATLoRALinear", "DeepSeekV41Config", "DeepSeekV41Tail"]
