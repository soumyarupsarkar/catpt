"""Cached-Activation Tail (CAT) post-training runtime.

Builds on embedding recycling (Saad-Falcon et al., EACL Findings 2023,
arXiv:2207.04993) to decouple frozen quantized/streamed trunk inference from
differentiable tail optimization.
"""

from __future__ import annotations

from typing import Any

__version__ = "0.4.0"

_LAZY_API_EXPORTS = frozenset({"harvest", "load_tail", "plan", "verify_parity"})
_LAZY_SPEC_EXPORTS = frozenset(
    {
        "SPEC_FORMAT",
        "BoundarySample",
        "BoundarySpec",
        "PlanReport",
        "TensorSpec",
        "assert_prefix_invariant",
        "standard_hidden_spec",
    }
)
_LAZY_PROTOCOL_EXPORTS = frozenset(
    {"AdapterProfile", "BoundaryHarvester", "TailModel", "TailPlugin"}
)
_LAZY_REGISTRY_EXPORTS = frozenset(
    {
        "HARVESTER_ENTRY_POINT_GROUP",
        "TAIL_ENTRY_POINT_GROUP",
        "auto_select_harvester",
        "auto_select_tail",
        "get_harvester",
        "get_tail_plugin",
        "list_harvesters",
        "list_tails",
        "register_harvester",
        "register_tail",
        "resolve_model_dir",
        "unregister_harvester",
        "unregister_tail",
    }
)
_LAZY_HF_ARCH_EXPORTS = frozenset(
    {
        "HFArchitectureSpec",
        "get_hf_architecture",
        "list_hf_architectures",
        "register_hf_architecture",
        "unregister_hf_architecture",
    }
)
_LAZY_ADAPTER_EXPORTS = frozenset(
    {
        "ADAPTER_CONFIG_FILENAME",
        "ADAPTER_WEIGHTS_FILENAME",
        "CATPT_CONFIG_FILENAME",
        "CATPT_CONFIG_FORMAT",
        "DEEPSEEK_V41_PROFILE",
        "STANDARD_PEFT_PROFILE",
        "DeepSeekV41AdapterProfile",
        "PeftAdapterInfo",
        "StandardPEFTProfile",
        "compute_adapter_provenance",
        "convert_legacy_to_peft",
        "inspect_peft_adapter",
        "load_peft_adapter",
        "save_peft_adapter",
    }
)
_LAZY_CACHE_EXPORTS = frozenset(
    {
        "CACHE_FORMAT",
        "LOGITS_SUFFIX",
        "PRODUCER_FILENAME",
        "PRODUCER_FORMAT",
        "SAMPLE_FORMAT",
        "BoundaryCache",
        "compute_run_fingerprint",
        "sequence_ids_hash",
    }
)
_LAZY_STREAMING_EXPORTS = frozenset({"LayerStreamRunner", "LayerStreamStats"})
_LAZY_PARITY_EXPORTS = frozenset(
    {"DeltaParityReport", "ParityReport", "verify_adapter_delta_parity", "verify_logit_parity"}
)
_LAZY_RL_EXPORTS = frozenset(
    {
        "SelfPlayPair",
        "TrajectoryGroup",
        "TrajectoryRecord",
        "assistant_span_positions_and_targets",
        "assistant_span_token_logprobs",
        "clipped_pg_kl_loss",
        "compute_group_advantages",
        "round_anchored_dpo_nll_loss",
        "select_self_play_pairs",
    }
)
_LAZY_CRITIC_EXPORTS = frozenset(
    {
        "CriticLossWeights",
        "LastTokenMLPCritic",
        "LinearLastTokenCritic",
        "MeanPoolMLPCritic",
        "MultiHeadAttentionCritic",
        "TurnCritic",
        "binary_auroc",
        "brier_and_ece",
        "build_critic_turn_advantages",
        "compute_same_state_pairwise_loss",
        "compute_turn_critic_loss",
        "fit_temperature_scaling",
        "make_cluster_folds",
        "matched_mlp_hidden_dim",
    }
)


def __getattr__(name: str) -> Any:
    if name in _LAZY_API_EXPORTS:
        from . import api

        return getattr(api, name)
    if name in _LAZY_SPEC_EXPORTS:
        from . import spec

        return getattr(spec, name)
    if name in _LAZY_PROTOCOL_EXPORTS:
        from . import protocols

        return getattr(protocols, name)
    if name in _LAZY_REGISTRY_EXPORTS:
        from . import registry

        return getattr(registry, name)
    if name in _LAZY_HF_ARCH_EXPORTS:
        from .models import hf_tail

        return getattr(hf_tail, name)
    if name in _LAZY_ADAPTER_EXPORTS:
        from . import adapter

        return getattr(adapter, name)
    if name in _LAZY_CACHE_EXPORTS:
        from . import cache

        return getattr(cache, name)
    if name in _LAZY_STREAMING_EXPORTS:
        from . import streaming

        return getattr(streaming, name)
    if name in _LAZY_PARITY_EXPORTS:
        from . import parity

        return getattr(parity, name)
    if name in _LAZY_RL_EXPORTS:
        from . import rl

        return getattr(rl, name)
    if name in _LAZY_CRITIC_EXPORTS:
        from . import critic

        return getattr(critic, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = sorted(
    {"__version__"}
    | _LAZY_API_EXPORTS
    | _LAZY_SPEC_EXPORTS
    | _LAZY_PROTOCOL_EXPORTS
    | _LAZY_REGISTRY_EXPORTS
    | _LAZY_HF_ARCH_EXPORTS
    | _LAZY_ADAPTER_EXPORTS
    | _LAZY_CACHE_EXPORTS
    | _LAZY_STREAMING_EXPORTS
    | _LAZY_PARITY_EXPORTS
    | _LAZY_RL_EXPORTS
    | _LAZY_CRITIC_EXPORTS
)
