"""High-level consumer facade for ``catpt`` (``plan``, ``harvest``, ``load_tail``, ``verify_parity``)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import torch

from .cache import BoundaryCache
from .parity import ParityReport, verify_logit_parity
from .protocols import TailModel
from .registry import auto_select_harvester, auto_select_tail, load_model_config, resolve_model_dir
from .spec import BoundarySpec, PlanReport


def plan(
    model_dir: str | Path,
    *,
    cut_layer: int,
    num_tokens: int = 0,
    tail: str | None = None,
    harvester: str | None = None,
    **kwargs: Any,
) -> PlanReport:
    """Dry-run feasibility, prefix-invariance, VRAM, and disk estimate without allocating GPU memory."""
    resolved = resolve_model_dir(model_dir, config_only=True)
    cfg = load_model_config(resolved)
    if harvester is not None:
        h = auto_select_harvester(cfg, backend=harvester)
        return h.plan(resolved, cut_layer=cut_layer, num_tokens=num_tokens, **kwargs)
    t = auto_select_tail(cfg, plugin_name=tail)
    return t.plan(resolved, cut_layer=cut_layer, num_tokens=num_tokens, **kwargs)


def harvest(
    model_dir: str | Path,
    sequences: Iterable[dict[str, Any]],
    out_dir: str | Path,
    *,
    cut_layer: int,
    backend: str | None = None,
    **kwargs: Any,
) -> BoundaryCache:
    """Harvest frozen trunk boundary state into a canonical `.safetensors` ``BoundaryCache``."""
    # Resolve config-only first to select the backend without forcing weight downloads for import-only paths,
    # then pass a resolved local directory to every harvester (including custom plugins expecting local paths).
    cfg_dir = resolve_model_dir(model_dir, config_only=True)
    cfg = load_model_config(cfg_dir)
    h = auto_select_harvester(cfg, backend=backend)
    config_only_harvest = (h.name == "vllm_hidden_states" and kwargs.get("raw_dump_dir") is not None) or (
        h.name == "tensorfold"
    )
    resolved_dir = cfg_dir if config_only_harvest else resolve_model_dir(model_dir)
    return h.harvest(resolved_dir, sequences, out_dir, cut_layer=cut_layer, **kwargs)


def load_tail(
    model_dir: str | Path,
    cache_or_spec: BoundaryCache | BoundarySpec | str | Path,
    *,
    plugin: str | None = None,
    **kwargs: Any,
) -> TailModel:
    """Materialize ONLY the differentiable suffix matching ``cache_or_spec``'s ``BoundarySpec``."""
    if isinstance(cache_or_spec, BoundarySpec):
        spec = cache_or_spec
    elif isinstance(cache_or_spec, BoundaryCache):
        spec = cache_or_spec.read_spec()
        if spec is None:
            raise ValueError("BoundaryCache manifest does not contain a 'boundary_spec'")
    else:
        cache = BoundaryCache(cache_or_spec)
        spec = cache.read_spec()
        if spec is None:
            raise ValueError(f"BoundaryCache at {cache_or_spec!r} does not contain a 'boundary_spec'")
    resolved = resolve_model_dir(model_dir)
    cfg = load_model_config(resolved)
    tail_plugin = auto_select_tail(cfg, plugin_name=plugin)
    return tail_plugin.load_tail(resolved, spec=spec, **kwargs)


def verify_parity(
    tail: TailModel,
    cache: BoundaryCache,
    *,
    sample_ids: Sequence[str] | None = None,
    adapter_enabled: bool = False,
    min_top1_agreement: float = 0.99,
    max_mean_kl: float = 0.02,
    max_rel_l2: float = 0.05,
) -> ParityReport:
    """Compare ``tail.forward_sample`` against stored ``.logits.safetensors`` reference probes."""
    if sample_ids is None:
        probe_ids = [
            str(s["id"]) for s in cache.list_samples() if s.get("has_reference_logits") and s.get("logits_file")
        ]
    else:
        probe_ids = [str(s) for s in sample_ids]
    if not probe_ids:
        raise ValueError("No probe samples with reference logits found in BoundaryCache")

    ref_rows: list[torch.Tensor] = []
    test_rows: list[torch.Tensor] = []

    # Preserve and restore both exact adapter-enabled state and nn.Module training mode (e.g. dropout).
    prev_adapter_enabled: bool | None = None
    if hasattr(tail, "is_adapter_enabled"):
        prev_adapter_enabled = bool(tail.is_adapter_enabled())
    elif hasattr(tail, "_adapter_state") and isinstance(tail._adapter_state, dict):
        prev_adapter_enabled = bool(tail._adapter_state.get("enabled", True))
    prev_training: bool | None = getattr(tail, "training", None) if isinstance(tail, torch.nn.Module) else None

    tail.set_adapter_enabled(bool(adapter_enabled))
    if isinstance(tail, torch.nn.Module):
        tail.eval()
    try:
        with torch.no_grad():
            for sid in probe_ids:
                sample = cache.load_sample(sid, include_reference=True, require_reference=True)
                assert sample.reference_logits is not None
                ref_lg = sample.reference_logits.float()
                if sample.reference_positions is not None:
                    pos = sample.reference_positions.to(dtype=torch.long)
                    tst_lg = tail.forward_sample(sample, logit_indices=pos).float()
                else:
                    last_pos = torch.tensor([sample.seq_len - 1], dtype=torch.long)
                    tst_lg = tail.forward_sample(sample, logit_indices=last_pos).float()
                if ref_lg.ndim == 1:
                    ref_lg = ref_lg.unsqueeze(0)
                if tst_lg.ndim == 1:
                    tst_lg = tst_lg.unsqueeze(0)
                ref_rows.append(ref_lg.cpu())
                test_rows.append(tst_lg.cpu())
    finally:
        if prev_adapter_enabled is not None:
            tail.set_adapter_enabled(prev_adapter_enabled)
        if prev_training is not None and isinstance(tail, torch.nn.Module):
            tail.train(prev_training)

    return verify_logit_parity(
        torch.cat(ref_rows, dim=0),
        torch.cat(test_rows, dim=0),
        min_top1_agreement=min_top1_agreement,
        max_mean_kl=max_mean_kl,
        max_rel_l2=max_rel_l2,
    )
