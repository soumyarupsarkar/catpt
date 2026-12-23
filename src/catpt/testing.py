"""Reusable plugin conformance test suite for third-party ``catpt`` harvesters and tails.

Plugin authors can validate their custom ``BoundaryHarvester`` + ``TailPlugin`` +
``AdapterProfile`` end-to-end in a single pytest call via ``assert_plugin_conformance(...)``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import torch

from .api import verify_parity
from .cache import BoundaryCache, LOGITS_SUFFIX
from .parity import verify_adapter_delta_parity
from .protocols import BoundaryHarvester, TailPlugin


def assert_plugin_conformance(
    harvester: BoundaryHarvester,
    tail_plugin: TailPlugin,
    model_dir: str | Path,
    sequences: Sequence[dict[str, Any]],
    *,
    cut_layer: int,
    tmp_path: Path,
    harvest_kwargs: dict[str, Any] | None = None,
    tail_kwargs: dict[str, Any] | None = None,
    min_top1_agreement: float = 0.99,
    max_mean_kl: float = 0.02,
    max_rel_l2: float = 0.05,
) -> dict[str, Any]:
    """Run the full ``catpt`` v0.3.0 plugin conformance contract:

    1. Protocol compliance checks on ``harvester`` and ``tail_plugin``.
    2. Dry-run ``plan()`` validity & non-empty ``BoundarySpec``.
    3. ``harvest()`` produces a producer-verified `.safetensors` ``BoundaryCache``.
    4. HTTP sample streaming matches local loads bit-for-bit AND normal training
       loads (`include_reference=False`) fetch ZERO `.logits.safetensors` files.
    5. ``tail_plugin.load_tail()`` achieves step-0 reference logit parity.
    6. Differentiable forward + backward produces finite non-zero gradients on
       trainable adapter parameters.
    7. ``save_peft()`` -> ``load_peft()`` roundtrip preserves adapted logits and
       passes ``verify_adapter_delta_parity`` (with non-zero LoRA weights).
    """
    assert isinstance(harvester, BoundaryHarvester), f"{harvester!r} does not satisfy BoundaryHarvester protocol"
    assert isinstance(tail_plugin, TailPlugin), f"{tail_plugin!r} does not satisfy TailPlugin protocol"

    h_kw = dict(harvest_kwargs or {})
    t_kw = dict(tail_kwargs or {})

    # 1. Dry-run plan
    plan_rep = tail_plugin.plan(model_dir, cut_layer=cut_layer, num_tokens=sum(len(s["ids"]) for s in sequences))
    assert plan_rep.valid, f"TailPlugin.plan failed: {plan_rep.reason}"
    assert plan_rep.boundary_spec is not None

    # 2. Harvest into canonical .safetensors BoundaryCache
    cache_dir = tmp_path / "conformance_cache"
    cache = harvester.harvest(model_dir, sequences, cache_dir, cut_layer=cut_layer, **h_kw)
    assert isinstance(cache, BoundaryCache)
    manifest = cache.verify_manifest(expected_cut_layer=cut_layer, require_producer_verified=True)
    spec = cache.read_spec()
    assert spec is not None and spec.prefix_invariant is True

    # 3. HTTP sample streaming matches local AND training loads fetch ZERO logits files
    requested_paths: list[str] = []
    sample_id0 = str(sequences[0]["id"])
    local_sample = cache.load_sample(sample_id0, include_reference=False)
    assert local_sample.reference_logits is None

    with cache.serve_http(on_request=requested_paths.append) as base_url:
        http_cache = BoundaryCache(base_url)
        http_cache.verify_manifest(expected_spec=spec, require_producer_verified=True)
        http_sample = http_cache.load_sample(sample_id0, include_reference=False)
        assert http_sample.reference_logits is None
        assert torch.equal(local_sample.input_ids, http_sample.input_ids)
        for k, v in local_sample.tensors.items():
            assert torch.equal(v, http_sample.tensors[k]), f"HTTP vs local tensor mismatch on {k!r}"

    logits_fetches = [p for p in requested_paths if p.endswith(LOGITS_SUFFIX)]
    assert logits_fetches == [], f"Training load fetched reference logits over HTTP: {logits_fetches}"

    # 4. Load tail & verify step-0 parity against probe reference logits
    tail = tail_plugin.load_tail(model_dir, spec=spec, **t_kw)
    parity_rep = verify_parity(
        tail,
        cache,
        adapter_enabled=False,
        min_top1_agreement=min_top1_agreement,
        max_mean_kl=max_mean_kl,
        max_rel_l2=max_rel_l2,
    )
    assert parity_rep.passed, f"Step-0 parity failed: {parity_rep.to_dict()}"

    # 5. Perturb adapter weights slightly so both A and B receive non-zero gradients, verify autograd
    params = list(tail.trainable_parameters())
    assert params, "TailModel must expose at least one trainable parameter"
    with torch.no_grad():
        for i, p in enumerate(params):
            g = torch.Generator(device=p.device).manual_seed(42 + i)
            p.normal_(0.0, 0.04, generator=g)

    for p in params:
        p.grad = None
    tail.set_adapter_enabled(True)
    logits = tail.forward_sample(local_sample)
    assert logits.ndim == 2 and logits.shape[0] == local_sample.seq_len
    assert torch.isfinite(logits).all()
    logits.float().square().mean().backward()
    finite_nonzero_count = 0
    for p in params:
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "Encountered non-finite gradient on trainable adapter parameter"
            if float(p.grad.abs().sum().item()) > 0.0:
                finite_nonzero_count += 1
    assert finite_nonzero_count > 0, "No trainable parameter received a finite non-zero gradient"

    # 6. PEFT save/reload roundtrip + centered adapter delta parity
    peft_dir = tmp_path / "conformance_peft"
    tail.save_peft(peft_dir)
    with torch.no_grad():
        tail.set_adapter_enabled(False)
        lg_base_1 = tail.forward_sample(local_sample).detach().cpu()
        tail.set_adapter_enabled(True)
        lg_adap_1 = tail.forward_sample(local_sample).detach().cpu()

    tail2 = tail_plugin.load_tail(model_dir, spec=spec, **t_kw)
    tail2.load_peft(peft_dir)
    with torch.no_grad():
        tail2.set_adapter_enabled(False)
        lg_base_2 = tail2.forward_sample(local_sample).detach().cpu()
        tail2.set_adapter_enabled(True)
        lg_adap_2 = tail2.forward_sample(local_sample).detach().cpu()

    delta_rep = verify_adapter_delta_parity(lg_base_1, lg_adap_1, lg_base_2, lg_adap_2)
    assert delta_rep.passed, f"PEFT reload delta parity failed: {delta_rep.to_dict()}"

    return {
        "plan": plan_rep.to_dict(),
        "manifest_samples": len(manifest["samples"]),
        "parity": parity_rep.to_dict(),
        "delta_parity": delta_rep.to_dict(),
    }
