"""Unit tests for catpt.rl online RL primitives and BoundaryCache shared-prefix deduplication."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

import catpt
from catpt.cache import BoundaryCache
from catpt.rl import (
    TrajectoryGroup,
    TrajectoryRecord,
    assistant_span_positions_and_targets,
    assistant_span_token_logprobs,
    clipped_pg_kl_loss,
    compute_group_advantages,
    round_anchored_dpo_nll_loss,
    select_self_play_pairs,
)
from catpt.spec import standard_hidden_spec


def test_group_advantages_rloo_grpo_and_zero_variance() -> None:
    # Exact leave-one-out: for [1, 0, 0, 0], A_0 = 1 - 0 = 1.0; A_1 = 0 - 1/3 = -1/3
    rloo = compute_group_advantages([1.0, 0.0, 0.0, 0.0], mode="rloo")
    assert rloo[0] == pytest.approx(1.0)
    assert all(a == pytest.approx(-1.0 / 3.0) for a in rloo[1:])
    assert sum(rloo) == pytest.approx(0.0, abs=1e-6)

    # GRPO group-normalized: mean 0, std ~1
    grpo = compute_group_advantages([1.0, 1.0, 0.0, 0.0], mode="grpo")
    assert grpo[0] == pytest.approx(1.0, abs=1e-4)
    assert grpo[2] == pytest.approx(-1.0, abs=1e-4)

    # Zero-variance groups produce exact zeros
    assert compute_group_advantages([1.0, 1.0, 1.0], mode="rloo") == [0.0, 0.0, 0.0]
    assert compute_group_advantages([0.0, 0.0, 0.0], mode="grpo") == [0.0, 0.0, 0.0]


def test_select_self_play_pairs_picks_high_contrast_winners_and_losers() -> None:
    grp = TrajectoryGroup(
        group_id="g0",
        trajectories=[
            TrajectoryRecord("s_win_long", "g0", 1.0, [(4, 12)], passed=True, seq_len=12),
            TrajectoryRecord("s_win_short", "g0", 1.0, [(4, 8)], passed=True, seq_len=8),
            TrajectoryRecord("s_lose_0", "g0", 0.0, [(4, 10)], passed=False, seq_len=10),
            TrajectoryRecord("s_lose_1", "g0", 0.0, [(4, 14)], passed=False, seq_len=14),
        ],
    )
    pairs = select_self_play_pairs(grp, max_pairs_per_group=2)
    assert len(pairs) == 2
    assert pairs[0].chosen.sample_id == "s_win_short"
    assert pairs[0].rejected.sample_id == "s_lose_1"
    assert pairs[1].chosen.sample_id == "s_win_long"
    assert pairs[1].rejected.sample_id == "s_lose_0"

    # Zero-variance group yields 0 pairs
    no_var = TrajectoryGroup("g1", [TrajectoryRecord("a", "g1", 1.0, [(2, 4)]), TrajectoryRecord("b", "g1", 1.0, [(2, 5)])])
    assert select_self_play_pairs(no_var) == []


def test_multiturn_assistant_span_logprobs_masks_non_assistant_tokens() -> None:
    torch.manual_seed(0)
    # Sequence length 12: [0..2]=prompt, [3..5]=asst_turn_0, [6..7]=tool_output, [8..11]=asst_turn_1
    ids = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12], dtype=torch.long)
    spans = [(3, 6), (8, 12)]
    pos_idx, targets = assistant_span_positions_and_targets(ids, spans)
    assert pos_idx.tolist() == [2, 3, 4, 7, 8, 9, 10]
    assert targets.tolist() == [4, 5, 6, 9, 10, 11, 12]

    logits = torch.randn(12, 32, requires_grad=True)
    lp = assistant_span_token_logprobs(logits, ids, spans)
    assert lp.shape == (7,)
    lp.sum().backward()
    assert logits.grad is not None
    # Non-assistant predictor positions (0, 1, 5, 6, 11) MUST have exact zero gradient!
    for non_asst_pos in (0, 1, 5, 6, 11):
        assert logits.grad[non_asst_pos].abs().sum().item() == 0.0
    for asst_pos in (2, 3, 4, 7, 8, 9, 10):
        assert logits.grad[asst_pos].abs().sum().item() > 0.0


def test_clipped_pg_kl_and_round_anchored_dpo_losses() -> None:
    torch.manual_seed(0)
    old = torch.tensor([-1.2, -0.8, -0.5])
    ref = torch.tensor([-1.1, -0.9, -0.6])
    pi = old.clone().requires_grad_(True)

    # At step 0 (pi == old), ratio == 1.0 and positive advantage pushes log-probs UP
    loss_pos, m_pos = clipped_pg_kl_loss(pi, old, ref, advantage=1.0, clip_eps=0.2, kl_coef=0.05)
    assert m_pos["mean_ratio"] == pytest.approx(1.0, abs=1e-6)
    assert m_pos["kl_k3"] >= 0.0
    loss_pos.backward()
    assert pi.grad is not None and (pi.grad < 0).all()  # descending loss increases pi

    # Negative advantage pushes log-probs DOWN (with kl_coef=0)
    pi2 = old.clone().requires_grad_(True)
    loss_neg, _ = clipped_pg_kl_loss(pi2, old, old, advantage=-1.0, clip_eps=0.2, kl_coef=0.0)
    loss_neg.backward()
    assert pi2.grad is not None and (pi2.grad > 0).all()

    # Round-anchored DPO+NLL sanity
    pw = torch.tensor([-0.5, -0.4], requires_grad=True)
    pl = torch.tensor([-1.5, -1.2], requires_grad=True)
    dpo_loss, dm = round_anchored_dpo_nll_loss(pw, pl, torch.tensor([-1.0, -1.0]), torch.tensor([-1.0, -1.0]))
    assert dm["reward_acc"] == 1.0 and dm["margin"] > 0.0
    dpo_loss.backward()
    assert pw.grad is not None and (pw.grad < 0).all()
    assert pl.grad is not None and (pl.grad > 0).all()


def test_boundary_cache_shared_prefix_deduplication_local_and_http(tmp_path: Path) -> None:
    """K rollouts sharing a prefix store prefix activations ONCE and reconstruct bit-exact samples (local & HTTP)."""
    torch.manual_seed(0)
    spec = standard_hidden_spec(cut_layer=8, hidden_size=32, dtype="BF16")
    prefix_len = 64
    prefix_ids = torch.arange(100, 100 + prefix_len, dtype=torch.int32)
    prefix_h = torch.randn(prefix_len, 32, dtype=torch.bfloat16)

    cache = BoundaryCache(tmp_path / "shared_prefix_cache")
    pref_rec = cache.save_shared_prefix(
        "grp_000",
        {"input_ids": prefix_ids, "hidden_states": prefix_h},
        spec=spec,
    )

    full_ref: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    entries = []
    for k in range(4):
        suf_len = 12 + k * 3
        suf_ids = torch.arange(500 + k * 50, 500 + k * 50 + suf_len, dtype=torch.int32)
        suf_h = torch.randn(suf_len, 32, dtype=torch.bfloat16)
        full_ids = torch.cat([prefix_ids, suf_ids], dim=0)
        full_h = torch.cat([prefix_h, suf_h], dim=0)
        sid = f"g0_r{k}"
        full_ref[sid] = (full_ids, full_h)
        entries.append(
            cache.save_suffix_sample(
                sid,
                pref_rec,
                {"input_ids": suf_ids, "hidden_states": suf_h},
                spec=spec,
                full_input_ids=full_ids,
            )
        )

    cache.finalize_manifest(
        spec=spec,
        samples=entries,
        model_name="demo-rl",
        producer="catpt-rl-test@0.3.1",
    )
    cache.verify_manifest(expected_spec=spec, expected_cut_layer=8, require_producer_verified=True)

    # Verify real disk savings: 4 suffix files + 1 prefix file < 4 full files
    total_stored = pref_rec["size"] + sum(e["size"] for e in entries)
    uncompressed_equiv = 4 * pref_rec["size"] + sum(e["size"] for e in entries)
    assert total_stored < uncompressed_equiv * 0.65

    # Local bit-exact reconstruction
    for sid, (want_ids, want_h) in full_ref.items():
        got = cache.load_sample(sid, expected_spec=spec)
        assert torch.equal(got.input_ids, want_ids)
        assert torch.equal(got.tensors["hidden_states"], want_h)

    # HTTP streaming reconstruction fetches prefix ONCE for all 4 samples thanks to prefix cache!
    req_log: list[str] = []
    with cache.serve_http(on_request=req_log.append) as base_url:
        http_cache = BoundaryCache(base_url)
        http_cache.verify_manifest(expected_spec=spec, require_producer_verified=True)
        for sid, (want_ids, want_h) in full_ref.items():
            got = http_cache.load_sample(sid, expected_spec=spec)
            assert torch.equal(got.input_ids, want_ids)
            assert torch.equal(got.tensors["hidden_states"], want_h)
    prefix_fetches = [p for p in req_log if "/prefixes/grp_000.safetensors" in p]
    assert len(prefix_fetches) == 1, f"Expected 1 cached prefix HTTP fetch, got {prefix_fetches}"

    # Top-level lazy export check
    assert catpt.compute_group_advantages is compute_group_advantages


def test_boundary_cache_shared_prefix_rejects_mismatched_prefix_spec_or_cut(tmp_path: Path) -> None:
    """Astra #5 regression: tampered prefix file with wrong cut_layer/spec_sha256 must be rejected even with matching hash."""
    import hashlib
    from safetensors.torch import save_file

    spec_l8 = standard_hidden_spec(cut_layer=8, hidden_size=32, dtype="BF16")
    spec_l12 = standard_hidden_spec(cut_layer=12, hidden_size=32, dtype="BF16")

    prefix_ids = torch.arange(10, 26, dtype=torch.int32)
    prefix_h = torch.randn(16, 32, dtype=torch.bfloat16)
    suf_ids = torch.arange(100, 108, dtype=torch.int32)
    suf_h = torch.randn(8, 32, dtype=torch.bfloat16)
    full_ids = torch.cat([prefix_ids, suf_ids], dim=0)

    cache = BoundaryCache(tmp_path / "tampered_prefix_cache")
    pref_rec = cache.save_shared_prefix(
        "grp_bad",
        {"input_ids": prefix_ids, "hidden_states": prefix_h},
        spec=spec_l8,
    )
    entry = cache.save_suffix_sample(
        "s0",
        pref_rec,
        {"input_ids": suf_ids, "hidden_states": suf_h},
        spec=spec_l8,
        full_input_ids=full_ids,
    )
    cache.finalize_manifest(spec=spec_l8, samples=[entry], model_name="demo-rl", producer="test")

    # Overwrite the prefix safetensors with cut_layer=12 metadata AND update the suffix's expected prefix sha256
    pref_path = tmp_path / "tampered_prefix_cache" / "prefixes" / "grp_bad.safetensors"
    bad_meta = {
        "role": "shared_prefix",
        "prefix_id": "grp_bad",
        "cut_layer": "12",
        "schema_id": spec_l12.schema_id,
        "spec_sha256": spec_l12.spec_sha256(),
    }
    save_file({"input_ids": prefix_ids, "hidden_states": prefix_h}, str(pref_path), metadata=bad_meta)
    new_sha = hashlib.sha256(pref_path.read_bytes()).hexdigest()

    # Re-write suffix pointing to the tampered prefix's new sha256 (same shapes/IDs, wrong cut_layer!)
    bad_pref_rec = dict(pref_rec, sha256=new_sha, size=pref_path.stat().st_size)
    entry2 = cache.save_suffix_sample(
        "s0",
        bad_pref_rec,
        {"input_ids": suf_ids, "hidden_states": suf_h},
        spec=spec_l8,
        full_input_ids=full_ids,
        overwrite=True,
    )
    cache.finalize_manifest(spec=spec_l8, samples=[entry2], model_name="demo-rl", producer="test")

    with pytest.raises(ValueError, match="cut_layer|spec_sha256"):
        cache.load_sample("s0", expected_spec=spec_l8)


def test_rldm_turn_advantages_all_fail_and_kind_centering() -> None:
    """RLDM (arXiv:2611.27068v4 Eq. 2 & 3): all-fail credit, sigma_min floor, and within-kind zero-sum centering."""
    from catpt.rl import compute_rldm_turn_advantages, diagnose_rldm_action_kinds

    # All-fail group: outcome A_RL = 0, but step credit rewards good turn 0 (p=0.9) and penalizes bad turn 1 (p=0.1)
    advs = compute_rldm_turn_advantages(
        [0.0, 0.0],
        [[0.9, 0.1], [0.8, 0.2]],
        outcome_mode="rloo",
        rldm_weight=0.3,
        sigma_min=0.1,
        kind_centered=False,
    )
    assert advs[0][0] > 0.0 and advs[0][1] < 0.0
    assert advs[1][0] > 0.0 and advs[1][1] < 0.0

    # Eq. 3 kind-centering: read turns score high (0.9, 0.8), mutate turns score low (0.3, 0.1)
    diag = diagnose_rldm_action_kinds([[0.9, 0.3], [0.8, 0.1]], [["read", "mutate"], ["read", "mutate"]])
    assert diag["recommend_kind_centered"] is True
    kc_advs = compute_rldm_turn_advantages(
        [0.0, 0.0],
        [[0.9, 0.3], [0.8, 0.1]],
        step_kinds_per_rollout=[["read", "mutate"], ["read", "mutate"]],
        outcome_mode="rloo",
        rldm_weight=0.3,
        sigma_min=0.1,
        kind_centered=True,
    )
    # Within each kind, credits sum to 0 -> better read > worse read, better mutate > worse mutate, zero kind bias!
    assert kc_advs[0][0] + kc_advs[1][0] == pytest.approx(0.0, abs=1e-6)
    assert kc_advs[0][1] + kc_advs[1][1] == pytest.approx(0.0, abs=1e-6)
    assert kc_advs[0][1] > 0.0 and kc_advs[1][1] < 0.0

    # rldm_weight=0.0 recovers exact outcome-only RLOO
    pure = compute_rldm_turn_advantages([1.0, 0.0], [[0.2, 0.8], [0.9, 0.1]], outcome_mode="rloo", rldm_weight=0.0)
    assert pure == [[1.0, 1.0], [-1.0, -1.0]]


