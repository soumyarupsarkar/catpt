"""Unit tests for catpt.rl online RL primitives and BoundaryCache shared-prefix deduplication."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import pytest
from safetensors import safe_open
from safetensors.torch import save_file
import torch

import catpt
from catpt.cache import BoundaryCache
from catpt.critic import build_critic_turn_advantages, compute_turn_critic_loss
from catpt.harvesters import import_vllm_hidden_states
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
from catpt.spec import TensorSpec, standard_hidden_spec


def test_builtin_versions_and_vllm_producer(tmp_path: Path) -> None:
    for name in ("pytorch_stream", "qwen4_stream", "tensorfold", "vllm_hidden_states"):
        assert catpt.get_harvester(name).version == catpt.__version__
    for name in ("hf_causal_lm", "qwen4_moe", "deepseek_v41"):
        assert catpt.get_tail_plugin(name).version == catpt.__version__

    config = {"model_type": "llama", "num_hidden_layers": 2, "hidden_size": 4, "vocab_size": 16}
    (tmp_path / "config.json").write_text(json.dumps(config))
    ids = torch.arange(3)
    save_file({"token_ids": ids, "hidden_states": torch.zeros(3, 4)}, tmp_path / "s.safetensors")
    cache = import_vllm_hidden_states(
        tmp_path, tmp_path / "cache", model_dir=tmp_path, cut_layer=1, sequences=[{"id": "s", "ids": ids}]
    )
    expected = f"vllm_hidden_states@{catpt.__version__}"
    assert cache.verify_manifest()["producer"] == expected
    assert cache.read_producer_metadata()["producer"] == expected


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
    assert torch.equal(lp, assistant_span_token_logprobs(logits[None], ids[None], spans))
    lp.sum().backward()
    assert logits.grad is not None
    # Non-assistant predictor positions (0, 1, 5, 6, 11) MUST have exact zero gradient!
    for non_asst_pos in (0, 1, 5, 6, 11):
        assert logits.grad[non_asst_pos].abs().sum().item() == 0.0
    for asst_pos in (2, 3, 4, 7, 8, 9, 10):
        assert logits.grad[asst_pos].abs().sum().item() > 0.0


@pytest.mark.parametrize("span", [(1.5, 3), (1, 3.5), ("1", 3), (True, 3), (1, 3.0)])
def test_assistant_spans_require_integer_indices(span) -> None:
    with pytest.raises(ValueError, match="integers"):
        assistant_span_positions_and_targets(torch.arange(4), [span])


def test_rl_rejects_unexpected_tensor_ranks() -> None:
    ids = torch.arange(4)
    for bad_ids in (ids.view(2, 2), ids.view(1, 1, 4), ids[0]):
        with pytest.raises(ValueError, match="input_ids"):
            assistant_span_positions_and_targets(bad_ids, [(1, 3)])
    with pytest.raises(ValueError, match="logits"):
        assistant_span_token_logprobs(torch.zeros(2, 4, 8), ids, [(1, 3)])
    with pytest.raises(ValueError, match="1D"):
        compute_group_advantages(torch.zeros(2, 2))
    matrix = torch.zeros(1, 4)
    vector = matrix[0]
    with pytest.raises(ValueError, match="1D"):
        clipped_pg_kl_loss(matrix, matrix, matrix, advantage=1.0)
    with pytest.raises(ValueError, match="1D"):
        round_anchored_dpo_nll_loss(vector, vector, vector, matrix)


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
        producer=f"catpt-rl-test@{catpt.__version__}",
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
        assert not any(p.endswith(".safetensors") for p in req_log)
        for sid, (want_ids, want_h) in full_ref.items():
            got = http_cache.load_sample(sid, expected_spec=spec)
            assert torch.equal(got.input_ids, want_ids)
            assert torch.equal(got.tensors["hidden_states"], want_h)
    prefix_fetches = [p for p in req_log if "/prefixes/grp_000.safetensors" in p]
    assert len(prefix_fetches) == 1, f"Expected 1 cached prefix HTTP fetch, got {prefix_fetches}"

    # Top-level lazy export check
    assert catpt.compute_group_advantages is compute_group_advantages


@pytest.fixture
def shared_cache(tmp_path: Path) -> BoundaryCache:
    """Two prefixes with identical token IDs but different activations."""
    cache = BoundaryCache(tmp_path)
    spec = standard_hidden_spec(cut_layer=1, hidden_size=2, dtype="F32")
    ids = torch.arange(5, dtype=torch.int32)
    entries = []
    for i in range(2):
        prefix = cache.save_shared_prefix(
            f"p{i}", {"input_ids": ids[:2], "hidden_states": torch.full((2, 2), float(i))}, spec=spec,
        )
        suffix = {"input_ids": ids[2:], "hidden_states": torch.zeros(3, 2)}
        entries.append(cache.save_suffix_sample(f"s{i}", prefix, suffix, spec=spec, full_input_ids=ids))
    cache.finalize_manifest(spec=spec, samples=entries, model_name="test", producer="test")
    return cache


def test_shared_prefix_reindex_rejected_without_changing_manifest(shared_cache: BoundaryCache) -> None:
    cache = shared_cache
    spec = cache.read_spec()
    before = cache.manifest_path.read_bytes()
    with pytest.raises(ValueError, match="shared-prefix"):
        cache.index_safetensors_dir(spec=spec, model_name="test", overwrite=True)
    assert cache.manifest_path.read_bytes() == before
    assert cache.verify_manifest()["producer_verified"]

    # A suffix copied without its prefix or producer must never be indexed as a full sample.
    orphan = BoundaryCache(cache.root / "orphan")
    orphan.root.mkdir()
    (orphan.root / "s0.safetensors").write_bytes(cache.sample_path("s0").read_bytes())
    with pytest.raises(ValueError, match="shared-prefix"):
        orphan.index_safetensors_dir(spec=spec, model_name="test", require_producer=False)
    assert not orphan.exists()


@pytest.mark.parametrize("change", ["swap", "prefix_len", "suffix_len", "strip"])
def test_shared_prefix_binding_required_on_verify_and_load(shared_cache: BoundaryCache, change: str) -> None:
    cache = shared_cache
    manifest = cache.read_manifest()
    first, second = manifest["samples"]
    if change == "swap":
        first.update({k: v for k, v in second.items() if k.startswith("prefix_")})
    elif change == "strip":
        for key in list(first):
            if key.startswith("prefix_") or key == "suffix_len":
                del first[key]
    else:
        first[change] += 1
    cache.write_manifest(manifest)
    for require_producer in (True, False):
        with pytest.raises(ValueError, match="prefix_id|prefix_len|suffix_len"):
            cache.verify_manifest(require_producer_verified=require_producer)
    with pytest.raises(ValueError, match="prefix_id|prefix_len|suffix_len"):
        cache.load_sample("s0")


def test_shared_prefix_digest_bound_even_if_id_is_reused(shared_cache: BoundaryCache) -> None:
    cache = shared_cache
    spec = cache.read_spec()
    entry = cache.list_samples()[0]
    new = cache.save_shared_prefix(
        "p0", {"input_ids": torch.arange(2, dtype=torch.int32), "hidden_states": torch.ones(2, 2)},
        spec=spec, overwrite=True,
    )
    # Both JSON files now agree on the replacement. The original suffix must still reject it.
    entry.update(prefix_sha256=new["sha256"], prefix_size=new["size"])
    cache.finalize_manifest(spec=spec, samples=[entry], model_name="test", producer="test")
    with pytest.raises(ValueError, match="prefix_sha256"):
        cache.verify_manifest()
    with pytest.raises(ValueError, match="prefix_sha256"):
        cache.load_sample("s0")


def test_shared_prefix_and_suffix_validate_shapes_and_schema(tmp_path: Path) -> None:
    cache = BoundaryCache(tmp_path)
    spec = standard_hidden_spec(cut_layer=1, hidden_size=2, dtype="F32")
    ids = torch.arange(4, dtype=torch.int32)
    tensors = {"input_ids": ids[:2], "hidden_states": torch.zeros(2, 2)}
    prefix = cache.save_shared_prefix("p", tensors, spec=spec)
    suffix = dict(tensors, input_ids=ids[2:])
    with pytest.raises(ValueError, match="length"):
        cache.save_shared_prefix("bad", dict(tensors, hidden_states=torch.zeros(1, 2)), spec=spec)
    for bad in (torch.zeros(1, 2), torch.zeros(2, 3), torch.zeros(2, 2).half(), torch.zeros(2)):
        with pytest.raises(ValueError, match="hidden_states"):
            cache.save_suffix_sample("s", prefix, dict(suffix, hidden_states=bad), spec=spec, full_input_ids=ids)

    compressed = replace(spec, tensors=dict(spec.tensors, hidden_states=TensorSpec("F32", 2, ("T//2", 2))))
    with pytest.raises(ValueError, match="unit sequence ratio"):
        cache.save_shared_prefix("bad", tensors, spec=compressed)
    with pytest.raises(ValueError, match="unit sequence ratio"):
        cache.save_suffix_sample("s", prefix, suffix, spec=compressed, full_input_ids=ids)
    assert not cache.sample_path("s").exists()


def test_load_validates_suffix_before_dtype_promotion(shared_cache: BoundaryCache) -> None:
    cache = shared_cache
    path = cache.sample_path("s0")
    with safe_open(path, framework="pt") as f:
        meta = f.metadata()
        tensors = {k: f.get_tensor(k).clone() for k in f.keys()}
    tensors["hidden_states"] = tensors["hidden_states"].half()
    save_file(tensors, path, metadata=meta)
    manifest = cache.read_manifest()
    manifest["samples"][0].update(size=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    cache.write_manifest(manifest)
    with pytest.raises(ValueError, match="dtype mismatch"):
        cache.load_sample("s0")


@pytest.mark.parametrize("corruption", ["cut_layer", "spec_sha256", "prefix_len", "length"])
def test_load_rejects_invalid_prefix_with_matching_digest(tmp_path: Path, corruption: str) -> None:
    spec_l8 = standard_hidden_spec(cut_layer=8, hidden_size=32, dtype="BF16")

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
    pref_path = cache.prefix_path("grp_bad")
    with safe_open(pref_path, framework="pt") as f:
        meta = f.metadata()
    if corruption == "length":
        prefix_h = prefix_h[:-1]
    else:
        meta[corruption] = "12"
    save_file({"input_ids": prefix_ids, "hidden_states": prefix_h}, pref_path, metadata=meta)

    # Bind the suffix to the new digest so only the invalid metadata or shape can cause rejection.
    pref_rec.update(sha256=hashlib.sha256(pref_path.read_bytes()).hexdigest(), size=pref_path.stat().st_size)
    entry = cache.save_suffix_sample(
        "s0",
        pref_rec,
        {"input_ids": suf_ids, "hidden_states": suf_h},
        spec=spec_l8,
        full_input_ids=full_ids,
    )
    cache.finalize_manifest(spec=spec_l8, samples=[entry], model_name="demo-rl", producer="test")

    if corruption == "prefix_len":
        with pytest.raises(ValueError, match=corruption):
            cache.verify_manifest()
    with pytest.raises(ValueError, match=corruption):
        cache.load_sample("s0", expected_spec=spec_l8)


def test_dr_grpo_cispo_and_capped_kl_k3() -> None:
    """Dr. GRPO group baseline, CISPO clipped importance weights, and capped Schulman k3 KL."""
    dr = compute_group_advantages([1.0, 0.0, 0.0, 0.0], mode="dr_grpo")
    assert dr == pytest.approx([0.75, -0.25, -0.25, -0.25])

    # CISPO keeps gradient alive even when ratio exceeds 1 + clip_eps_high (unlike PPO which zeroes it)
    old = torch.tensor([-2.0, -2.0])
    ref = torch.tensor([-2.0, -2.0])
    pi = torch.tensor([-0.5, -0.5], requires_grad=True)  # exp(1.5) ~= 4.48 > 1.28
    loss, m = clipped_pg_kl_loss(
        pi, old, ref, advantage=1.0, clip_eps=0.2, clip_eps_high=0.28, kl_coef=0.0, clip_mode="cispo"
    )
    assert m["clipped_frac"] == 1.0
    loss.backward()
    assert pi.grad is not None and (pi.grad < 0).all()

    # Capped Schulman k3 KL prevents exp(ref - pi) explosion on rare suppressed tokens
    pi_low = torch.tensor([-12.0, -12.0], requires_grad=True)
    _, m_kl = clipped_pg_kl_loss(
        pi_low, pi_low.detach(), torch.tensor([-0.1, -0.1]), advantage=0.0, kl_coef=0.04, max_kl_per_tok=20.0
    )
    assert m_kl["kl_k3"] == pytest.approx(20.0, abs=1e-5)


def test_frozen_trunk_attention_critic_causality_and_advantages() -> None:
    """MultiHeadAttentionCritic V(s_t) is strictly causal on H[:resp_start] and satisfies TurnCritic protocol."""
    from catpt.critic import MultiHeadAttentionCritic, RMSNorm, TurnCritic

    torch.manual_seed(0)
    critic = MultiHeadAttentionCritic(d_model=32, num_heads=4, head_dim=8, dropout=0.0)
    critic.eval()
    assert isinstance(critic, TurnCritic)
    assert isinstance(critic.norm, RMSNorm)
    assert not hasattr(catpt, "RMSNorm")

    h1 = torch.randn(16, 32)
    h2 = h1.clone()
    h2[8:] = torch.randn(8, 32) * 50.0  # perturb action + post-action tokens only
    bf = torch.tensor([0.25, 0.5])

    out1 = critic.forward_turn(h1, resp_start=8, resp_end=13, budget_feats=bf)
    out2 = critic.forward_turn(h2, resp_start=8, resp_end=13, budget_feats=bf)
    assert torch.allclose(out1["v_logit"], out2["v_logit"], atol=1e-6)
    assert not torch.allclose(out1["q_logit"], out2["q_logit"], atol=1e-4)

    advs = build_critic_turn_advantages(
        group_rewards=[1.0, 0.0],
        turn_v_oof=[[0.4, 0.9], [0.4, 0.05]],
        mode="baseline_only",
    )
    assert advs[0] == pytest.approx([0.6, 0.1])
    assert advs[1] == pytest.approx([-0.4, -0.05])


@pytest.mark.parametrize(
    "critic_cls",
    [catpt.LinearLastTokenCritic, catpt.LastTokenMLPCritic, catpt.MeanPoolMLPCritic, catpt.MultiHeadAttentionCritic],
)
def test_critic_validates_turn_bounds_and_prefix_only_matches_full(critic_cls) -> None:
    critic = critic_cls(d_model=4)
    critic.eval()
    h, budget = torch.randn(4, 4), torch.zeros(2)
    for start, end in [(0, 2), (-1, 3), (3, 2), (1, 5), (1.5, 3), (True, 3)]:
        with pytest.raises(ValueError, match="resp_start.*resp_end"):
            critic.forward_turn(h, resp_start=start, resp_end=end, budget_feats=budget)
    with pytest.raises(ValueError, match="shape"):
        critic.forward_turn(h.unsqueeze(0), resp_start=1, resp_end=4, budget_feats=budget)
    pred_prefix = critic.forward_turn(h[:2], resp_start=2, resp_end=2, budget_feats=budget)
    pred_full = critic.forward_turn(h, resp_start=2, resp_end=4, budget_feats=budget)
    assert torch.allclose(pred_prefix["v_logit"], pred_full["v_logit"], atol=1e-6)
    loss, _ = compute_turn_critic_loss(pred_full, target_reward=0.5, target_unauth=0, target_exec=1)
    assert torch.isfinite(loss)


@pytest.mark.parametrize("name", ["target_reward", "target_unauth", "target_exec"])
@pytest.mark.parametrize("bad", [-0.01, 1.01, float("nan"), float("inf"), float("-inf")])
def test_critic_rejects_invalid_bce_targets(name, bad) -> None:
    pred = {"v_logit": torch.tensor(0.0), "q_logit": torch.tensor(0.0)}
    with pytest.raises(ValueError, match=name):
        compute_turn_critic_loss(pred, **{"target_reward": 0.5, name: bad})


def test_critic_advantages_require_matching_rollouts_and_turns() -> None:
    for vs, qs in [([], None), ([[0.1]], []), ([[0.1]], [[0.2, 0.3]])]:
        with pytest.raises(ValueError, match="length"):
            build_critic_turn_advantages(group_rewards=[1.0], turn_v_oof=vs, turn_q_oof=qs)
    for mode in ("dr_grpo_plus_q_delta", "hybrid_baseline_q_delta"):
        with pytest.raises(ValueError, match="turn_q_oof"):
            build_critic_turn_advantages(group_rewards=[1.0], turn_v_oof=[[0.1]], mode=mode)
    # Different rollouts can have different numbers of turns.
    advs = build_critic_turn_advantages(
        group_rewards=[1.0, 0.0], turn_v_oof=[[0.5, 0.8], [0.2]], turn_q_oof=[[1.0, 0.3], [0.2]],
        mode="dr_grpo_plus_q_delta", q_delta_weight=0.5,
    )
    assert advs == [[0.75, 0.25], [-0.5]]
