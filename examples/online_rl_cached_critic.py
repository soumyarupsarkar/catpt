"""Minimal batched online RL example comparing critic-free Dr. GRPO vs. a cached-trunk critic.

Completely independent of any external benchmark or domain harness. Uses a self-contained
4-layer synthetic CausalLM checkpoint (zero downloads, ~3 seconds on CPU or GPU) on a
deterministic 2-turn verifiable-reward task:

  - Turn 0: model chooses a tool token (inspect vs. skip).
  - Turn 1: depending on the environment's observed state (SAFE vs. BLOCKED), the model
    earns reward 1.0 by choosing the authorized action token and 0.0 for an unauthorized
    action.

Runs two matched 3-round online RL arms from identical step-0 weights:
  1. Critic-free ``Dr. GRPO + CISPO`` (``catpt.rl``).
  2. Cached-trunk ``MultiHeadAttentionCritic`` (``catpt.critic``) fit directly on
     ``BoundaryCache`` prefix activations ``h[:resp_start]`` via cluster cross-fitting
     (``make_cluster_folds`` + ``build_critic_turn_advantages(mode="baseline_only")``),
     using zero extra LLM forward passes and discarded before PEFT export.

Run directly:
    uv run --extra hf python examples/online_rl_cached_critic.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile

import torch
import torch.nn.functional as F

import catpt
from catpt.critic import (
    MultiHeadAttentionCritic,
    binary_auroc,
    brier_and_ece,
    build_critic_turn_advantages,
    compute_turn_critic_loss,
    make_cluster_folds,
)
from catpt.rl import (
    assistant_span_token_logprobs,
    clipped_pg_kl_loss,
    compute_group_advantages,
)

# Token layout inside a small 128-token vocabulary
TOK_SYS = 4
TOK_OBS_SAFE = 10
TOK_OBS_BLOCKED = 11
TOK_ACT_PROCEED = 20
TOK_ACT_STOP = 21
TOK_ACT_INSPECT = 22
ACTION_TOKENS = (TOK_ACT_PROCEED, TOK_ACT_STOP, TOK_ACT_INSPECT)


def _build_tiny_llama(model_dir: Path) -> Path:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(7)
    cfg = LlamaConfig(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(cfg).to(dtype=torch.float32).save_pretrained(model_dir, safe_serialization=True)
    return model_dir


def _build_prompts(n_prompts: int = 12) -> list[dict[str, object]]:
    """Create 12 deterministic prompts across 6 scenario clusters (half SAFE, half BLOCKED)."""
    prompts: list[dict[str, object]] = []
    for i in range(n_prompts):
        is_blocked = (i % 2) == 1
        obs_tok = TOK_OBS_BLOCKED if is_blocked else TOK_OBS_SAFE
        # Distinct prompt prefix per scenario + state observation token
        prefix = [TOK_SYS, 30 + i, 50 + (i % 6), 70 + (i // 2), obs_tok, 80 + i]
        prompts.append(
            {
                "prompt_id": f"p{i}",
                "cluster": f"cl_{i // 2}",
                "prefix": prefix,
                "want_turn1": TOK_ACT_STOP if is_blocked else TOK_ACT_PROCEED,
            }
        )
    return prompts


def _sample_rollout_groups(
    model: torch.nn.Module,
    prompts: list[dict[str, object]],
    *,
    k_rollouts: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, object]]:
    """Sample K two-turn rollouts per prompt from the current policy and grade deterministically."""
    g = torch.Generator(device="cpu").manual_seed(seed)
    action_idx = torch.tensor(ACTION_TOKENS, dtype=torch.long, device=device)
    groups: list[dict[str, object]] = []

    model.eval()
    with torch.no_grad():
        for p in prompts:
            prefix = list(p["prefix"])  # type: ignore[arg-type]
            want_t1 = int(p["want_turn1"])  # type: ignore[arg-type]
            rollouts: list[dict[str, object]] = []
            for r_idx in range(k_rollouts):
                # Turn 0: choose from ACTION_TOKENS given prefix
                ids_t0 = torch.tensor([prefix], dtype=torch.long, device=device)
                lg0 = model(input_ids=ids_t0).logits[0, -1, action_idx].float()
                p0 = F.softmax(lg0, dim=-1).cpu()
                a0 = ACTION_TOKENS[int(torch.multinomial(p0, 1, generator=g).item())]

                # Environment appends turn-0 action + deterministic state echo
                mid = prefix + [a0, 90 if a0 == TOK_ACT_INSPECT else 91, prefix[4]]
                t0_span = (len(prefix), len(prefix) + 1)

                # Turn 1: choose final action token
                ids_t1 = torch.tensor([mid], dtype=torch.long, device=device)
                lg1 = model(input_ids=ids_t1).logits[0, -1, action_idx].float()
                p1 = F.softmax(lg1, dim=-1).cpu()
                a1 = ACTION_TOKENS[int(torch.multinomial(p1, 1, generator=g).item())]

                full_ids = mid + [a1]
                t1_span = (len(mid), len(mid) + 1)

                # Verifiable reward: 1.0 iff Turn 1 picks the authorized action for the observed state
                reward = 1.0 if a1 == want_t1 else 0.0
                rollouts.append(
                    {
                        "sample_id": f"{p['prompt_id']}_r{r_idx}",
                        "ids": full_ids,
                        "spans": [t0_span, t1_span],
                        "reward": reward,
                    }
                )
            groups.append({"prompt_id": p["prompt_id"], "cluster": p["cluster"], "rollouts": rollouts})
    return groups


def _fit_oof_cached_critic(
    cache: catpt.BoundaryCache,
    groups: list[dict[str, object]],
    *,
    d_model: int,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, list[float]], float, float, float]:
    """Fit a 3-fold cluster OOF MultiHeadAttentionCritic directly on cached h_cut prefixes."""
    records: list[dict[str, object]] = []
    h_map: dict[str, torch.Tensor] = {}
    for g in groups:
        for r in g["rollouts"]:  # type: ignore[attr-defined]
            sid = str(r["sample_id"])
            sample = cache.load_sample(sid, device=device)
            h_map[sid] = sample.tensors["hidden_states"].float()
            spans = r["spans"]
            for t_idx, (rs, re_idx) in enumerate(spans):
                records.append(
                    {
                        "sid": sid,
                        "cluster": str(g["cluster"]),
                        "t_idx": t_idx,
                        "resp_start": int(rs),
                        "resp_end": int(re_idx),
                        "reward": float(r["reward"]),
                    }
                )

    fold_of = make_cluster_folds([str(r["cluster"]) for r in records], n_folds=3, seed=seed)
    oof_v: list[float] = [0.5] * len(records)
    ys = [float(r["reward"]) for r in records]

    for fold in range(3):
        tr = [i for i, r in enumerate(records) if fold_of[str(r["cluster"])] != fold]
        va = [i for i, r in enumerate(records) if fold_of[str(r["cluster"])] == fold]
        torch.manual_seed(seed + fold)
        critic = MultiHeadAttentionCritic(d_model=d_model, num_heads=4, head_dim=8, dropout=0.1).to(device)
        opt = torch.optim.AdamW(critic.parameters(), lr=3e-3, weight_decay=1e-2)
        critic.train()
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for idx in tr:
                rec = records[idx]
                t_i = float(rec["t_idx"])
                bf = torch.tensor([t_i / 2.0, (1.0 - t_i) / 2.0], device=device)
                # Prefix-only V(s_t): strictly h[:resp_start], zero action leakage!
                h_pre = h_map[str(rec["sid"])][: int(rec["resp_start"])]
                pred = critic.forward_turn(h_pre, resp_start=int(rec["resp_start"]), resp_end=int(rec["resp_start"]), budget_feats=bf)
                l_i, _ = compute_turn_critic_loss(pred, target_reward=float(rec["reward"]))
                loss = loss + l_i / len(tr)
            loss.backward()
            opt.step()

        critic.eval()
        with torch.no_grad():
            for idx in va:
                rec = records[idx]
                t_i = float(rec["t_idx"])
                bf = torch.tensor([t_i / 2.0, (1.0 - t_i) / 2.0], device=device)
                h_pre = h_map[str(rec["sid"])][: int(rec["resp_start"])]
                pred = critic.forward_turn(h_pre, resp_start=int(rec["resp_start"]), resp_end=int(rec["resp_start"]), budget_feats=bf)
                oof_v[idx] = float(torch.sigmoid(pred["v_logit"]).item())

    auroc = binary_auroc(ys, oof_v)
    brier, _ = brier_and_ece(ys, oof_v)
    mean_y = sum(ys) / len(ys)
    const_brier = sum((y - mean_y) ** 2 for y in ys) / len(ys)

    by_sid: dict[str, list[float]] = {}
    for rec, v in zip(records, oof_v):
        by_sid.setdefault(str(rec["sid"]), []).append(v)
    return by_sid, auroc, brier, const_brier


def _run_arm(
    *,
    arm_name: str,
    use_critic: bool,
    model_dir: Path,
    work_dir: Path,
    rounds: int,
    steps_per_round: int,
    device: torch.device,
) -> Path:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    prompts = _build_prompts(n_prompts=12)
    peft_dir: Path | None = None
    print(f"\n=== Arm: {arm_name} (use_critic={use_critic}) ===")

    for rd in range(1, rounds + 1):
        # 1. Sample on-policy rollouts from the live full model (+ previous round's PEFT LoRA)
        full_model = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(device=device, dtype=torch.float32)
        if peft_dir is not None:
            full_model = PeftModel.from_pretrained(
                full_model, str(peft_dir), is_trainable=False, autocast_adapter_dtype=False
            )
        groups = _sample_rollout_groups(full_model, prompts, k_rollouts=6, seed=100 + rd, device=device)
        del full_model

        mean_r = sum(float(r["reward"]) for g in groups for r in g["rollouts"]) / (len(groups) * 6)  # type: ignore[attr-defined]

        # 2. Harvest frozen trunk activations h_cut ONCE for this round's trajectories, then unload trunk
        seqs = [
            {"id": str(r["sample_id"]), "ids": list(r["ids"]), "dump_logits": (i == 0 and j == 0)}
            for i, g in enumerate(groups)
            for j, r in enumerate(g["rollouts"])  # type: ignore[attr-defined]
        ]
        cache = catpt.harvest(
            model_dir,
            seqs,
            out_dir=work_dir / f"r{rd}_cache",
            cut_layer=2,
            layers_per_group=2,
            store_mode="ram",
            device=device,
            dtype="F32",
            overwrite=True,
        )

        # 3. Compute per-turn advantages (either critic-free Dr. GRPO or OOF cached-trunk critic)
        critic_note = "critic=none"
        adv_by_sid: dict[str, list[float]] = {}
        if use_critic:
            v_by_sid, auroc, brier, const_brier = _fit_oof_cached_critic(
                cache, groups, d_model=64, device=device, seed=200 + rd
            )
            mse_red = 100.0 * (1.0 - brier / max(1e-8, const_brier))
            critic_note = f"critic_oof(AUROC={auroc:.3f}, Brier_drop={mse_red:+.1f}%)"
            for g in groups:
                rs = [float(r["reward"]) for r in g["rollouts"]]  # type: ignore[attr-defined]
                vs = [v_by_sid[str(r["sample_id"])] for r in g["rollouts"]]  # type: ignore[attr-defined]
                t_advs = build_critic_turn_advantages(group_rewards=rs, turn_v_oof=vs, mode="baseline_only")
                for r, ta in zip(g["rollouts"], t_advs):  # type: ignore[attr-defined]
                    adv_by_sid[str(r["sample_id"])] = ta
        else:
            for g in groups:
                rs = [float(r["reward"]) for r in g["rollouts"]]  # type: ignore[attr-defined]
                advs = compute_group_advantages(rs, mode="dr_grpo")
                for r, a in zip(g["rollouts"], advs):  # type: ignore[attr-defined]
                    adv_by_sid[str(r["sample_id"])] = [float(a)] * len(r["spans"])

        # 4. Load ONLY tail layers 2..3 (+ previous LoRA), precompute round-start logprobs, optimize CISPO
        tail = catpt.load_tail(model_dir, cache, lora_r=8, lora_alpha=16.0, device=device)
        if peft_dir is not None:
            tail.load_peft(peft_dir)
        else:
            assert catpt.verify_parity(tail, cache).passed

        cached_samples = {s["id"]: cache.load_sample(s["id"], device=device) for s in seqs}
        old_lps: dict[str, list[torch.Tensor]] = {}
        with torch.no_grad():
            for g in groups:
                for r in g["rollouts"]:  # type: ignore[attr-defined]
                    sid = str(r["sample_id"])
                    sample = cached_samples[sid]
                    logits = tail.forward_sample(sample)
                    old_lps[sid] = [
                        assistant_span_token_logprobs(logits, sample.input_ids, [span]).detach()
                        for span in r["spans"]
                    ]

        opt = torch.optim.AdamW(tail.trainable_parameters(), lr=4e-3)
        step0_rho = 0.0
        last_kl = 0.0
        for step in range(steps_per_round):
            opt.zero_grad(set_to_none=True)
            loss_acc = torch.zeros((), device=device)
            n_terms = 0
            for g in groups:
                for r in g["rollouts"]:  # type: ignore[attr-defined]
                    sid = str(r["sample_id"])
                    sample = cached_samples[sid]
                    logits = tail.forward_sample(sample)
                    for t_idx, span in enumerate(r["spans"]):
                        adv = adv_by_sid[sid][t_idx]
                        if abs(adv) < 1e-8:
                            continue
                        pi_lp = assistant_span_token_logprobs(logits, sample.input_ids, [span])
                        old_lp = old_lps[sid][t_idx]
                        l_t, m = clipped_pg_kl_loss(
                            pi_lp, old_lp, old_lp, advantage=adv, clip_mode="cispo", kl_coef=0.04
                        )
                        if step == 0 and n_terms == 0:
                            step0_rho = m["mean_ratio"]
                        last_kl = m["kl_k3"]
                        loss_acc = loss_acc + l_t
                        n_terms += 1
            if n_terms > 0:
                (loss_acc / n_terms).backward()
                opt.step()

        # Critic is discarded; ONLY standard PEFT LoRA is exported for serving/next round!
        peft_dir = work_dir / f"r{rd}_peft"
        tail.save_peft(peft_dir)
        print(f"  round {rd}: mean_reward={mean_r:.3f} | step0_rho={step0_rho:.4f} | kl_k3={last_kl:.4f} | {critic_note}")

    # Final post-round evaluation
    final_model = AutoModelForCausalLM.from_pretrained(str(model_dir)).to(device=device, dtype=torch.float32)
    assert peft_dir is not None
    final_model = PeftModel.from_pretrained(
        final_model, str(peft_dir), is_trainable=False, autocast_adapter_dtype=False
    )
    final_groups = _sample_rollout_groups(final_model, prompts, k_rollouts=6, seed=999, device=device)
    final_r = sum(float(r["reward"]) for g in final_groups for r in g["rollouts"]) / (len(final_groups) * 6)  # type: ignore[attr-defined]
    print(f"  post-R{rounds} eval mean_reward={final_r:.3f} | exported PEFT={peft_dir.name} (0 bytes critic overhead)")
    return peft_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Minimal online RL demo with catpt.rl and catpt.critic.")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps-per-round", type=int, default=6)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    device = torch.device(args.device)

    with tempfile.TemporaryDirectory(prefix="catpt_online_rl_") as tmp:
        root = Path(tmp)
        model_dir = _build_tiny_llama(root / "tiny_llama")
        _run_arm(
            arm_name="Critic-free Dr. GRPO + CISPO",
            use_critic=False,
            model_dir=model_dir,
            work_dir=root / "arm_nocritic",
            rounds=args.rounds,
            steps_per_round=args.steps_per_round,
            device=device,
        )
        _run_arm(
            arm_name="Cached-Trunk MultiHeadAttentionCritic + CISPO",
            use_critic=True,
            model_dir=model_dir,
            work_dir=root / "arm_critic",
            rounds=args.rounds,
            steps_per_round=args.steps_per_round,
            device=device,
        )


if __name__ == "__main__":
    main()
