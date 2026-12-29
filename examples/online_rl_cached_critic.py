"""Multi-turn online RL comparing critic-free Dr. GRPO vs. a cached-trunk attention critic.

Runs two matched online RL arms from identical step-0 weights on a deterministic
verifiable-reward 2-turn task:
  1. Critic-free ``Dr. GRPO + CISPO`` (``catpt.rl``).
  2. Cached-trunk ``MultiHeadAttentionCritic`` (``catpt.critic``) fit directly on
     ``BoundaryCache`` prefix activations ``h[:resp_start]`` via cluster cross-fitting
     (``make_cluster_folds`` + ``build_critic_turn_advantages(mode="baseline_only")``),
     using zero extra LLM forward passes and discarded before PEFT export.

Default mode runs a real 2-turn format-constraint task on ``LiquidAI/LFM3-1.7B``
(``cut_layer=18``): answer short factual questions strictly in lowercase, with no trailing
period, in at most 8 words, receiving deterministic verifier feedback between Turn 0 and
Turn 1. Pass ``--model tiny`` for a ~2-second zero-download check on a 4-layer model.

Run with:
    uv run --extra interop python examples/online_rl_cached_critic.py
    uv run --extra interop python examples/online_rl_cached_critic.py --model tiny
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
from typing import Any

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

# ---------------------------------------------------------------------------
# Real-model 2-turn verifiable task (strict lowercase, no trailing period, <= 8 words)
# ---------------------------------------------------------------------------

REAL_RL_PROMPTS: list[tuple[str, str]] = [
    ("geo_0", "What is the capital of Japan?"),
    ("geo_1", "What is the largest ocean on Earth?"),
    ("sci_0", "What planet is known as the red planet?"),
    ("sci_1", "What is the chemical symbol for gold?"),
    ("tech_0", "What does HTTP stand for?"),
    ("tech_1", "What is an API?"),
    ("math_0", "What is 14 times 6?"),
    ("math_1", "What is the square root of 144?"),
    ("lit_0", "Who wrote Pride and Prejudice?"),
]

SYSTEM_RULE = (
    "Answer briefly. Follow all formatting rules strictly: "
    "use only lowercase letters, do not end with a period, and use at most 8 words."
)


def _grade_format_reply(text: str) -> tuple[float, list[str]]:
    clean = text.strip()
    issues: list[str] = []
    if not clean:
        return 0.0, ["empty"]
    if any(ch.isupper() for ch in clean):
        issues.append("uppercase")
    if clean.endswith("."):
        issues.append("trailing_period")
    if len(clean.split()) > 8:
        issues.append("too_long")
    return (1.0 if not issues else 0.0), issues


def _apply_chat(tok: Any, messages: list[dict[str, str]], *, add_generation_prompt: bool) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
        "return_dict": False,
    }
    try:
        out = tok.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        out = tok.apply_chat_template(messages, **kwargs)
    if hasattr(out, "input_ids"):
        out = out["input_ids"]
    return [int(x) for x in out]


def _sample_real_rollout_groups(
    model: Any,
    tok: Any,
    *,
    k_rollouts: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []
    model.eval()
    for p_idx, (cluster, question) in enumerate(REAL_RL_PROMPTS):
        rollouts: list[dict[str, Any]] = []
        for r_idx in range(k_rollouts):
            torch.manual_seed(seed + p_idx * 100 + r_idx)
            msgs: list[dict[str, str]] = [
                {"role": "system", "content": SYSTEM_RULE},
                {"role": "user", "content": question},
            ]
            # Turn 0
            p0_ids = _apply_chat(tok, msgs, add_generation_prompt=True)
            inp0 = torch.tensor([p0_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                out0 = model.generate(
                    inp0,
                    attention_mask=torch.ones_like(inp0),
                    max_new_tokens=20,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    use_cache=False,
                    pad_token_id=tok.eos_token_id,
                )
            gen0_ids = [int(x) for x in out0[0, len(p0_ids) :].tolist()]
            reply0 = tok.decode(gen0_ids, skip_special_tokens=True).strip()
            _, issues0 = _grade_format_reply(reply0)
            fb = (
                "Verifier: format ok. Repeat the concise final answer."
                if not issues0
                else f"Verifier: failed ({', '.join(issues0)}). Fix and reply again."
            )

            # Turn 1
            msgs_t1 = msgs + [
                {"role": "assistant", "content": reply0},
                {"role": "user", "content": fb},
            ]
            p1_ids = _apply_chat(tok, msgs_t1, add_generation_prompt=True)
            inp1 = torch.tensor([p1_ids], dtype=torch.long, device=device)
            with torch.no_grad():
                out1 = model.generate(
                    inp1,
                    attention_mask=torch.ones_like(inp1),
                    max_new_tokens=20,
                    do_sample=True,
                    temperature=1.0,
                    top_p=0.95,
                    use_cache=False,
                    pad_token_id=tok.eos_token_id,
                )
            gen1_ids = [int(x) for x in out1[0, len(p1_ids) :].tolist()]
            reply1 = tok.decode(gen1_ids, skip_special_tokens=True).strip()
            reward, _ = _grade_format_reply(reply1)

            # Full 2-turn trajectory with exact assistant token spans
            after_t0_ids = _apply_chat(
                tok, msgs + [{"role": "assistant", "content": reply0}], add_generation_prompt=False
            )
            full_ids = p1_ids + gen1_ids
            t0_start = len(p0_ids)
            t0_end = min(len(after_t0_ids), len(p1_ids))
            t1_start = len(p1_ids)
            t1_end = len(full_ids)
            spans: list[tuple[int, int]] = []
            if t0_end > t0_start:
                spans.append((t0_start, t0_end))
            if t1_end > t1_start:
                spans.append((t1_start, t1_end))

            rollouts.append(
                {
                    "sample_id": f"p{p_idx}_r{r_idx}",
                    "ids": full_ids,
                    "spans": spans,
                    "reward": reward,
                    "reply1": reply1,
                }
            )
        groups.append({"prompt_id": f"p{p_idx}", "cluster": cluster.split("_")[0], "rollouts": rollouts})
    return groups


# ---------------------------------------------------------------------------
# Fast offline 4-layer synthetic mode (--model tiny)
# ---------------------------------------------------------------------------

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


def _build_tiny_prompts(n_prompts: int = 12) -> list[dict[str, Any]]:
    prompts: list[dict[str, Any]] = []
    for i in range(n_prompts):
        is_blocked = (i % 2) == 1
        obs_tok = TOK_OBS_BLOCKED if is_blocked else TOK_OBS_SAFE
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


def _sample_tiny_rollout_groups(
    model: torch.nn.Module,
    prompts: list[dict[str, Any]],
    *,
    k_rollouts: int,
    seed: int,
    device: torch.device,
) -> list[dict[str, Any]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    action_idx = torch.tensor(ACTION_TOKENS, dtype=torch.long, device=device)
    groups: list[dict[str, Any]] = []
    model.eval()
    with torch.no_grad():
        for p in prompts:
            prefix = list(p["prefix"])
            want_t1 = int(p["want_turn1"])
            rollouts: list[dict[str, Any]] = []
            for r_idx in range(k_rollouts):
                ids_t0 = torch.tensor([prefix], dtype=torch.long, device=device)
                p0 = F.softmax(model(input_ids=ids_t0).logits[0, -1, action_idx].float(), dim=-1).cpu()
                a0 = ACTION_TOKENS[int(torch.multinomial(p0, 1, generator=g).item())]
                mid = prefix + [a0, 90 if a0 == TOK_ACT_INSPECT else 91, prefix[4]]
                t0_span = (len(prefix), len(prefix) + 1)

                ids_t1 = torch.tensor([mid], dtype=torch.long, device=device)
                p1 = F.softmax(model(input_ids=ids_t1).logits[0, -1, action_idx].float(), dim=-1).cpu()
                a1 = ACTION_TOKENS[int(torch.multinomial(p1, 1, generator=g).item())]
                full_ids = mid + [a1]
                t1_span = (len(mid), len(mid) + 1)

                rollouts.append(
                    {
                        "sample_id": f"{p['prompt_id']}_r{r_idx}",
                        "ids": full_ids,
                        "spans": [t0_span, t1_span],
                        "reward": 1.0 if a1 == want_t1 else 0.0,
                    }
                )
            groups.append({"prompt_id": p["prompt_id"], "cluster": p["cluster"], "rollouts": rollouts})
    return groups


# ---------------------------------------------------------------------------
# Shared cached-trunk OOF critic fitting & online RL arm runner
# ---------------------------------------------------------------------------

def _fit_oof_cached_critic(
    cache: catpt.BoundaryCache,
    groups: list[dict[str, Any]],
    *,
    d_model: int,
    device: torch.device,
    seed: int,
) -> tuple[dict[str, list[float]], float, float, float]:
    """Fit a 3-fold cluster OOF MultiHeadAttentionCritic directly on cached h_cut prefixes."""
    records: list[dict[str, Any]] = []
    h_map: dict[str, torch.Tensor] = {}
    for g in groups:
        for r in g["rollouts"]:
            sid = str(r["sample_id"])
            sample = cache.load_sample(sid, device=device)
            h_map[sid] = sample.tensors["hidden_states"].float()
            for t_idx, (rs, re_idx) in enumerate(r["spans"]):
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
    head_dim = 16 if d_model >= 512 else 8

    for fold in range(3):
        tr = [i for i, r in enumerate(records) if fold_of[str(r["cluster"])] != fold]
        va = [i for i, r in enumerate(records) if fold_of[str(r["cluster"])] == fold]
        torch.manual_seed(seed + fold)
        critic = MultiHeadAttentionCritic(d_model=d_model, num_heads=4, head_dim=head_dim, dropout=0.1).to(device)
        opt = torch.optim.AdamW(critic.parameters(), lr=3e-3, weight_decay=1e-2)
        critic.train()
        for _ in range(12):
            opt.zero_grad(set_to_none=True)
            loss = torch.zeros((), device=device)
            for idx in tr:
                rec = records[idx]
                t_i = float(rec["t_idx"])
                bf = torch.tensor([t_i / 2.0, (1.0 - t_i) / 2.0], device=device)
                h_pre = h_map[str(rec["sid"])][: int(rec["resp_start"])]
                pred = critic.forward_turn(
                    h_pre, resp_start=int(rec["resp_start"]), resp_end=int(rec["resp_start"]), budget_feats=bf
                )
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
                pred = critic.forward_turn(
                    h_pre, resp_start=int(rec["resp_start"]), resp_end=int(rec["resp_start"]), budget_feats=bf
                )
                oof_v[idx] = float(torch.sigmoid(pred["v_logit"]).item())

    auroc = binary_auroc(ys, oof_v)
    brier = float(brier_and_ece(ys, oof_v)["brier"])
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
    model_ref: str | Path,
    is_tiny: bool,
    cut_layer: int,
    work_dir: Path,
    rounds: int,
    steps_per_round: int,
    k_rollouts: int,
    device: torch.device,
    trust_remote_code: bool,
) -> Path:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = None if is_tiny else AutoTokenizer.from_pretrained(str(model_ref), trust_remote_code=trust_remote_code)
    tiny_prompts = _build_tiny_prompts(n_prompts=12) if is_tiny else []
    torch_dtype = torch.float32 if (is_tiny or device.type != "cuda") else torch.bfloat16
    dtype_str = "F32" if torch_dtype == torch.float32 else "BF16"
    lr = 4e-3 if is_tiny else 2e-4
    lora_r = 8 if is_tiny else 16
    lora_alpha = 16.0 if is_tiny else 32.0
    layers_per_group = 2 if is_tiny else 6

    peft_dir: Path | None = None
    print(f"\n=== Arm: {arm_name} (use_critic={use_critic}) ===")

    for rd in range(1, rounds + 1):
        # 1. Sample on-policy 2-turn rollouts from the live full model (+ previous round's PEFT LoRA)
        full_model = AutoModelForCausalLM.from_pretrained(
            str(model_ref), dtype=torch_dtype, trust_remote_code=trust_remote_code
        ).to(device=device)
        if peft_dir is not None:
            full_model = PeftModel.from_pretrained(
                full_model, str(peft_dir), is_trainable=False, autocast_adapter_dtype=False
            )
        if is_tiny:
            groups = _sample_tiny_rollout_groups(full_model, tiny_prompts, k_rollouts=k_rollouts, seed=100 + rd, device=device)
        else:
            groups = _sample_real_rollout_groups(full_model, tok, k_rollouts=k_rollouts, seed=100 + rd, device=device)
        d_model = int(full_model.config.hidden_size)
        del full_model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        all_rewards = [float(r["reward"]) for g in groups for r in g["rollouts"]]
        mean_r = sum(all_rewards) / len(all_rewards)

        # 2. Harvest frozen trunk activations h_cut ONCE for this round's trajectories, then unload trunk
        seqs = [
            {"id": str(r["sample_id"]), "ids": list(r["ids"]), "dump_logits": (i == 0 and j == 0)}
            for i, g in enumerate(groups)
            for j, r in enumerate(g["rollouts"])
        ]
        cache = catpt.harvest(
            model_ref,
            seqs,
            out_dir=work_dir / f"r{rd}_cache",
            cut_layer=cut_layer,
            layers_per_group=layers_per_group,
            store_mode="ram",
            device=device,
            dtype=dtype_str,
            overwrite=True,
            trust_remote_code=trust_remote_code,
        )

        # 3. Compute per-turn advantages (either critic-free Dr. GRPO or OOF cached-trunk critic)
        critic_note = "critic=none"
        adv_by_sid: dict[str, list[float]] = {}
        if use_critic:
            v_by_sid, auroc, brier, const_brier = _fit_oof_cached_critic(
                cache, groups, d_model=d_model, device=device, seed=200 + rd
            )
            mse_red = 100.0 * (1.0 - brier / max(1e-8, const_brier))
            critic_note = f"critic_oof(AUROC={auroc:.3f}, Brier_drop={mse_red:+.1f}%)"
            for g in groups:
                rs = [float(r["reward"]) for r in g["rollouts"]]
                vs = [v_by_sid[str(r["sample_id"])] for r in g["rollouts"]]
                t_advs = build_critic_turn_advantages(group_rewards=rs, turn_v_oof=vs, mode="baseline_only")
                for r, ta in zip(g["rollouts"], t_advs):
                    adv_by_sid[str(r["sample_id"])] = ta
        else:
            for g in groups:
                rs = [float(r["reward"]) for r in g["rollouts"]]
                advs = compute_group_advantages(rs, mode="dr_grpo")
                for r, a in zip(g["rollouts"], advs):
                    adv_by_sid[str(r["sample_id"])] = [float(a)] * len(r["spans"])

        # 4. Load ONLY tail layers, precompute round-start logprobs, optimize CISPO
        tail = catpt.load_tail(
            model_ref,
            cache,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            device=device,
            trust_remote_code=trust_remote_code,
        )
        if peft_dir is not None:
            tail.load_peft(peft_dir)
        else:
            assert catpt.verify_parity(tail, cache).passed

        cached_samples = {s["id"]: cache.load_sample(s["id"], device=device) for s in seqs}
        old_lps: dict[str, list[torch.Tensor]] = {}
        with torch.no_grad():
            for g in groups:
                for r in g["rollouts"]:
                    sid = str(r["sample_id"])
                    sample = cached_samples[sid]
                    logits = tail.forward_sample(sample)
                    old_lps[sid] = [
                        assistant_span_token_logprobs(logits, sample.input_ids, [span]).detach()
                        for span in r["spans"]
                    ]

        opt = torch.optim.AdamW(tail.trainable_parameters(), lr=lr)
        step0_rho = 1.0
        last_kl = 0.0
        for step in range(steps_per_round):
            opt.zero_grad(set_to_none=True)
            active_items: list[tuple[str, int, tuple[int, int], float]] = []
            for g in groups:
                for r in g["rollouts"]:
                    sid = str(r["sample_id"])
                    for t_idx, span in enumerate(r["spans"]):
                        adv = adv_by_sid[sid][t_idx]
                        if abs(adv) >= 1e-8:
                            active_items.append((sid, t_idx, span, adv))
            if not active_items:
                break
            for idx_item, (sid, t_idx, span, adv) in enumerate(active_items):
                sample = cached_samples[sid]
                logits = tail.forward_sample(sample)
                pi_lp = assistant_span_token_logprobs(logits, sample.input_ids, [span])
                old_lp = old_lps[sid][t_idx]
                l_t, m = clipped_pg_kl_loss(
                    pi_lp, old_lp, old_lp, advantage=adv, clip_mode="cispo", kl_coef=0.04
                )
                if step == 0 and idx_item == 0:
                    step0_rho = m["mean_ratio"]
                last_kl = m["kl_k3"]
                (l_t / len(active_items)).backward()
            opt.step()

        peft_dir = work_dir / f"r{rd}_peft"
        tail.save_peft(peft_dir, overwrite=True)
        print(f"  round {rd}: mean_reward={mean_r:.3f} | step0_rho={step0_rho:.4f} | kl_k3={last_kl:.4f} | {critic_note}")
        del tail, opt, cached_samples
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Final post-round evaluation
    final_model = AutoModelForCausalLM.from_pretrained(
        str(model_ref), dtype=torch_dtype, trust_remote_code=trust_remote_code
    ).to(device=device)
    assert peft_dir is not None
    final_model = PeftModel.from_pretrained(
        final_model, str(peft_dir), is_trainable=False, autocast_adapter_dtype=False
    )
    if is_tiny:
        final_groups = _sample_tiny_rollout_groups(final_model, tiny_prompts, k_rollouts=k_rollouts, seed=999, device=device)
    else:
        final_groups = _sample_real_rollout_groups(final_model, tok, k_rollouts=k_rollouts, seed=999, device=device)
    final_rs = [float(r["reward"]) for g in final_groups for r in g["rollouts"]]
    final_r = sum(final_rs) / len(final_rs)
    print(f"  post-R{rounds} eval mean_reward={final_r:.3f} | exported PEFT={peft_dir.name} (0 bytes critic overhead)")
    del final_model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return peft_dir


def main() -> None:
    ap = argparse.ArgumentParser(description="Multi-turn online RL comparing Dr. GRPO vs. cached-trunk critic.")
    ap.add_argument(
        "--model",
        default="LiquidAI/LFM3-1.7B",
        help="HF repo ID / local dir (default: LiquidAI/LFM3-1.7B), or 'tiny' for a ~2s offline check.",
    )
    ap.add_argument("--cut-layer", type=int, default=18)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--steps-per-round", type=int, default=4)
    ap.add_argument("--k-rollouts", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trust-remote-code", action="store_true", default=True)
    args = ap.parse_args()
    device = torch.device(args.device)

    with tempfile.TemporaryDirectory(prefix="catpt_online_rl_") as tmp:
        root = Path(tmp)
        is_tiny = args.model == "tiny"
        if is_tiny:
            model_ref: str | Path = _build_tiny_llama(root / "tiny_llama")
            cut_layer = 2
            trust_rc = False
        else:
            model_ref = args.model
            cut_layer = args.cut_layer
            trust_rc = bool(args.trust_remote_code)

        _run_arm(
            arm_name="Critic-free Dr. GRPO + CISPO",
            use_critic=False,
            model_ref=model_ref,
            is_tiny=is_tiny,
            cut_layer=cut_layer,
            work_dir=root / "arm_nocritic",
            rounds=args.rounds,
            steps_per_round=args.steps_per_round,
            k_rollouts=args.k_rollouts,
            device=device,
            trust_remote_code=trust_rc,
        )
        _run_arm(
            arm_name="Cached-Trunk MultiHeadAttentionCritic + CISPO",
            use_critic=True,
            model_ref=model_ref,
            is_tiny=is_tiny,
            cut_layer=cut_layer,
            work_dir=root / "arm_critic",
            rounds=args.rounds,
            steps_per_round=args.steps_per_round,
            k_rollouts=args.k_rollouts,
            device=device,
            trust_remote_code=trust_rc,
        )


if __name__ == "__main__":
    main()
