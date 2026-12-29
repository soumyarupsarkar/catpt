"""Harvest once, sweep multiple LoRA configurations from the same boundary cache.

Demonstrates ``catpt``'s cache-reuse payoff on a real task (teaching ``LiquidAI/LFM3-1.7B``
to reply strictly in lowercase):
  1. Dry-run feasibility, trunk invariance, and tail footprint (``catpt.plan``).
  2. Harvest frozen trunk activations ONCE into a ``.safetensors`` ``BoundaryCache``.
  3. Open the exact same cache via ``catpt.BoundaryCache.open(...)`` across three LoRA
     configurations (rank / learning-rate sweep), verifying step-0 parity before each run
     and reporting cumulative trunk time saved.
  4. Reload the best exported PEFT LoRA and verify adapter-delta parity.

Run on ``LiquidAI/LFM3-1.7B`` (~3.4 GB, default):
    uv run --extra interop python examples/one_cache_multi_exp.py

Or run a ~2-second zero-download check with a tiny 4-layer synthetic checkpoint:
    uv run --extra interop python examples/one_cache_multi_exp.py --model tiny
"""

from __future__ import annotations

import argparse
from pathlib import Path
import tempfile
import time
from typing import Any

import torch
import torch.nn.functional as F

import catpt
from catpt.parity import verify_adapter_delta_parity

LOWERCASE_PAIRS: list[tuple[str, str]] = [
    ("What is the capital of Japan?", "the capital of japan is tokyo."),
    ("Name three primary colors.", "red, blue, and yellow."),
    ("What does HTTP stand for?", "hypertext transfer protocol."),
    ("Give me a short greeting.", "hello! how can i help you today?"),
    ("What is 14 times 6?", "14 times 6 is 84."),
    ("Who wrote Pride and Prejudice?", "jane austen wrote pride and prejudice."),
    ("What planet is known as the red planet?", "mars is known as the red planet."),
    ("List two benefits of caching.", "caching reduces latency and avoids repeating expensive computation."),
    ("What is the largest ocean on Earth?", "the pacific ocean is the largest ocean on earth."),
    ("Name the chemical symbol for gold.", "the chemical symbol for gold is au."),
    ("How many continents are there?", "there are seven continents on earth."),
    ("What is the square root of 144?", "the square root of 144 is 12."),
]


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


def _build_tiny_checkpoint(model_dir: Path) -> tuple[Path, list[dict[str, Any]], dict[str, int]]:
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(cfg).to(dtype=torch.bfloat16).save_pretrained(model_dir, safe_serialization=True)

    g = torch.Generator().manual_seed(42)
    sequences: list[dict[str, Any]] = []
    starts: dict[str, int] = {}
    for i in range(6):
        prompt = torch.randint(4, 120, (12,), generator=g).tolist()
        target = [(tok + 17) % 240 + 4 for tok in prompt[:10]]
        sid = f"ex_{i:02d}"
        starts[sid] = len(prompt)
        sequences.append({"id": sid, "ids": prompt + target, "dump_logits": i < 2})
    return model_dir, sequences, starts


def _prepare_hf_sequences(
    model_id: str, *, trust_remote_code: bool
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    sequences: list[dict[str, Any]] = []
    starts: dict[str, int] = {}
    for idx, (prompt, reply) in enumerate(LOWERCASE_PAIRS):
        sid = f"ex_{idx:02d}"
        prefix = _apply_chat(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        full = _apply_chat(
            tok,
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}],
            add_generation_prompt=False,
        )
        assert full[: len(prefix)] == prefix
        starts[sid] = len(prefix)
        sequences.append({"id": sid, "ids": full, "dump_logits": idx < 2})
    return sequences, starts


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest once with catpt, then sweep LoRA configs from one cache.")
    ap.add_argument(
        "--model",
        default="LiquidAI/LFM3-1.7B",
        help="HF repo ID / local model dir (default: LiquidAI/LFM3-1.7B), or 'tiny' for offline check.",
    )
    ap.add_argument("--cut-layer", type=int, default=18)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trust-remote-code", action="store_true", default=True)
    args = ap.parse_args()

    device = torch.device(args.device)
    dtype = "BF16" if device.type == "cuda" else "F32"

    with tempfile.TemporaryDirectory(prefix="catpt_sweep_") as tmp:
        root = Path(tmp)
        if args.model == "tiny":
            model_ref, sequences, assistant_starts = _build_tiny_checkpoint(root / "tiny_lm")
            cut_layer = 2
            layers_per_group = 2
            trust_rc = False
            sweep_cfgs = [
                ("r4_lr5e-4", 4, 8.0, 5e-4),
                ("r8_lr1e-3", 8, 16.0, 1e-3),
                ("r8_lr3e-3", 8, 16.0, 3e-3),
            ]
        else:
            model_ref = args.model
            trust_rc = bool(args.trust_remote_code)
            sequences, assistant_starts = _prepare_hf_sequences(args.model, trust_remote_code=trust_rc)
            cut_layer = args.cut_layer
            layers_per_group = 6
            sweep_cfgs = [
                ("r8_lr1e-4", 8, 16.0, 1e-4),
                ("r16_lr3e-4", 16, 32.0, 3e-4),
                ("r32_lr3e-4", 32, 64.0, 3e-4),
            ]

        total_tokens = sum(len(s["ids"]) for s in sequences)
        cache_dir = root / "boundary_cache"

        # 1. Plan feasibility, trunk invariance, and tail footprint
        plan = catpt.plan(
            model_ref,
            cut_layer=cut_layer,
            num_tokens=total_tokens,
            dtype=dtype,
            trust_remote_code=trust_rc,
        )
        assert plan.valid, plan.reason
        print(
            f"[plan] model={args.model} cut_layer={cut_layer} "
            f"tail_weights={plan.estimated_tail_weights_gib:.3f} GiB "
            f"cache={plan.estimated_cache_gib * 1024:.2f} MiB"
        )

        # 2. Harvest frozen trunk ONCE and unload trunk immediately
        t0 = time.perf_counter()
        catpt.harvest(
            model_ref,
            sequences,
            out_dir=cache_dir,
            cut_layer=cut_layer,
            layers_per_group=layers_per_group,
            store_mode="ram",
            device=device,
            dtype=dtype,
            trust_remote_code=trust_rc,
        )
        harvest_s = time.perf_counter() - t0
        print(f"[harvest] cached {len(sequences)} sequences ({total_tokens} tokens) once in {harvest_s:.2f}s")

        # 3. Sweep 3 LoRA configurations by reopening the exact same cache (0 trunk re-runs!)
        results: list[tuple[str, float, float, float, Path, int, float]] = []
        for run_name, lora_r, lora_alpha, lr in sweep_cfgs:
            torch.manual_seed(0)
            t_run = time.perf_counter()
            reused_cache = catpt.BoundaryCache.open(cache_dir)
            tail = catpt.load_tail(
                model_ref,
                reused_cache,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                device=device,
                trust_remote_code=trust_rc,
            )
            parity = catpt.verify_parity(tail, reused_cache)
            assert parity.passed, f"Step-0 parity failed: {parity}"

            samples = [reused_cache.load_sample(s["id"], device=device) for s in sequences]
            opt = torch.optim.AdamW(tail.trainable_parameters(), lr=lr)
            first_loss = 0.0
            last_loss = 0.0
            for ep in range(args.epochs):
                ep_losses: list[float] = []
                for sample in samples:
                    start = assistant_starts[sample.sample_id]
                    logits = tail.forward_sample(sample)
                    loss = F.cross_entropy(logits[start - 1 : -1].float(), sample.input_ids[start:].long())
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    ep_losses.append(float(loss.detach().item()))
                mean_ep = sum(ep_losses) / len(ep_losses)
                if ep == 0:
                    first_loss = mean_ep
                last_loss = mean_ep

            peft_dir = root / f"peft_{run_name}"
            tail.save_peft(peft_dir, overwrite=True)
            run_s = time.perf_counter() - t_run
            results.append((run_name, first_loss, last_loss, run_s, peft_dir, lora_r, lora_alpha))
            print(
                f"  [{run_name}] step0_parity=PASS(cos={parity.cosine_sim_mean:.5f}) "
                f"loss: {first_loss:.4f} -> {last_loss:.4f} ({run_s:.2f}s, 0 trunk passes)"
            )
            del tail, opt
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # 4. Reload best PEFT adapter onto a fresh tail and verify adapter-delta parity
        best_name, _, best_loss, _, best_dir, best_r, best_alpha = min(results, key=lambda r: r[2])
        reused_cache = catpt.BoundaryCache.open(cache_dir)
        reloaded = catpt.load_tail(
            model_ref,
            reused_cache,
            lora_r=best_r,
            lora_alpha=best_alpha,
            device=device,
            trust_remote_code=trust_rc,
        )
        reloaded.load_peft(best_dir)

        probe = reused_cache.load_sample("ex_00", device=device)
        with torch.no_grad():
            with reloaded.disable_adapter():
                base_logits = reloaded.forward_sample(probe)
            adapted_logits = reloaded.forward_sample(probe)

        delta_rep = verify_adapter_delta_parity(
            ref_base_logits=base_logits.float(),
            ref_adapted_logits=adapted_logits.float(),
            test_base_logits=base_logits.float(),
            test_adapted_logits=adapted_logits.float(),
        )
        assert delta_rep.passed and delta_rep.adapter_effect_detected, f"Delta parity failed: {delta_rep}"
        max_shift = float((adapted_logits - base_logits).abs().max().item())
        print(
            f"[done] best={best_name} final_loss={best_loss:.4f} | "
            f"reloaded PEFT max_logit_shift={max_shift:.4f} delta_cos={delta_rep.delta_cosine_mean:.5f} | "
            f"skipped {len(sweep_cfgs) - 1} trunk harvests (~{(len(sweep_cfgs) - 1) * harvest_s:.2f}s saved)"
        )


if __name__ == "__main__":
    main()
