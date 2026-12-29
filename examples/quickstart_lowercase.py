"""Follow-along catpt quickstart: teach LiquidAI/LFM3-1.7B to reply strictly in lowercase.

Demonstrates the full cached-activation tail workflow on a real modern model:
  1. Dry-run `catpt.plan()` for trunk invariance, tail weight size, and cache disk cost
  2. Stream frozen trunk layers 0..17 once via `catpt.harvest()` into a `.safetensors` cache
  3. Materialize ONLY tail layers 18..23 with BF16 LoRA via `catpt.load_tail()` and verify
     exact step-0 logit parity with `catpt.verify_parity()`
  4. Run assistant-only SFT directly on the cached activations (zero trunk passes)
  5. Export a standard PEFT LoRA via `tail.save_peft()` and compare before/after generation
     on held-out prompts using `peft.PeftModel.from_pretrained()`

Run with:
    uv run --extra interop python examples/quickstart_lowercase.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

import catpt

TRAIN_PAIRS: list[tuple[str, str]] = [
    ("What is the capital of Japan?", "the capital of japan is tokyo."),
    ("Explain photosynthesis in one sentence.", "photosynthesis is how plants turn sunlight, water, and carbon dioxide into glucose and oxygen."),
    ("Name three primary colors.", "red, blue, and yellow."),
    ("Why is the sky blue?", "molecules in the atmosphere scatter shorter blue wavelengths of sunlight more than red ones."),
    ("What does HTTP stand for?", "hypertext transfer protocol."),
    ("Give me a short greeting.", "hello! how can i help you today?"),
    ("What is 14 times 6?", "14 times 6 is 84."),
    ("Summarize what a compiler does.", "a compiler translates source code written in a programming language into machine code."),
    ("Who wrote Pride and Prejudice?", "jane austen wrote pride and prejudice."),
    ("What planet is known as the red planet?", "mars is known as the red planet."),
    ("List two benefits of caching.", "caching reduces latency and avoids repeating expensive computation."),
    ("Explain what a binary search does.", "binary search repeatedly halves a sorted list until it finds the target value."),
    ("What is the boiling point of water at sea level?", "water boils at 100 degrees celsius, or 212 degrees fahrenheit, at sea level."),
    ("Write a one-line Python function to square a number.", "def square(x): return x * x"),
    ("What is the largest ocean on Earth?", "the pacific ocean is the largest ocean on earth."),
    ("Why do leaves change color in autumn?", "as days shorten, chlorophyll breaks down and reveals yellow, orange, and red pigments."),
    ("What is the difference between RAM and NVMe storage?", "ram is fast volatile memory, while nvme is slower persistent storage."),
    ("Name the chemical symbol for gold.", "the chemical symbol for gold is au."),
    ("Give one tip for writing clear documentation.", "explain why a design choice matters before walking through the details."),
    ("What causes ocean tides?", "ocean tides are driven mainly by the gravitational pull of the moon and the sun."),
    ("How many continents are there?", "there are seven continents on earth."),
    ("What is an API?", "an api is a defined interface that lets two pieces of software communicate."),
    ("Describe gravity in one short sentence.", "gravity is the attractive force between objects that have mass."),
    ("What is the square root of 144?", "the square root of 144 is 12."),
]

EVAL_PROMPTS: list[str] = [
    "What is the capital of France?",
    "Explain why memory bandwidth matters for LLMs in one sentence.",
    "Name three programming languages.",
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


def _generate_reply(model: Any, tok: Any, prompt: str, device: torch.device) -> str:
    ids = _apply_chat(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
    inp = torch.tensor([ids], dtype=torch.long, device=device)
    with torch.no_grad():
        out = model.generate(
            inp,
            attention_mask=torch.ones_like(inp),
            max_new_tokens=48,
            do_sample=False,
            use_cache=False,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0, len(ids) :], skip_special_tokens=True).strip()


def main() -> None:
    ap = argparse.ArgumentParser(description="Teach a model to reply strictly in lowercase using catpt.")
    ap.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    ap.add_argument("--cut-layer", type=int, default=18, help="Train only layers cut_layer..L-1 (18..23 for LFM3-1.7B).")
    ap.add_argument("--out-dir", type=Path, default=Path("./catpt_lowercase_out"))
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--layers-per-group", type=int, default=6)
    ap.add_argument("--store-mode", choices=("ram", "disk"), default="ram")
    ap.add_argument("--gradient-checkpointing", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trust-remote-code", action="store_true", default=True)
    ap.add_argument("--skip-generate", action="store_true")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    dtype_str = "BF16" if dtype == torch.bfloat16 else "F32"

    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=args.trust_remote_code)

    # Build tokenized chat sequences and record where each assistant reply starts (assistant-only SFT)
    sequences: list[dict[str, Any]] = []
    assistant_starts: dict[str, int] = {}
    total_tokens = 0
    for idx, (prompt, reply) in enumerate(TRAIN_PAIRS):
        sid = f"ex_{idx:02d}"
        prefix_ids = _apply_chat(tok, [{"role": "user", "content": prompt}], add_generation_prompt=True)
        full_ids = _apply_chat(
            tok,
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}],
            add_generation_prompt=False,
        )
        assert full_ids[: len(prefix_ids)] == prefix_ids, f"Chat template prefix mismatch on {sid}"
        assistant_starts[sid] = len(prefix_ids)
        total_tokens += len(full_ids)
        sequences.append({"id": sid, "ids": full_ids, "dump_logits": idx < 2})

    # 1. Dry-run feasibility, trunk invariance, tail weight size, and cache disk cost
    plan = catpt.plan(
        args.model,
        cut_layer=args.cut_layer,
        num_tokens=total_tokens,
        dtype=dtype_str,
        trust_remote_code=args.trust_remote_code,
    )
    assert plan.valid, plan.reason
    print(
        f"[1/5 plan] {args.model} @ cut_layer={args.cut_layer}: "
        f"tail_layers={plan.extra['tail_layers']}, "
        f"tail_weights={plan.estimated_tail_weights_gib:.2f} GiB, "
        f"cache={plan.estimated_cache_gib * 1024:.2f} MiB ({total_tokens} tokens)"
    )

    # 2. Harvest frozen trunk layers 0..cut_layer-1 once (unloading each group between passes)
    cache_dir = args.out_dir / "boundary_cache"
    cache = catpt.harvest(
        args.model,
        sequences,
        cache_dir,
        cut_layer=args.cut_layer,
        layers_per_group=args.layers_per_group,
        store_mode=args.store_mode,
        device=device,
        dtype=dtype_str,
        overwrite=True,
        trust_remote_code=args.trust_remote_code,
    )
    print(f"[2/5 harvest] cached {len(sequences)} trajectories to {cache_dir}")

    # 3. Materialize ONLY tail layers + norm + lm_head, attach LoRA, verify exact step-0 parity
    tail = catpt.load_tail(
        args.model,
        cache,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        gradient_checkpointing=args.gradient_checkpointing,
        device=device,
        trust_remote_code=args.trust_remote_code,
    )
    parity = catpt.verify_parity(tail, cache)
    print(
        f"[3/5 parity] passed={parity.passed} top1={parity.top1_agreement:.3f} "
        f"cos={parity.cosine_sim_mean:.6f} mean_kl={parity.mean_kl_ref_to_test:.6f} "
        f"rel_l2={parity.rel_l2_diff:.6f}"
    )
    assert parity.passed, f"Step-0 parity failed: {parity.to_dict()}"

    # 4. Train assistant-only SFT directly on the cached activations (zero frozen-trunk forward passes)
    torch.manual_seed(0)
    tail.train()
    opt = torch.optim.AdamW(tail.trainable_parameters(), lr=args.lr, weight_decay=0.0)
    sample_ids = [s["id"] for s in sequences]
    for epoch in range(1, args.epochs + 1):
        losses: list[float] = []
        for sid in sample_ids:
            sample = cache.load_sample(sid, include_reference=False, device=device)
            start = assistant_starts[sid]
            logits = tail.forward_sample(sample)
            # Predict tokens [start .. T-1] from logits [start-1 .. T-2]
            pred = logits[start - 1 : -1].float()
            target = sample.input_ids[start:].long()
            loss = F.cross_entropy(pred, target)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        print(f"[4/5 train] epoch {epoch}/{args.epochs} mean_assistant_loss={sum(losses) / len(losses):.4f}")

    # 5. Export standard PEFT LoRA (and note that future sweeps reuse `cache_dir` with BoundaryCache.open)
    adapter_dir = tail.save_peft(
        args.out_dir / "lowercase_lora",
        base_model_name_or_path=args.model,
        overwrite=True,
    )
    print(f"[5/5 export] saved standard PEFT LoRA to {adapter_dir}")
    del tail, opt
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if args.skip_generate:
        return

    # Reload into the full unmodified model via standard PEFT and compare before vs. after on held-out prompts
    from peft import PeftModel

    base = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=dtype,
        trust_remote_code=args.trust_remote_code,
    ).to(device)
    base.eval()
    adapted = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    adapted.eval()

    print("\nHeld-out comparison (base vs. catpt tail LoRA):")
    for prompt in EVAL_PROMPTS:
        with adapted.disable_adapter():
            before = _generate_reply(adapted, tok, prompt, device)
        after = _generate_reply(adapted, tok, prompt, device)
        print(f"\nQ: {prompt}\n  before: {before}\n  after:  {after}")


if __name__ == "__main__":
    main()
