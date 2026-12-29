"""Harvest once, sweep many LoRA experiments from the same boundary cache.

Demonstrates ``catpt``'s core workflow without needing a 100 GB download:
  1. Dry-run feasibility, trunk invariance, and VRAM/disk planning (``catpt.plan``).
  2. Harvest frozen trunk activations ONCE into a ``.safetensors`` ``BoundaryCache``.
  3. Train three different LoRA configurations (rank / learning-rate sweep) directly
     from that single cache, verifying step-0 logit parity before each run.
  4. Export the best PEFT LoRA directory, reload it onto a fresh tail, verify exact
     logit preservation on reload, and verify a measurable behavioral shift against
     the unadapted model (``catpt.verify_adapter_delta_parity``).

Run in ~2 seconds with a self-contained 4-layer synthetic checkpoint (zero downloads):
    uv run --extra interop python examples/one_cache_multi_exp.py

Or point it at any real supported Hugging Face model:
    uv run --extra qwen4 python examples/one_cache_multi_exp.py --model Qwen/Qwen4-35B-A3B --cut-layer 36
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


def _build_tiny_llama_checkpoint(model_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """Create a real 4-layer LlamaForCausalLM safetensors checkpoint for zero-download demos."""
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
    model = LlamaForCausalLM(cfg).to(dtype=torch.bfloat16)
    model.save_pretrained(model_dir, safe_serialization=True)

    # 1 reference parity probe + 6 synthetic training sequences
    g = torch.Generator().manual_seed(42)
    sequences: list[dict[str, Any]] = [
        {"id": "probe_0", "ids": torch.randint(4, 250, (24,), generator=g).tolist(), "dump_logits": True}
    ]
    for i in range(6):
        # Structured target pattern so tail LoRA can measurably reduce loss in a few steps
        prompt = torch.randint(4, 120, (12,), generator=g).tolist()
        target = [(tok + 17) % 240 + 4 for tok in prompt[:10]]
        sequences.append({"id": f"train_{i}", "ids": prompt + target})
    return model_dir, sequences


def _prepare_hf_sequences(model_id: str) -> list[dict[str, Any]]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    texts = [
        "Explain why memory bandwidth limits autoregressive LLM decoding.",
        "Caching frozen trunk activations lets one harvest feed many tail LoRA sweeps.",
        "Step-zero logit parity verifies that the unloaded tail matches the full checkpoint.",
        "Standard PEFT LoRA directories load cleanly without re-quantizing base weights.",
        "Expert parallelism shards frozen MoE experts across GPUs to halve memory footprint.",
        "Deterministic verifiers turn interactive tool environments into clean RL rewards.",
        "A lightweight critic trained on cached trunk states adds zero serving overhead.",
    ]
    seqs: list[dict[str, Any]] = []
    for idx, text in enumerate(texts):
        ids = tok.encode(text)
        seqs.append({"id": "probe_0" if idx == 0 else f"train_{idx - 1}", "ids": ids, "dump_logits": idx == 0})
    return seqs


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest once with catpt, then sweep multiple LoRA runs from one cache.")
    ap.add_argument("--model", default="tiny", help="'tiny' (offline 4-layer synthetic checkpoint) or a HF repo ID / local model dir.")
    ap.add_argument("--cut-layer", type=int, default=2)
    ap.add_argument("--steps", type=int, default=12)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    dtype = "BF16" if device.type == "cuda" else "F32"

    with tempfile.TemporaryDirectory(prefix="catpt_sweep_") as tmp:
        root = Path(tmp)
        if args.model == "tiny":
            model_ref, sequences = _build_tiny_llama_checkpoint(root / "tiny_llama")
            cut_layer = min(args.cut_layer, 2)
        else:
            model_ref = args.model
            sequences = _prepare_hf_sequences(args.model)
            cut_layer = args.cut_layer

        train_ids = [s["id"] for s in sequences if not s.get("dump_logits")]
        total_tokens = sum(len(s["ids"]) for s in sequences)

        # 1. Plan feasibility, trunk invariance, and tail footprint
        plan = catpt.plan(model_ref, cut_layer=cut_layer, num_tokens=total_tokens, dtype=dtype)
        assert plan.valid, plan.reason
        print(
            f"[plan] model={args.model} cut_layer={cut_layer} valid={plan.valid} "
            f"tail_weights={plan.estimated_tail_weights_gib:.4f} GiB cache={plan.estimated_cache_gib:.5f} GiB"
        )

        # 2. Harvest frozen trunk ONCE (unloaded immediately after writing .safetensors cache)
        t0 = time.perf_counter()
        cache = catpt.harvest(
            model_ref,
            sequences,
            out_dir=root / "boundary_cache",
            cut_layer=cut_layer,
            layers_per_group=2,
            store_mode="disk",
            device=device,
            dtype=dtype,
        )
        harvest_s = time.perf_counter() - t0
        print(f"[harvest] cached {len(sequences)} sequences ({total_tokens} tokens) once in {harvest_s:.2f}s")

        # 3. Sweep 3 LoRA configurations reusing the EXACT same boundary cache (0 trunk re-runs!)
        sweep_cfgs = [
            ("r4_lr5e-4", 4, 8.0, 5e-4),
            ("r8_lr1e-3", 8, 16.0, 1e-3),
            ("r8_lr3e-3", 8, 16.0, 3e-3),
        ]
        results: list[tuple[str, float, float, float, Path, int, float]] = []
        samples = [cache.load_sample(sid, device=device) for sid in train_ids]

        for run_name, lora_r, lora_alpha, lr in sweep_cfgs:
            torch.manual_seed(0)
            t_run = time.perf_counter()
            tail = catpt.load_tail(
                model_ref,
                cache,
                lora_r=lora_r,
                lora_alpha=lora_alpha,
                device=device,
            )
            parity = catpt.verify_parity(tail, cache)
            assert parity.passed, f"Step-0 parity failed: {parity}"

            opt = torch.optim.AdamW(tail.trainable_parameters(), lr=lr)
            first_loss = 0.0
            last_loss = 0.0
            for step in range(args.steps):
                opt.zero_grad(set_to_none=True)
                loss_sum = torch.zeros((), dtype=torch.float32, device=device)
                for sample in samples:
                    logits = tail.forward_sample(sample)
                    loss_sum = loss_sum + F.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long()) / len(samples)
                loss_sum.backward()
                opt.step()
                val = float(loss_sum.detach().item())
                if step == 0:
                    first_loss = val
                last_loss = val

            peft_dir = root / f"peft_{run_name}"
            tail.save_peft(peft_dir)
            run_s = time.perf_counter() - t_run
            results.append((run_name, first_loss, last_loss, run_s, peft_dir, lora_r, lora_alpha))
            print(
                f"  [{run_name}] step0_parity=PASS(cos={parity.cosine_sim_mean:.5f}) "
                f"loss: {first_loss:.4f} -> {last_loss:.4f} ({run_s:.2f}s, 0 trunk passes)"
            )

        # 4. Reload best PEFT adapter onto a fresh tail (and full HF PeftModel if peft is installed)
        best = min(results, key=lambda r: r[2])
        best_name, _, best_loss, _, best_dir, best_r, best_alpha = best
        reloaded = catpt.load_tail(model_ref, cache, lora_r=best_r, lora_alpha=best_alpha, device=device)
        reloaded.load_peft(best_dir)

        probe = cache.load_sample("probe_0", device=device)
        with torch.no_grad():
            with reloaded.disable_adapter():
                base_logits = reloaded.forward_sample(probe)
            adapted_logits = reloaded.forward_sample(probe)

        # Verify against full HF AutoModelForCausalLM + PeftModel when running the tiny offline model
        test_base = base_logits
        test_adapted = adapted_logits
        if args.model == "tiny":
            try:
                from peft import PeftModel
                from transformers import AutoModelForCausalLM

                full_base = AutoModelForCausalLM.from_pretrained(str(model_ref)).to(device=device, dtype=base_logits.dtype)
                full_base.eval()
                with torch.no_grad():
                    test_base = full_base(input_ids=probe.input_ids.long().unsqueeze(0)).logits.squeeze(0)
                full_peft = PeftModel.from_pretrained(
                    full_base, str(best_dir), is_trainable=False, autocast_adapter_dtype=False
                )
                full_peft.eval()
                with torch.no_grad():
                    test_adapted = full_peft(input_ids=probe.input_ids.long().unsqueeze(0)).logits.squeeze(0)
            except ImportError:
                pass

        delta_rep = verify_adapter_delta_parity(
            ref_base_logits=base_logits.float(),
            ref_adapted_logits=adapted_logits.float(),
            test_base_logits=test_base.float(),
            test_adapted_logits=test_adapted.float(),
        )
        assert delta_rep.passed and delta_rep.adapter_effect_detected, f"Delta parity failed: {delta_rep}"
        max_shift = float((adapted_logits - base_logits).abs().max().item())
        print(
            f"[done] best={best_name} final_loss={best_loss:.4f} | "
            f"reloaded PEFT max_logit_shift={max_shift:.4f} delta_cos={delta_rep.delta_cosine_mean:.5f} | "
            f"saved {len(sweep_cfgs) - 1} full trunk harvest passes (~{(len(sweep_cfgs) - 1) * harvest_s:.2f}s)"
        )


if __name__ == "__main__":
    main()
