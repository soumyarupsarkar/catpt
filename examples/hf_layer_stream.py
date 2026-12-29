"""Minimal catpt example: 2-slot layer-streamed harvesting + tail LoRA training on a Hugging Face model.

Run with a local checkpoint directory or Hugging Face Hub repo ID:
    uv run --extra qwen4 python examples/hf_layer_stream.py --model-dir Qwen/Qwen4-35B-A3B --cut-layer 36
"""

from __future__ import annotations

import argparse
from pathlib import Path
import torch

import catpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Harvest & fine-tune a supported Hugging Face tail with catpt.")
    ap.add_argument(
        "--model-dir",
        type=str,
        required=True,
        help="Local checkpoint directory or Hugging Face Hub repo ID (e.g. Qwen/Qwen4-35B-A3B).",
    )
    ap.add_argument("--cut-layer", type=int, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("./catpt_demo_out"))
    ap.add_argument("--layers-per-group", type=int, default=4)
    ap.add_argument("--store-mode", choices=("ram", "disk"), default="ram")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--trust-remote-code", action="store_true")
    args = ap.parse_args()

    # 1. Dry-run feasibility, prefix-invariance, VRAM, and disk estimate (zero GPU allocation)
    plan = catpt.plan(
        args.model_dir,
        cut_layer=args.cut_layer,
        num_tokens=512,
        trust_remote_code=args.trust_remote_code,
    )
    if not plan.valid:
        raise SystemExit(f"Invalid cut_layer={args.cut_layer}: {plan.reason} (valid: {plan.valid_cut_layers})")
    print("Plan:", plan.to_dict())

    # 2. Stream frozen trunk layers 0..cut_layer-1 in bounded groups (unloading each group between passes)
    sequences = [
        {"id": "probe_0", "ids": [1, 15, 29, 42, 7, 13, 21, 9], "dump_logits": True},
        {"id": "train_0", "ids": [1, 12, 34, 56, 78, 90, 11, 22]},
    ]
    cache = catpt.harvest(
        args.model_dir,
        sequences,
        args.out_dir / "boundary_cache",
        cut_layer=args.cut_layer,
        layers_per_group=args.layers_per_group,
        store_mode=args.store_mode,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )

    # 3. Materialize ONLY suffix layers [cut_layer..L-1] + norm + lm_head, attach BF16 LoRA, verify step-0 parity
    tail = catpt.load_tail(
        args.model_dir,
        cache,
        lora_r=16,
        lora_alpha=32.0,
        device=args.device,
        trust_remote_code=args.trust_remote_code,
    )
    parity = catpt.verify_parity(tail, cache)
    print("Step-0 parity:", parity.to_dict())
    assert parity.passed

    # 4. Run one example optimization step on cached activations and export a standard PEFT LoRA directory
    opt = torch.optim.AdamW(tail.trainable_parameters(), lr=1e-4)
    sample = cache.load_sample("train_0", include_reference=False, device=args.device)
    logits = tail.forward_sample(sample)
    targets = sample.input_ids[1:].long()
    loss = torch.nn.functional.cross_entropy(logits[:-1].float(), targets)
    loss.backward()
    opt.step()

    adapter_dir = tail.save_peft(args.out_dir / "peft_adapter", overwrite=True)
    print(f"Exported standard PEFT LoRA adapter to {adapter_dir} (loss={loss.item():.4f})")


if __name__ == "__main__":
    main()
