"""Multi-GPU / multi-node cluster example: HTTP boundary streaming + suffix LoRA training.

Rank 0 hosts the canonical `.safetensors` BoundaryCache over HTTP so worker nodes
need ZERO local cache disk (`0 GB` duplication) and training loads never fetch
reference `.logits.safetensors` probes. All ranks materialize ONLY the model suffix
and all-reduce only the tiny trainable LoRA gradients.

Launch on a 2-GPU node (or across nodes with `--nnodes=2 --master_addr=<head_ip>`):
    uv run torchrun --standalone --nproc_per_node=2 examples/cluster_ddp_http.py \\
        --model-dir Qwen/Qwen4-35B-A3B --cut-layer 32 --cache-dir ./boundary_cache

Run a self-contained 2-rank CPU smoke test (no checkpoint download required):
    uv run torchrun --standalone --nproc_per_node=2 examples/cluster_ddp_http.py --smoke-test
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist

import catpt
from catpt.cache import BoundaryCache


def _build_smoke_fixture(root: Path) -> tuple[Path, Path]:
    """Create a tiny real Llama checkpoint + harvested BoundaryCache on rank 0 for --smoke-test."""
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    ckpt = root / "tiny_llama"
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=False,
    )
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(str(ckpt))
    seqs = [
        {"id": "probe_0", "ids": [1, 7, 13, 19, 25, 31, 37], "dump_logits": True},
        {"id": "train_0", "ids": [1, 2, 4, 8, 16, 32, 64, 12]},
        {"id": "train_1", "ids": [1, 3, 6, 12, 24, 48, 96, 18]},
    ]
    cache_dir = root / "boundary_cache"
    catpt.harvest(ckpt, seqs, cache_dir, cut_layer=2, layers_per_group=1, device="cpu")
    return ckpt, cache_dir


def _allreduce_trainable_grads(params: list[torch.nn.Parameter], world_size: int) -> None:
    if world_size <= 1:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(float(world_size))


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed catpt suffix training with HTTP boundary streaming.")
    ap.add_argument("--model-dir", type=str, default=None, help="Local checkpoint directory or HF Hub repo ID.")
    ap.add_argument("--cut-layer", type=int, default=32)
    ap.add_argument("--cache-dir", type=Path, default=None, help="Pre-harvested BoundaryCache on rank 0.")
    ap.add_argument("--out-dir", type=Path, default=Path("./cluster_peft_out"))
    ap.add_argument("--cache-host", type=str, default="127.0.0.1", help="Bind/advertise IP for rank-0 HTTP cache.")
    ap.add_argument("--cache-port", type=int, default=0, help="Port for rank-0 HTTP cache (0 = ephemeral).")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=float, default=32.0)
    ap.add_argument("--smoke-test", action="store_true", help="Run a self-contained 2-rank CPU smoke test.")
    args = ap.parse_args()

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    use_cuda = (not args.smoke_test) and torch.cuda.is_available()
    device = torch.device(f"cuda:{local_rank}" if use_cuda else "cpu")

    if world_size > 1:
        if use_cuda:
            torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl" if use_cuda else "gloo")

    tmp_ctx = tempfile.TemporaryDirectory(prefix="catpt_cluster_smoke_") if (args.smoke_test and rank == 0) else contextlib.nullcontext()
    try:
        with tmp_ctx as td:
            if args.smoke_test:
                shared = [None, None, None]
                if rank == 0:
                    assert td is not None
                    root = Path(td)
                    ckpt, cdir = _build_smoke_fixture(root)
                    shared = [str(ckpt), str(cdir), str(root / "peft_out")]
                if world_size > 1:
                    dist.broadcast_object_list(shared, src=0)
                model_dir = str(shared[0])
                cache_dir = Path(str(shared[1]))
                out_dir = Path(str(shared[2]))
                lora_r, lora_alpha = 4, 8.0
            else:
                if not args.model_dir or args.cache_dir is None:
                    raise SystemExit("Pass --model-dir and --cache-dir (or --smoke-test).")
                model_dir = args.model_dir
                cache_dir = args.cache_dir
                out_dir = args.out_dir
                lora_r, lora_alpha = args.lora_r, args.lora_alpha

            # Rank 0 serves the local BoundaryCache over HTTP; worker nodes stream read-only (0 GB extra disk).
            http_ctx = (
                BoundaryCache(cache_dir).serve_http(host=args.cache_host, port=args.cache_port)
                if rank == 0
                else contextlib.nullcontext()
            )
            with http_ctx as served_url:
                url_box = [served_url if rank == 0 else None]
                if world_size > 1:
                    dist.broadcast_object_list(url_box, src=0)
                cache_url = str(url_box[0])

                # Rank 0 reads local disk; remote/worker ranks stream over HTTP.
                cache = BoundaryCache(cache_dir) if rank == 0 else BoundaryCache(cache_url)
                cache.verify_manifest()

                # Load ONLY suffix layers on every rank.
                # For DeepSeek-V4.1 All-to-All Expert Parallelism (`ep_dp`), also pass:
                #   ep_size=world_size, ep_rank=rank, ep_group=dist.group.WORLD
                torch.manual_seed(42)  # identical initial LoRA weights across ranks
                tail = catpt.load_tail(model_dir, cache, lora_r=lora_r, lora_alpha=lora_alpha, device=device)

                if rank == 0:
                    parity = catpt.verify_parity(tail, cache)
                    assert parity.passed, f"Step-0 parity failed: {parity.to_dict()}"
                    print(f"[rank 0] Step-0 parity passed (top1={parity.top1_agreement:.0%}) | streaming cache at {cache_url}")
                if world_size > 1:
                    dist.barrier()

                # Shard training samples across ranks (never fetching reference .logits.safetensors).
                train_ids = [str(s["id"]) for s in cache.list_samples() if not s.get("has_reference_logits")]
                if not train_ids:
                    train_ids = [str(s["id"]) for s in cache.list_samples()]
                my_ids = train_ids[rank::world_size] or [train_ids[rank % len(train_ids)]]

                params = tail.trainable_parameters()
                opt = torch.optim.AdamW(params, lr=1e-4)
                opt.zero_grad(set_to_none=True)

                total_loss = 0.0
                for sid in my_ids:
                    sample = cache.load_sample(sid, include_reference=False, device=device)
                    logits = tail.forward_sample(sample)
                    loss = torch.nn.functional.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
                    (loss / len(my_ids)).backward()
                    total_loss += float(loss.item())

                # Sync only trainable LoRA gradients across ranks (not frozen trunk weights).
                _allreduce_trainable_grads(params, world_size)
                opt.step()

                if world_size > 1:
                    dist.barrier()
                if rank == 0:
                    peft_dir = tail.save_peft(out_dir, overwrite=True)
                    print(
                        f"[rank 0] Synced 1 step across {world_size} rank(s) "
                        f"(rank-0 loss={total_loss / len(my_ids):.4f}) -> {peft_dir}"
                    )
                if world_size > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
