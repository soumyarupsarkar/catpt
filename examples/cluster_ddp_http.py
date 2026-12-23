"""Multi-GPU / multi-node DP cluster example: HTTP boundary streaming + suffix LoRA training.

Rank 0 hosts the canonical `.safetensors` BoundaryCache over HTTP so worker nodes
need ZERO local cache disk (`0 GB` duplication) and training loads never fetch
reference `.logits.safetensors` probes. All ranks materialize ONLY the model suffix
and all-reduce only the tiny trainable LoRA gradients with exact global sample
weighting (even when the sample count is not divisible by world_size).

Single-node (2 GPUs):
    uv run --extra qwen4 torchrun --standalone --nproc_per_node=2 examples/cluster_ddp_http.py \\
        --model-dir Qwen/Qwen4-35B-A3B --cut-layer 32 --cache-dir ./boundary_cache

Multi-node (2 nodes x 1 GPU, replacing <HEAD_IP> with rank-0's routable IP):
    # Head node (node_rank=0):
    uv run --extra qwen4 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=0 \\
        --rdzv_backend=c10d --rdzv_endpoint=<HEAD_IP>:29500 \\
        examples/cluster_ddp_http.py --model-dir Qwen/Qwen4-35B-A3B --cut-layer 32 \\
        --cache-dir ./boundary_cache --cache-bind-host 0.0.0.0 --cache-advertise-host <HEAD_IP>

    # Worker node (node_rank=1; needs NO local --cache-dir):
    uv run --extra qwen4 torchrun --nnodes=2 --nproc_per_node=1 --node_rank=1 \\
        --rdzv_backend=c10d --rdzv_endpoint=<HEAD_IP>:29500 \\
        examples/cluster_ddp_http.py --model-dir Qwen/Qwen4-35B-A3B --cut-layer 32

Self-contained 2-rank CPU smoke test (no checkpoint download required):
    uv run --extra hf torchrun --standalone --nproc_per_node=2 examples/cluster_ddp_http.py --smoke-test

Note: This example demonstrates Data Parallelism (DP). Expert Parallelism (`ep_dp`,
such as `DeepSeekV41Tail` across 2x DGX Spark) runs collectives inside every forward
pass, so all ranks must participate in parity and synchronized equal-length forward
schedules — see `docs/CASE_STUDY_DEEPSEEK.md` and `tests/test_catpt.py`.
"""

from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import tempfile
from urllib.parse import urlparse, urlunparse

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
        {"id": "train_2", "ids": [1, 5, 10, 20, 40, 80, 15, 30]},
    ]
    cache_dir = root / "boundary_cache"
    catpt.harvest(ckpt, seqs, cache_dir, cut_layer=2, layers_per_group=1, device="cpu")
    return ckpt, cache_dir


def _allreduce_sum_trainable_grads(params: list[torch.nn.Parameter], world_size: int) -> None:
    if world_size <= 1:
        return
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)


def _rewrite_url_host(url: str, advertise_host: str) -> str:
    parsed = urlparse(url)
    host = f"[{advertise_host}]" if ":" in advertise_host and not advertise_host.startswith("[") else advertise_host
    netloc = f"{host}:{parsed.port}" if parsed.port is not None else host
    return urlunparse(parsed._replace(netloc=netloc))


def main() -> None:
    ap = argparse.ArgumentParser(description="Distributed DP catpt suffix training with HTTP boundary streaming.")
    ap.add_argument("--model-dir", type=str, default=None, help="Local checkpoint directory or HF Hub repo ID.")
    ap.add_argument("--cut-layer", type=int, default=32)
    ap.add_argument("--cache-dir", type=Path, default=None, help="Pre-harvested BoundaryCache on rank 0.")
    ap.add_argument("--out-dir", type=Path, default=Path("./cluster_peft_out"))
    ap.add_argument("--cache-bind-host", type=str, default="127.0.0.1", help="Bind address for rank-0 HTTP cache.")
    ap.add_argument(
        "--cache-advertise-host",
        type=str,
        default=None,
        help="Routable IP/hostname workers use to reach rank-0 HTTP cache (required when binding 0.0.0.0).",
    )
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

    tmp_ctx = (
        tempfile.TemporaryDirectory(prefix="catpt_cluster_smoke_")
        if (args.smoke_test and rank == 0)
        else contextlib.nullcontext()
    )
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
                expected_cut = 2
                lora_r, lora_alpha = 4, 8.0
                bind_host, advertise_host = "127.0.0.1", "127.0.0.1"
            else:
                if not args.model_dir:
                    raise SystemExit("Pass --model-dir (or --smoke-test).")
                if rank == 0 and args.cache_dir is None:
                    raise SystemExit("Rank 0 must pass --cache-dir (worker ranks stream over HTTP).")
                model_dir = args.model_dir
                cache_dir = args.cache_dir
                out_dir = args.out_dir
                expected_cut = int(args.cut_layer)
                lora_r, lora_alpha = args.lora_r, args.lora_alpha
                bind_host = args.cache_bind_host
                advertise_host = args.cache_advertise_host or bind_host
                if rank == 0 and advertise_host in ("0.0.0.0", "::"):
                    raise SystemExit(
                        "Cannot advertise wildcard bind address '0.0.0.0'/'::' to workers; "
                        "pass --cache-advertise-host <HEAD_ROUTABLE_IP>."
                    )

            # Rank 0 serves the local BoundaryCache over HTTP; worker nodes stream read-only (0 GB extra disk).
            http_ctx = (
                BoundaryCache(cache_dir).serve_http(host=bind_host, port=args.cache_port)
                if rank == 0
                else contextlib.nullcontext()
            )
            with http_ctx as served_url:
                url_box = [
                    _rewrite_url_host(served_url, advertise_host) if (rank == 0 and served_url) else None
                ]
                if world_size > 1:
                    dist.broadcast_object_list(url_box, src=0)
                cache_url = str(url_box[0])

                # Rank 0 reads local disk; remote/worker ranks stream over HTTP.
                cache = BoundaryCache(cache_dir) if (rank == 0 and cache_dir is not None) else BoundaryCache(cache_url)
                cache.verify_manifest(expected_cut_layer=expected_cut)

                # Load ONLY suffix layers on every rank with identical initial LoRA weights.
                torch.manual_seed(42)
                tail = catpt.load_tail(model_dir, cache, lora_r=lora_r, lora_alpha=lora_alpha, device=device)

                if rank == 0:
                    parity = catpt.verify_parity(tail, cache)
                    assert parity.passed, f"Step-0 parity failed: {parity.to_dict()}"
                    print(
                        f"[rank 0] Step-0 parity passed (top1={parity.top1_agreement:.0%}) "
                        f"| cut_layer={expected_cut} | streaming cache at {cache_url}"
                    )
                if world_size > 1:
                    dist.barrier()

                # Partition training samples across ranks WITHOUT duplication; normalize by global sample count
                # so every sample receives identical 1/N weight even when N is not divisible by world_size.
                train_ids = [str(s["id"]) for s in cache.list_samples() if not s.get("has_reference_logits")]
                if not train_ids:
                    train_ids = [str(s["id"]) for s in cache.list_samples()]
                global_count = len(train_ids)
                my_ids = train_ids[rank::world_size]

                params = tail.trainable_parameters()
                opt = torch.optim.AdamW(params, lr=1e-4)
                opt.zero_grad(set_to_none=True)

                local_loss_sum = 0.0
                for sid in my_ids:
                    sample = cache.load_sample(sid, include_reference=False, device=device)
                    logits = tail.forward_sample(sample)
                    loss = torch.nn.functional.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
                    (loss / float(global_count)).backward()
                    local_loss_sum += float(loss.item())

                # Sum scaled grads across ranks (idle ranks contribute exact zeros) -> exact 1/N global average!
                _allreduce_sum_trainable_grads(params, world_size)
                opt.step()

                loss_t = torch.tensor([local_loss_sum], dtype=torch.float64, device=device)
                if world_size > 1:
                    dist.all_reduce(loss_t, op=dist.ReduceOp.SUM)
                global_mean_loss = float(loss_t.item()) / float(global_count)

                if world_size > 1:
                    dist.barrier()
                if rank == 0:
                    peft_dir = tail.save_peft(out_dir, overwrite=True)
                    print(
                        f"[rank 0] Synced 1 step across {world_size} rank(s) "
                        f"({global_count} samples, global mean loss={global_mean_loss:.4f}) -> {peft_dir}"
                    )
                if world_size > 1:
                    dist.barrier()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
