# `catpt`

### Post-train large language models on hardware you already own.

Consumer GPUs and small clusters can serve huge open models thanks to quantization, yet standard post-training still expects full-model residency in PyTorch autograd. `catpt` caches frozen early layers (the trunk) to NVMe or RAM once, unloads them, and trains standard PEFT LoRA adapters on only the remaining layers (the tail) across SFT, preference optimization, and multi-turn online RL. Because the cached trunk activations are immutable, one harvest feeds hyperparameter sweeps, multiple objectives, and lightweight learned RL critics without re-running the frozen trunk.

![catpt architecture comparing cached-activation tail training against full and tail-only LoRA](assets/cat_architecture.png)

### What `catpt` Enables

- Post-train models far larger than training VRAM: demonstrated on Blackfrost `DeepSeek-V4.1-Flash-1214` (`199 GiB` EXL3 checkpoint across 2x DGX Spark at `cut_layer=15`, `65.5 GiB` resident / `93.2 GiB` peak per node, exporting a `95.1 MB` PEFT LoRA; see the [DeepSeek case study](docs/CASE_STUDY_DEEPSEEK.md)).
- Harvest once, iterate many times: sweep LoRA rank, learning rate, or training objective directly from one `.safetensors` boundary cache without re-running the frozen trunk.
- Run multi-turn online RL with a nearly free learned critic: combine `catpt.rl` (`Dr. GRPO`, `RLOO`, `CISPO`, PPO clipping, self-play DPO) with a lightweight `MultiHeadAttentionCritic` (`catpt.critic`) trained directly on cached trunk activations (`1.01M` params on DeepSeek-1214, zero extra LLM forward passes, discarded before serving).
- Drop straight into standard serving runtimes: export standard Hugging Face [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directories that load without re-quantizing base weights, verified with step-0 and post-training parity checks.
- Extend without forking: register new sequential Hugging Face architectures in one call (`catpt.register_hf_architecture`), or plug in custom architectures, harvesters, and critics via Python protocols and entry points.

---

## Quickstart

### 1. Install

```bash
uv add "catpt[hf] @ git+https://github.com/soumyarupsarkar/catpt.git"
# For Qwen4-MoE (transformers>=5.26 + tiktoken):
uv add "catpt[qwen4] @ git+https://github.com/soumyarupsarkar/catpt.git"
# For PEFT reload/generation in the quickstart below:
uv add "catpt[interop] @ git+https://github.com/soumyarupsarkar/catpt.git"
```

### 2. Follow-along example: teach `LiquidAI/LFM3-1.7B` to reply in lowercase

This runs end-to-end on a consumer GPU (or CPU) in under a minute using `LiquidAI/LFM3-1.7B` (`24` layers, ungated, ~3.4 GB). Freezing layers `0..17` (`cut_layer=18`) trains only the last 6 layers (`~1.1 GiB` tail weights) on 24 lowercase Q&A pairs, verifies exact step-0 parity against the full model, and exports a standard PEFT LoRA:

```python
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
import catpt

model = "LiquidAI/LFM3-1.7B"
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)

pairs = [
    ("What is the capital of Japan?", "the capital of japan is tokyo."),
    ("Name three primary colors.", "red, blue, and yellow."),
    ("What does HTTP stand for?", "hypertext transfer protocol."),
    # ... see examples/quickstart_lowercase.py for the full 24-pair runnable script
]

sequences, assistant_starts = [], {}
for i, (prompt, reply) in enumerate(pairs):
    prefix = tok.apply_chat_template(
        [{"role": "user", "content": prompt}],
        add_generation_prompt=True, enable_thinking=False, return_dict=False,
    )
    full = tok.apply_chat_template(
        [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}],
        enable_thinking=False, return_dict=False,
    )
    sid = f"ex_{i:02d}"
    assistant_starts[sid] = len(prefix)
    sequences.append({"id": sid, "ids": full, "dump_logits": i < 2})

# 1. Dry-run trunk invariance, tail weight footprint, and cache size (zero GPU allocation)
plan = catpt.plan(model, cut_layer=18, num_tokens=sum(len(s["ids"]) for s in sequences), trust_remote_code=True)
assert plan.valid, plan.reason

# 2. Stream frozen trunk layers 0..17 once -> immutable .safetensors boundary cache
cache = catpt.harvest(
    model, sequences, "./lowercase_cache",
    cut_layer=18, layers_per_group=6, device="cuda", overwrite=True, trust_remote_code=True,
)

# 3. Load ONLY layers 18..23 + embedding_norm + lm_head, attach LoRA, verify step-0 parity
tail = catpt.load_tail(model, cache, lora_r=16, lora_alpha=32.0, device="cuda", trust_remote_code=True)
assert catpt.verify_parity(tail, cache).passed

# 4. Run assistant-only SFT on the cached activations (zero frozen-trunk forward passes)
opt = torch.optim.AdamW(tail.trainable_parameters(), lr=3e-4)
for _ in range(4):
    for s in sequences:
        sample = cache.load_sample(s["id"], device="cuda")
        start = assistant_starts[s["id"]]
        logits = tail.forward_sample(sample)
        loss = F.cross_entropy(logits[start - 1 : -1].float(), sample.input_ids[start:].long())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

# 5. Export a standard PEFT LoRA directory (loads directly via peft.PeftModel.from_pretrained)
tail.save_peft("./lowercase_lora", base_model_name_or_path=model, overwrite=True)
```

To try a different LoRA rank or learning rate without re-running the frozen trunk, open the existing cache directly:

```python
cache = catpt.BoundaryCache.open("./lowercase_cache")
tail = catpt.load_tail(model, cache, lora_r=32, lora_alpha=64.0, device="cuda", trust_remote_code=True)
```

Run the complete self-contained script (including before/after generation on held-out prompts via `PeftModel.from_pretrained`):

```bash
uv run --extra interop python examples/quickstart_lowercase.py
```

### 3. Scaling up: `Qwen/Qwen4-35B-A3B` on a 16 GB GPU (`cut_layer=36`)

The same 4-call API scales to checkpoints that cannot fit in standard BF16 or 4-bit QLoRA. On `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16 checkpoint on disk), freezing layers `0..35` (`cut_layer=36`) brings BF16 tail weights down to `7.3 GiB` (estimated `~10-12 GiB` VRAM at short sequence lengths with gradient checkpointing and on-demand CPU PLE lookup; use `cut_layer=32` at `~13.6 GiB` weights on a 24 GB GPU):

```python
plan = catpt.plan("Qwen/Qwen4-35B-A3B", cut_layer=36, num_tokens=500_000)
assert plan.valid, plan.reason

cache = catpt.harvest(
    "Qwen/Qwen4-35B-A3B", sequences, "./qwen4_cache",
    cut_layer=36, layers_per_group=4, store_mode="disk", device="cuda",
)
tail = catpt.load_tail(
    "Qwen/Qwen4-35B-A3B", cache, lora_r=16, lora_alpha=32.0, gradient_checkpointing=True, device="cuda",
)
assert catpt.verify_parity(tail, cache).passed
```

### Runnable Recipes

- [`examples/quickstart_lowercase.py`](examples/quickstart_lowercase.py): end-to-end lowercase SFT on `LiquidAI/LFM3-1.7B` with step-0 parity and before/after `PeftModel` generation.
- [`examples/one_cache_multi_exp.py`](examples/one_cache_multi_exp.py): harvest once, sweep 3 LoRA rank/LR runs from the same cache, and measure wall-clock trunk savings (`--model LiquidAI/LFM3-1.7B` or `--model tiny` for a 2-second offline check).
- [`examples/online_rl_cached_critic.py`](examples/online_rl_cached_critic.py): self-contained multi-turn online RL comparing critic-free `Dr. GRPO + CISPO` against a cached-trunk `MultiHeadAttentionCritic` on a deterministic verifiable task.
- [`examples/cluster_ddp_http.py`](examples/cluster_ddp_http.py): multi-node `torchrun` training where rank 0 streams cached `.safetensors` over HTTP (`0 GB` worker disk) and syncs only LoRA gradients.
- [`examples/custom_plugin.py`](examples/custom_plugin.py): register and conformance-test a custom layer-streamed dual-stream architecture in ~1 second without modifying `catpt`.

---

## How `catpt` Works

Post-training large checkpoints breaks on modest hardware when the entire model must stay resident in PyTorch autograd. `catpt` decouples frozen trunk execution from tail optimization in three verifiable stages:

1. Harvest boundary activations once: run layers `0 .. cut_layer - 1` using any supported harvester (2-slot layer-streamed PyTorch, vLLM `extract_hidden_states`, TensorFold, or a custom plugin) to write immutable `.safetensors` boundary payloads, separate `{id}.logits.safetensors` reference probes, and SHA-256 provenance (`producer.json` + finalized `manifest.json`).
2. Unload the trunk and train the tail: materialize only `layers cut_layer .. L - 1` plus the final norm and frozen LM head, preserving original layer IDs and verifying step-0 logit parity before taking an optimizer step. Training never loads reference logits, workers can stream samples read-only over HTTP (`cache.serve_http()`), and quantized MoE tails keep frozen EXL3 experts compressed in place across devices via All-to-All Expert Parallelism (`ep_dp`).
3. Verify parity and serve directly: re-check full-logit and centered adapter-delta parity (`verify_adapter_delta_parity`) with the exported PEFT LoRA active in your serving runtime, with zero base-weight re-quantization.

When a cache can be reused vs. when to re-harvest:
- Reuse directly: sweeping learning rate, LoRA rank/alpha, objective, seed, or fitting a value critic over the same frozen trunk, `cut_layer`, and dataset skips trunk execution completely.
- Harvest incrementally: in multi-round online RL, harvest only each round's new rollouts while reusing fixed offline anchor caches across all rounds.
- Re-harvest from scratch: changing the starting checkpoint, quantization, tokenizer/chat template, or `cut_layer` invalidates earlier caches (enforced automatically by `BoundaryCache` provenance checks).

### Batched Online RL & Cached-Trunk Critics (`catpt.rl`, `catpt.critic`)

Online RL does not always need a separate value model, since group-relative methods like `Dr. GRPO` and `RLOO` estimate advantages directly from sampled rollouts. When multi-turn tasks benefit from turn-level credit assignment, however, standard actor-critic setups normally pay for a second full-LLM critic in VRAM. Because `catpt` already caches immutable boundary activations $h_{\text{cut}}$ for every rollout, `catpt` supports both regimes cleanly:

- Policy-gradient primitives (`catpt.rl`): multi-turn assistant-span logprob extraction, critic-free group advantage estimators (`dr_grpo`, `rloo`, `grpo`), self-play preference pairing, and `clipped_pg_kl_loss` supporting `CISPO` and `PPO` clipping with capped Schulman $k_3$ KL.
- Cached-trunk critics (`catpt.critic`): `MultiHeadAttentionCritic` (plus `LinearLastTokenCritic`, `LastTokenMLPCritic`, `MeanPoolMLPCritic`, and the `TurnCritic` protocol) fits directly on cached prefix states $h_{\text{cut}}[:\text{turn}]$ in a fast pass during training. It avoids loading a second LLM critic, needs zero extra LLM forward passes, and is discarded before deployment so serving overhead stays zero.

---

## Supported Models, Backends & Extending `catpt`

| Model Family / Engine | Harvester | Tail | Notes |
|---|---|---|---|
| **LiquidAI LFM2.5 / LFM3** (`LFM3-1.7B`, `LFM2.5-1.2B-Instruct`) | `pytorch_stream` | `hf_causal_lm` | Hybrid conv + sliding/full attention; automatic `embedding_norm`, conv masks, and per-layer-type RoPE (`trust_remote_code=True` for `lfm3`) |
| **Qwen4-MoE** (`Qwen/Qwen4-35B-A3B`, `transformers>=5.26`) | `qwen4_stream` | `qwen4_moe` | Hybrid Gated DeltaNet + Sparse Attention + 4-stream HC + MoE; on-demand CPU PLE lookup; drops PLE & vision encoder in tail |
| **DeepSeek-V4.1-Flash (EXL3)** (`1214`) | `tensorfold` | `deepseek_v41` | Compressed EXL3 routed experts with All-to-All EP (`ep_dp`); supports cuts `15..19` and `20, 24, 28, 32, 36` |
| **Standard HF CausalLMs** (Llama, Qwen2/3, Mistral, Phi-3, OLMo-2, SmolLM3, or user-registered) | `pytorch_stream` or `vllm_hidden_states` | `hf_causal_lm` | 2-slot RAM/NVMe layer streaming or vLLM `extract_hidden_states`; exact per-layer sliding-window masks; standard PEFT export |

### Extending `catpt` from User Code

For a new sequential Hugging Face `model_type` whose layers pass a single `hidden_states` tensor across the cut, register it in one call without editing `catpt` (trunk-invariance checks still reject quantized configs, loops, shared KV layers, and per-layer embeddings automatically):

```python
import catpt

catpt.register_hf_architecture(
    "my_model_type",
    final_norm_attr="norm",
    default_target_projections=("q_proj", "k_proj", "v_proj", "o_proj"),
    non_attention_layer_types=("conv",),
)
```

For architectures with multi-tensor boundary states, custom inference engines, or custom critics, implement the structural Python `Protocol`s (`BoundaryHarvester`, `TailPlugin`, `TailModel`, `AdapterProfile`, `TurnCritic`), register them via `catpt.register_harvester()` / `catpt.register_tail()` (or `pyproject.toml` entry points `catpt.harvesters` / `catpt.tails`), and validate end-to-end with `catpt.testing.assert_plugin_conformance(...)`. See [`examples/custom_plugin.py`](examples/custom_plugin.py).

---

## Systems Highlights (`DeepSeek-V4.1-Flash-1214`)

Measured on 2x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 200 GbE RoCEv2) fine-tuning Blackfrost `DeepSeek-V4.1-Flash-1214` (`199 GiB`, `2.92 bpw` EXL3 `mul1`) with `r=32, alpha=64` BF16 LoRA (`wq_a`, `wq_b`, `wkv`, `wo_b`):

| Metric (2x DGX Spark, `ep_dp`) | `cut_layer = 24` (`v0.3`, offline) | `cut_layer = 15` (`v0.4`, offline) | `cut_layer = 15` (`v0.5`, online RL) |
|---|---|---|---|
| Trained tail depth | Last 16/40 layers (`40%`) | Last 25/40 layers (`62.5%`) | Last 25/40 layers (`62.5%`) |
| Boundary cache (`0 GB` worker disk via HTTP) | `3,136` seqs · `82.6 GiB` (`26.4m`) | `5,476` seqs · `152.5 GiB` (`32.1m`) | Reused `v0.4` anchor + per-round rollouts |
| Memory per Spark (resident / peak alloc) | `43.6 / 66.3 GiB` | `65.5 / 93.2 GiB` | `65.5 / 93.2 GiB` |
| Training schedule | `80` steps (`3h 44m`) | `115` steps (`7h 51m`) | `68` steps across 3 rounds + `1.01M` critic (`OOF AUROC 0.963`) |
| Live Zig TP2 post-training parity (10 probes) | `10/10` top-1 · `0.9971` cos · `KL 0.00061` | `10/10` top-1 · `0.9962` cos · `KL 0.00294` | `10/10` top-1 · `0.9965` cos · `KL 0.00102` |
| Exported standard PEFT LoRA | `60.8 MB` (`30.4M` params) | `95.1 MB` (`47.5M` params) | `95.1 MB` (`47.5M` params, `0` critic overhead) |

All-to-All Expert Parallelism (`ep_dp`) sharding the `384` frozen EXL3 experts across 2 Sparks cut resident VRAM by `46.1%` (`80.9 -> 43.6 GiB`) and sped up steps by `1.41x` (`252.5 -> 179.4 s`) over DDP by halving EXL3 weight-unpack bandwidth. See [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md) for the full EP benchmark, PEFT key profile, parity breakdown, and downstream [Penance](https://github.com/soumyarupsarkar/penance) scorecards.

<details>
<summary><strong>DeepSeek-V4.1-Flash-1214 TensorFold Zig patches (serving LoRA &amp; boundary dump)</strong></summary>

The TensorFold Zig patches use the reserved `9000+` range so they never collide with Mia's upstream `00xx`/`01xx` series, and separate serving from training dump code:

- 2x DGX Spark (`TP=2`, tested on Mia `v1.6.1`): copy [`patches/mia-1214/9000-dsv41-lora-serving.patch`](patches/mia-1214/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214/start-sh-lora-overlay.patch`](patches/mia-1214/start-sh-lora-overlay.patch) for serving. Add [`patches/mia-1214/9001-dsv41-cat-dump.patch`](patches/mia-1214/9001-dsv41-cat-dump.patch) for `tf-dsv41 cat-dump` boundary harvesting.
- 1x DGX Spark (`TP=1`, `1.55 bpw`, offline-verified): apply [`patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch`](patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch) and [`patches/mia-1214-one-spark/start-sh-lora-overlay.patch`](patches/mia-1214-one-spark/start-sh-lora-overlay.patch).
- Verify patch stacks: `uv run python scripts/verify_mia_patches.py --recipe all`.

</details>

---

## Limitations & Tradeoffs

- Freezing early layers trades capacity for memory: tail-only LoRA cannot modify early token representations, embeddings, or trunk routing. Shallow cuts work well for behavioral steering and formatting, while deep reasoning or heavy domain shifts need deeper cuts (and where tail-only matches full-depth LoRA remains an open empirical question).
- Cross-layer trunk dependencies require dedicated plugins: generic `hf_causal_lm` assumes a single `hidden_states` tensor is sufficient to resume at `cut_layer`. Models with cross-layer KV cache sharing or per-layer embeddings (such as `gemma-4-E2B/E4B`), looped/recurrent layers, or multi-stream hyper-connections are rejected loudly until a dedicated plugin caches the full boundary state (as `qwen4_moe` and `deepseek_v41` do).
- Cache invalidation: boundary caches are tied strictly to the frozen trunk checkpoint, quantization, tokenizer/chat template, and `cut_layer`. Changing any of those requires a fresh harvest.
- Quantized serving parity: on unquantized PyTorch checkpoints, step-0 and adapter-delta parity are tight. On deeply quantized MoE checkpoints (such as 25-layer `2.92 bpw` EXL3 DeepSeek-1214), live Zig TP2 passes whole-logit checks (`10/10` top-1, `KL ~ 0.001-0.003`) while diverging beyond `catpt`'s strict unquantized adapter-delta defaults (`delta_cos ~ 0.933`, `delta_rel_l2 ~ 0.31-0.35`).

---

## Prior Art

The core techniques behind `catpt` build on established work: freezing early layers and tuning only the final layers ([AutoFreeze](https://arxiv.org/abs/2102.01386), [TipSweep](https://arxiv.org/abs/2611.31166)), caching frozen intermediate representations ([Embedding Recycling](https://arxiv.org/abs/2207.04993)), training LoRAs directly on native EXL3 weights ([`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)), critic-free policy-gradient objectives ([Dr. GRPO](https://arxiv.org/abs/2503.20783), [CISPO / MiniMax-M1](https://arxiv.org/abs/2506.13585)), and lightweight RL value estimation from actor internal states or prefixes ([POISE](https://arxiv.org/abs/2605.07579), [VETTA](https://arxiv.org/abs/2610.08402)).

`catpt` packages these ideas into a reusable, engine-agnostic systems runtime: evicting the frozen trunk via `.safetensors` boundary caches, enforcing trunk-invariance and provenance checks, verifying step-0 and post-training parity, scaling quantized MoE tails with All-to-All EP, and exporting standard PEFT adapters.

---

## Open Experiments & Contributing

Independent experiments, reproductions, hardware reports, new model/engine plugins, and clean negative results are all welcome via issues or PRs:

- Tail depth vs. full-depth LoRA: where does freezing early layers match full-depth LoRA across coding, math, tool use, and domain adaptation, and where does it fall short?
- Cached-trunk critic depth and design: which cut layers give the strongest value-estimation signal, and how do linear probes, MLPs, and causal attention critics compare?
- Rollout efficiency in online RL: how much rollout compute can a lightweight cached-trunk critic save compared to critic-free GRPO or RLOO on long-horizon verifiable tasks?
- Cross-quantization adapter transfer: how reliably do tail LoRAs trained on one quantization format (EXL3, FP8, NVFP4, BF16) transfer across serving engines?
- New harvesters and architectures: plugins for Gemma 4 (shared KV + PLE), SGLang, llama.cpp, or MLX without modifying `catpt` core.

```bash
uv pip install -e ".[dev,hf,interop]"
uv run pytest -v
```

---

## Acknowledgments

Built and tested with [LiquidAI `LFM3-1.7B`](https://huggingface.co/LiquidAI/LFM3-1.7B), [Qwen `Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B), [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3), [TensorFold](https://github.com/ashhart/TensorFold), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [vLLM (`#57245`)](https://github.com/vllm-project/vllm/pull/57245), and [Penance](https://github.com/soumyarupsarkar/penance).

## How to Cite

If you use `catpt` in your work, please cite it as:

```bibtex
@software{sarkar2026catpt,
  author = {Sarkar, Soumyarup},
  title = {{CATPT}: Memory-Efficient {LLM} Post-Training and Online {RL} with {NVMe}-Cached Activations},
  year = {2026},
  url = {https://github.com/soumyarupsarkar/catpt}
}
```

## License

Apache-2.0. See [LICENSE](LICENSE).
