# `catpt`

### Post-train large language models on hardware you already own.

Consumer GPUs and small clusters can serve huge open models thanks to quantization, yet standard post-training still expects full-model residency in PyTorch autograd. `catpt` caches frozen early layers (the trunk) to NVMe or RAM once, unloads them, and trains standard PEFT LoRA adapters on only the remaining layers (the tail) across SFT, preference optimization, and multi-turn online RL. Because the cached trunk activations are immutable, one harvest feeds hyperparameter sweeps, multiple objectives, and lightweight learned RL critics without re-running the frozen trunk.

![catpt architecture comparing cached-activation tail training against full and tail-only LoRA](assets/cat_architecture.png)

### What `catpt` Enables

- Post-train quantized checkpoints far larger than training VRAM: measured on Blackfrost `DeepSeek-V4.1-Flash-1214` (`199 GiB` EXL3 across 2x DGX Spark at `cut_layer=15`, `65.5 GiB` resident / `93.2 GiB` peak alloc per node, exporting a `95.1 MB` standard PEFT LoRA; see the [DeepSeek case study](docs/CASE_STUDY_DEEPSEEK.md)).
- Harvest once, sweep many runs: reuse one `.safetensors` boundary cache across LoRA ranks, learning rates, seeds, and loss objectives with zero frozen-trunk re-execution.
- Train multi-turn online RL with a nearly free learned critic: pair `catpt.rl` (`Dr. GRPO`, `RLOO`, `CISPO`, PPO clipping, self-play DPO) with a `~0.5M-1.0M` causal attention critic (`catpt.critic`) fit directly on cached trunk states (`0.963` OOF AUROC on DeepSeek-1214, zero extra LLM forward passes, zero serving overhead).
- Stream and extend on your own hardware: 2-slot layer-streamed harvesting for consumer GPUs, vLLM and TensorFold backends, standard PEFT export with step-0 parity checks, and one-call registration for new Hugging Face architectures (`catpt.register_hf_architecture`).

---

## Quickstart

```bash
uv add "catpt[interop] @ git+https://github.com/soumyarupsarkar/catpt.git"  # HF + PEFT (LFM3, Llama, Qwen, etc.)
# or for Qwen4-MoE (transformers>=5.26 + tiktoken):
uv add "catpt[qwen4] @ git+https://github.com/soumyarupsarkar/catpt.git"
```

### Teach `LiquidAI/LFM3-1.7B` to reply strictly in lowercase (`cut_layer=18`)

Freezing layers `0..17` of `LiquidAI/LFM3-1.7B` (`24` layers, ungated, ~3.4 GB) leaves only the last 6 layers (`~1.1 GiB` tail weights) in training memory. Below is the core 4-call loop; [`examples/quickstart_lowercase.py`](examples/quickstart_lowercase.py) runs the full 24-pair script plus before/after generation via `PeftModel.from_pretrained`:

```python
import torch, torch.nn.functional as F
from transformers import AutoTokenizer
import catpt

model = "LiquidAI/LFM3-1.7B"
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
pairs = [
    ("What is the capital of Japan?", "the capital of japan is tokyo."),
    ("Name three primary colors.", "red, blue, and yellow."),
    ("What does HTTP stand for?", "hypertext transfer protocol."),
]
sequences, assistant_starts = [], {}
for i, (q, a) in enumerate(pairs):
    prefix = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False, return_dict=False)
    full = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], enable_thinking=False, return_dict=False)
    assistant_starts[f"ex_{i}"] = len(prefix)
    sequences.append({"id": f"ex_{i}", "ids": full, "dump_logits": i == 0})

# 1. Dry-run trunk invariance, tail weight size, and cache footprint (zero GPU allocation)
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

# 4. Run assistant-only SFT on cached activations (zero frozen-trunk forward passes)
opt = torch.optim.AdamW(tail.trainable_parameters(), lr=3e-4)
for _ in range(4):
    for s in sequences:
        sample = cache.load_sample(s["id"], device="cuda")
        start = assistant_starts[s["id"]]
        loss = F.cross_entropy(tail.forward_sample(sample)[start - 1 : -1].float(), sample.input_ids[start:].long())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

# 5. Export a standard PEFT LoRA directory (loadable via peft.PeftModel.from_pretrained)
tail.save_peft("./lowercase_lora", base_model_name_or_path=model, overwrite=True)
```

Reuse the exact same cache for a second LoRA rank or learning rate without touching the frozen trunk again:

```python
cache = catpt.BoundaryCache.open("./lowercase_cache")
tail = catpt.load_tail(model, cache, lora_r=32, lora_alpha=64.0, device="cuda", trust_remote_code=True)
```

Run the full 24-pair script (including before/after held-out generation):

```bash
uv run --extra interop python examples/quickstart_lowercase.py
```

Observed output on `LiquidAI/LFM3-1.7B` (`cut_layer=18`, `1.17 GiB` tail weights):

```text
[3/5 parity] passed=True top1=1.000 cos=0.999987 mean_kl=0.000000 rel_l2=0.000000
[4/5 train]  epoch 1/4 -> 4/4 mean_assistant_loss: 1.5037 -> 0.0476

Q: What is the capital of France?
  before: The capital of France is **Paris**. It is known for its art, fashion, gastronomy...
  after:  the capital of france is paris.

Q: Name three programming languages.
  before: 1. Python  2. JavaScript  3. Java
  after:  sure! here are three popular programming languages: python, javascript, and java.
```

<details>
<summary><b>Want to scale up to a 35B MoE? Teach <code>Qwen/Qwen4-35B-A3B</code> lowercase on a 16 GB GPU (<code>cut_layer=36</code>)</b></summary>

A 16 GB GPU can serve low-bit quantizations of `Qwen/Qwen4-35B-A3B` (`105.8 GiB` BF16 on disk), while standard BF16 LoRA needs `~75-85 GiB` VRAM and 4-bit QLoRA needs `~25-35 GiB`. Freezing layers `0..35` (`cut_layer=36`) brings BF16 tail weights down to `7.3 GiB` (estimated `~10-12 GiB` VRAM at short sequence lengths with gradient checkpointing and on-demand CPU PLE lookup; use `cut_layer=32` at `~13.6 GiB` weights on a 24 GB GPU). Requires `catpt[qwen4]`.

```python
import torch, torch.nn.functional as F
from transformers import AutoTokenizer
import catpt

model = "Qwen/Qwen4-35B-A3B"
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
pairs = [
    ("What is the capital of Japan?", "the capital of japan is tokyo."),
    ("Name three primary colors.", "red, blue, and yellow."),
    ("What does HTTP stand for?", "hypertext transfer protocol."),
]
sequences, assistant_starts = [], {}
for i, (q, a) in enumerate(pairs):
    prefix = tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, enable_thinking=False, return_dict=False)
    full = tok.apply_chat_template([{"role": "user", "content": q}, {"role": "assistant", "content": a}], enable_thinking=False, return_dict=False)
    assistant_starts[f"ex_{i}"] = len(prefix)
    sequences.append({"id": f"ex_{i}", "ids": full, "dump_logits": i == 0})

# 1. Dry-run feasibility, trunk invariance, tail weights (~7.3 GiB), and disk estimate (zero weight download)
plan = catpt.plan(model, cut_layer=36, num_tokens=500_000)
assert plan.valid, plan.reason

# 2. Stream frozen layers 0..35 four at a time (unloading each group) -> .safetensors cache
cache = catpt.harvest(
    model, sequences, "./qwen4_lowercase_cache",
    cut_layer=36, layers_per_group=4, store_mode="disk", device="cuda", overwrite=True,
)

# 3. Load ONLY layers 36..39 + hyper_connection_mixer + lm_head (no PLE table or vision encoder), verify parity
tail = catpt.load_tail(model, cache, lora_r=16, lora_alpha=32.0, gradient_checkpointing=True, device="cuda")
assert catpt.verify_parity(tail, cache).passed

# 4. Run assistant-only SFT on cached activations
opt = torch.optim.AdamW(tail.trainable_parameters(), lr=1e-4)
for _ in range(4):
    for s in sequences:
        sample = cache.load_sample(s["id"], device="cuda")
        start = assistant_starts[s["id"]]
        loss = F.cross_entropy(tail.forward_sample(sample)[start - 1 : -1].float(), sample.input_ids[start:].long())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()

# 5. Export a standard PEFT LoRA directory (load directly into vLLM --lora-modules or HF peft)
tail.save_peft("./qwen4_lowercase_lora", base_model_name_or_path=model, overwrite=True)
```

Or run the full 24-pair script directly (pass `--skip-generate` on 16 GB GPUs and serve the exported LoRA on your quantized runtime):

```bash
uv run --extra qwen4 python examples/quickstart_lowercase.py \
  --model Qwen/Qwen4-35B-A3B --cut-layer 36 --layers-per-group 4 --store-mode disk --gradient-checkpointing --skip-generate
```

</details>

For multi-turn online RL with a cached-trunk critic, see [Online RL & Frozen-Trunk Critics](#online-rl--frozen-trunk-critics-catptrl-catptcritic).

---

## How `catpt` Works

Post-training large checkpoints fails on modest hardware when the entire model must stay resident in PyTorch autograd. `catpt` decouples frozen trunk execution from tail optimization in three verifiable stages:

1. Harvest boundary activations once: run frozen layers `0 .. cut_layer - 1` using any supported harvester (2-slot layer-streamed PyTorch, vLLM `extract_hidden_states`, TensorFold, or a custom plugin) to write immutable `.safetensors` boundary payloads, separate `{id}.logits.safetensors` reference probes, and SHA-256 provenance (`producer.json` + finalized `manifest.json`).
2. Unload the trunk and train the tail: materialize only `layers cut_layer .. L - 1` plus final norm and frozen LM head under their original layer IDs, verify step-0 logit parity before taking an optimizer step, and train LoRA adapters (plus an optional cached-trunk critic). Training never loads reference logits, workers stream samples read-only over HTTP (`cache.serve_http()`), and quantized MoE tails keep frozen EXL3 experts compressed across devices via All-to-All Expert Parallelism (`ep_dp`).
3. Verify parity and serve (or sample the next RL round): export a standard PEFT LoRA directory with zero base-weight re-quantization, re-verify full-logit and adapter-delta parity (`verify_adapter_delta_parity`) in your serving runtime, and for multi-round online RL generate fresh rollouts from the updated policy and repeat.

When to reuse a cache vs. re-harvest:
- Reuse directly: sweeping learning rate, LoRA rank/alpha, loss objective, seed, or fitting a value critic over the same frozen trunk, `cut_layer`, and dataset skips trunk execution completely.
- Harvest incrementally: multi-round online RL harvests only each round's new rollouts while reusing fixed offline anchor caches across every round.
- Re-harvest from scratch: changing the starting checkpoint, quantization, tokenizer/chat template, or `cut_layer` invalidates earlier caches, and `BoundaryCache` catches mismatches automatically.

---

## Online RL & Frozen-Trunk Critics (`catpt.rl`, `catpt.critic`)

Online RL does not always need a value model, since group-relative estimators like `Dr. GRPO` and `RLOO` compute baselines directly from sampled rollouts (`catpt.rl` includes multi-turn assistant-span logprobs, `dr_grpo`/`rloo`/`grpo`, self-play pairing, and `CISPO`/`PPO` clipping with capped Schulman $k_3$ KL). When multi-turn agent tasks need turn-level credit assignment, however, standard actor-critic setups normally pay for a separate LLM-scale critic in VRAM.

`catpt.critic` reuses the frozen trunk states $h_{\text{cut}}$ that `catpt` already writes to NVMe or RAM for tail training:

- No LLM critic backbone in VRAM: `MultiHeadAttentionCritic` (a `~0.5M-1.0M` causal attention head with learned recency slopes, alongside `LinearLastTokenCritic`, `LastTokenMLPCritic`, `MeanPoolMLPCritic`, and the `TurnCritic` protocol) attends strictly over cached prefix states $h_{\text{cut}}[:\text{turn}]$ once you unload the trunk. Unlike probing a live, updating actor for single-turn variance reduction ([POISE](https://arxiv.org/abs/2605.07579)), cached trunk representations stay stationary across policy updates and sweeps; unlike keeping a separate trainable truncated Transformer critic in VRAM ([VETTA](https://arxiv.org/abs/2610.08402)), the critic needs zero extra LLM blocks or forward passes, and you drop it before PEFT export so serving costs nothing.
- Leakage-free multi-turn credit assignment: scenario-cluster out-of-fold cross-fitting (`make_cluster_folds` + `build_critic_turn_advantages`) prevents sibling-rollout leakage without requiring paired cross-rollout probes.
- Measured results (on Penance's verifiable multi-turn agent tasks): in our Inkling-2-Mini ablations, frozen mid-network `h_cut` states outperformed deeper pre-LM-head `h_tail` states across all four critic architectures (removing the tail forward pass too), and `MultiHeadAttentionCritic` beat parameter-matched mean-pooling by `+25.0 pp` on held-out `PreconditionEval` (`70.8%` vs. `45.8%`). On `199 GiB` `DeepSeek-V4.1-Flash-1214` (`cut_layer=15`), a `1.01M` critic on cached `hc_pre` states reached `0.963` Round-3 OOF AUROC (`-70.0%` Brier MSE vs. constant baseline) with zero extra LLM passes. Generalization to math, coding, and deeper cuts remains an open empirical question.

```python
from catpt.critic import MultiHeadAttentionCritic, build_critic_turn_advantages, compute_turn_critic_loss
from catpt.rl import assistant_span_token_logprobs, clipped_pg_kl_loss

# 1. Fit a lightweight causal attention critic directly on cached trunk prefixes h_cut[:resp_start]
critic = MultiHeadAttentionCritic(d_model=2048, num_heads=4, head_dim=16).to("cuda")
h_pre = cache.load_sample(sid, device="cuda").tensors["hidden_states"][:resp_start].float()
pred = critic.forward_turn(h_pre, resp_start=resp_start, resp_end=resp_start, budget_feats=budget)
critic_loss, _ = compute_turn_critic_loss(pred, target_reward=reward)

# 2. Turn out-of-fold V(s_t) into per-turn advantages and optimize only the tail LoRA with CISPO
turn_advs = build_critic_turn_advantages(group_rewards=rewards, turn_v_oof=oof_values, mode="baseline_only")
pi_lp = assistant_span_token_logprobs(tail.forward_sample(sample), sample.input_ids, [turn_span])
pg_loss, _ = clipped_pg_kl_loss(pi_lp, old_lp, ref_lp, advantage=turn_advs[i][t], clip_mode="cispo", kl_coef=0.04)
```

Run the self-contained 2-turn verifiable-reward comparison on `LiquidAI/LFM3-1.7B` (`cut_layer=18`, or pass `--model tiny` for a 2-second offline check):

```bash
uv run --extra interop python examples/online_rl_cached_critic.py
# Critic-free Dr. GRPO + CISPO:       round 1: 0.500 -> round 2: 0.556 -> post-R2 eval: 0.778
# Cached-trunk MultiHeadAttentionCritic: round 1: 0.500 -> round 2: 0.694 -> post-R2 eval: 0.722 (OOF AUROC 0.685 -> 0.706, 0 bytes critic overhead)
```

---

## Demonstrated Scale (`DeepSeek-V4.1-Flash-1214`)

Measured on 2x NVIDIA DGX Spark (GB10, 128 GB unified memory each, 200 GbE RoCEv2) fine-tuning Blackfrost `DeepSeek-V4.1-Flash-1214` (`199 GiB`, `2.92 bpw` EXL3 `mul1`) with `r=32, alpha=64` BF16 LoRA (`wq_a`, `wq_b`, `wkv`, `wo_b`):

| Metric (2x DGX Spark, `ep_dp`) | `cut_layer = 24` (`v0.3`, offline) | `cut_layer = 15` (`v0.4`, offline) | `cut_layer = 15` (`v0.5`, online RL) |
|---|---|---|---|
| Trained tail depth | Last 16/40 layers (`40%`) | Last 25/40 layers (`62.5%`) | Last 25/40 layers (`62.5%`) |
| Boundary cache (`0 GB` worker disk via HTTP) | `3,136` seqs · `82.6 GiB` (`26.4m`) | `5,476` seqs · `152.5 GiB` (`32.1m`) | Reused `v0.4` anchor + per-round rollouts |
| Memory per Spark (resident / peak alloc) | `43.6 / 66.3 GiB` | `65.5 / 93.2 GiB` | `65.5 / 93.2 GiB` |
| Training schedule | `80` steps (`3h 44m`) | `115` steps (`7h 51m`) | `68` steps (3 rounds) + `1.01M` critic (`AUROC 0.963`) |
| Live Zig TP2 post-training parity (10 probes) | `10/10` top-1 · `0.9971` cos · `KL 0.00061` | `10/10` top-1 · `0.9962` cos · `KL 0.00294` | `10/10` top-1 · `0.9965` cos · `KL 0.00102` |
| Exported standard PEFT LoRA | `60.8 MB` (`30.4M` params) | `95.1 MB` (`47.5M` params) | `95.1 MB` (`47.5M` params, `0` critic overhead) |

Sharding the `384` frozen EXL3 experts across 2 Sparks with All-to-All Expert Parallelism (`ep_dp`) cut resident VRAM by `46.1%` (`80.9 -> 43.6 GiB`) and sped up steps by `1.41x` (`252.5 -> 179.4 s`) over DDP by halving EXL3 weight-unpack bandwidth. See [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md) for the full EP benchmark, PEFT key profile, parity breakdown, and downstream [Penance](https://github.com/soumyarupsarkar/penance) scorecards.

<details>
<summary><strong>DeepSeek-V4.1-Flash-1214 TensorFold Zig patches (serving LoRA &amp; boundary dump)</strong></summary>

The TensorFold Zig patches use the reserved `9000+` range so they never collide with Mia's upstream `00xx`/`01xx` series, and separate serving from training dump code:

- 2x DGX Spark (`TP=2`, tested on Mia `v1.6.1`): copy [`patches/mia-1214/9000-dsv41-lora-serving.patch`](patches/mia-1214/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214/start-sh-lora-overlay.patch`](patches/mia-1214/start-sh-lora-overlay.patch) for serving. Add [`patches/mia-1214/9001-dsv41-cat-dump.patch`](patches/mia-1214/9001-dsv41-cat-dump.patch) for `tf-dsv41 cat-dump` boundary harvesting.
- 1x DGX Spark (`TP=1`, `1.55 bpw`, offline-verified): apply [`patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch`](patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch) and [`patches/mia-1214-one-spark/start-sh-lora-overlay.patch`](patches/mia-1214-one-spark/start-sh-lora-overlay.patch).
- Verify patch stacks: `uv run python scripts/verify_mia_patches.py --recipe all`.

</details>

---

## Supported Models, Recipes & Extending `catpt`

| Model Family / Engine | Harvester | Tail | Notes |
|---|---|---|---|
| LiquidAI LFM2.5 / LFM3 (`LFM3-1.7B`, `LFM2.5-1.2B-Instruct`) | `pytorch_stream` | `hf_causal_lm` | Hybrid conv + sliding/full attention; automatic `embedding_norm`, conv masks, and per-layer-type RoPE (`trust_remote_code=True` for `lfm3`) |
| Qwen4-MoE (`Qwen/Qwen4-35B-A3B`, `transformers>=5.26`) | `qwen4_stream` | `qwen4_moe` | Hybrid Gated DeltaNet + Sparse Attention + 4-stream HC + MoE; on-demand CPU PLE lookup; drops PLE & vision encoder in tail |
| DeepSeek-V4.1-Flash (EXL3 `1214`) | `tensorfold` | `deepseek_v41` | Compressed EXL3 routed experts with All-to-All EP (`ep_dp`); supports cuts `15..19` and `20, 24, 28, 32, 36` |
| Standard HF CausalLMs (Llama, Qwen2/3, Mistral, Phi-3, OLMo-2, SmolLM3, or user-registered) | `pytorch_stream` or `vllm_hidden_states` | `hf_causal_lm` | 2-slot RAM/NVMe layer streaming or vLLM `extract_hidden_states`; exact per-layer sliding-window masks; standard PEFT export |

### Extending `catpt` from User Code

Register any new sequential Hugging Face `model_type` whose layers pass a single `hidden_states` tensor across the cut in one call without editing `catpt` (invariance checks still reject quantized configs, loops, shared KV layers, and per-layer embeddings automatically):

```python
import catpt

catpt.register_hf_architecture(
    "my_model_type",
    final_norm_attr="norm",
    default_target_projections=("q_proj", "k_proj", "v_proj", "o_proj"),
    non_attention_layer_types=("conv",),
)
```

For multi-tensor boundary states, custom serving engines, or custom critics, implement the structural Python `Protocol`s (`BoundaryHarvester`, `TailPlugin`, `TailModel`, `AdapterProfile`, `TurnCritic`), register them via `catpt.register_harvester()` / `catpt.register_tail()` (or `pyproject.toml` entry points `catpt.harvesters` / `catpt.tails`), and validate end-to-end with `catpt.testing.assert_plugin_conformance(...)`.

### Runnable Recipes

- [`examples/quickstart_lowercase.py`](examples/quickstart_lowercase.py): follow-along lowercase SFT on `LiquidAI/LFM3-1.7B` with step-0 parity and before/after `PeftModel` generation.
- [`examples/one_cache_multi_exp.py`](examples/one_cache_multi_exp.py): harvest once, sweep 3 LoRA rank/LR configs via `BoundaryCache.open`, and measure wall-clock trunk savings (`--model LiquidAI/LFM3-1.7B` or `--model tiny`).
- [`examples/online_rl_cached_critic.py`](examples/online_rl_cached_critic.py): self-contained 2-turn verifiable-reward online RL comparing critic-free `Dr. GRPO + CISPO` against `MultiHeadAttentionCritic` (`--model LiquidAI/LFM3-1.7B` or `--model tiny`).
- [`examples/cluster_ddp_http.py`](examples/cluster_ddp_http.py): multi-node `torchrun` training streaming `.safetensors` over HTTP (`0 GB` worker disk) while syncing only LoRA gradients.
- [`examples/custom_plugin.py`](examples/custom_plugin.py): register and conformance-test a custom dual-stream architecture in ~1 second without modifying `catpt`.

---

## Limitations, Prior Art & Open Experiments

### Limitations & Tradeoffs

- Freezing early layers trades capacity for memory: tail-only LoRA cannot update early token representations, embeddings, or trunk routing. Shallow cuts work well for behavioral steering and formatting, while deep reasoning or heavy domain shifts need deeper cuts.
- Cross-layer trunk dependencies require dedicated plugins: generic `hf_causal_lm` assumes a single `hidden_states` tensor is sufficient at `cut_layer`. `catpt` rejects models with cross-layer KV sharing or per-layer embeddings (such as `gemma-4-E2B/E4B`), looped layers, or multi-stream hyper-connections until a dedicated plugin caches the full boundary state (as `qwen4_moe` and `deepseek_v41` do).
- Cache invalidation: each boundary cache ties strictly to its frozen checkpoint, quantization, tokenizer/chat template, and `cut_layer`; changing any of those requires a fresh harvest.
- Quantized serving parity: unquantized PyTorch parity is tight, while deeply quantized MoE checkpoints (such as 25-layer `2.92 bpw` EXL3 DeepSeek-1214) pass whole-logit checks (`10/10` top-1, `KL ~ 0.001-0.003`) yet diverge beyond `catpt`'s strict unquantized adapter-delta defaults (`delta_cos ~ 0.933`, `delta_rel_l2 ~ 0.31-0.35`).

### Prior Art

`catpt` builds on several established ideas: freezing early layers ([AutoFreeze](https://arxiv.org/abs/2102.01386), [TipSweep](https://arxiv.org/abs/2611.31166)), caching frozen intermediate representations ([Embedding Recycling](https://arxiv.org/abs/2207.04993)), training LoRAs on native EXL3 weights ([`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora)), critic-free policy-gradient objectives ([Dr. GRPO](https://arxiv.org/abs/2503.20783), [CISPO / MiniMax-M1](https://arxiv.org/abs/2506.13585)), and lightweight RL value estimation ([POISE](https://arxiv.org/abs/2605.07579), [VETTA](https://arxiv.org/abs/2610.08402)).

`catpt` adds two things on top of that work: an engine-agnostic runtime that evicts frozen trunks to NVMe or RAM caches so you can post-train models larger than training VRAM (with parity checks, quantized MoE Expert Parallelism, and standard PEFT export), and a multi-turn RL critic that trains directly on those stationary cached trunk activations with zero extra LLM forward passes.

### Open Experiments & Contributing

We welcome independent experiments, hardware reports, new plugins, and clean negative results via issues or PRs. Useful benchmark reports include model, quantization, hardware, cut layer, trainable params, peak memory, cache size, harvest/train wall time, and downstream quality.

- Tail depth vs. full-depth LoRA: where does freezing early layers match full-depth LoRA across coding, math, tool use, quantization recovery, and domain adaptation, and where does it fall short?
- Cached-trunk critic depth and generalization: which cut layers give the strongest value signal across tasks (including math/coding RLVR), and how do linear probes, MLPs, and causal attention critics compare?
- Rollout efficiency and sweep economics: how much rollout compute can a cached-trunk critic save vs. critic-free GRPO/RLOO, and how much wall time does cache reuse save in real hyperparameter sweeps?
- Cross-quantization transfer and new plugins: how reliably do tail LoRAs transfer across quantization formats (EXL3, FP8, NVFP4, BF16), and adding plugins for Gemma 4 (shared KV + PLE), SGLang, llama.cpp, or MLX.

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
