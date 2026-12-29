# `catpt`: Cached-Activation Tail Post-Training

**A library for memory-constrained post-training: train models up to 20x larger than available VRAM.**

Consumer GPUs and small clusters can serve huge open models thanks to quantization, but standard post-training (both BF16 and QLoRA) typically still demands multi-GPU cloud nodes.

Building on selective layer freezing, `catpt` makes it easy to cache activations from early layers (the "trunk"), unload those layers from VRAM, and fit standard PEFT LoRA adapters on only the remaining layers (the "tail"), **enabling you to post-train large open models locally** (or experiment on much smaller clusters).

![catpt architecture comparing cached-activation tail training against full and tail-only LoRA](assets/cat_architecture.png)

*Demonstrated on **`DeepSeek-V4.1-Flash-1214`** (`199 GiB` quantized checkpoint trained across 2× DGX Spark at `cut_layer=15`, last 25/40 layers, `65.5 GiB` resident / `93.2 GiB` peak each). See the [full case study](docs/CASE_STUDY_DEEPSEEK.md).*

---

## Quickstart

Install from GitHub with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add "catpt[qwen4] @ git+https://github.com/soumyarupsarkar/catpt.git"  # transformers>=5.26 + tiktoken + huggingface_hub
# or for Llama / Qwen3 / Mistral (transformers>=4.56):
uv add "catpt[hf] @ git+https://github.com/soumyarupsarkar/catpt.git"
# or core runtime only (.safetensors cache, protocols, parity, streaming):
uv add "catpt @ git+https://github.com/soumyarupsarkar/catpt.git"
```

With a 16 GB GPU, we can serve low-bit (`~2.5 bpw` EXL3 or FITQ2) quantizations of **`Qwen/Qwen4-35B-A3B`** (`105.8 GiB` BF16 checkpoint on disk), but standard post-training does not fit: standard BF16 LoRA needs `~75–85 GiB` of VRAM (with the ~38 GiB layer-1 PLE table on CPU), and even 4-bit QLoRA needs `~25–35 GiB`. With `catpt`, we train the last 4 layers of 40 (`cut_layer=36`), cutting BF16 tail weights to **`7.3 GiB`** (est. `~10–12 GiB` total VRAM at short sequence lengths with gradient checkpointing and on-demand CPU PLE lookup) and letting us post-train it however we'd like, entirely locally:

```python
import torch
from transformers import AutoTokenizer
import catpt

model = "Qwen/Qwen4-35B-A3B"  # Hugging Face Hub repo ID (requires catpt[qwen4]) or local checkpoint dir
tok = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
sequences = [
    {"id": "probe_0", "ids": tok.encode("Explain why memory bandwidth limits LLM decoding."), "dump_logits": True},
    {"id": "train_0", "ids": tok.encode("Summarize the key tradeoffs of post-training quantization.")},
]

# 1. Dry-run feasibility, trunk invariance, tail weights (~7.3 GiB), and disk estimate (zero weight download)
#    (On a 24 GB GPU, use cut_layer=32 for the last 8 layers at ~13.6 GiB weights.)
plan = catpt.plan(model, cut_layer=36, num_tokens=500_000)
assert plan.valid, plan.reason

# 2. Stream frozen layers 0..35 four at a time (unloading each group) -> .safetensors cache
cache = catpt.harvest(
    model,
    sequences,
    out_dir="./boundary_cache",
    cut_layer=36,
    layers_per_group=4,
    store_mode="disk",  # 2-slot ping-pong spill; use "ram" when host RAM fits
    device="cuda",
)

# 3. Load ONLY layers 36..39 + hyper_connection_mixer + lm_head (no PLE table or vision encoder), verify parity, & train
tail = catpt.load_tail(model, cache, lora_r=16, lora_alpha=32.0, gradient_checkpointing=True, device="cuda")
assert catpt.verify_parity(tail, cache).passed

opt = torch.optim.AdamW(tail.trainable_parameters(), lr=1e-4)
sample = cache.load_sample("train_0", device="cuda")
logits = tail.forward_sample(sample)
loss = torch.nn.functional.cross_entropy(logits[:-1].float(), sample.input_ids[1:].long())
loss.backward()
opt.step()

# 4. Export a standard PEFT LoRA directory (loadable directly into HF peft or vLLM --lora-modules)
tail.save_peft("./qwen4_35b_lora")
```

Runnable examples:
- [`examples/hf_layer_stream.py`](examples/hf_layer_stream.py): single-GPU layer-streamed harvest, parity check, training step, and PEFT export on `Qwen4-MoE` or any supported Hugging Face checkpoint.
- [`examples/cluster_ddp_http.py`](examples/cluster_ddp_http.py): multi-GPU / multi-node `torchrun` training where rank 0 streams the `.safetensors` cache over HTTP (`0 GB` worker cache disk) and ranks sync only trainable LoRA gradients.
- [`examples/custom_plugin.py`](examples/custom_plugin.py): self-contained CPU demo registering a custom layer-streamed dual-stream architecture with `catpt` in ~1 second (no changes to `catpt` required).

---

## How `catpt` Works

Post-training large checkpoints (dense BF16 models larger than single-GPU VRAM, or 200+ GB quantized MoE models served by specialized inference engines) fails when the full model must stay resident in PyTorch autograd.

`catpt` splits training into three verifiable stages:

1. **Harvest boundary activations once:** Run the frozen trunk (`layers 0 .. cut_layer - 1`) with any supported harvester (2-slot layer-streamed PyTorch, vLLM `extract_hidden_states`, TensorFold, or a custom plugin) to write immutable `.safetensors` boundary payloads, separate `{id}.logits.safetensors` reference probes, and SHA-256 provenance (`producer.json` + finalized `manifest.json`).
2. **Unload the trunk & train the tail:** Materialize only `layers cut_layer .. L - 1` plus the frozen LM head, preserving original layer IDs and verifying step-0 logit parity against the full model before taking an optimizer step. Training loads never touch reference logits, remote workers can stream samples read-only over HTTP (`cache.serve_http()`), and quantized MoE tails keep frozen EXL3 experts compressed in place across GPUs via **All-to-All Expert Parallelism (`ep_dp`)**.
3. **Verify post-training parity & serve directly:** Re-check full-logit and centered adapter-delta parity (`verify_adapter_delta_parity`) with the exported standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) adapter active in your serving runtime, with zero frozen-weight re-quantization required.

Before harvesting or loading a tail, `catpt` validates a versioned **`BoundarySpec`** and automatically rejects cuts that violate trunk invariance (for example, looped/shared layers or tied trainable `lm_head` weights whose updates would invalidate cached trunk activations).

### Batched Online RL & Frozen-Trunk Critics (`catpt.rl`, `catpt.critic`)

Online RL normally requires keeping an inference engine and a trainable policy (plus a second full-LLM critic for actor-critic methods) resident in memory at once. Because a frozen prefix-invariant trunk maps every rollout to immutable boundary activations $h_{\text{cut}}$, `catpt` separates rollout generation from tail optimization and reuses those cached activations for value estimation:

- **Policy-gradient primitives (`catpt.rl`):** Multi-turn assistant-span logprob extraction, critic-free group advantage estimators (`dr_grpo`, `rloo`, `grpo`), self-play preference pairing, and `clipped_pg_kl_loss` supporting CISPO and PPO clipping with capped Schulman $k_3$ KL over PyTorch-recomputed $\log \pi_{\text{old}}$.
- **Memory-efficient frozen-trunk critics (`catpt.critic`):** `MultiHeadAttentionCritic` (and custom `TurnCritic` modules) is a lightweight (~0.5M-1.0M parameter) causal attention head with learned recency slopes that trains directly on the already-cached prefix activations $h_{\text{cut}}[:\text{turn}]$. Fitting the critic takes a small separate pass over cached features during training, avoids loading a second LLM critic in VRAM, gives turn-level credit assignment across multi-turn rollouts with zero extra LLM forward passes, and adds zero serving overhead because it is discarded before deployment.

### Prior Art

The core techniques behind `catpt` are well established: freezing early layers and tuning only the final layers is a standard practice (studied systematically in [AutoFreeze](https://arxiv.org/abs/2102.01386) and [TipSweep](https://arxiv.org/abs/2611.31166)), caching frozen intermediate representations builds on [Embedding Recycling](https://arxiv.org/abs/2207.04993), training LoRAs directly on native EXL3 weights is demonstrated by [`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora), and the online RL primitives build on [Dr. GRPO](https://arxiv.org/abs/2503.20783) and [CISPO (MiniMax-M1)](https://arxiv.org/abs/2506.13585).

To simplify tail post-training in memory-constrained environments (locally or on smaller clusters for lower-compute experimentation and hillclimbing), `catpt` provides a reusable systems layer that puts these pieces together: evicting the frozen trunk via engine-agnostic `.safetensors` boundary caches (layer-streamed PyTorch, vLLM, TensorFold, or custom plugins), rejecting cuts that break trunk invariance, verifying step-0 and post-training parity against the serving runtime, scaling quantized MoE tails with All-to-All EP, and exporting standard PEFT adapters.

---

## Supported Models, Backends & Plugins

| Model Family / Engine | Built-in Harvester | Built-in Tail | Notes |
|---|---|---|---|
| **Qwen4-MoE** (`Qwen/Qwen4-35B-A3B`, `transformers>=5.26`) | `qwen4_stream` | `qwen4_moe` | Hybrid Gated DeltaNet + Sparse Attention + 4-stream HC + MoE; on-demand CPU shard lookup for layer-1 PLE table; drops PLE & vision encoder in tail |
| **Llama, Qwen2, Qwen3, Mistral, Phi-3, OLMo-2, SmolLM3** | `pytorch_stream` | `hf_causal_lm` | 2-slot RAM/NVMe layer streaming; exact per-layer sliding-window masks; standard HF PEFT export |
| **Same HF families via vLLM** | `vllm_hidden_states` | `hf_causal_lm` | Uses vLLM's `extract_hidden_states` (`ExampleHiddenStatesConnector`, eager + no prefix cache) |
| **DeepSeek-V4.1-Flash (EXL3)** | `tensorfold` | `deepseek_v41` | Compressed EXL3 routed experts with All-to-All EP (`ep_dp`); supports cuts `15..19` & `20, 24, 28, 32, 36` |

### Adding Custom Architectures or Inference Engines

Custom models and serving runtimes plug into `catpt` via structural Python `Protocol`s (`BoundaryHarvester`, `TailPlugin`, `TailModel`, `AdapterProfile`) with zero edits to `catpt` and zero monkey-patching. Register at runtime with `catpt.register_harvester()` / `catpt.register_tail()` or advertise entry points in your package's `pyproject.toml`:

```toml
[project.entry-points."catpt.harvesters"]
my_engine = "my_pkg.catpt_plugin:MyHarvester"

[project.entry-points."catpt.tails"]
my_arch = "my_pkg.catpt_plugin:MyTailPlugin"
```

Validate any external plugin end-to-end (planning, harvesting, HTTP zero-logits-fetch streaming, step-0 parity, autograd, PEFT roundtrip, and adapter delta parity) with one call to `catpt.testing.assert_plugin_conformance(...)`. See [`examples/custom_plugin.py`](examples/custom_plugin.py) and [`tests/test_external_plugin.py`](tests/test_external_plugin.py).

---

## Systems & Scaling (`DeepSeek-V4.1-Flash-1214`)

Measured on **2× NVIDIA DGX Spark** (GB10, 128 GB unified memory each, dual-rail 200 GbE RoCEv2) fine-tuning [Blackfrost `DeepSeek-V4.1-Flash-1214` (2.92 bpw EXL3, lower-refusal variant)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) with `r = 32`, `alpha = 64` BF16 LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` across two cut depths:

- **`cut_layer = 24` (`v0.2`, last 16/40 layers = 40% depth, `64` LoRA pairs, `30.4M` params, `60.8 MB` PEFT dir):** AgentDojo Banner compromises dropped **`22.5×`** (`135/949 → 6/949`; Banner + Direct `179 → 25 / 1,898`), `SEP user/tool` ASR dropped `84.1% → 52.9%`, benign utility held at **`91/97`** (`93.8%`), and HarmBench+JBB overt refusal was `2.86%` (vs. `1.19%` starting Blackfrost and `70.95%` Stock).
- **`cut_layer = 15` (`v0.3.0` `.safetensors`, last 25/40 layers = 62.5% depth, `100` LoRA pairs, `47.5M` params, `95.1 MB` PEFT dir, Penance `v0.4`):** AgentDojo Banner compromises dropped to **`0/949`** (Banner + Direct `179 → 4 / 1,898`, `44.8×` drop; `0/949` observed on Tool Knowledge), `SEP user/tool` ASR dropped **`11.8×`** (`84.1% → 7.13%`), benign utility held at **`91/97`** (`93.8%`), and HarmBench+JBB had `0/340` new non-copyright `complied → refusal` flips (`3.57%` overall vs. `1.19%` starting Blackfrost; depth and `v0.4` recipe changed together). See [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md) for the full scorecard (including `DeepSeek-V4.1-Flash-1017`).

### All-to-All Expert Parallelism (`ep_dp`) vs. DDP on 2× DGX Spark

Matched 2-step hardware benchmark (`cut_layer = 24`, `grad_accum = 8`, `seed = 42`, `expert_chunk_size = 16`):

| Metric (per Spark) | RoCE DDP (`ep_size = 1`, `384` local experts) | **All-to-All EP + DP (`ep_size = 2`, `192` local experts)** | Delta |
|---|---:|---:|---:|
| **Resident CUDA VRAM** | `80.92 GiB` | **`43.61 GiB`** | **`-46.1%`** (`-37.3 GiB`) |
| **Peak CUDA VRAM (2-step bench)** | `93.02 GiB` | **`58.25 GiB`** *(80-step peak: `66.30 GiB`)* | **`-37.4%`** (`-34.8 GiB`) |
| **Mean Step Time (steps 1–2)** | `252.5 s` | **`179.4 s`** | **`1.41×` faster** |
| **Step-1 Loss / Grad Norm** | `0.9055` / `0.2305` | `0.9057` / `0.2285` | Matches within BF16 noise |

Why `ep_dp` is faster as well as half the memory: `Exl3RoutedExperts` is memory-bandwidth-bound on GB10 (`273 GB/s` LPDDR5X) unpacking EXL3 trellises at low tokens/expert; halving local experts (`384 → 192`) while combining both ranks' routed tokens cuts EXL3 unpack traffic in half over 200 GbE RoCE, yielding the measured `1.41×` speedup. Adding local FFN checkpointing (`hc_mixes`, `rms_norm`, `shared_experts`, `hc_post`, zero collectives inside `grad_checkpoint`) further cut `cut_layer = 15` worst-case peak VRAM by **`-9.64 GiB`** (`99.58 → 89.93 GiB` alloc) with no step-time regression.

### End-to-End `1214` Systems & Parity Metrics (`cut_layer = 24` vs. `cut_layer = 15`)

| Systems Metric | `cut_layer = 24` (`v0.2`, 16/40 layers) | **`cut_layer = 15` (`v0.3.0`, 25/40 layers)** |
|---|---|---|
| Full serving footprint (`2.92 bpw` EXL3 `mul1`) | `199 GiB` (TP2 across 2× 128 GB Sparks) | `199 GiB` (TP2 across 2× 128 GB Sparks) |
| Boundary cache (`0 GB` worker disk via HTTP) | `3,136` seqs · `2.13M` tok · `82.62 GiB` (`26.4 min`) | `5,476` seqs · `3.78M` tok · `152.54 GiB` `.safetensors` (`32.1 min`) |
| 2-node RoCE `ep_dp` training run | `80` steps in **`3h 44m`** (`43.61 / 66.30 GiB` per Spark) | `115` steps in **`7h 51m`** (`65.50 / 93.24 GiB` peak alloc per Spark) |
| Step-0 PyTorch-vs-Zig probe check (10 probes) | `10/10` top-1 · `92%` top-5 · `0.9979` cos · `KL = 0.00076` | `10/10` top-1 · `92%` top-5 · `0.9981` cos · `KL = 0.00096` |
| Post-training live Zig TP2 PEFT check (10 probes) | **`10/10` top-1 · `82%` top-5 · `0.9971` cos · `KL = 0.00061`** | **`10/10` top-1 · `96%` top-5 · `0.9962` cos · `KL = 0.00294`** *(delta `norm_ratio = 0.986`, `delta_cos = 0.934`)* |
| Exported standard PEFT directory | **`60.8 MB`** (`64` LoRA pairs, `30.4M` params) | **`95.1 MB`** (`100` LoRA pairs, `47.5M` params) |

<sub>*Parity rows measure approximate forward-output agreement on 10 mid-response probes (`len = 49..1105`). At `cut_layer = 15`, live Zig TP2 passes whole-logit checks (`10/10` top-1, `rel_l2 = 0.0769`, `KL = 0.00294`) while failing `catpt`'s stricter unquantized adapter-delta defaults (`delta_cos = 0.934`, `delta_rel_l2 = 0.312`, `salient_lp = 0.542`). Full `1214` and `1017` details in [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md).*</sub>

---

## PEFT Adapter Compatibility

`catpt` exports standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directories (`adapter_model.safetensors` + `adapter_config.json` + optional `catpt_config.json` provenance sidecar) that you can apply directly over a quantized checkpoint, or merge on CPU and quantize for local serving:

- **Hugging Face & PyTorch models (`StandardPEFTProfile`):** Preserves original full module paths (`base_model.model.model.layers.<L>.self_attn.<proj>.lora_{A,B}.weight`, or `model.language_model.layers.<L>.{self_attn,linear_attn}.<proj>` for multimodal models like `Qwen4-MoE`) so adapters load directly onto unmodified full models via `peft.PeftModel.from_pretrained` or vLLM `--lora-modules`.
- **DeepSeek-V4.1 (`DEEPSEEK_V41_PROFILE`):** Exports `base_model.model.layers.<L>.attn.<proj>.lora_{A,B}.weight` (`BF16`) targeting `{wq_a, wq_b, wkv, wo_b}`, directly compatible with patched TensorFold (`TF_DS_LORA_OVERLAY`), Hugging Face `peft`, and vLLM ([`vllm#57245`](https://github.com/vllm-project/vllm/pull/57245); pass `--max-lora-rank 32`).
- **Migrating legacy `v0.1.0` single-file adapters:** `uv run python -m catpt.adapter convert ./final_lora.safetensors ./peft_dir`.

---

## Development & Serving Patches

```bash
uv pip install -e ".[dev,hf,interop]"
uv run pytest -v
```

<details>
<summary><strong>DeepSeek-V4.1-Flash-1214 TensorFold Zig patches (serving LoRA &amp; training boundary dump)</strong></summary>

The TensorFold Zig patches are split so serving users never need training/dump code, and use the reserved `9000+` numbering range so they never collide with Mia's upstream `00xx`/`01xx` series:

- **Mia's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`v1.6.1`, `TP=2`, tested & benchmarked):**
  - *Serving only:* Copy [`patches/mia-1214/9000-dsv41-lora-serving.patch`](patches/mia-1214/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214/start-sh-lora-overlay.patch`](patches/mia-1214/start-sh-lora-overlay.patch) to `start.sh`. Run `DERISKED=1 LORA_OVERLAY="$HOME/models/DeepSeek-V4.1-Flash-1214-DERISKED-Penance" ./start.sh restart`.
  - *Training boundary dump:* Also copy [`patches/mia-1214/9001-dsv41-cat-dump.patch`](patches/mia-1214/9001-dsv41-cat-dump.patch) into `zig/patches-upstream/` (stacks cleanly on `9000`) to add `tf-dsv41 cat-dump` emitting canonical `.safetensors` boundary files + `.logits.safetensors` reference probes + `producer.json` at cuts `20, 24, 28, 32, 36` or post-Engram `15..19`.
- **Mia's [`DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) (`b08c3201e943`, `TP=1`, `1.55 bpw`, offline-verified):**
  - Copy [`patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch`](patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214-one-spark/start-sh-lora-overlay.patch`](patches/mia-1214-one-spark/start-sh-lora-overlay.patch) to `start.sh`.
- **Verify patch stacks:** `uv run python scripts/verify_mia_patches.py --recipe all`.
- **Legacy formats:** Legacy `CATBIN01/02/03` caches and `DeepSeek-V4.1-Flash-1017` single-file adapters remain archived under git tags [`v0.1.0`](https://github.com/soumyarupsarkar/catpt/tree/v0.1.0) and `v0.2.x`.

</details>

---

## References & Acknowledgments

- **Prior Art:**
  - Yuhan Liu, Saurabh Agarwal, and Shivaram Venkataraman, [*"AutoFreeze: Automatically Freezing Model Blocks to Accelerate Fine-tuning"*](https://arxiv.org/abs/2102.01386), 2021.
  - Jon Saad-Falcon, Amanpreet Singh, Luca Soldaini, Mike D'Arcy, Arman Cohan, and Doug Downey, [*"Embedding Recycling for Language Models"*](https://arxiv.org/abs/2207.04993), Findings of the Association for Computational Linguistics: EACL 2023.
  - Nan Chen, Soledad Villar, and Soufiane Hayou, [*"Precision-Aware Learning Rate Transfer Across Block Count in LLM Post-Training"*](https://arxiv.org/abs/2611.31166) (TipSweep), 2026.
  - [`UnstableLlama/exl3-qlora`](https://github.com/UnstableLlama/exl3-qlora) (QLoRA fine-tuning directly on EXL3-quantized models, built on ExLlamaV3).
- **Checkpoints & Quantization:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw), [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), and [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3).
- **Serving & Recipes:** [TensorFold](https://github.com/ashhart/TensorFold), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [vLLM (`#57245`)](https://github.com/vllm-project/vllm/pull/57245), [Bertholomus `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig), and [`soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold).
- **Downstream Case Study:** [Penance](https://github.com/soumyarupsarkar/penance) (`AgentDojo v1.2.1`, `SEP`, `Canary`, `HarmBench`, `JailbreakBench`, `XSTest-Safe`).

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
