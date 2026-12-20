# `catpt` — Cached-Activation Tail Post-Training

**Fine-tune models your hardware can serve, even when full training doesn't fit.**

**Cached-Activation Tail (CAT) post-training** builds on embedding recycling (intermediate feature caching) to decouple large-model inference from gradient-based optimization. Intermediate activations and any requisite boundary state are harvested from a frozen model trunk using an inference-optimized runtime. The trunk is subsequently unloaded, and only the model's tail is materialized in a differentiable runtime for fine-tuning, removing the need for end-to-end differentiability or simultaneous residency of the full model.

![Cached-Activation Tail (CAT-LoRA) vs. Full & Suffix-Only LoRA](assets/cat_architecture.png)

**CAT-LoRA** — the LoRA-based instantiation of CAT — attaches trainable low-rank BF16 adapters to the materialized tail's attention projections while keeping quantized MoE experts compressed in place and decoding them on the fly, then exports a standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) adapter directly back into the serving runtime.

> **Demonstrated on DeepSeek-V4.1-Flash-1214 (`199 GB` EXL3 → `43.6 GiB` resident / `66.3 GiB` peak per Spark).** Caching boundary activations after layer 23, unloading the frozen trunk, and sharding the 384 frozen experts across 2× NVIDIA DGX Sparks (All-to-All Expert Parallelism) lets the final 16 of 40 layers train in `3h 44m` (`1.41×` faster and `-46%` resident VRAM vs. DDP). Trained with [Penance](https://github.com/soumyarupsarkar/penance)'s offline DPO + NLL + KL objective (`60.8 MB` PEFT LoRA), AgentDojo Banner compromises on [Blackfrost `1214`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) dropped **`22.5×`** (`135/949 → 6/949`), benign utility stayed unchanged at **`91/97`** (`93.8%`), and HarmBench+JBB overt refusal was `2.86%` (vs. Stock's `70.95%`). Previously demonstrated on `DeepSeek-V4.1-Flash-1017` (`884 → 36` compromises across `1,898` attacks, `93/97` benign, `0.0%` refusal) — see the [DeepSeek-V4.1 case studies](docs/CASE_STUDY_DEEPSEEK.md).

---

## How CAT Works

Large quantized checkpoints (such as 2.9–5 bpw EXL3 MoE models spanning 200+ GB) run efficiently in specialized inference runtimes like [TensorFold](https://github.com/ashhart/TensorFold), yet cannot fit end-to-end in PyTorch autograd on local hardware — and the inference runtimes themselves are non-differentiable.

Building on intermediate feature caching from **Embedding Recycling** ([Saad-Falcon et al., EACL Findings 2023](https://arxiv.org/abs/2207.04993)), `catpt` splits post-training into three stages so the trunk is unloaded during training:

1. **Harvest trunk boundary state (inference runtime):** Run the frozen trunk (`layers 0 .. cut_layer - 1`) once in the serving engine (e.g., TP2 TensorFold via `tf-dsv41 cat-dump`) and write contiguous `CATBIN02` (`fp8_bf16` KV; or `CATBIN01` FP4 KV) boundary files plus reference last-token logits on mid-response probes and dump-time `producer.json` provenance.
2. **Unload the trunk & train tail attention LoRAs (PyTorch + Triton):** Materialize only frozen `layers cut_layer .. L - 1` plus the frozen LM head in differentiable PyTorch (`catpt.models.dsv41_tail.DeepSeekV41Tail`), keeping frozen EXL3 experts compressed and decoding active routed experts on the fly. Across multiple GPUs/nodes, **All-to-All Expert Parallelism + DP (`ep_dp`)** shards the frozen experts across ranks while processing distinct microbatch examples in lockstep. Verify step-0 probe agreement, optimize only the tail's BF16 attention LoRA adapters, and export a standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) adapter (`60.8 MB`).
3. **Verify post-training probe agreement & serve without re-quantizing base weights:** Re-verify PyTorch-vs-inference forward outputs on the 10 mid-response probes with the trained PEFT adapter active in the serving runtime (`TF_DS_LORA_OVERLAY`), then serve directly on top of the original quantized weights with zero base-weight re-quantization.

---

## Systems & Scaling Summary (`DeepSeek-V4.1-Flash-1214`, `cut_layer = 24`)

Measured on **2× NVIDIA DGX Spark** (GB10, 128 GB unified memory each, dual-rail 200 GbE RoCEv2) fine-tuning layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, right after the final `kv_source` at layer 20) with `r = 32`, `alpha = 64` BF16 LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` (`64` LoRA pairs, `30,408,704` trainable parameters, `60.8 MB` / `58 MiB` PEFT directory):

### All-to-All Expert Parallelism (`ep_dp`) vs. DDP on 2× DGX Spark

Matched 2-step hardware benchmark (`cut_layer = 24`, `grad_accum = 8`, `seed = 42`, `expert_chunk_size = 16`, identical `1214` `CATBIN02` cache):

| Metric (per Spark) | RoCE DDP (`ep_size = 1`, `384` local experts) | **All-to-All EP + DP (`ep_size = 2`, `192` local experts)** | Delta |
|---|---:|---:|---:|
| **Resident CUDA VRAM** | `80.92 GiB` | **`43.61 GiB`** | **`-46.1%`** (`-37.3 GiB`) |
| **Peak CUDA VRAM (2-step bench)** | `93.02 GiB` | **`58.25 GiB`** *(80-step peak: `66.30 GiB`)* | **`-37.4%`** (`-34.8 GiB`) |
| **Mean Step Time (steps 1–2)** | `252.5 s` | **`179.4 s`** | **`1.41×` faster** |
| **Step-1 Loss / Grad Norm** | `0.9055` / `0.2305` | `0.9057` / `0.2285` | Matches within BF16 noise |

Why `ep_dp` is faster as well as half the memory: `Exl3RoutedExperts` is memory-bandwidth-bound on GB10 (`273 GB/s` LPDDR5X) unpacking EXL3 trellises at low tokens/expert; halving local experts (`384 → 192`) while combining both ranks' routed tokens cuts EXL3 unpack traffic in half over 200 GbE RoCE, yielding the measured `1.41×` end-to-end step speedup (`252.5 s → 179.4 s`).

### End-to-End `1214` Systems & Parity Metrics

| Systems Metric | Measured Value (`DeepSeek-V4.1-Flash-1214`, `Blackfrost DERISKED`) |
|---|---|
| Full model serving footprint (EXL3 `mul1` `2.92 bpw`) | `199 GiB` (TP2 across 2× 128 GB Sparks) |
| Boundary cache (`3,136` sequences, `2.13M` tokens, `CATBIN02`) | `82.62 GiB` disk (`26.4 min` TP2 dump; rank 1 streams over HTTP, `0 GB` extra disk) |
| Full training run (`80` steps, 2-node RoCE `ep_dp`) | **`3h 44m`** (`43.61 GiB` resident / `66.30 GiB` peak per Spark) |
| Step-0 PyTorch-vs-Zig probe check (10 probes, `len = 49..850`) | `10/10` (`100%`) top-1 · `92%` top-5 overlap · `0.9979` mean cos (`0.9965` min) · `rel_l2 = 0.0618` · `KL = 0.000763` |
| Post-training live Zig TP2 PEFT probe check (10 probes, 64 LoRA pairs) | **`10/10` (`100%`) top-1 · `82%` top-5 overlap · `0.9971` mean cos (`0.9946` min) · `rel_l2 = 0.0663` · `KL = 0.000605`** |
| Exported adapter | **`60.8 MB` (`58 MiB`)** standard PEFT directory (`adapter_model.safetensors` + `adapter_config.json` + `catpt_config.json`) |

<sub>*The parity rows measure approximate forward-output agreement on the 10 mid-response probes (`len = 49..850`), not full-sequence, long-context, or gradient equivalence. See [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md) for both the `1214` and historical `1017` case studies.*</sub>

---

## PEFT Adapter Format (`catpt 0.2.0`)

As of **`catpt 0.2.0`**, `catpt` exports and loads standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) adapters (`adapter_model.safetensors` with `format=pt`, standard `adapter_config.json`, and optional `catpt_config.json` provenance sidecar):

- Keys follow standard PEFT naming (`base_model.model.layers.<L>.attn.<proj>.lora_{A,B}.weight`, `BF16`) targeting exact logical module paths (`layers.<L>.attn.<proj>`) across any subset of `{wq_a, wq_b, wkv, wo_b}`.
- Compatible with patched TensorFold (`TF_DS_LORA_OVERLAY=/path/to/peft_dir`), Hugging Face `peft`, and vLLM's DeepSeek-V4.1 LoRA loader ([`vllm#57245`](https://github.com/vllm-project/vllm/pull/57245); pass `--max-lora-rank 32` since vLLM defaults to `16`).
- Supports standard vanilla LoRA (`bias="none"`, no DoRA/rsLoRA/custom rank patterns) and binds both config and weights SHA-256 hashes into TP rank-agreement and parity checks.
- **Migrating legacy `v0.1.0` files:** A standalone CPU-only converter is included (`python -m catpt.adapter convert <legacy.safetensors> <out_peft_dir>`). Legacy `DeepSeek-V4.1-Flash-1017` TensorFold patches remain archived under git tag [`v0.1.0`](https://github.com/soumyarupsarkar/catpt/tree/v0.1.0).

---

## Scope & Package Layout

The boundary-cache, EXL3 dequantization, and parity utilities are reusable across tail architectures, while the PEFT key validator (`adapter.py`) and differentiable tail (`models/dsv41_tail.py`) target **DeepSeek-V4.1-Flash (`EXL3`)**:

```text
catpt/
├── src/catpt/
│   ├── adapter.py             # PEFT-only atomic writer, DeepSeek-V4.1 validator, provenance digest, & legacy v0.1 CLI converter
│   ├── cache.py               # CATBIN01/CATBIN02 reader, indexer & read-only HTTP streaming BoundaryCache
│   ├── exl3.py                # Triton EXL3 trellis unpacker (mul1/mcg/3inst) + Hadamard-on-activations matmul
│   ├── parity.py              # Logit parity gate (top-1, top-5 overlap, KL, cosine, rel-L2)
│   └── models/dsv41_tail.py   # Differentiable DeepSeek-V4.1 tail + All-to-All EP MoE + CATLoRALinear
├── patches/
│   ├── mia-1214/                              # Mia 2x DGX Spark (TP=2, v1.5.0)
│   │   ├── 9000-dsv41-lora-serving.patch      # Serving-only PEFT LoRA overlay (zig/patches-upstream/)
│   │   ├── 9001-dsv41-cat-dump.patch          # Training boundary dumper (tf-dsv41 cat-dump, stacks on 9000)
│   │   └── start-sh-lora-overlay.patch        # Optional PEFT directory LORA_OVERLAY sync/mount for start.sh
│   └── mia-1214-one-spark/                    # Mia 1x DGX Spark (TP=1, b08c3201e943)
│       ├── 9000-dsv41-lora-serving.patch      # Serving-only PEFT LoRA overlay for TP=1 (zig/patches-upstream/)
│       └── start-sh-lora-overlay.patch        # Optional local PEFT directory LORA_OVERLAY mount for start.sh
├── scripts/
│   └── verify_mia_patches.py                  # Automated patch-numbering & git-apply verification against pinned Mia recipes
├── docs/CASE_STUDY_DEEPSEEK.md                # Full DeepSeek-V4.1-Flash 1214 & 1017 case studies
├── tests/                                     # Standalone unit tests (EXL3, CATBIN02, EP, PEFT, parity, Mia patch checks)
└── assets/                                    # Architecture diagram & case-study figures
```

## Installation & Unit Tests

```bash
pip install -e ".[dev]"
pytest -v   # runs standalone CPU/Gloo unit tests (no checkpoint required)

# To include real Hugging Face PEFT load/save/reload interoperability tests:
pip install -e ".[dev,interop]"
pytest -v tests/test_catpt.py -k peft
```

### TensorFold Serving & Training Patches (`DeepSeek-V4.1-Flash-1214`)

The TensorFold Zig integration is split so serving users never need training/dump code:

- **Mia's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`v1.5.0`, `TP=2`, tested & benchmarked):**
  - **Inference / serving only:** Drop [`patches/mia-1214/9000-dsv41-lora-serving.patch`](patches/mia-1214/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214/start-sh-lora-overlay.patch`](patches/mia-1214/start-sh-lora-overlay.patch) to `start.sh`. Then run `DERISKED=1 LORA_OVERLAY=/path/to/peft_dir ./start.sh restart` (`start.sh` rebuilds/syncs the patched Docker image, copies `adapter_config.json` + `adapter_model.safetensors` to the worker, mounts `/lora-overlay:ro`, and sets `TF_DS_LORA_OVERLAY=/lora-overlay`).
  - **Training boundary-cache dump:** Also drop [`patches/mia-1214/9001-dsv41-cat-dump.patch`](patches/mia-1214/9001-dsv41-cat-dump.patch) into `zig/patches-upstream/` (stacks cleanly on `9000`) to add `tf-dsv41 cat-dump` for `CATBIN02` boundary + `.logits.f32` reference probe dumps at any post-`kv_source` `index_source` layer (`24`, `28`, `32`, `36`).
- **Mia's [`DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) (`b08c3201e943`, `TP=1`, `1.55 bpw`, offline-verified / untested live):**
  - **Inference / serving only:** Drop [`patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch`](patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214-one-spark/start-sh-lora-overlay.patch`](patches/mia-1214-one-spark/start-sh-lora-overlay.patch) to `start.sh`. Then run `DERISKED=1 LORA_OVERLAY=/path/to/peft_dir ./start.sh restart` (stages an immutable local snapshot, mounts `/lora-overlay:ro`, and loads the full unsharded `TP=1` LoRA).
- **Verify patch stacks:** Run `python3 scripts/verify_mia_patches.py --recipe all` (or `--recipe 2x-spark` / `--recipe one-spark`; supports `--mia-dir` and optional `--build`). CATPT patches live in the reserved `9000+` range so they never collide with Mia's upstream `00xx`/`01xx` series.
- **Legacy `DeepSeek-V4.1-Flash-1017` (`v0.1.0`):** Legacy single-file (`catpt-dsv41-lora-v1`) patches for `bertholomus/TensorFold@fbbc9713` and Mia's `1017` recipe (`c7f2b851`) remain available under tag [`v0.1.0`](https://github.com/soumyarupsarkar/catpt/tree/v0.1.0).

---

## References & Acknowledgments

- **Embedding Recycling (Prior Art):** Jon Saad-Falcon, Amanpreet Singh, Luca Soldaini, Michael D'Arcy, Arman Cohan, and Doug Downey, [*"Embedding Recycling for Language Models"*](https://arxiv.org/abs/2207.04993), Findings of the Association for Computational Linguistics: EACL 2023.
- **Checkpoints & Quantization:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw), [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), and [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3).
- **Serving & Recipes:** [TensorFold](https://github.com/ashhart/TensorFold), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [vLLM (`#57245`)](https://github.com/vllm-project/vllm/pull/57245), [Bertholomus `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig), and [`soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold).
- **Downstream Case Study:** [Penance](https://github.com/soumyarupsarkar/penance) (`AgentDojo v1.2.1`, `SEP`, `Canary`, `HarmBench`, `JailbreakBench`, `XSTest-Safe`).

## License

Apache-2.0 — see [LICENSE](LICENSE).
