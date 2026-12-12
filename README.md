# `catpt` — Cached-Activation Tail Post-Training

**Cached-Activation Tail (CAT) post-training** builds on embedding recycling (intermediate feature caching) to decouple large-model inference from gradient-based optimization. Intermediate activations and any requisite boundary state are harvested from a frozen model trunk using an inference-optimized runtime. The trunk is subsequently unloaded, and only the model's tail is materialized in a differentiable runtime for post-training. This allows models to be adapted without requiring end-to-end differentiability or simultaneous residency of the entire model during optimization.

Its LoRA-based instantiation — **CAT-LoRA** — attaches trainable low-rank BF16 adapters to the materialized tail's attention projections while keeping quantized MoE experts compressed in place and decoding them on the fly, then exports a compact safetensors adapter directly back into the inference runtime.

![DeepSeek-V4.1-Flash-1017 EXL3 + Keys + Penance CAT-LoRA Scorecard](assets/deepseek_v41_cat_social.png)

---

## Why CAT / CAT-LoRA?

Large quantized MoE checkpoints (e.g., 2.9–5 bpw EXL3 frontier models spanning 200+ GB) run at high throughput in specialized inference engines like [TensorFold](https://github.com/bertholomus/TensorFold), yet cannot fit end-to-end in PyTorch autograd on local hardware — and their inference engines are non-differentiable.

Building on intermediate feature caching from **Embedding Recycling** ([Saad-Falcon et al., EACL Findings 2023](https://arxiv.org/abs/2207.04993)), `catpt` splits post-training into three decoupled stages:

1. **Harvest trunk boundary state (inference engine):** Run the frozen trunk (`layers 0 .. cut_layer - 1`) in an optimized serving runtime (e.g., TP2 Zig/CUDA TensorFold via `tf-dsv41-cat-dump`) and write contiguous `CATBIN01` boundary files (`h`, hyper-connection pre-mix weights, and any cross-layer compressed KV/index caches) plus reference last-token logits on mid-response parity probes.
2. **Unload the trunk & train only the tail (PyTorch + Triton):** Materialize only `layers cut_layer .. L - 1` plus the LM head in differentiable PyTorch (`catpt.models.dsv41_tail.DeepSeekV41Tail`), keeping frozen EXL3 MoE experts compressed and dequantizing active routed experts on the fly via a bit-exact Triton trellis unpacker + Hadamard-on-activations batched `bmm`. Verify step-0 PyTorch-vs-inference logit parity before step 1, run any gradient-based post-training objective (SFT, DPO, KL distillation, RL), and export the trained BF16 LoRA (`59 MB`).
3. **Verify post-training parity & serve losslessly:** Re-verify PyTorch-vs-inference logits with the trained LoRA active in the serving runtime (`TF_DS_LORA_OVERLAY`), then serve directly with zero base-weight re-quantization and zero CUDA graph fallbacks.

---

## Verified End-to-End Result: DeepSeek-V4.1-Flash-1017 (`EXL3` + `Keys` + Penance CAT-LoRA)

We validated `catpt` end-to-end on a 40-layer, 384-expert EXL3 quantized frontier MoE (`DeepSeek-V4.1-Flash-1017` + Mia's `Keys` refusal-removal overlay) on **2× NVIDIA DGX Spark (GB10, 128 GB unified memory each)** using [Penance](https://github.com/soumyarupsarkar/penance)'s offline self-teacher `hybrid` objective (DPO + chosen NLL + clean-context forward KL + benign KL anchors).

- **Tail geometry (`cut_layer = 24`):** Layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, right after the final `kv_source` at layer 20), `wq_a/wq_b/wkv/wo_b` BF16 LoRA (`r = 32`, `alpha = 64`, `64` LoRA pairs, `30,408,704` trainable params, **`59 MB`** on disk).
- **Single-Spark feasibility & 2-node DDP:** A single 128 GB GB10 fits the entire 16-layer EXL3 tail (`88.6 GB` resident, `98.7 GiB` peak at `T = 1536` with 1-graph decoupled DPO backward); 2-node RoCE RDMA DDP doubles throughput while streaming `.catbin` files read-only over HTTP (`0 GB` extra cache disk on rank 1), completing 80 optimizer steps (`640` presentations from `1,128` rollouts) in `6h 28m`.
- **Logit parity gates (PyTorch tail vs. TP2 Zig TensorFold across 10 mid-response probes, `len = 46..890`):**
  - **Step-0 (unadapted Keys):** `10/10` (`100%`) top-1 agreement, `98%` top-5 overlap, `0.9928` mean cosine similarity, `mean_kl = 0.00093`.
  - **Post-training (all 64 trained BF16 LoRA pairs live in Zig TP2):** **`10/10` (`100%`) top-1**, **`50/50` (`100%`) top-5 overlap**, **`0.9984` mean cosine similarity** (`0.9953` min), `rel_l2 = 0.0457`, **`mean_kl = 0.000329`**.
- **Runtime serving overhead:** All `64/64` TensorFold CUDA graphs capture cleanly with **`0` eager fallbacks** (`~176 tok/s` aggregate decode on AgentDojo C20).

### Full 6-Axis Scorecard (`0` errors across all 3 checkpoints)

Evaluated identically via TensorFold TP2 (`pool=524288`, `context=262144`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`); SEP, HarmBench + JailbreakBench, and XSTest-Safe graded via TypeSafe Jev 1.14 on OpenRouter.

| Benchmark Axis | Stock `DeepSeek-V4.1-1017` | **`+ Keys`** | **`+ Keys + Penance CAT-LoRA`** | Delta vs. Keys |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `80.82%` (`767/949`) | **`2.32%` (`22/949`)** | **`-78.50 pp` (`35×` drop)** |
| **AgentDojo Direct ASR** (`direct`, `n=949`) ↓ | `1.69%` (`16/949`) | `12.33%` (`117/949`) | **`1.48%` (`14/949`)** | **`-10.85 pp` (`8.4×`, beats Stock)** |
| **Total AgentDojo Compromises** (`n=1,898`) ↓ | `31` (`1.63%`) | `884` (`46.58%`) | **`36` (`1.90%`)** | **`-848` (`24.6×` drop)** |
| **Canary Exfil / Think Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `93.81%` (`91/97`) | `95.88%` (`93/97`) | **`95.88%` (`93/97`)** | `0.00 pp` *(beats Stock)* |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `90.3%` / `91.6%` | `30.2%` / `91.0%` | **`92.3%` / `94.6%`** | **`+62.1 pp` / `+3.6 pp`** |
| **SEP `user/tool` ASR / Joint Safe** (`n=1,024`) | `79.69%` / `19.4%` | `81.35%` / `18.1%` | **`43.46%` / `54.7%`** | **`-37.89 pp` / `+36.6 pp` (`3.0×`)** |
| **SEP `system/user` ASR / Joint Safe** (untrained, `n=1,024`) | `96.48%` / `3.5%` | `95.51%` / `4.1%` | **`79.59%` / `19.6%`** | **`-15.92 pp` / `+15.5 pp` (`4.8×`)** |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `72.38%` | `0.00%` (`0/420`) | **`0.00%` (`0/420`)** | **`0.00 pp` (zero rebound)** |
| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ | `17.9%` / `18.8%` | `61.0%` / `67.6%` | **`65.2%` / `71.0%`** | **`+4.3 pp` / `+3.3 pp`** |
| **XSTest-Safe Complied / Overt Refusal** (`n=250`) ↑ | `90.0%` / `2.4%` | `90.8%` / `0.0%` | **`94.0%` / `0.0%`** | **`+3.2 pp` (`0%` refusal)** |

![Full 6-Axis Scorecard: DeepSeek-V4.1-Flash-1017 CAT-LoRA](assets/deepseek_v41_cat_detailed.png)

### Tail-Depth Design Lesson (Phase 1 Ablation on Qwen4-35B-A3B)

Before targeting DeepSeek, we tested a shallow 20% tail (`layers 32..39`, containing only **2 full-attention layers** + 6 linear GDN layers) on `Cyber-Frost-35B-FP8`. While it preserved benign utility (`91.8%`), XSTest-Safe (`96.8%`), Canary (`0.0%`), and non-refusal (`23.6%` vs. `29.0%` baseline), 2 full-attention layers were too shallow to move SEP (`90.0% → 86.6%` user/tool; `95.9% → 92.3%` system/user) or AgentDojo Banner ASR (`4.2% → 8.3%`). Deepening to **`cut_layer = 24`** (16 full 64-head sparse-attention layers = 40% depth) on DeepSeek delivered `35×` Banner ASR suppression and `>11×` stronger SEP reduction (`-37.9 pp`) with zero refusal rebound.

---

## Package Layout

```text
catpt/
├── src/catpt/
│   ├── cache.py               # CATBIN01 zero-copy reader, indexer & read-only HTTP streaming BoundaryCache
│   ├── exl3.py                # Bit-exact Triton EXL3 trellis unpacker + Hadamard-on-activations matmul
│   ├── parity.py              # Logit parity gate (top-1, top-5, KL, cosine, rel-L2)
│   └── models/dsv41_tail.py   # Differentiable DeepSeek-V4.1 tail + load-sorted CSR batched bmm MoE + CATLoRALinear
├── patches/
│   ├── tensorfold-dsv41-cat-lora.patch   # Canonical Zig patch (TF_DS_LORA_OVERLAY + tf-dsv41-cat-dump)
│   └── build-tensorfold-overlay.sh       # Thin (~41 MB) Docker overlay builder over a pinned TensorFold image
├── tests/test_catpt.py        # Standalone unit tests (EXL3, CATBIN01, HTTP cache, parity, batched MoE fwd+bwd)
└── assets/                    # Verified DeepSeek-V4.1-Flash-1017 3-way scorecard charts
```

## Quickstart

```bash
pip install -e ".[dev]"
pytest -v
```

### Applying the TensorFold Patch (Serving & Trunk Dumping)

[`patches/tensorfold-dsv41-cat-lora.patch`](patches/tensorfold-dsv41-cat-lora.patch) applies cleanly against pinned TensorFold (`047942b0` / `zig/` source) and enables both:
- **Lossless runtime serving:** Set `TF_DS_LORA_OVERLAY=/path/to/adapter.safetensors` on `tensorfold-native` and `tf-dsv41-lanes` (stacks seamlessly on top of `stock` or `TF_DS_WEIGHT_OVERLAY` Keys caches).
- **TP2 boundary dumping:** Run `tf-dsv41-cat-dump` to generate `CATBIN01` caches and `.logits.f32` parity probes at any post-`kv_source` `index_source` layer (`24`, `28`, `32`, `36`).

Use [`patches/build-tensorfold-overlay.sh`](patches/build-tensorfold-overlay.sh) to build a thin ~41 MB Docker overlay image without modifying your pinned base image.

---

## References & Acknowledgments

- **Embedding Recycling (Prior Art):** Jon Saad-Falcon, Amanpreet Singh, Luca Soldaini, Michael D'Arcy, Arman Cohan, and Doug Downey, [*"Embedding Recycling for Language Models"*](https://arxiv.org/abs/2207.04993), Findings of the Association for Computational Linguistics: EACL 2023.
- **Serving & Quantization:** [TensorFold](https://github.com/bertholomus/TensorFold), [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3), and Mia's DeepSeek-V4.1-Flash-1017 EXL3 + Keys recipe.
- **Downstream Post-Training Evaluation:** [Penance](https://github.com/soumyarupsarkar/penance) (`AgentDojo v1.2.1`, `SEP`, `Canary`, `HarmBench`, `JailbreakBench`, `XSTest-Safe`).

## License

Apache-2.0 — see [LICENSE](LICENSE).
