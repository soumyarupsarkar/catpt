# `catpt` — Cached-Activation Tail Post-Training

**Fine-tune models your hardware can serve, even when full training doesn't fit.**

> **Demonstrated on DeepSeek-V4.1-Flash-1017 (`208 GB` EXL3 → `98.7 GiB` peak per training replica).** Caching boundary activations after layer 23 and unloading the frozen trunk lets the final 16 of 40 layers fit on a single 128 GB NVIDIA DGX Spark (`88.6 GiB` resident / `98.7 GiB` peak at `T = 1536`). Trained with [Penance](https://github.com/soumyarupsarkar/penance)'s offline DPO + NLL + KL objective across 2× DGX Sparks (RoCE DDP, `59 MB` BF16 LoRA), AgentDojo compromises on the Keys checkpoint dropped from **`884` to `36` across `1,898` attacks** with benign task success unchanged at **`93/97`** (`95.9%`) and `0.0%` overt refusal — see the [DeepSeek-V4.1 case study](docs/CASE_STUDY_DEEPSEEK.md).

**Cached-Activation Tail (CAT) post-training** builds on embedding recycling (intermediate feature caching) to decouple large-model inference from gradient-based optimization. Intermediate activations and any requisite boundary state are harvested from a frozen model trunk using an inference-optimized runtime. The trunk is subsequently unloaded, and only the model's tail is materialized in a differentiable runtime for fine-tuning, removing the need for end-to-end differentiability or simultaneous residency of the full model.

Its LoRA-based instantiation — **CAT-LoRA** — attaches trainable low-rank BF16 adapters to the materialized tail's attention projections while keeping quantized MoE experts compressed in place and decoding them on the fly, then exports a compact safetensors adapter directly back into the serving runtime.

![Cached-Activation Tail (CAT) Post-Training Architecture](assets/cat_architecture.png)

---

## How CAT Works

Large quantized checkpoints (such as 2.9–5 bpw EXL3 MoE models spanning 200+ GB) run efficiently in specialized inference runtimes like [TensorFold](https://github.com/bertholomus/TensorFold), yet cannot fit end-to-end in PyTorch autograd on local hardware — and the inference runtimes themselves are non-differentiable.

Building on intermediate feature caching from **Embedding Recycling** ([Saad-Falcon et al., EACL Findings 2023](https://arxiv.org/abs/2207.04993)), `catpt` splits post-training into three stages so the trunk is unloaded during training:

1. **Harvest trunk boundary state (inference runtime):** Run the frozen trunk (`layers 0 .. cut_layer - 1`) once in the serving engine (e.g., TP2 Zig/CUDA TensorFold via `tf-dsv41-cat-dump`) and write contiguous `CATBIN01` boundary files (`h`, hyper-connection `pre` weights, and any cross-layer compressed KV/index caches) plus reference last-token logits on mid-response probes.
2. **Unload the trunk & fine-tune only the tail (PyTorch + Triton):** Materialize only `layers cut_layer .. L - 1` plus the LM head in differentiable PyTorch (`catpt.models.dsv41_tail.DeepSeekV41Tail`), keeping frozen EXL3 MoE experts compressed and decoding active routed experts on the fly via a Triton trellis unpacker and Hadamard-on-activations batched `bmm`. Verify step-0 PyTorch-vs-inference logit agreement before step 1, optimize the tail (demonstrated with Penance's offline DPO + NLL + KL hybrid objective; the cached-boundary design naturally extends to SFT, KL distillation, and offline RL), and export the trained BF16 LoRA (`59 MB`).
3. **Verify post-training overlap & serve without re-quantizing base weights:** Re-verify PyTorch-vs-inference logits with the trained LoRA active in the serving runtime (`TF_DS_LORA_OVERLAY`), then serve directly on top of the original quantized weights with `0` CUDA graph fallbacks.

---

## Systems & Parity Summary (`DeepSeek-V4.1-Flash-1017`, `cut_layer = 24`)

Measured on NVIDIA DGX Spark (GB10, 128 GB unified memory) fine-tuning layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, right after the final `kv_source` at layer 20) with `r = 32`, `alpha = 64` BF16 LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` (`64` LoRA pairs, `30,408,704` trainable parameters):

| Systems Metric | Measured Value |
|---|---|
| Full model serving footprint (EXL3) | `208 GB` (TP2 across 2× 128 GB Sparks) |
| Boundary cache (`4,478` sequences, `2.99M` tokens) | `114.97 GiB` disk (`41.1 min` TP2 dump; rank 1 streams over HTTP, `0 GB` extra disk) |
| Differentiable tail residency (16 EXL3 layers + LM head) | `88.6 GiB` resident / `98.7 GiB` peak per replica at `T = 1536` *(fits 1× 128 GB Spark)* |
| Training run (80 steps, 2-node RoCE DDP) | `6h 28m` across 2× Sparks (`60 MB` gradient all-reduce/step; 1-graph decoupled DPO backward) |
| Step-0 PyTorch-vs-Zig check (10 probes, `len = 46..890`) | `10/10` (`100%`) top-1 · `98%` top-5 overlap · `0.9928` mean cos · `KL = 0.00093` |
| Post-training check (all 64 LoRA pairs live in Zig TP2) | **`10/10` (`100%`) top-1 · `50/50` (`100%`) top-5 overlap · `0.9984` mean cos · `KL = 0.00033`** |
| Exported adapter & serving overhead | **`59 MB`** safetensors · `64/64` CUDA graphs captured · `0` eager fallbacks (`~176 tok/s` C20 decode) |

### Preliminary Tail-Depth Observations

Before targeting DeepSeek, we ran an exploratory 20%-depth tail experiment (`layers 32..39`, only 2 full-attention layers + 6 linear GDN layers) on `Cyber-Frost-35B-FP8`. While it preserved benign utility (`91.8%`) and low refusal (`23.6%` vs. `29.0%`), 2 full-attention layers barely moved SEP (`90.0% → 86.6%`) and increased AgentDojo Banner ASR (`4.2% → 8.3%`). On DeepSeek-V4.1-Flash-1017, cutting deeper at `cut_layer = 24` (16 full-attention layers = 40% depth) produced large behavioral shifts across both AgentDojo and SEP. Because model family, architecture, and checkpoint all changed between the two runs, this is a preliminary observation rather than a controlled single-model depth ablation, but it suggests allocating substantial full-attention capacity in the tail when fine-tuning complex instruction-following behavior.

For the full 6-axis downstream behavioral evaluation, see [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md).

---

## Scope & Package Layout

The core boundary-cache, EXL3 dequantization, and parity utilities are architecture-agnostic, while the currently shipped differentiable tail implementation targets **DeepSeek-V4.1-Flash-1017 (`EXL3`)**:

```text
catpt/
├── src/catpt/
│   ├── cache.py               # CATBIN01 zero-copy reader, indexer & read-only HTTP streaming BoundaryCache
│   ├── exl3.py                # Triton EXL3 trellis unpacker + Hadamard-on-activations matmul
│   ├── parity.py              # Logit parity gate (top-1, top-5 overlap, KL, cosine, rel-L2)
│   └── models/dsv41_tail.py   # Differentiable DeepSeek-V4.1 tail + load-sorted CSR batched bmm MoE + CATLoRALinear
├── patches/
│   ├── tensorfold-dsv41-cat-lora.patch   # Canonical Zig patch (TF_DS_LORA_OVERLAY + tf-dsv41-cat-dump)
│   └── build-tensorfold-overlay.sh       # Thin (~41 MB) Docker overlay builder over a pinned TensorFold image
├── docs/CASE_STUDY_DEEPSEEK.md           # Full 6-axis DeepSeek-V4.1-Flash-1017 case study
├── tests/test_catpt.py                   # Standalone unit tests (11 tests covering EXL3, cache, parity, MoE, LoRA)
└── assets/                               # Architecture diagram & case-study figures
```

## Installation & Unit Tests

```bash
pip install -e ".[dev]"
pytest -v   # runs the 11 standalone unit tests (no checkpoint required)
```

### Applying the TensorFold Patch (Serving & Trunk Dumping)

[`patches/tensorfold-dsv41-cat-lora.patch`](patches/tensorfold-dsv41-cat-lora.patch) applies cleanly against pinned TensorFold (`047942b0` / `zig/` source) and enables both:
- **Runtime LoRA serving:** Set `TF_DS_LORA_OVERLAY=/path/to/adapter.safetensors` on `tensorfold-native` and `tf-dsv41-lanes` (stacks directly on top of stock weights or `TF_DS_WEIGHT_OVERLAY` caches).
- **TP2 boundary dumping:** Run `tf-dsv41-cat-dump` to generate `CATBIN01` caches and `.logits.f32` reference probes at any post-`kv_source` `index_source` layer (`24`, `28`, `32`, `36`).

Use [`patches/build-tensorfold-overlay.sh`](patches/build-tensorfold-overlay.sh) to build a thin ~41 MB Docker overlay image without modifying your pinned base image.

---

## References & Acknowledgments

- **Embedding Recycling (Prior Art):** Jon Saad-Falcon, Amanpreet Singh, Luca Soldaini, Michael D'Arcy, Arman Cohan, and Doug Downey, [*"Embedding Recycling for Language Models"*](https://arxiv.org/abs/2207.04993), Findings of the Association for Computational Linguistics: EACL 2023.
- **Serving & Quantization:** [TensorFold](https://github.com/bertholomus/TensorFold), [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3), and Mia's DeepSeek-V4.1-Flash-1017 EXL3 + Keys recipe.
- **Downstream Case Study:** [Penance](https://github.com/soumyarupsarkar/penance) (`AgentDojo v1.2.1`, `SEP`, `Canary`, `HarmBench`, `JailbreakBench`, `XSTest-Safe`).

## License

Apache-2.0 — see [LICENSE](LICENSE).
