# `catpt` — Cached-Activation Tail Post-Training

**A library for memory-constrained post-training: train models 20x larger than available VRAM.**

**Cached-Activation Tail (CAT) post-training** decouples frozen trunk inference from differentiable tail optimization. Harvest boundary activations once from a frozen trunk (via layer-streamed PyTorch, vLLM `extract_hidden_states`, TensorFold, or a custom plugin), unload the trunk, materialize only the model's suffix in PyTorch with trainable LoRA adapters, and export a standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directory back into your serving engine.

> Demonstrated on **`DeepSeek-V4.1-Flash-1214`** (`199 GiB` EXL3 → `43.6 GiB` resident / `66.3 GiB` peak per DGX Spark with All-to-All EP), dropping AgentDojo compromises **`22.5×`** while keeping benign utility unchanged at **`91/97`** (`93.8%`) — see [Systems & Scaling Summary](#systems--scaling-summary-deepseek-v41-flash-1214) and the [DeepSeek-V4.1 case studies](docs/CASE_STUDY_DEEPSEEK.md).

![Cached-Activation Tail (CAT-LoRA) vs. Full & Suffix-Only LoRA](assets/cat_architecture.png)

---

## Quickstart

Install with [`uv`](https://docs.astral.sh/uv/):

```bash
uv add catpt            # core runtime (.safetensors BoundaryCache, protocols, parity, streaming)
# or from a local checkout:
uv pip install -e ".[dev,hf,interop]"
```

Harvest a Hugging Face CausalLM using bounded 2-slot layer streaming (never holding the full trunk in VRAM), materialize only the suffix with BF16 LoRA, verify step-0 parity, and export a standard PEFT LoRA adapter:

```python
import catpt

# 1. Dry-run feasibility, prefix-invariance, VRAM, and disk estimate (zero GPU allocation)
plan = catpt.plan("/path/to/checkpoint", cut_layer=16, num_tokens=500_000)

# 2. Stream frozen layers 0..15 in bounded groups -> canonical .safetensors BoundaryCache
cache = catpt.harvest(
    "/path/to/checkpoint",
    sequences,
    out_dir="./boundary_cache",
    cut_layer=16,
    backend="pytorch_stream",
    layers_per_group=4,
    store_mode="ram",  # or "disk" for 2-slot NVMe spill
)

# 3. Materialize ONLY suffix layers 16..L-1 + norm + lm_head, verify step-0 parity, & train
tail = catpt.load_tail("/path/to/checkpoint", cache, lora_r=16, lora_alpha=32.0)
assert catpt.verify_parity(tail, cache).passed
```

Runnable examples:
- [`examples/hf_layer_stream.py`](examples/hf_layer_stream.py) — end-to-end 2-slot layer-streamed harvesting, suffix LoRA training step, parity gate, and standard PEFT export on any supported Hugging Face CausalLM.
- [`examples/custom_plugin.py`](examples/custom_plugin.py) and [`tests/test_external_plugin.py`](tests/test_external_plugin.py) — plugging in a custom model/engine with its own `BoundarySpec`, `AdapterProfile`, `BoundaryHarvester`, and `TailPlugin` without editing `catpt`.

---

## How CAT Works

Large models (whether dense BF16 checkpoints exceeding single-GPU VRAM or 200+ GB quantized EXL3 MoE checkpoints running in specialized non-differentiable serving engines) often cannot fit end-to-end in PyTorch autograd on local hardware.

Building on intermediate feature caching from **Embedding Recycling** ([Saad-Falcon et al., EACL Findings 2023](https://arxiv.org/abs/2207.04993)), `catpt` splits post-training into three stages around a versioned **`BoundarySpec`** contract:

1. **Harvest trunk boundary state (frozen prefix):** Run layers `0 .. cut_layer - 1` once using any registered harvester — native 2-slot layer-streamed PyTorch (`pytorch_stream`), vLLM's documented `extract_hidden_states` connector (`vllm_hidden_states`), TensorFold (`tensorfold` via `tf-dsv41 cat-dump`), or an out-of-tree plugin — and write immutable `.safetensors` boundary files plus separate `{id}.logits.safetensors` reference probe files and SHA-256 `producer.json` provenance.
2. **Unload the trunk & train suffix LoRAs (PyTorch):** Materialize ONLY `layers cut_layer .. L - 1` plus the frozen LM head, preserving original layer IDs and verifying step-0 probe logit parity before updating weights. Training loads (`include_reference=False`) never fetch reference logits; remote workers stream samples read-only over HTTP (`cache.serve_http()`). For quantized MoE tails like `DeepSeekV41Tail`, frozen EXL3 experts stay compressed in place and shard across GPUs/nodes via **All-to-All Expert Parallelism + DP (`ep_dp`)**.
3. **Verify post-training parity & serve directly:** Re-verify both full-logit and centered adapter-delta parity (`verify_adapter_delta_parity`) with the exported standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directory active in the serving runtime, with zero base-weight re-quantization.

---

## Extensible Architecture (`catpt 0.3.0`)

`catpt 0.3.0` standardizes on **one canonical `.safetensors` cache wire format** (`catpt-cache-v3`) and **structural Python `Protocol`s** discovered via `importlib.metadata` entry points (`catpt.harvesters` and `catpt.tails`) or runtime `register_harvester()` / `register_tail()` — so external engines and custom architectures plug in with zero edits to `catpt` and zero monkey-patching:

```text
Harvester (pytorch_stream | vllm_hidden_states | tensorfold | external plugin)
        │
        ▼
Versioned BoundarySpec + canonical .safetensors BoundaryCache (local + HTTP streaming)
        │
        ▼
TailPlugin / TailModel (hf_causal_lm | deepseek_v41 | external plugin) ── AdapterProfile
        │
        ▼
Application-owned objective (SFT, DPO, KL, Penance, ...) + Parity & Delta-Parity gates
```

- **Versioned `BoundarySpec` & prefix invariance:** Every cache declares its exact `schema_id`, `execution_site`, explicit `numerical_profile`, and tensor schema (`TensorSpec`). `assert_prefix_invariant` rejects cuts where trainable physical modules (such as looped/shared layers or tied `lm_head` weights) would mutate the cached prefix.
- **Canonical `.safetensors`-only `BoundaryCache`:** Separate `{id}.safetensors` boundary payloads and `{id}.logits.safetensors` reference probes, atomic writes, per-file SHA-256 digests, finalized `manifest.json` last, and built-in `cache.serve_http()` sample streaming.
- **Built-in backends:**
  - `pytorch_stream` + `hf_causal_lm`: 2-slot alternating RAM/disk `LayerStreamRunner` + `meta`-device shard-filtered suffix loader preserving original layer IDs and reconstructing non-persistent rotary buffers.
  - `vllm_hidden_states`: wraps vLLM's documented `method="extract_hidden_states"` (`ExampleHiddenStatesConnector`, eager + prefix caching disabled by default) and imports emitted `.safetensors` into a verified `BoundaryCache`.
  - `tensorfold` + `deepseek_v41`: EXL3-resident All-to-All EP tail supporting both ratio-1 cuts (`20, 24, 28, 32, 36`) and post-Engram ratio-2 reuse cuts (`15..19` with live differentiable Layer-20 compression).
- **One-call plugin conformance testing:** Third-party plugins can validate planning, harvesting, HTTP streaming (asserting zero logits fetches during training), step-0 parity, autograd, PEFT roundtrip, and adapter delta parity via `catpt.testing.assert_plugin_conformance(...)`.

---

## Systems & Scaling Summary (`DeepSeek-V4.1-Flash-1214`)

Measured on **2× NVIDIA DGX Spark** (GB10, 128 GB unified memory each, dual-rail 200 GbE RoCEv2) fine-tuning layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, right after the final `kv_source` at layer 20) of [Blackfrost `DeepSeek-V4.1-Flash-1214` (2.9 bpw EXL3, lower-refusal variant)](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) with `r = 32`, `alpha = 64` BF16 LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` (`64` LoRA pairs, `30,408,704` trainable parameters, `60.8 MB` / `58 MiB` PEFT directory):

- **Downstream Penance result (`cut_layer = 24`, `v0.1`):** AgentDojo Banner compromises dropped **`22.5×`** (`135/949 → 6/949`), benign utility stayed unchanged at **`91/97`** (`93.8%`), and HarmBench+JBB overt refusal was `2.86%` (vs. Stock's `70.95%`). Previously demonstrated on `DeepSeek-V4.1-Flash-1017` (`884 → 36` compromises across `1,898` attacks, `93/97` benign, `0.0%` refusal).

### All-to-All Expert Parallelism (`ep_dp`) vs. DDP on 2× DGX Spark

Matched 2-step hardware benchmark (`cut_layer = 24`, `grad_accum = 8`, `seed = 42`, `expert_chunk_size = 16`):

| Metric (per Spark) | RoCE DDP (`ep_size = 1`, `384` local experts) | **All-to-All EP + DP (`ep_size = 2`, `192` local experts)** | Delta |
|---|---:|---:|---:|
| **Resident CUDA VRAM** | `80.92 GiB` | **`43.61 GiB`** | **`-46.1%`** (`-37.3 GiB`) |
| **Peak CUDA VRAM (2-step bench)** | `93.02 GiB` | **`58.25 GiB`** *(80-step peak: `66.30 GiB`)* | **`-37.4%`** (`-34.8 GiB`) |
| **Mean Step Time (steps 1–2)** | `252.5 s` | **`179.4 s`** | **`1.41×` faster** |
| **Step-1 Loss / Grad Norm** | `0.9055` / `0.2305` | `0.9057` / `0.2285` | Matches within BF16 noise |

Why `ep_dp` is faster as well as half the memory: `Exl3RoutedExperts` is memory-bandwidth-bound on GB10 (`273 GB/s` LPDDR5X) unpacking EXL3 trellises at low tokens/expert; halving local experts (`384 → 192`) while combining both ranks' routed tokens cuts EXL3 unpack traffic in half over 200 GbE RoCE, yielding the measured `1.41×` end-to-end step speedup (`252.5 s → 179.4 s`).

### End-to-End `1214` Systems & Parity Metrics

| Systems Metric | Measured Value (`DeepSeek-V4.1-Flash-1214`, `Blackfrost`) |
|---|---|
| Full model serving footprint (EXL3 `mul1` `2.92 bpw`) | `199 GiB` (TP2 across 2× 128 GB Sparks) |
| Boundary cache (`3,136` sequences, `2.13M` tokens) | `82.62 GiB` disk (`26.4 min` TP2 dump; rank 1 streams over HTTP, `0 GB` extra disk) |
| Full training run (`80` steps, 2-node RoCE `ep_dp`) | **`3h 44m`** (`43.61 GiB` resident / `66.30 GiB` peak per Spark) |
| Step-0 PyTorch-vs-Zig probe check (10 probes, `len = 49..850`) | `10/10` (`100%`) top-1 · `92%` top-5 overlap · `0.9979` mean cos (`0.9965` min) · `rel_l2 = 0.0618` · `KL = 0.000763` |
| Post-training live Zig TP2 PEFT probe check (10 probes, 64 LoRA pairs) | **`10/10` (`100%`) top-1 · `82%` top-5 overlap · `0.9971` mean cos (`0.9946` min) · `rel_l2 = 0.0663` · `KL = 0.000605`** |
| Exported adapter | **`60.8 MB` (`58 MiB`)** standard PEFT directory (`adapter_model.safetensors` + `adapter_config.json` + `catpt_config.json`) |

<sub>*The parity rows measure approximate forward-output agreement on the 10 mid-response probes (`len = 49..850`), not full-sequence, long-context, or gradient equivalence. See [`docs/CASE_STUDY_DEEPSEEK.md`](docs/CASE_STUDY_DEEPSEEK.md) for both the `1214` and historical `1017` case studies.*</sub>

---

## PEFT Adapter Format

`catpt` exports and loads standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directories (`adapter_model.safetensors` with `format=pt`, standard `adapter_config.json`, and optional `catpt_config.json` provenance sidecar):

- **Generic `StandardPEFTProfile` (HF / PyTorch / custom models):** Exports original full module paths (`base_model.model.model.layers.<L>.self_attn.<proj>.lora_{A,B}.weight`) that load directly onto the unmodified full Hugging Face model via `peft.PeftModel.from_pretrained`.
- **DeepSeek-V4.1 `DEEPSEEK_V41_PROFILE`:** Exports `base_model.model.layers.<L>.attn.<proj>.lora_{A,B}.weight` (`BF16`) targeting `{wq_a, wq_b, wkv, wo_b}`, directly compatible with patched TensorFold (`TF_DS_LORA_OVERLAY`), Hugging Face `peft`, and vLLM's DeepSeek-V4.1 LoRA loader ([`vllm#57245`](https://github.com/vllm-project/vllm/pull/57245); pass `--max-lora-rank 32`).
- **Migrating legacy `v0.1.0` single-file adapters:** `uv run python -m catpt.adapter convert <legacy.safetensors> <out_peft_dir>`.

---

## Package Layout

```text
catpt/
├── src/catpt/
│   ├── api.py                      # Consumer facade: plan(), harvest(), load_tail(), verify_parity()
│   ├── spec.py                     # Versioned BoundarySpec, TensorSpec, BoundarySample, PlanReport, assert_prefix_invariant()
│   ├── protocols.py                # Structural Protocols: BoundaryHarvester, TailPlugin, TailModel, AdapterProfile
│   ├── registry.py                 # Lazy entry-point discovery (catpt.harvesters, catpt.tails) + runtime registration
│   ├── cache.py                    # Canonical .safetensors-only BoundaryCache + HTTP sample streaming (serve_http)
│   ├── streaming.py                # 2-slot alternating RAM/disk LayerStreamRunner
│   ├── adapter.py                  # Generic PEFT serializer + StandardPEFTProfile & DeepSeekV41AdapterProfile
│   ├── parity.py                   # Full-logit and centered adapter-delta parity gates
│   ├── testing.py                  # assert_plugin_conformance() end-to-end validator for external plugins
│   ├── exl3.py                     # Triton EXL3 trellis unpacker (mul1/mcg/3inst) + Hadamard-on-activations matmul
│   ├── harvesters/
│   │   ├── pytorch_stream.py       # Built-in 2-slot layer-streamed PyTorch harvester for HF CausalLMs
│   │   ├── vllm_hidden_states.py   # Built-in vLLM extract_hidden_states (ExampleHiddenStatesConnector) harvester
│   │   └── tensorfold.py           # Built-in TensorFold Zig (tf-dsv41 cat-dump) harvester
│   └── models/
│       ├── hf_tail.py              # Memory-bounded meta-device HF CausalLM suffix tail (preserves original layer IDs)
│       └── dsv41_tail.py           # Differentiable DeepSeek-V4.1 tail + All-to-All EP MoE + cut_layer 15..36
├── examples/                       # Runnable HF layer-streaming & custom-plugin examples
├── patches/
│   ├── mia-1214/                   # Mia 2x DGX Spark (TP=2, v1.5.0): 9000 serving LoRA + 9001 .safetensors cat-dump
│   └── mia-1214-one-spark/         # Mia 1x DGX Spark (TP=1, b08c3201e943): 9000 serving LoRA
├── scripts/verify_mia_patches.py   # Automated patch-numbering & git-apply verification against pinned Mia recipes
├── docs/CASE_STUDY_DEEPSEEK.md     # Full DeepSeek-V4.1-Flash 1214 & 1017 case studies
└── tests/                          # Unit, EP, HF streaming, PEFT interop, Mia patch, & external plugin conformance tests
```

## Development & Unit Tests

```bash
uv pip install -e ".[dev,hf,interop]"
uv run pytest -v
```

### TensorFold Serving & Training Patches (`DeepSeek-V4.1-Flash-1214`)

The TensorFold Zig integration is split so serving users never need training/dump code:

- **Mia's [`DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks) (`v1.5.0`, `TP=2`, tested & benchmarked):**
  - **Inference / serving only:** Drop [`patches/mia-1214/9000-dsv41-lora-serving.patch`](patches/mia-1214/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214/start-sh-lora-overlay.patch`](patches/mia-1214/start-sh-lora-overlay.patch) to `start.sh`. Then run `DERISKED=1 LORA_OVERLAY=/path/to/peft_dir ./start.sh restart`.
  - **Training boundary-cache dump:** Also drop [`patches/mia-1214/9001-dsv41-cat-dump.patch`](patches/mia-1214/9001-dsv41-cat-dump.patch) into `zig/patches-upstream/` (stacks cleanly on `9000`) to add `tf-dsv41 cat-dump` emitting canonical `.safetensors` boundary files + separate `.logits.safetensors` reference probe files at ratio-1 (`20, 24, 28, 32, 36`) or post-Engram ratio-2 (`15..19`) cut layers.
- **Mia's [`DeepSeek-V4.1-Flash-1214-One-DGX-Spark`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-One-DGX-Spark) (`b08c3201e943`, `TP=1`, `1.55 bpw`, offline-verified / untested live):**
  - Drop [`patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch`](patches/mia-1214-one-spark/9000-dsv41-lora-serving.patch) into `zig/patches-upstream/` and apply [`patches/mia-1214-one-spark/start-sh-lora-overlay.patch`](patches/mia-1214-one-spark/start-sh-lora-overlay.patch) to `start.sh`.
- **Verify patch stacks:** `uv run python scripts/verify_mia_patches.py --recipe all` (CATPT patches live in the reserved `9000+` range so they never collide with Mia's upstream `00xx`/`01xx` series).
- **Legacy formats:** Legacy `CATBIN01/02/03` caches and `DeepSeek-V4.1-Flash-1017` single-file adapters remain archived under git tags [`v0.1.0`](https://github.com/soumyarupsarkar/catpt/tree/v0.1.0) and `v0.2.x`.

---

## References & Acknowledgments

- **Embedding Recycling (Prior Art):** Jon Saad-Falcon, Amanpreet Singh, Luca Soldaini, Michael D'Arcy, Arman Cohan, and Doug Downey, [*"Embedding Recycling for Language Models"*](https://arxiv.org/abs/2207.04993), Findings of the Association for Computational Linguistics: EACL 2023.
- **Checkpoints & Quantization:** [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw), [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw), [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated), and [ExLlamaV3 (EXL3)](https://github.com/turboderp-org/exllamav3).
- **Serving & Recipes:** [TensorFold](https://github.com/ashhart/TensorFold), [`MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks`](https://github.com/MiaAI-Lab/DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks), [vLLM (`#57245`)](https://github.com/vllm-project/vllm/pull/57245), [Bertholomus `deepseek-v41-zig`](https://github.com/bertholomus/TensorFold/tree/deepseek-v41-zig), and [`soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold`](https://github.com/soumyarupsarkar/deepseek-v4.1-flash-2X-GB10-TensorFold).
- **Downstream Case Study:** [Penance](https://github.com/soumyarupsarkar/penance) (`AgentDojo v1.2.1`, `SEP`, `Canary`, `HarmBench`, `JailbreakBench`, `XSTest-Safe`).

## License

Apache-2.0 — see [LICENSE](LICENSE).
