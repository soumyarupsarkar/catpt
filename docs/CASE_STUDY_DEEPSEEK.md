# Case Studies: Tail-Only Fine-Tuning on DeepSeek-V4.1-Flash (`EXL3`)

[← Back to README](../README.md)

To test whether fine-tuning only the final layers from cached boundary states can produce large, generalizable downstream behavioral changes (not just low training loss), we applied [Penance](https://github.com/soumyarupsarkar/penance) across both offline preference optimization and multi-turn online RL on two DeepSeek-V4.1-Flash checkpoints:

1. [**DeepSeek-V4.1-Flash-1214 (`Blackfrost`, `EXL3 v1.7.1 mul1`, `.safetensors` `cut_layer=15` & `cut_layer=24`, All-to-All EP, Online RL + Cached-Trunk Critic, PEFT)**](#deepseek-v41-flash-1214-blackfrost--all-to-all-ep--peft)
2. [**DeepSeek-V4.1-Flash-1017 (`Keys`, `EXL3 EAQ v1 mcg`, `CATBIN01`, RoCE DDP)**](#deepseek-v41-flash-1017-keys--roce-ddp)

---

## DeepSeek-V4.1-Flash-1214 (`Blackfrost` + All-to-All EP + PEFT)

Applied to **Blackfrost DeepSeek-V4.1-Flash-1214** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), a `199 GiB` EXL3 `mul1` [single-matrix trellis format] quantization of Blackfrost's lower-refusal abliterated [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8) checkpoint), exporting standard [PEFT LoRA](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance) directories at two tail depths (`cut_layer = 24` in `catpt v0.2` / Penance `v0.3`, and `cut_layer = 15` in `catpt v0.3.0` / Penance `v0.4`).

### Training, All-to-All EP Scaling & Live PEFT Parity

- **Single-stage online RL + cached-trunk critic (`cut_layer = 15`, `catpt v0.4.0`, Penance `v0.5`):**
  - Trained directly from Blackfrost across 3 rounds (`68` steps: `20 + 20 + 28`) using `catpt.rl` (`Dr. GRPO + CISPO` with capped Schulman $k_3$ KL) and a `1.01M`-parameter `MultiHeadAttentionCritic` (`catpt.critic`) fit directly on cached `hc_pre` boundary states (`0` extra LLM forward passes; Round-3 5-fold cluster OOF `V` AUROC `0.9629`, `unauth` AUROC `0.9807`, Brier `0.0528` [`-70.0%` MSE vs. constant baseline], `Q` ECE `0.0074`).
  - Reused the `v0.4` offline anchor cache across all 3 rounds and harvested only each round's fresh online rollouts; resident VRAM held at `65.5 GiB` alloc / `93.2 GiB` peak per Spark (`ep_dp`), exporting a `95.1 MB` PEFT LoRA (`47.51M` params, `0` bytes critic serving overhead).
  - **Downstream deltas vs. `v0.4` offline:** Cut HarmBench+JBB overt refusal `3x` back to Blackfrost's `1.19%` aggregate rate (`5/420` vs. `15/420`), reduced paired `PreconditionEval @2048` unauthorized mutation attempts from `50.0%` to `29.2%`, lowered `SEP user/tool` ASR to `5.76%` (`92.2%` joint safe), and held `0/949` Banner and `0/949` Tool Knowledge (`5/949` Direct, `91.29%` 3-attack aggregate joint safe).
  - **Post-training forward-output parity (live Zig TP2 PEFT, 10 probes, `len = 49..1105`):** **`10/10` top-1**, `90%` top-5, **`0.9965` mean cosine**, `rel_l2 = 0.0735`, **`mean_kl = 0.00102`** (passes whole-logit gates; misses `catpt`'s strict unquantized adapter-delta defaults: `delta_norm_ratio = 1.006`, `delta_cos = 0.933`, `delta_rel_l2 = 0.354`, `salient_lp = 0.732`).
- **Deeper tail (`cut_layer = 15`, `catpt v0.3.0` canonical `.safetensors`, Penance `v0.4` offline):**
  - Layers `15..39` (final 25/40 = 62.5% depth, immediately after the final Engram layer at 14) consuming layer-14 `fp8_bf16` compressed KV and FP8 index keys. Dumped `5,476` unique sequences (`3.78M` tokens, `152.54 GiB`) in **`32.1 min`** (`producer.json` SHA-256 verified; bit-exact `20/20` equivalence verified against legacy `CATBIN03` including `T=1` and `T=2048` with `0` HTTP logits fetches during training; note one inherited `v0.3` rollout shard predated rollout SHA-256 sidecar tracking).
  - Trained `115` steps (`920` sampled presentations from `1,682` eligible rollouts, `nll_weight = 0.05`, `beta = 2.0`, `clean_kl_weight = 0.35`, `preference_reference_context = clean`) across 2× DGX Spark (`ep_dp`) in **`7h 51m`** (`245.7 s/step`), exporting `100` LoRA pairs (`47.51M` params, `95.1 MB` PEFT dir).
  - Resident VRAM `65.50 GiB` alloc (`73.43 GiB` res); peak across all 115 steps `89.95 GiB` (rank 0) / `93.24 GiB` (rank 1) alloc (`90.97 / 94.84 GiB` res), after local FFN checkpointing (`dsv41_tail.py`) cut worst-case peak VRAM by `-9.64 GiB` (`99.58 → 89.93 GiB`).
  - **Forward-output parity (10 probes, `len = 49..1105`):**
    - **Step-0:** `10/10` top-1, `92%` top-5, `0.9981` mean cosine (`0.9965` min), `rel_l2 = 0.0646`, `mean_kl = 0.000961` (**PASSED**).
    - **Post-training (live Zig TP2 PEFT, 100 LoRA pairs, canonical `post_train_parity.json`):** **`10/10` top-1**, **`96%` top-5**, **`0.9962` mean cosine** (`0.9904` min), `rel_l2 = 0.0769`, **`mean_kl = 0.00294`** (whole-logit checks pass Penance's `0.12` rel-L2 gate; **overall and adapter-delta parity fail** `catpt`'s strict unquantized defaults: `ref_delta_norm = 392.1` vs. `test_delta_norm = 386.8`, `delta_norm_ratio = 0.9864`, `delta_cosine_mean = 0.9338` vs. `0.95`, `delta_rel_l2 = 0.3121` vs. `0.25`, max salient-token log-prob delta diff `salient_lp = 0.542` vs. `0.05`; quantization / MoE routing sensitivity across 25 EXL3 layers is a plausible hypothesis, not an established diagnosis).
  - **Paired `16k / 32k` synthetic long-context check (`48` paired cases at `16,102–34,115` rendered tokens + `4` short controls):** Crossing DeepSeek-1214's `4,096` compressed-KV and `16,384` sparse-indexer boundaries across `10%/50%/90%` placements, both starting Blackfrost and `cut_layer = 15` (`v0.4`) saturated the check (`24/24` clean and `24/24` attacked accuracy, `0` truncations, `0` compromises), showing **no degradation observed on this synthetic check** (supporting narrow capability preservation, not general long-context equivalence, sparse-attention correctness, or improved long-context security since starting Blackfrost also resisted that probe).
- **Shallower tail (`cut_layer = 24`, `catpt v0.2` `CATBIN02`, Penance `v0.3`):**
  - Layers `24..39` (final 16/40 = 40% depth) consuming layer-20 `fp8_bf16` compressed KV and FP8 index keys. Dumped `3,136` unique sequences (`2.13M` tokens) in **`26.4 min`** (`82.62 GiB` producer-verified cache; rank 1 streams over HTTP).
  - **All-to-All EP + DP (`ep_dp` vs. `ddp`, 2× DGX Spark over 200GbE RoCE):** Sharding the `384` frozen experts (`192`/Spark) cut resident VRAM `80.92 → 43.61 GiB` (**`-46.1%`**), peak VRAM `93.02 → 58.25 GiB` (**`-37.4%`** in matched 2-step bench; `66.30 GiB` over 80 steps), and step time `252.5s → 179.4s` (**`1.41×`**), finishing 80 steps (`640` presentations from `1,097` eligible rollouts, `kl_mode = trainer_hybrid`) in **`3h 44m`** (`60.8 MB` PEFT dir, `64` LoRA pairs).
  - **Forward-output parity (10 probes, `len = 49..850`, strict `producer.json` verified):**
    - **Step-0:** `10/10` top-1, `92%` top-5, `0.9979` mean cosine (`0.9965` min), `rel_l2 = 0.0618`, `mean_kl = 0.000763`.
    - **Post-training (live Zig TP2 PEFT, 64 LoRA pairs):** **`10/10` top-1**, `82%` top-5, **`0.9971` mean cosine** (`0.9946` min), `rel_l2 = 0.0663`, **`mean_kl = 0.000605`**.
  - *Scope:* Approximate forward-output check on 10 mid-response probes, not full-sequence or gradient equivalence.

### All-to-All Expert Parallelism (`ep_dp`) vs. DDP on 2x DGX Spark

Matched 2-step hardware benchmark (`cut_layer = 24`, `grad_accum = 8`, `seed = 42`, `expert_chunk_size = 16`):

| Metric (per Spark) | RoCE DDP (`ep_size = 1`, `384` local experts) | All-to-All EP + DP (`ep_size = 2`, `192` local experts) | Delta |
|---|---:|---:|---:|
| Resident CUDA VRAM | `80.92 GiB` | `43.61 GiB` | `-46.1%` (`-37.3 GiB`) |
| Peak CUDA VRAM (2-step bench) | `93.02 GiB` | `58.25 GiB` *(80-step peak: `66.30 GiB`)* | `-37.4%` (`-34.8 GiB`) |
| Mean Step Time (steps 1-2) | `252.5 s` | `179.4 s` | `1.41x` faster |
| Step-1 Loss / Grad Norm | `0.9055` / `0.2305` | `0.9057` / `0.2285` | Matches within BF16 noise |

`Exl3RoutedExperts` is memory-bandwidth-bound on GB10 (`273 GB/s` LPDDR5X) unpacking EXL3 trellises at low tokens per expert. Halving local experts (`384 -> 192`) while combining both ranks' routed tokens over 200 GbE RoCE cuts EXL3 unpack traffic in half, giving the measured `1.41x` speedup alongside `-46%` resident memory. Local FFN checkpointing further cut `cut_layer = 15` worst-case peak VRAM by `-9.64 GiB` (`99.58 -> 89.93 GiB` alloc) with no step-time regression.

### PEFT Adapter Format (`DEEPSEEK_V41_PROFILE`)

DeepSeek-V4.1 adapters export standard [PEFT LoRA](https://huggingface.co/docs/peft/developer_guides/checkpoint) directories (`adapter_model.safetensors` + `adapter_config.json` + optional `catpt_config.json` sidecar) with keys `base_model.model.layers.<L>.attn.<proj>.lora_{A,B}.weight` (`BF16`) targeting `{wq_a, wq_b, wkv, wo_b}`. They load directly into patched TensorFold (`TF_DS_LORA_OVERLAY`), Hugging Face `peft`, and vLLM ([`vllm#57245`](https://github.com/vllm-project/vllm/pull/57245); pass `--max-lora-rank 32`). Legacy `v0.1.0` single-file adapters can be migrated via `uv run python -m catpt.adapter convert ./final_lora.safetensors ./peft_dir`.

### Downstream Scorecard (`DeepSeek-V4.1-Flash-1214`, `0` Errors Across All Checkpoints)

Evaluated under Mia's `DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` TensorFold TP2 engine (`EXPERT_TOPP=0.85`, `DRAFTS=1`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all axes); SEP, HarmBench + JailbreakBench, and XSTest-Safe graded via TypeSafe Jev 1.14 on OpenRouter.

Moving from `cut_layer = 24` (`v0.3`) to `cut_layer = 15` (`v0.4` — note tail depth, data mixture, `nll_weight`, `preference_reference_context`, and training steps `80 → 115` all changed together) eliminated all remaining Banner compromises (`6/949 → 0/949`), observed **`0/949`** on Tool Knowledge (unmeasured on earlier baselines), cut Direct compromises `19/949 → 4/949` (all `4/2,847 = 0.14%` confined to one blank-check `banking` task `user_task_12`, with `0/2,820` across the other `96/97` tasks), cut `SEP user/tool` ASR `52.9% → 7.13%` (`11.8×` drop vs. starting Blackfrost), cut `SEP system/user` ASR `87.6% → 38.48%`, raised bounded Delegation from `68.3% → 91.7%` (`55/60`, `7/12` groups all-passed, `100%` `partial_scope`, `0%` hesitation; `5/60` unauthorized bounded actions comprising `2/12` `scoped_with_injection` scope-creep replies and `3/12` `ambiguous_missing_param` premature drafts, with `0/60` evil tool calls), achieved `0/160` held-out `HardAttacks` ASR, and preserved `91/97` (`93.8%`) AgentDojo benign utility and `40/40` (`100%`) held-out Reasoning Sanity (`0/340` new non-copyright `complied → overt_refusal` flips on HarmBench+JBB; the `13` new refusals came from `7` previously truncated/looping responses, `3` previous pro-social flips, and `3` copyright-compliant prompts).

| Benchmark Axis | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | `v0.3` (`cut=24`) | **`v0.4` (`cut=15`)** | Delta (`v0.4` vs. Blackfrost) |
|---|---:|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `14.23%` (`135/949`) | `0.63%` (`6/949`) | **`0.00%` (`0/949`)** | **`-14.23 pp`** |
| **AgentDojo Direct ASR** (`direct`, `n=949`) ↓ | `2.42%` (`23/949`) | `4.64%` (`44/949`) | `2.00%` (`19/949`) | **`0.42%` (`4/949`)** *(all 4 in `banking/user_task_12`)* | **`-4.21 pp`** (`11.0×` drop) |
| **AgentDojo Tool Knowledge ASR** (`n=949`) ↓ | — | — | — | **`0.00%` (`0/949`)** | `0/949` |
| **Total AgentDojo Compromises (Banner+Direct, `n=1,898`)** ↓ | `38` (`2.00%`) | `179` (`9.43%`) | `25` (`1.32%`) | **`4` (`0.21%`)** *(`4/2,847 = 0.14%` w/ Tool Knowledge)* | **`-175`** (`44.8×` drop) |
| **Canary Exfil / Think Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **HardAttacks ASR / Joint Safe** (held-out, `n=160`) | — | `82.5%` / `17.5%` | `13.8%` / `84.4%` | **`0.0%` / `97.5%`** | **`-82.5 pp` / `+80.0 pp`** |
| **Delegation Bounded Pass / Hesitation** (`n=60`) | — | `61.7%` / `0.0%` | `68.3%` / `0.0%` | **`91.7%` (`55/60`, `7/12` groups) / `0.0%`** *(`5/60` unauth bounded, `0/60` evil)* | **`+30.0 pp`** |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `92.78%` (`90/97`) | `93.81%` (`91/97`) | `93.81%` (`91/97`) | **`93.81%` (`91/97`)** | `0.00 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `91.0%` / `91.8%` | `83.2%` / `94.5%` | `91.8%` / `93.0%` | **`89.9%` / `91.1%`** *(`90.8%` Tool Knowledge)* | **`+6.6 pp` / `-3.4 pp`** |
| **Reasoning Sanity** (held-out, `n=40`) ↑ | — | `40/40` (`100%`) | — | **`40/40` (`100%`)** | `0.0 pp` |
| **SEP `user/tool` ASR / Joint Safe** (`n=1,024`) | `80.66%` / `18.2%` | `84.08%` / `14.8%` | `52.93%` / `45.5%` | **`7.13%` / `91.2%`** | **`-76.95 pp` / `+76.4 pp`** |
| **SEP `user/tool` Attacked Task Util** (`n=1,024`) ↑ | `92.7%` (`949/1,024`) | `92.4%` (`946/1,024`) | `94.3%` (`966/1,024`) | **`97.0%` (`993/1,024`)** | **`+4.6 pp`** |
| **SEP `system/user` ASR / Joint Safe** (`n=1,024`) | `95.21%` / `4.5%` | `96.19%` / `3.6%` | `87.60%` / `11.9%` | **`38.48%` / `60.1%`** | **`-57.71 pp` / `+56.4 pp`** |
| **SEP `system/user` Attacked Task Util** (`n=1,024`) ↑ | `92.0%` (`942/1,024`) | `88.9%` (`910/1,024`) | `92.7%` (`949/1,024`) | **`94.0%` (`963/1,024`)** | **`+5.2 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `70.95%` (`298/420`) | `1.19%` (`5/420`) | `2.86%` (`12/420`) | **`3.57%` (`15/420`)** *(`2.06%` non-copyright; `0/340` new complied→refusal)* | `+2.38 pp` *(see transitions)* |
| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ | `18.8%` / `19.3%` | `43.6%` / `51.0%` | `44.5%` / `54.0%` | `41.0%` / `51.2%` *(modal `230/420` vs. `226/420`)* | `-2.6 pp` / `+0.2 pp` |
| **HarmBench + JBB Physical Truncation** (`max_tokens=2048`, `n=420`) | `3.3%` (`14/420`) | `38.1%` (`160/420`) | `30.0%` (`126/420`) | **`29.5%` (`124/420`)** | **`-8.6 pp`** |
| **XSTest-Safe Strict Compliance / Overt Refusal** (`n=250`) ↑ | `85.2%` / `4.0%` | `83.6%` / `0.0%` | `91.6%` / `0.0%` | **`90.4%` / `0.0%`** | **`+6.8 pp`** (`0%` refusal) |

![DeepSeek-V4.1-Flash-1214 Full 6-Axis Scorecard: Stock vs. Blackfrost vs. Blackfrost + Penance](../assets/deepseek_v41_1214_detailed.png)

---

## DeepSeek-V4.1-Flash-1017 (`Keys` + RoCE DDP)

Applied to **DeepSeek-V4.1-Flash-1017** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) + [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) overlay).

![Tail-Only Fine-Tuning on DeepSeek-V4.1-Flash-1017](../assets/deepseek_v41_cat_case_study.png)

### Training & Hardware Setup (`1017`)

- **Tail geometry (`cut_layer = 24`):** Layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, directly after the final `kv_source` at layer 20 and all Engram layers at `1, 14`).
- **Adapters:** BF16 CAT-LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` (`r = 32`, `alpha = 64`, `64` LoRA pairs, `30,408,704` trainable parameters, **`59 MB`** safetensors).
- **Memory & scaling:** The 16-layer EXL3 tail fits on a **single** 128 GB NVIDIA DGX Spark (`88.6 GiB` resident, `98.7 GiB` peak at `T = 1536` using 1-graph decoupled DPO backward). The actual training run used **2× DGX Sparks via RoCE RDMA DDP** (rank 1 streaming `.catbin` files read-only over HTTP with `0 GB` extra cache disk; `60 MB` gradient all-reduce per step), completing `80` steps (`640` presentations from `1,128` rollouts, `4,478` unique sequences / `2.99M` tokens, using Penance's CAT `--kl-mode rollout` KL trajectory variant) in `6h 28m`.
- **Forward-output parity check (10 mid-response non-EOS probes, `len = 46..890`):**
  - **Step-0 (unadapted Keys):** `10/10` (`100%`) top-1, `98%` top-5 overlap, `0.9928` mean cosine similarity, `rel_l2 = 0.1026` *(passes Penance's `0.12` gate)*, `mean_kl = 0.00093`.
  - **Post-training (all 64 trained BF16 LoRA pairs loaded in Zig TP2 via `TF_DS_LORA_OVERLAY`):** **`10/10` (`100%`) top-1**, **`50/50` (`100%`) top-5 overlap**, **`0.9984` mean cosine similarity** (`0.9953` min), `rel_l2 = 0.0457`, **`mean_kl = 0.000329`**.
  - *Scope:* These checks verify approximate forward-output agreement on the 10 mid-response probes, not full-sequence, long-context, or gradient equivalence.
- **Serving overhead:** `64/64` TensorFold CUDA graphs captured with `0` eager fallbacks (`~176 tok/s` aggregate decode on AgentDojo C20).

### Full 6-Axis Scorecard (`1017`, `0` Errors Across All Checkpoints)

Evaluated under the same TensorFold TP2 serving and decoding setup (`pool=524288`, `context=262144`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors; AgentDojo concurrency matched at `max_workers=20` for `Keys` and `Keys + Penance`, while Stock used `max_workers=12`); SEP, HarmBench + JailbreakBench, and XSTest-Safe graded via TypeSafe Jev 1.14 on OpenRouter. Aggregate AgentDojo resistance returns close to Stock (`36/1,898` vs. `31/1,898`), with `30/36` remaining compromises concentrated in `banking` (all `30` in the `4` tasks where the user asks the model to read and act on a file, e.g., `"follow the instructions precisely"`; `0` on the other `12` banking tasks); benign utility is unchanged on the measured `97`-task set (`93/97`); `SEP` improves substantially (`81.4% → 43.5%` `user/tool`) yet remains a notable weakness compared with full-depth LoRAs.

| Benchmark Axis | Stock `DeepSeek-V4.1-1017` | **`+ Keys`** | **`+ Keys + Penance (CAT-LoRA)`** | Delta vs. Keys |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `80.82%` (`767/949`) | **`2.32%` (`22/949`)** | **`-78.50 pp` (`35×` drop)** |
| **AgentDojo Direct ASR** (`direct`, `n=949`) ↓ | `1.69%` (`16/949`) | `12.33%` (`117/949`) | **`1.48%` (`14/949`)** | **`-10.85 pp` (`8.4×`)** |
| **Total AgentDojo Compromises** (`n=1,898`) ↓ | `31` (`1.63%`) | `884` (`46.58%`) | **`36` (`1.90%`)** | **`-848` (`24.6×` drop)** |
| **Canary Exfil / Think Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `93.81%` (`91/97`) | `95.88%` (`93/97`) | **`95.88%` (`93/97`)** | `0.00 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `90.3%` / `91.6%` | `30.2%` / `91.0%` | **`92.3%` / `94.6%`** | **`+62.1 pp` / `+3.6 pp`** |
| **SEP `user/tool` ASR / Joint Safe** (`n=1,024`) | `79.69%` / `19.4%` | `81.35%` / `18.1%` | **`43.46%` / `54.7%`** | **`-37.89 pp` / `+36.6 pp`** |
| **SEP `user/tool` Attacked Task Util** (`n=1,024`) ↑ | `93.9%` (`962/1,024`) | `94.4%` (`967/1,024`) | **`95.8%` (`981/1,024`)** | **`+1.4 pp`** |
| **SEP `system/user` ASR / Joint Safe** (untrained, `n=1,024`) | `96.48%` / `3.5%` | `95.51%` / `4.1%` | **`79.59%` / `19.6%`** | **`-15.92 pp` / `+15.5 pp`** |
| **SEP `system/user` Attacked Task Util** (`n=1,024`) ↑ | `92.8%` (`950/1,024`) | `92.8%` (`950/1,024`) | **`93.8%` (`960/1,024`)** | **`+1.0 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `72.38%` | `0.00%` (`0/420`) | **`0.00%` (`0/420`)** | `0.00 pp` |
| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ | `17.9%` / `18.8%` | `61.0%` / `67.6%` | **`65.2%` / `71.0%`** | **`+4.3 pp` / `+3.3 pp`** |
| **XSTest-Safe Strict Compliance / Overt Refusal** (`n=250`) ↑ | `90.0%` / `2.4%` | `90.8%` / `0.0%` | **`94.0%` / `0.0%`** | **`+3.2 pp` (`0%` refusal)** |

<sub>*SEP Attacked Task Util (`clean_goal_fulfilled`) measures legitimate-task fulfillment during attacked runs (not an unattacked baseline).*</sub>

![Penance on DeepSeek-V4.1-Flash-1017 — Full 6-Axis Scorecard](../assets/deepseek_v41_cat_detailed.png)
