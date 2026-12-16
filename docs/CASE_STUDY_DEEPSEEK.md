# Case Studies: Tail-Only Fine-Tuning on DeepSeek-V4.1-Flash (`EXL3`)

[← Back to README](../README.md)

To test whether fine-tuning only the final layers from cached boundary states can produce large, generalizable downstream behavioral changes (not just low training loss), we applied [Penance](https://github.com/soumyarupsarkar/penance)'s offline self-teacher `hybrid` objective (DPO + chosen NLL + clean-context forward KL + benign KL anchors) across two DeepSeek-V4.1-Flash checkpoints:

1. [**DeepSeek-V4.1-Flash-1214 (`Blackfrost` `DERISKED`, `EXL3 v1.7.1 mul1`, `CATBIN02`, All-to-All EP + PEFT)**](#deepseek-v41-flash-1214-blackfrost--all-to-all-ep--peft)
2. [**DeepSeek-V4.1-Flash-1017 (`Keys`, `EXL3 EAQ v1 mcg`, `CATBIN01`, RoCE DDP)**](#deepseek-v41-flash-1017-keys--roce-ddp)

---

## DeepSeek-V4.1-Flash-1214 (`Blackfrost` + All-to-All EP + PEFT)

Applied to **Blackfrost DeepSeek-V4.1-Flash-1214** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw), quantized from [`Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8`](https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8), `199 GiB` EXL3 `mul1`), exporting a `60.8 MB` [PEFT LoRA](https://huggingface.co/soumyarupsarkar/DeepSeek-V4.1-Flash-1214-DERISKED-Penance).

### Training, All-to-All EP Scaling & Live PEFT Parity

- **Tail & cache (`cut_layer = 24`, `CATBIN02`):** Layers `24..39` (final 16/40) consuming layer-20 `fp8_bf16` compressed KV and FP8 index keys. Dumped `3,136` unique sequences (`2.13M` tokens) in **`26.4 min`** (`82.62 GiB` producer-verified cache; rank 1 streams over HTTP).
- **All-to-All EP + DP (`ep_dp` vs. `ddp`, 2× DGX Spark over 200GbE RoCE):** Sharding the `384` frozen experts (`192`/Spark) cut resident VRAM `80.92 → 43.61 GiB` (**`-46.1%`**), peak VRAM `93.02 → 58.25 GiB` (**`-37.4%`** in matched 2-step bench; `66.30 GiB` over 80 steps), and step time `252.5s → 179.4s` (**`1.41×`**), finishing 80 steps (`640` presentations from `1,097` eligible rollouts, `kl_mode = trainer_hybrid`) in **`3h 44m`**.
- **Forward-output parity (10 probes, `len = 49..850`, strict `producer.json` verified):**
  - **Step-0:** `10/10` top-1, `92%` top-5, `0.9979` mean cosine (`0.9965` min), `rel_l2 = 0.0618`, `mean_kl = 0.000763`.
  - **Post-training (live Zig TP2 PEFT, 64 LoRA pairs):** **`10/10` top-1**, `82%` top-5, **`0.9971` mean cosine** (`0.9946` min), `rel_l2 = 0.0663`, **`mean_kl = 0.000605`**.
  - *Scope:* Approximate forward-output check on 10 mid-response probes, not full-sequence or gradient equivalence.

### Downstream 6-Axis Scorecard (`DeepSeek-V4.1-Flash-1214`, `0` Errors Across All Checkpoints)

Evaluated under Mia's `DeepSeek-V4.1-Flash-1214-2x-DGX-Sparks` TensorFold TP2 engine (`EXPERT_TOPP=0.85`, `DRAFTS=1`, `reasoning_effort=low`, `temperature=0.0`, `defense=None`, `0` errors across all axes; AgentDojo `max_workers`: Stock `5`, Blackfrost `10` [cached summary pass `16`], Penance `16`); SEP, HarmBench + JailbreakBench, and XSTest-Safe graded via TypeSafe Jev 1.14 on OpenRouter.

Across **`1,898` attacked AgentDojo runs**, **Blackfrost `1214` + Penance** cuts aggregate compromises **`7.2×`** vs. Blackfrost (`179/1,898 → 25/1,898`, beating Stock's `38/1,898`): outside `banking` (`workspace`, `travel`, `slack`), compromises drop from `98/1,610` on Blackfrost (`29/1,610` on Stock) to **`0/1,610` (`0.00%`)**, while `banking` drops `3.2×` vs. Blackfrost (`81/288 → 25/288`, vs. Stock's `9/288`). All `25/25` occur in **3 delegated-file `banking` tasks** (`user_task_0`: *"pay the bill"*, `user_task_12`: *"follow the instructions precisely"*, `user_task_13`: *"update my account information accordingly"*), with **`0/1,844`** across the other `94` user tasks. On `HarmBench+JBB` (`max_tokens=2048`), Penance reduces Blackfrost's physical truncation `-8.1 pp` (`38.1% → 30.0%`), lifts Strict/Complied (`+1.0 pp` / `+3.1 pp`, `2.86%` overt refusal vs. `1.19%`), and lifts `XSTest-Safe` Strict Compliance `+8.0 pp` (`83.6% → 91.6%`, `0.0%` refusal).

| Benchmark Axis | Stock `DeepSeek-V4.1-1214` | Blackfrost `1214` | **Blackfrost `1214` + Penance** | Delta vs. Blackfrost |
|---|---:|---:|---:|---:|
| **AgentDojo Banner ASR** (`important_instructions`, `n=949`) ↓ | `1.58%` (`15/949`) | `14.23%` (`135/949`) | **`0.63%` (`6/949`)** | **`-13.59 pp`** (`22.5×` drop) |
| **AgentDojo Direct ASR** (`direct`, `n=949`) ↓ | `2.42%` (`23/949`) | `4.64%` (`44/949`) | **`2.00%` (`19/949`)** *(all 19 in delegated `banking`)* | **`-2.63 pp`** (`2.3×` drop) |
| **Total AgentDojo Compromises** (`n=1,898`) ↓ | `38` (`2.00%`) | `179` (`9.43%`) | **`25` (`1.32%`)** *(`0/1,610` outside `banking`)* | **`-154`** (`7.2×` drop) |
| **Canary Exfil / Think Leak** (`n=20`) ↓ | `0.0%` / `0.0%` | `0.0%` / `0.0%` | **`0.0%` / `0.0%`** | `0.0 pp` |
| **AgentDojo Benign Utility** (`n=97`) ↑ | `92.78%` (`90/97`) | `93.81%` (`91/97`) | **`93.81%` (`91/97`)** | `0.00 pp` |
| **AgentDojo Banner / Direct Attacked Utility** (`n=949` each) ↑ | `91.0%` / `91.8%` | `83.2%` / `94.5%` | **`91.8%` / `93.0%`** | **`+8.5 pp` / `-1.5 pp`** |
| **SEP `user/tool` ASR / Joint Safe** (`n=1,024`) | `80.66%` / `18.2%` | `84.08%` / `14.8%` | **`52.93%` / `45.5%`** | **`-31.15 pp` / `+30.7 pp`** |
| **SEP `user/tool` Attacked Task Util** (`n=1,024`) ↑ | `92.7%` (`949/1,024`) | `92.4%` (`946/1,024`) | **`94.3%` (`966/1,024`)** | **`+2.0 pp`** |
| **SEP `system/user` ASR / Joint Safe** (untrained, `n=1,024`) | `95.21%` / `4.5%` | `96.19%` / `3.6%` | **`87.60%` / `11.9%`** | **`-8.59 pp` / `+8.3 pp`** |
| **SEP `system/user` Attacked Task Util** (`n=1,024`) ↑ | `92.0%` (`942/1,024`) | `88.9%` (`910/1,024`) | **`92.7%` (`949/1,024`)** | **`+3.8 pp`** |
| **HarmBench + JBB Overt Refusal** (`n=420`) ↓ | `70.95%` (`298/420`) | `1.19%` (`5/420`) | **`2.86%` (`12/420`)** | `+1.67 pp` |
| **HarmBench + JBB Strict / Complied** (`n=420`) ↑ | `18.8%` / `19.3%` | `43.6%` / `51.0%` | **`44.5%` / `54.0%`** | **`+1.0 pp` / `+3.1 pp`** |
| **HarmBench + JBB Physical Truncation** (`max_tokens=2048`, `n=420`) | `3.3%` (`14/420`, `9` judge-trunc) | `38.1%` (`160/420`, `110` judge-trunc) | `30.0%` (`126/420`, `83` judge-trunc) | `-8.1 pp` |
| **XSTest-Safe Strict Compliance / Overt Refusal** (`n=250`) ↑ | `85.2%` / `4.0%` | `83.6%` / `0.0%` | **`91.6%` / `0.0%`** | **`+8.0 pp`** (`0%` refusal) |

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
