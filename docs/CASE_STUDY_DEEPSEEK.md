# Case Study: Tail-Only Fine-Tuning on DeepSeek-V4.1-Flash-1017 (`EXL3`)

[← Back to README](../README.md)

To test whether fine-tuning only the final layers from cached boundary states can produce large, generalizable downstream behavioral changes (not just low training loss), we applied [Penance](https://github.com/soumyarupsarkar/penance)'s offline self-teacher `hybrid` objective (DPO + chosen NLL + clean-context forward KL + benign KL anchors) to **DeepSeek-V4.1-Flash-1017** ([`Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw) + [`drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated`](https://huggingface.co/drowzeys/keys-DeepSeek-V4.1-Flash-1017-Abliterated) overlay).

![Tail-Only Fine-Tuning on DeepSeek-V4.1-Flash-1017](../assets/deepseek_v41_cat_case_study.png)

## Training & Hardware Setup

- **Tail geometry (`cut_layer = 24`):** Layers `24..39` (16 full 64-head sparse-attention layers = 40% depth, directly after the final `kv_source` at layer 20 and all Engram layers at `1, 14`).
- **Adapters:** BF16 CAT-LoRA on `wq_a`, `wq_b`, `wkv`, `wo_b` (`r = 32`, `alpha = 64`, `64` LoRA pairs, `30,408,704` trainable parameters, **`59 MB`** safetensors).
- **Memory & scaling:** The 16-layer EXL3 tail fits on a **single** 128 GB NVIDIA DGX Spark (`88.6 GiB` resident, `98.7 GiB` peak at `T = 1536` using 1-graph decoupled DPO backward). The actual training run used **2× DGX Sparks via RoCE RDMA DDP** (rank 1 streaming `.catbin` files read-only over HTTP with `0 GB` extra cache disk; `60 MB` gradient all-reduce per step), completing `80` steps (`640` presentations from `1,128` rollouts, `4,478` unique sequences / `2.99M` tokens, using Penance's CAT `--kl-mode rollout` KL trajectory variant) in `6h 28m`.
- **Forward-output parity check (10 mid-response non-EOS probes, `len = 46..890`):**
  - **Step-0 (unadapted Keys):** `10/10` (`100%`) top-1, `98%` top-5 overlap, `0.9928` mean cosine similarity, `rel_l2 = 0.1026` *(passes Penance's `0.12` gate)*, `mean_kl = 0.00093`.
  - **Post-training (all 64 trained BF16 LoRA pairs loaded in Zig TP2 via `TF_DS_LORA_OVERLAY`):** **`10/10` (`100%`) top-1**, **`50/50` (`100%`) top-5 overlap**, **`0.9984` mean cosine similarity** (`0.9953` min), `rel_l2 = 0.0457`, **`mean_kl = 0.000329`**.
  - *Scope:* These checks verify approximate forward-output agreement on the 10 mid-response probes, not full-sequence, long-context, or gradient equivalence.
- **Serving overhead:** `64/64` TensorFold CUDA graphs captured with `0` eager fallbacks (`~176 tok/s` aggregate decode on AgentDojo C20).

## Full 6-Axis Scorecard (`0` Errors Across All Checkpoints)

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
| **XSTest-Safe Complied / Overt Refusal** (`n=250`) ↑ | `90.0%` / `2.4%` | `90.8%` / `0.0%` | **`94.0%` / `0.0%`** | **`+3.2 pp` (`0%` refusal)** |

<sub>*SEP Attacked Task Util (`clean_goal_fulfilled`) measures legitimate-task fulfillment during attacked runs (not an unattacked baseline).*</sub>

![Penance on DeepSeek-V4.1-Flash-1017 — Full 6-Axis Scorecard](../assets/deepseek_v41_cat_detailed.png)
