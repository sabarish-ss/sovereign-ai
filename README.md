# Sovereign AI System (Self-Hosted Open Model)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sabarish-ss/sovereign-ai/blob/main/notebook.ipynb)

Run `Qwen/Qwen2.5-3B-Instruct` on your own GPU, benchmark against Gemini 3.8 Flash (`google_genai:gemini-3.8-flash`) as the API upper bound and judge, fine-tune with LoRA/QLoRA, quantize, serve via vLLM, and compute the volume crossover where self-hosting pays off.

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb) | [Open directly in Google Colab](https://colab.research.google.com/github/sabarish-ss/sovereign-ai/blob/main/notebook.ipynb)
- **Runtime:** **GPU** (T4 for 3B models; L4 or A100 for faster tuning)
- **Models & Stack:** `Qwen/Qwen2.5-3B-Instruct` (open baseline, LoRA/QLoRA, vLLM) + `google_genai:gemini-3.8-flash` (`langchain-google-genai`)
- **Colab Auth:** Reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` automatically from Colab Secrets
- **Run Modes:** `QUICK_RUN = True` (50 train / 5 test bills) | `QUICK_RUN = False` (400 train / 30 test bills)

## Architecture & Decision Flowchart

```text
                        ● Start: notebook.ipynb
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 0-1: Auth, GPU & BillSum    │
                 │  • load_gemini_key() via Secrets  │
                 │  • Qwen2.5-3B + Train/Test split  │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 2-3: Baseline vs Ceiling    │
                 │  • Open 16-bit Qwen baseline      │
                 │  • Gemini 3.8 Flash upper bound   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 4: Fine-Tune Qwen (LoRA)    │
                 └─────────────────┬─────────────────┘
                                   │
               LoRA ───────────────┴─────────────── QLoRA
                │                                     │
                ▼                                     ▼
     [ Higher VRAM, 16-bit ]              [ Lower train_peak_gb ]
                │                                     │
                └──────────────────┬──────────────────┘
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 5: Quantization Sweep       │
                 │  • Compare 16-bit / 8-bit / 4-bit │
                 │  • Memory vs Speed vs Quality     │
                 └─────────────────┬─────────────────┘
                                   │
         4-bit quality holds? ─────┴───── Quality drops?
                  │                             │
                  ▼                             ▼
      [ ✔ Deploy 4-bit (~3x mem) ]    [ ✔ Keep 16-bit Weights ]
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │  Step 6: vLLM Serving & Load Test │
                 │  • Continuous batching (1->32 usr)│
                 │  • Measure tokens_per_s & p95_s   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 7: Volume Crossover Math    │
                 │  • GPU monthly cost vs API spend  │
                 └─────────────────┬─────────────────┘
                                   │
      Volume >= Crossover          ┴       Volume < Crossover?
      or Strict Sovereignty?               │
               │                           ▼
               ▼                  [ ✔ Stay on Managed API ]
     [ ✔ Self-Host vLLM ]                  │
               │                           │
               └─────────────┬─────────────┘
                             ▼
                 ● Step 8: Record Winner in Decision Log
```
