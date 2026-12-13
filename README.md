# Sovereign AI System (Self-Hosted Open Model)

Run an open-weight model on your own GPU, close the quality gap to a frontier API via LoRA/QLoRA and quantization, serve with vLLM, and find the monthly volume crossover where self-hosting pays off.

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb)
- **Runtime:** **GPU** (T4 for 3B models; L4 or A100 for faster tuning)
- **Run Modes:** `QUICK_RUN = True` (50 train / 5 test BillSum bills) | `QUICK_RUN = False` (400 train / 30 test bills)
- **Switchability:** Uses OpenAI-compatible vLLM endpoint (`base_url` swap in LangChain)

## Architecture & Decision Flowchart

```text
                        ● Start: notebook.ipynb
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 0-1: GPU Setup & BillSum    │
                 │  • Train / Test split             │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 2-3: Baseline vs Ceiling    │
                 │  • Base open model score          │
                 │  • Frontier API upper bound       │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 4: Fine-Tune (400 examples) │
                 └─────────────────┬─────────────────┘
                                   │
               LoRA ───────────────┴─────────────── QLoRA
                │                                     │
                ▼                                     ▼
     [ Higher VRAM, full ]                [ Lower train_peak_gb ]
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

## Key Decisions Captured
- **Gap Closure:** Measure `(tuned - baseline) / (frontier - baseline)` after fine-tuning.
- **Quantization:** Quantify VRAM savings vs. inference latency (8-bit overhead vs. 4-bit / 16-bit).
- **Build vs. Buy:** Compute exact request volume floor where dedicated GPU beats per-token API billing.
