# Sovereign AI Lab (Self-Hosted Open Model)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/sabarish-ss/sovereign-ai/blob/main/notebook.ipynb)

> **Status:** *Notebook lab template (unexecuted — 37 cells, 0 saved outputs).* No benchmark numbers are committed or claimed here. Run [`notebook.ipynb`](./notebook.ipynb) on a Colab GPU to measure live quality, latency, VRAM, and crossover numbers.

**Thesis:** Compare a self-hosted open model (`Qwen/Qwen2.5-3B-Instruct`) against a managed API baseline (`google_genai:gemini-3.8-flash`) on BillSum legislative summarization—moving systematically through LoRA vs QLoRA fine-tuning, 16/8/4-bit quantization, vLLM serving, and the monthly volume crossover where owning a GPU beats paying per token.

---

## Quick Start
- **Notebook:** [`notebook.ipynb`](./notebook.ipynb) | [Open in Google Colab](https://colab.research.google.com/github/sabarish-ss/sovereign-ai/blob/main/notebook.ipynb)
- **Runtime:** **GPU** (T4 works for 3B; L4 or A100 speeds up tuning)
- **Auth:** `load_gemini_key()` reads `GEMINI_API_KEY` or `GOOGLE_API_KEY` from Colab Secrets
- **Run Modes:** `QUICK_RUN = True` (50 train / 5 test bills) | `QUICK_RUN = False` (400 train / 30 test bills)
- **Defaults to Verify Before Running:** `MODEL` / `JUDGE_MODEL` (`google_genai:gemini-3.8-flash`), `GPU_USD_PER_HOUR = 0.80`, and fallback API rates (`API_USD_PER_M_INPUT = 3.00`, `API_USD_PER_M_OUTPUT = 15.00`) are editable placeholders in Cells 6 and 33—update them to match your current pricing page.

## Experiment Pipeline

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
                 │  Step 2-3: Baseline vs API Bound  │
                 │  • Open 16-bit Qwen baseline      │
                 │  • API upper bound + ROUGE/judge  │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 4: Fine-Tune Qwen           │
                 │  • r=16, alpha=32, all-linear     │
                 └─────────────────┬─────────────────┘
                                   │
               LoRA ───────────────┴─────────────── QLoRA
                │                                     │
                ▼                                     ▼
     [ 16-bit, higher VRAM ]             [ 4-bit, lower train VRAM ]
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
      [ Keep 4-bit weights ]         [ Keep 16-bit weights ]
                  │                             │
                  └──────────────┬──────────────┘
                                 ▼
                 ┌───────────────────────────────────┐
                 │  Step 6: vLLM Serving             │
                 │  • OpenAI-compat localhost:8001   │
                 │  • Measure throughput & latency   │
                 └─────────────────┬─────────────────┘
                                   │
                                   ▼
                 ┌───────────────────────────────────┐
                 │  Step 7: Volume Crossover Math    │
                 │  • GPU/month vs API $/request     │
                 └─────────────────┬─────────────────┘
                                   │
      Volume >= Crossover          ┴       Volume < Crossover?
      or Strict Sovereignty?               │
               │                           ▼
               ▼                  [ Stay on Managed API ]
     [ Self-Host vLLM ]                    │
               │                           │
               └─────────────┬─────────────┘
                             ▼
                 ● Step 8: Record Winner in Decision Log
```

## Repository Contents (3 Tracked Files)
- [`notebook.ipynb`](./notebook.ipynb) — End-to-end lab (Steps 0–8 + glossary/FAQ)
- [`README.md`](./README.md) — Overview and pipeline map
- `.gitignore` — Standard ignores

## Cost Crossover Formula (Step 7)
`gpu_month_usd = GPU_USD_PER_HOUR * 24 * 30` compared against measured per-request API cost (or the editable token-price fallback when Step 3 is skipped). Self-hosting wins economically once monthly request volume crosses `gpu_month_usd / api_usd_per_request`, or earlier if strict data residency requires local weights.

---

<sub>Part of <a href="https://github.com/sabarish-ss">Sabarish S's AI Engineering Portfolio</a>.</sub>
