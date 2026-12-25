# Multimodal VLM LoRA Eval

Evaluation harness, synthetic document/chart VQA benchmark, analytical **LoRA / QLoRA VRAM planner**, FastAPI service, and Colab GPU fine-tuning workflow for compact open Vision-Language Models (`Qwen2.5-VL-3B-Instruct`, `SmolVLM-2B-Instruct`, `PaliGemma-3B-Mix-224`).

> **Provenance Guarantee:** Every metric in this repository is explicitly tagged as **`measured`** (executed locally on CPU), **`oracle_reference`** (privileged ground-truth ceiling), or **`analytical_estimate`** (closed-form parameter and memory math). GPU fine-tuning accuracy numbers are **not fabricated** — the Colab T4/L4 QLoRA notebook is included unrun with empty outputs and exports standardized JSONL for apples-to-apples local comparison via `vlm-eval compare`.

![Sample Multimodal Benchmark Grid](docs/assets/sample_multimodal_grid.png)

## Why This Repo Exists

When adapting compact VLMs (2B–3B parameters) to structured document and chart extraction:
1. **Unstructured benchmarks hide failure modes.** A single aggregate accuracy score masks whether errors come from visual measurement, temporal reasoning, OCR/text extraction, or broken JSON formatting.
2. **VRAM surprises kill Colab runs.** Full fine-tuning of a 3B VLM overflows even a 40 GB A100 in standard mixed-precision AdamW, whereas 4-bit NF4 QLoRA (`r=16`) drops peak memory by **~13x** to fit comfortably on a free-tier **16 GB T4**.
3. **Evaluation harnesses should outlive the notebook.** Keeping dataset generation, scoring, baseline comparison, and VRAM planning in a typed, CPU-first Python package lets you plug in any local checkpoint or hosted VLM API via one standardized JSONL schema.

---

## KPIs & What We Measured

All evaluation reports score predictions against the held-out `test` split (`n=15`, 5 per task) across five KPIs:

| KPI | Definition | Why It Matters |
| :--- | :--- | :--- |
| **Exact Match (EM)** | All expected JSON keys match ground truth exactly (numeric tolerance `±0.01`, normalized text). | Strict end-to-end extraction correctness. |
| **Numeric Tolerance Accuracy (±2%)** | Fraction of numeric fields within `±2%` relative error (or `±0.5` absolute floor for small values). | Separates near-miss visual readings from hallucinated numbers. |
| **Token F1** | Normalized unigram precision/recall harmonic mean between raw output and canonical JSON answer. | Rewards partial structured recall (e.g., right trend direction, wrong delta). |
| **JSON Schema Validity** | Percentage of outputs parsing into a valid JSON object containing all `expected_keys`. | Measures production contract compliance for downstream APIs. |
| **Mean Latency (ms)** | Per-sample inference wall-clock latency recorded during evaluation. | Tracks serving cost alongside accuracy. |

### Benchmark Tasks (`data/dataset.jsonl`)

60 deterministically rendered `640×420` PNGs (`seed=42`) split `train=30` / `val=15` / `test=15`:

- **`bar_chart_value`** — Extract `{"category", "value"}` from a 4-bar color-coded chart (`0–100` scale).
- **`trend_comparison`** — Classify 5-period KPI direction (`increasing` / `decreasing` / `flat`) and `delta_pct`.
- **`invoice_extraction`** — Extract `{"vendor", "invoice_id", "total"}` from a synthetic business invoice document.

---

## Results & Comparative Analysis

### 1. Local CPU Baselines vs. Oracle Ceiling (`measured` on `test`, `n=15`)

| Model / Baseline | Provenance | Exact Match | Numeric Tol ±2% | Token F1 | JSON Validity | Mean Latency (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `majority_prior` | `measured` | 0.0% | 0.0% | 56.5% | 100.0% | 0.00 |
| `pixel_color_heuristic` | `measured` | 33.3% | 33.3% | 75.9% | 100.0% | 21.73 |
| `structured_metadata_upper_bound` | `oracle_reference` | 100.0% | 100.0% | 100.0% | 100.0% | 0.00 |

#### Per-Task Breakdown (`pixel_color_heuristic`, `measured`)

| Task | `n` | Exact Match | Numeric Tol ±2% | Token F1 | Mean Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bar_chart_value` | 5 | **100.0%** | **100.0%** | **100.0%** | 30.78 |
| `trend_comparison` | 5 | 0.0% | 0.0% | 80.0% | 16.94 |
| `invoice_extraction` | 5 | 0.0% | 0.0% | 47.7% | 17.48 |

> **Key Insight:** Pure pixel color geometry solves clean bar-height reading (`100%` EM) and gets the trend direction token right (`80%` F1 via banner color), yet fails completely on exact `delta_pct` and OCR-dependent invoice extraction (`0%` EM) — isolating the exact capability gap where fine-tuned VLMs add value.

![Measured Local Baseline Task Metrics](docs/assets/baseline_task_metrics.png)

### 2. Analytical LoRA / QLoRA VRAM Feasibility (`analytical_estimate`)

Estimated peak training VRAM (GiB) at `batch_size=2`, `seq_len=1024`, `image_tokens=512`, gradient checkpointing **ON** (targeting `q,k,v,o,gate,up,down` projections in the LM tower):

| Model | Method | Trainable Params % | Est. Peak VRAM (GiB) | T4 (15 GiB usable) | L4 (22.5 GiB usable) | A100-40GB |
| :--- | :--- | ---: | ---: | :---: | :---: | :---: |
| `Qwen2.5-VL-3B-Instruct` | Full FT (bf16 + AdamW) | 100.00% | 57.27 | OOM | OOM | OOM |
| `Qwen2.5-VL-3B-Instruct` | LoRA (`r=16`, bf16) | 0.80% | 8.82 | FIT | FIT | FIT |
| `Qwen2.5-VL-3B-Instruct` | **QLoRA (`r=16`, NF4)** | **0.80%** | **4.40** | **FIT** | **FIT** | **FIT** |
| `SmolVLM-2B-Instruct` | Full FT (bf16 + AdamW) | 100.00% | 34.88 | OOM | OOM | FIT |
| `SmolVLM-2B-Instruct` | LoRA (`r=16`, bf16) | 0.80% | 5.82 | FIT | FIT | FIT |
| `SmolVLM-2B-Instruct` | **QLoRA (`r=16`, NF4)** | **0.80%** | **3.36** | **FIT** | **FIT** | **FIT** |
| `PaliGemma-3B-Mix-224` | Full FT (bf16 + AdamW) | 100.00% | 44.85 | OOM | OOM | OOM |
| `PaliGemma-3B-Mix-224` | LoRA (`r=16`, bf16) | 0.67% | 7.07 | FIT | FIT | FIT |
| `PaliGemma-3B-Mix-224` | **QLoRA (`r=16`, NF4)** | **0.67%** | **3.54** | **FIT** | **FIT** | **FIT** |

![Analytical LoRA and QLoRA VRAM Comparison](docs/assets/lora_vram_comparison.png)

Full 63-row matrix (`r=8, 16, 32` across all 3 models and 3 GPUs) is saved in `results/vram_plan.json` and served live via `POST /vram-plan`.

---

## Engineering Decisions & Design Trade-offs

- **Synthetic PNGs over scraped PDFs for the core harness:** Deterministic rendering ensures reproducible pixel geometry, zero copyright/PII risk, and instant local CI execution — while the evaluation schema works identically on real documents.
- **No privileged metadata leakage in `pixel_color_heuristic`:** The heuristic baseline only inspects raw RGB PNG arrays and the user question string (never reading `sample.metadata` or `sample.answer`). Only `structured_metadata_upper_bound` accesses ground truth, and it is explicitly tagged `oracle_reference`.
- **Keep the vision tower in `bf16` for QLoRA math:** Quantizing the LM tower to 4-bit NF4 yields most of the VRAM savings while preserving high-frequency OCR and chart-line fidelity in the smaller vision encoder.
- **Standardized JSONL handoff between Colab and local CLI:** Separating GPU fine-tuning (`notebooks/01_qwen25_vl_3b_qlora_colab.ipynb`) from local scoring (`vlm-eval compare`) keeps local dev lightweight (CPU-only dependencies) and prevents metric drift between environments.
- **Guard optional GPU/API adapters behind lazy imports:** `HFVLMLoRAAdapter` and `HostedVLMAdapter` never pull CUDA wheels or fail at import time in CPU-only containers.

---

## Quickstart

```bash
# 1. Create virtual environment and install CPU dependencies
python -m venv .venv
.venv\Scripts\activate      # Windows (or `source .venv/bin/activate` on Linux/macOS)
pip install -e ".[dev]"

# 2. Run the full local pipeline
vlm-eval generate-data
vlm-eval run-baselines
vlm-eval vram-plan
vlm-eval charts

# 3. Start the FastAPI service
uvicorn vlm_lora.api:app --host 0.0.0.0 --port 8000
```

### Compare Colab QLoRA Notebook Outputs

After running [`notebooks/01_qwen25_vl_3b_qlora_colab.ipynb`](notebooks/01_qwen25_vl_3b_qlora_colab.ipynb) on a Colab T4/L4 GPU runtime, download the two exported JSONL files and run:

```bash
vlm-eval compare \
  --preds results/pixel_color_heuristic_test_predictions.jsonl \
          zeroshot_test_predictions.jsonl \
          qlora_r16_test_predictions.jsonl
```

### FastAPI Endpoints

- `GET /health` — Service status and version.
- `GET /tasks` — Benchmark task definitions, splits, supported models, and GPU targets.
- `POST /vram-plan` — Compute analytical VRAM breakdown for custom rank, batch size, sequence length, image tokens, and GPU.
- `GET /results` — Latest measured local baseline evaluation summary.

---

## Repository Structure

```text
multimodal-vlm-lora-eval/
├── .github/workflows/ci.yml                 # Ruff lint/format, pytest, VRAM planner smoke check
├── data/                                    # Generated 60-item benchmark (images/, train/val/test JSONL)
├── docs/assets/                             # Visually inspected PNG charts & sample grid
├── notebooks/
│   └── 01_qwen25_vl_3b_qlora_colab.ipynb    # Unrun Colab T4/L4 QLoRA training & eval notebook
├── results/                                 # Measured baseline JSON/JSONL + analytical vram_plan.json
├── scripts/run_all.py                       # One-command reproducible CPU runner
├── src/vlm_lora/
│   ├── api.py                               # FastAPI service
│   ├── charts.py                            # Matplotlib chart generators
│   ├── cli.py                               # `vlm-eval` CLI entrypoint
│   ├── dataset.py                           # Synthetic PNG benchmark & sample grid generator
│   ├── evals.py                             # Baseline runner & JSONL comparator
│   ├── memory.py                            # Analytical LoRA/QLoRA VRAM estimator
│   ├── metrics.py                           # EM, Numeric ±2%, Token F1, JSON Schema Validity
│   ├── schemas.py                           # Pydantic schemas
│   └── evaluators/
│       ├── base.py                          # Majority prior, pixel heuristic, oracle ceiling
│       └── adapters.py                      # HF PEFT LoRA & Gemini/OpenAI API adapters
├── tests/test_vlm_lora.py                   # Unit & integration tests
├── Dockerfile
├── .env.example
├── LICENSE                                  # MIT (2026 Rohit Luniya)
└── pyproject.toml
```

---

## Limitations & Scope for Improvement

- **No GPU-measured VLM fine-tuning numbers yet:** This environment is CPU-only; zero-shot vs. QLoRA `Qwen2.5-VL-3B-Instruct` accuracy gains require executing the included Colab T4/L4 notebook.
- **Synthetic clean visual domain:** Rendered charts and invoices lack real-world scan skew, blur, handwriting, and multi-column table layouts. Adding perturbations (rotation, JPEG compression, noisy backgrounds) and integrating public benchmarks (ChartQA / DocVQA) is the natural next step.
- **Analytical VRAM estimates are approximations:** Real PyTorch peak memory depends on CUDA allocator fragmentation, dynamic image tiling resolution, fused kernels (FlashAttention-2), and batch padding.
- **Small test split (`n=15`):** Suitable for fast smoke verification and CI; scale `--n-per-task` (e.g., `200+`) before drawing statistically significant model comparisons.

---

## License

MIT License — Copyright (c) 2026 Rohit Luniya.
