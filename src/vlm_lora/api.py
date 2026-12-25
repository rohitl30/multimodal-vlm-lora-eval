"""FastAPI service exposing VRAM planning, benchmark metadata, and evaluation results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException

from vlm_lora import __version__
from vlm_lora.memory import GPU_CATALOG, MODEL_CATALOG, estimate_vram
from vlm_lora.schemas import VRAMPlanRequest, VRAMPlanResult

app = FastAPI(
    title="Multimodal VLM LoRA Eval API",
    version=__version__,
    description=(
        "Serves analytical LoRA/QLoRA VRAM feasibility plans, benchmark task definitions, "
        "and measured local CPU baseline evaluation reports."
    ),
)

RESULTS_PATH = Path("results/baseline_summary.json")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/tasks")
def list_tasks() -> dict[str, Any]:
    return {
        "benchmark": "synthetic_multimodal_chart_trend_invoice_v1",
        "splits": {"train": 30, "val": 15, "test": 15},
        "tasks": [
            {
                "id": "bar_chart_value",
                "description": "Extract exact numeric value for a named category bar from a rendered PNG bar chart.",
                "expected_keys": ["category", "value"],
            },
            {
                "id": "trend_comparison",
                "description": "Identify overall trend direction (increasing/decreasing/flat) and percentage delta from P1 to P5.",
                "expected_keys": ["trend", "delta_pct"],
            },
            {
                "id": "invoice_extraction",
                "description": "Extract vendor name, invoice_id, and total amount from a rendered synthetic invoice PNG.",
                "expected_keys": ["vendor", "invoice_id", "total"],
            },
        ],
        "models": list(MODEL_CATALOG.keys()),
        "gpus": list(GPU_CATALOG.keys()),
    }


@app.post("/vram-plan", response_model=VRAMPlanResult)
def vram_plan(req: VRAMPlanRequest) -> VRAMPlanResult:
    try:
        return estimate_vram(req)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/results")
def get_results() -> dict[str, Any]:
    if not RESULTS_PATH.exists():
        return {
            "provenance": "none",
            "reports": [],
            "message": "Run `vlm-eval run-baselines` first.",
        }
    data = json.loads(RESULTS_PATH.read_text(encoding="utf-8"))
    return {"source": str(RESULTS_PATH), "reports": data}
