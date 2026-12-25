"""Pydantic schemas for multimodal VQA datasets, predictions, metrics, and VRAM plans."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

TaskType = Literal["bar_chart_value", "trend_comparison", "invoice_extraction"]
SplitType = Literal["train", "val", "test"]
ResultProvenance = Literal["measured", "oracle_reference", "analytical_estimate"]


class VQASample(BaseModel):
    """Single multimodal image-question-answer benchmark record."""

    sample_id: str
    task: TaskType
    split: SplitType
    image_path: str
    question: str
    expected_keys: list[str]
    answer: dict[str, Any]
    answer_text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class PredictionRecord(BaseModel):
    """Standardized evaluator output record (JSONL format shared with Colab notebook)."""

    sample_id: str
    task: TaskType
    split: SplitType
    model_name: str
    raw_output: str
    parsed_output: dict[str, Any] | None = None
    latency_ms: float = Field(ge=0.0)
    provenance: ResultProvenance = "measured"


class TaskMetrics(BaseModel):
    """Aggregated metrics for one task slice."""

    task: TaskType
    n_samples: int
    exact_match: float
    numeric_tol_acc: float
    token_f1: float
    json_schema_validity: float
    mean_latency_ms: float


class ModelEvalReport(BaseModel):
    """Full evaluation summary for a single model or baseline."""

    model_name: str
    split: SplitType
    provenance: ResultProvenance
    n_samples: int
    exact_match: float
    numeric_tol_acc: float
    token_f1: float
    json_schema_validity: float
    mean_latency_ms: float
    per_task: list[TaskMetrics]
    notes: str = ""


class VRAMPlanRequest(BaseModel):
    """Request payload for analytical LoRA/QLoRA VRAM estimation."""

    model_id: str = "Qwen2.5-VL-3B-Instruct"
    method: Literal["full_ft", "lora", "qlora"] = "qlora"
    lora_rank: int = Field(default=16, ge=0, le=256)
    batch_size: int = Field(default=2, ge=1, le=64)
    seq_len: int = Field(default=1024, ge=128, le=8192)
    image_tokens: int = Field(default=512, ge=64, le=4096)
    gradient_checkpointing: bool = True
    gpu_name: str = "T4-16GB"


class VRAMPlanResult(BaseModel):
    """Detailed analytical VRAM breakdown for one model/method/GPU configuration."""

    provenance: Literal["analytical_estimate"] = "analytical_estimate"
    model_id: str
    total_params_b: float
    lm_params_b: float
    vision_params_b: float
    method: str
    lora_rank: int
    trainable_params_m: float
    trainable_pct: float
    batch_size: int
    seq_len: int
    image_tokens: int
    gradient_checkpointing: bool
    base_weights_gb: float
    adapter_weights_gb: float
    optimizer_states_gb: float
    gradients_gb: float
    activations_gb: float
    overhead_gb: float
    total_vram_gb: float
    gpu_name: str
    gpu_vram_gb: float
    headroom_gb: float
    fits: bool
    status: Literal["FIT", "TIGHT", "OOM"]
