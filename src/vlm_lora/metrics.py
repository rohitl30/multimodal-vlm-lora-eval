"""Evaluation metrics for structured multimodal Chart/Trend/Invoice VQA."""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from vlm_lora.schemas import (
    ModelEvalReport,
    PredictionRecord,
    ResultProvenance,
    SplitType,
    TaskMetrics,
    TaskType,
    VQASample,
)


def extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object from raw model text, handling markdown code fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        obj = json.loads(text)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except json.JSONDecodeError:
            return None


def _normalize_text(val: Any) -> str:
    s = str(val).strip().lower()
    s = re.sub(r"[^a-z0-9.\-\s]+", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def compute_token_f1(pred_text: str, gold_text: str) -> float:
    pred_tokens = _normalize_text(pred_text).split()
    gold_tokens = _normalize_text(gold_text).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(gold_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_tokens)
    rec = overlap / len(gold_tokens)
    return round(2 * prec * rec / (prec + rec), 4)


def check_schema_validity(parsed: dict[str, Any] | None, expected_keys: list[str]) -> bool:
    if parsed is None:
        return False
    return all(k in parsed for k in expected_keys)


def check_numeric_tolerance(
    parsed: dict[str, Any] | None,
    gold: dict[str, Any],
    rel_tol: float = 0.02,
) -> float:
    """Return fraction of numeric gold fields matched within ±rel_tol (or ±0.5 absolute for small values)."""
    if parsed is None:
        return 0.0
    numeric_keys = [
        k for k, v in gold.items() if isinstance(v, (int, float)) and not isinstance(v, bool)
    ]
    if not numeric_keys:
        return 1.0
    hits = 0
    for key in numeric_keys:
        g = float(gold[key])
        p_raw = parsed.get(key)
        if not isinstance(p_raw, (int, float)) or isinstance(p_raw, bool):
            continue
        p = float(p_raw)
        tol = max(abs(g) * rel_tol, 0.5)
        if abs(p - g) <= tol:
            hits += 1
    return hits / len(numeric_keys)


def check_exact_match(parsed: dict[str, Any] | None, gold: dict[str, Any]) -> bool:
    if parsed is None:
        return False
    if set(gold.keys()) != set(parsed.keys()):
        return False
    for k, gv in gold.items():
        pv = parsed.get(k)
        if isinstance(gv, (int, float)) and not isinstance(gv, bool):
            if not isinstance(pv, (int, float)) or isinstance(pv, bool):
                return False
            if abs(float(pv) - float(gv)) > 1e-2:
                return False
        elif _normalize_text(pv) != _normalize_text(gv):
            return False
    return True


def score_predictions(
    samples: list[VQASample],
    predictions: list[PredictionRecord],
    model_name: str,
    split: SplitType,
    provenance: ResultProvenance,
    notes: str = "",
) -> ModelEvalReport:
    """Aggregate exact match, numeric tolerance accuracy, token F1, JSON validity, and latency."""
    sample_map = {s.sample_id: s for s in samples}
    rows: list[dict[str, Any]] = []
    for pred in predictions:
        sample = sample_map.get(pred.sample_id)
        if sample is None:
            continue
        parsed = (
            pred.parsed_output
            if pred.parsed_output is not None
            else extract_json_object(pred.raw_output)
        )
        valid = check_schema_validity(parsed, sample.expected_keys)
        em = check_exact_match(parsed, sample.answer) if valid else False
        num_acc = check_numeric_tolerance(parsed, sample.answer) if valid else 0.0
        f1 = compute_token_f1(pred.raw_output, sample.answer_text)
        rows.append(
            {
                "task": sample.task,
                "em": float(em),
                "num_acc": float(num_acc),
                "f1": float(f1),
                "valid": float(valid),
                "latency_ms": pred.latency_ms,
            }
        )

    if not rows:
        raise ValueError("No matching predictions found for the provided dataset samples.")

    tasks_order: list[TaskType] = ["bar_chart_value", "trend_comparison", "invoice_extraction"]
    per_task: list[TaskMetrics] = []
    for task in tasks_order:
        t_rows = [r for r in rows if r["task"] == task]
        if not t_rows:
            continue
        n = len(t_rows)
        per_task.append(
            TaskMetrics(
                task=task,
                n_samples=n,
                exact_match=round(sum(r["em"] for r in t_rows) / n, 4),
                numeric_tol_acc=round(sum(r["num_acc"] for r in t_rows) / n, 4),
                token_f1=round(sum(r["f1"] for r in t_rows) / n, 4),
                json_schema_validity=round(sum(r["valid"] for r in t_rows) / n, 4),
                mean_latency_ms=round(sum(r["latency_ms"] for r in t_rows) / n, 3),
            )
        )

    n_all = len(rows)
    return ModelEvalReport(
        model_name=model_name,
        split=split,
        provenance=provenance,
        n_samples=n_all,
        exact_match=round(sum(r["em"] for r in rows) / n_all, 4),
        numeric_tol_acc=round(sum(r["num_acc"] for r in rows) / n_all, 4),
        token_f1=round(sum(r["f1"] for r in rows) / n_all, 4),
        json_schema_validity=round(sum(r["valid"] for r in rows) / n_all, 4),
        mean_latency_ms=round(sum(r["latency_ms"] for r in rows) / n_all, 3),
        per_task=per_task,
        notes=notes,
    )
