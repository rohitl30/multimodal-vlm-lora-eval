"""Evaluation orchestration helpers for local baselines and external JSONL runs."""

from __future__ import annotations

import json
from pathlib import Path

from vlm_lora.dataset import load_dataset
from vlm_lora.evaluators.base import (
    MajorityPriorEvaluator,
    OracleUpperBoundEvaluator,
    PixelColorHeuristicEvaluator,
)
from vlm_lora.metrics import score_predictions
from vlm_lora.schemas import ModelEvalReport, PredictionRecord, SplitType


def run_local_baselines(
    manifest_path: str | Path = "data/dataset.jsonl",
    results_dir: str | Path = "results",
    eval_split: SplitType = "test",
) -> list[ModelEvalReport]:
    """Run all measured local CPU baselines + oracle ceiling and persist JSON/JSONL artifacts."""
    train_samples = load_dataset(manifest_path, split="train")
    eval_samples = load_dataset(manifest_path, split=eval_split)
    out_dir = Path(results_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    evaluators = [
        MajorityPriorEvaluator(train_samples),
        PixelColorHeuristicEvaluator(),
        OracleUpperBoundEvaluator(),
    ]
    notes_map = {
        "majority_prior": "Fits per-task mode/median on train split only; no image input.",
        "pixel_color_heuristic": "Direct PNG pixel inspection (bar heights + trend banner color); no OCR or metadata.",
        "structured_metadata_upper_bound": "Privileged oracle reference reading ground-truth JSON (ceiling only).",
    }

    reports: list[ModelEvalReport] = []
    for ev in evaluators:
        preds = [ev.predict(s) for s in eval_samples]
        pred_file = out_dir / f"{ev.name}_{eval_split}_predictions.jsonl"
        with pred_file.open("w", encoding="utf-8") as f:
            for p in preds:
                f.write(p.model_dump_json() + "\n")

        report = score_predictions(
            samples=eval_samples,
            predictions=preds,
            model_name=ev.name,
            split=eval_split,
            provenance=ev.provenance,
            notes=notes_map.get(ev.name, ""),
        )
        reports.append(report)

    summary_path = out_dir / "baseline_summary.json"
    summary_path.write_text(
        json.dumps([r.model_dump() for r in reports], indent=2),
        encoding="utf-8",
    )
    return reports


def load_predictions_jsonl(path: str | Path) -> list[PredictionRecord]:
    """Load standardized PredictionRecord entries from a JSONL file."""
    records: list[PredictionRecord] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(PredictionRecord.model_validate_json(line))
    return records


def compare_prediction_files(
    manifest_path: str | Path,
    prediction_files: list[str | Path],
    split: SplitType = "test",
) -> list[ModelEvalReport]:
    """Score and compare one or more standardized JSONL prediction files."""
    samples = load_dataset(manifest_path, split=split)
    reports: list[ModelEvalReport] = []
    for pf in prediction_files:
        preds = load_predictions_jsonl(pf)
        if not preds:
            continue
        model_name = preds[0].model_name
        prov = preds[0].provenance
        reports.append(
            score_predictions(
                samples=samples,
                predictions=preds,
                model_name=model_name,
                split=split,
                provenance=prov,
                notes=f"Loaded from {Path(pf).name}",
            )
        )
    return reports
