"""Unit and integration tests for multimodal-vlm-lora-eval."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from vlm_lora.api import app
from vlm_lora.dataset import generate_dataset, load_dataset
from vlm_lora.evals import compare_prediction_files, run_local_baselines
from vlm_lora.memory import build_vram_matrix, estimate_vram
from vlm_lora.metrics import (
    check_exact_match,
    check_numeric_tolerance,
    compute_token_f1,
    extract_json_object,
)
from vlm_lora.schemas import VRAMPlanRequest


def test_dataset_generation_and_splits(tmp_path: Path) -> None:
    samples = generate_dataset(output_dir=tmp_path, n_per_task=12, seed=7)
    assert len(samples) == 36
    assert sum(1 for s in samples if s.split == "train") == 18
    assert sum(1 for s in samples if s.split == "val") == 9
    assert sum(1 for s in samples if s.split == "test") == 9
    for s in samples:
        assert Path(s.image_path).exists()
    loaded = load_dataset(tmp_path / "dataset.jsonl", split="test")
    assert len(loaded) == 9


def test_metrics_parsing_and_scoring() -> None:
    obj = extract_json_object('```json\n{"category": "Q1", "value": 42}\n```')
    assert obj == {"category": "Q1", "value": 42}
    assert check_exact_match(obj, {"category": "Q1", "value": 42}) is True
    assert check_numeric_tolerance({"value": 42.5}, {"value": 42.0}, rel_tol=0.02) == 1.0
    assert check_numeric_tolerance({"value": 55.0}, {"value": 42.0}, rel_tol=0.02) == 0.0
    assert compute_token_f1("increasing 12.5", "increasing 12.5") == 1.0


def test_vram_estimator_monotonicity() -> None:
    full_ft = estimate_vram(
        VRAMPlanRequest(model_id="Qwen2.5-VL-3B-Instruct", method="full_ft", gpu_name="T4-16GB")
    )
    lora_r16 = estimate_vram(
        VRAMPlanRequest(
            model_id="Qwen2.5-VL-3B-Instruct", method="lora", lora_rank=16, gpu_name="T4-16GB"
        )
    )
    qlora_r16 = estimate_vram(
        VRAMPlanRequest(
            model_id="Qwen2.5-VL-3B-Instruct", method="qlora", lora_rank=16, gpu_name="T4-16GB"
        )
    )
    assert full_ft.provenance == "analytical_estimate"
    assert full_ft.total_vram_gb > lora_r16.total_vram_gb > qlora_r16.total_vram_gb
    assert full_ft.fits is False
    assert qlora_r16.fits is True
    assert 0.5 < qlora_r16.trainable_pct < 3.0

    matrix = build_vram_matrix()
    assert len(matrix) == 3 * 7 * 3  # 3 models x 7 configs x 3 GPUs


def test_baselines_and_compare(tmp_path: Path) -> None:
    generate_dataset(output_dir=tmp_path / "data", n_per_task=12, seed=42)
    reports = run_local_baselines(
        manifest_path=tmp_path / "data/dataset.jsonl",
        results_dir=tmp_path / "results",
        eval_split="test",
    )
    by_name = {r.model_name: r for r in reports}
    assert by_name["majority_prior"].provenance == "measured"
    assert by_name["pixel_color_heuristic"].provenance == "measured"
    assert by_name["structured_metadata_upper_bound"].provenance == "oracle_reference"
    assert by_name["structured_metadata_upper_bound"].exact_match == 1.0
    # Pixel heuristic should read bar charts accurately without privileged metadata
    bar_metrics = next(
        t for t in by_name["pixel_color_heuristic"].per_task if t.task == "bar_chart_value"
    )
    assert bar_metrics.numeric_tol_acc >= 0.75

    compared = compare_prediction_files(
        manifest_path=tmp_path / "data/dataset.jsonl",
        prediction_files=[tmp_path / "results/pixel_color_heuristic_test_predictions.jsonl"],
        split="test",
    )
    assert len(compared) == 1
    assert compared[0].model_name == "pixel_color_heuristic"


def test_fastapi_endpoints() -> None:
    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["status"] == "ok"

    r_tasks = client.get("/tasks")
    assert r_tasks.status_code == 200
    assert len(r_tasks.json()["tasks"]) == 3

    r_plan = client.post(
        "/vram-plan",
        json={
            "model_id": "Qwen2.5-VL-3B-Instruct",
            "method": "qlora",
            "lora_rank": 16,
            "gpu_name": "T4-16GB",
        },
    )
    assert r_plan.status_code == 200
    body = r_plan.json()
    assert body["provenance"] == "analytical_estimate"
    assert body["fits"] is True

    r_results = client.get("/results")
    assert r_results.status_code == 200
