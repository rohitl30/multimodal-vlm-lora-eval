"""One-command local CPU reproduction: generate data, run baselines, compute VRAM plan, render charts."""

from __future__ import annotations

import json
from pathlib import Path

from vlm_lora.charts import plot_baseline_task_metrics, plot_lora_vram_comparison
from vlm_lora.dataset import generate_dataset, render_sample_grid
from vlm_lora.evals import run_local_baselines
from vlm_lora.memory import build_vram_matrix


def main() -> None:
    samples = generate_dataset(output_dir="data", n_per_task=20, seed=42)
    render_sample_grid(samples, out_path="docs/assets/sample_multimodal_grid.png")
    reports = run_local_baselines(
        manifest_path="data/dataset.jsonl", results_dir="results", eval_split="test"
    )
    matrix = build_vram_matrix(
        batch_size=2, seq_len=1024, image_tokens=512, gradient_checkpointing=True
    )
    Path("results/vram_plan.json").write_text(
        json.dumps([r.model_dump() for r in matrix], indent=2), encoding="utf-8"
    )
    plot_baseline_task_metrics(reports, out_path="docs/assets/baseline_task_metrics.png")
    plot_lora_vram_comparison(out_path="docs/assets/lora_vram_comparison.png")
    print(
        f"Complete: {len(samples)} samples, {len(reports)} eval reports, {len(matrix)} VRAM rows."
    )


if __name__ == "__main__":
    main()
