"""CLI entrypoint (`vlm-eval`) for data generation, baselines, VRAM planning, and charts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from vlm_lora.charts import plot_baseline_task_metrics, plot_lora_vram_comparison
from vlm_lora.dataset import generate_dataset, load_dataset, render_sample_grid
from vlm_lora.evals import compare_prediction_files, run_local_baselines
from vlm_lora.memory import build_vram_matrix
from vlm_lora.schemas import ModelEvalReport


def _print_reports_table(reports: list[ModelEvalReport]) -> None:
    header = (
        f"{'Model':<34} {'Provenance':<17} {'EM':>7} {'Num±2%':>8} "
        f"{'TokF1':>7} {'JSON%':>7} {'Lat(ms)':>9}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        print(
            f"{r.model_name:<34} {r.provenance:<17} "
            f"{r.exact_match * 100:>6.1f}% {r.numeric_tol_acc * 100:>7.1f}% "
            f"{r.token_f1 * 100:>6.1f}% {r.json_schema_validity * 100:>6.1f}% "
            f"{r.mean_latency_ms:>9.2f}"
        )


def cmd_generate_data(args: argparse.Namespace) -> None:
    samples = generate_dataset(output_dir=args.out_dir, n_per_task=args.n_per_task, seed=args.seed)
    grid_path = render_sample_grid(samples, out_path=args.grid_out)
    print(f"Generated {len(samples)} multimodal VQA samples in {args.out_dir}")
    print(f"Saved sample grid to {grid_path}")


def cmd_run_baselines(args: argparse.Namespace) -> None:
    reports = run_local_baselines(
        manifest_path=args.manifest,
        results_dir=args.results_dir,
        eval_split=args.split,
    )
    _print_reports_table(reports)


def cmd_vram_plan(args: argparse.Namespace) -> None:
    rows = build_vram_matrix(
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        image_tokens=args.image_tokens,
        gradient_checkpointing=not args.no_grad_ckpt,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps([r.model_dump() for r in rows], indent=2), encoding="utf-8")
    print(f"Saved {len(rows)} analytical VRAM plan rows to {out_path}")
    # Print compact T4/L4 summary for r=16 & full_ft
    subset = [
        r
        for r in rows
        if r.gpu_name == "T4-16GB"
        and ((r.method == "full_ft") or (r.method in ("lora", "qlora") and r.lora_rank == 16))
    ]
    print(f"{'Model':<24} {'Method':<8} {'Train%':>7} {'VRAM(GB)':>9} {'T4 Status':>10}")
    print("-" * 64)
    for r in subset:
        print(
            f"{r.model_id:<24} {r.method:<8} {r.trainable_pct:>6.2f}% "
            f"{r.total_vram_gb:>9.2f} {r.status:>10}"
        )


def cmd_compare(args: argparse.Namespace) -> None:
    reports = compare_prediction_files(
        manifest_path=args.manifest,
        prediction_files=args.preds,
        split=args.split,
    )
    _print_reports_table(reports)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps([r.model_dump() for r in reports], indent=2),
            encoding="utf-8",
        )
        print(f"Saved comparison JSON to {out_path}")


def cmd_charts(args: argparse.Namespace) -> None:
    summary_path = Path(args.summary)
    if not summary_path.exists():
        raise FileNotFoundError(
            f"Summary file {summary_path} not found. Run `vlm-eval run-baselines` first."
        )
    raw = json.loads(summary_path.read_text(encoding="utf-8"))
    reports = [ModelEvalReport.model_validate(item) for item in raw]
    p1 = plot_baseline_task_metrics(
        reports, out_path=Path(args.assets_dir) / "baseline_task_metrics.png"
    )
    p2 = plot_lora_vram_comparison(out_path=Path(args.assets_dir) / "lora_vram_comparison.png")
    samples = load_dataset(args.manifest)
    p3 = render_sample_grid(samples, out_path=Path(args.assets_dir) / "sample_multimodal_grid.png")
    print(f"Generated charts: {p1}, {p2}, {p3}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="vlm-eval", description="Multimodal VLM LoRA Eval CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_gen = sub.add_parser("generate-data", help="Generate synthetic multimodal VQA PNGs + JSONL.")
    p_gen.add_argument("--out-dir", default="data")
    p_gen.add_argument("--n-per-task", type=int, default=20)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--grid-out", default="docs/assets/sample_multimodal_grid.png")
    p_gen.set_defaults(func=cmd_generate_data)

    p_base = sub.add_parser("run-baselines", help="Run local CPU baselines + oracle ceiling.")
    p_base.add_argument("--manifest", default="data/dataset.jsonl")
    p_base.add_argument("--results-dir", default="results")
    p_base.add_argument("--split", choices=["train", "val", "test"], default="test")
    p_base.set_defaults(func=cmd_run_baselines)

    p_vram = sub.add_parser("vram-plan", help="Compute analytical LoRA/QLoRA VRAM matrix.")
    p_vram.add_argument("--batch-size", type=int, default=2)
    p_vram.add_argument("--seq-len", type=int, default=1024)
    p_vram.add_argument("--image-tokens", type=int, default=512)
    p_vram.add_argument("--no-grad-ckpt", action="store_true")
    p_vram.add_argument("--out", default="results/vram_plan.json")
    p_vram.set_defaults(func=cmd_vram_plan)

    p_cmp = sub.add_parser("compare", help="Compare standardized JSONL prediction files.")
    p_cmp.add_argument("--manifest", default="data/dataset.jsonl")
    p_cmp.add_argument("--split", choices=["train", "val", "test"], default="test")
    p_cmp.add_argument("--preds", nargs="+", required=True)
    p_cmp.add_argument("--out", default=None)
    p_cmp.set_defaults(func=cmd_compare)

    p_ch = sub.add_parser("charts", help="Render PNG charts into docs/assets/.")
    p_ch.add_argument("--manifest", default="data/dataset.jsonl")
    p_ch.add_argument("--summary", default="results/baseline_summary.json")
    p_ch.add_argument("--assets-dir", default="docs/assets")
    p_ch.set_defaults(func=cmd_charts)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
