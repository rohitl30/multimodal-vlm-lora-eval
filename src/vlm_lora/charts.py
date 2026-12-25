"""Matplotlib chart generation for measured baselines and analytical VRAM budgets."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from vlm_lora.memory import build_vram_matrix
from vlm_lora.schemas import ModelEvalReport


def plot_baseline_task_metrics(
    reports: list[ModelEvalReport],
    out_path: str | Path = "docs/assets/baseline_task_metrics.png",
) -> Path:
    """Plot per-task Exact Match and Numeric Tolerance (±2%) across local baselines + oracle."""
    tasks = ["bar_chart_value", "trend_comparison", "invoice_extraction"]
    task_labels = ["Bar Chart\nValue", "Trend\nComparison", "Invoice\nExtraction"]
    colors = ["#94a3b8", "#2563eb", "#0f766e"]

    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.9), sharey=True)
    fig.patch.set_facecolor("white")
    x = np.arange(len(tasks))
    n_models = max(len(reports), 1)
    width = 0.25 if n_models <= 3 else 0.72 / n_models

    for idx, rep in enumerate(reports):
        by_task = {t.task: t for t in rep.per_task}
        em_vals = [by_task[t].exact_match * 100.0 if t in by_task else 0.0 for t in tasks]
        num_vals = [by_task[t].numeric_tol_acc * 100.0 if t in by_task else 0.0 for t in tasks]
        offset = (idx - (n_models - 1) / 2) * width
        label = rep.model_name.replace("_", " ").title()
        if rep.provenance == "oracle_reference":
            label += " (Oracle)"
        c = colors[idx % len(colors)]

        bars1 = axes[0].bar(x + offset, em_vals, width, label=label, color=c, edgecolor="white")
        bars2 = axes[1].bar(x + offset, num_vals, width, label=label, color=c, edgecolor="white")
        for b in bars1:
            h = b.get_height()
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                h + 2.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1e293b",
            )
        for b in bars2:
            h = b.get_height()
            axes[1].text(
                b.get_x() + b.get_width() / 2,
                h + 2.0,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
                color="#1e293b",
            )

    for ax, title in zip(
        axes,
        ["Exact Match (Measured Test Split)", "Numeric Tolerance ±2% (Measured Test Split)"],
        strict=True,
    ):
        ax.set_title(title, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(task_labels, fontsize=9.5, color="#334155")
        ax.set_ylim(0, 118)
        ax.grid(axis="y", linestyle="--", alpha=0.35, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Accuracy (%)", fontsize=10, color="#334155")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", ncol=min(len(labels), 3), frameon=False, fontsize=9.5
    )
    fig.suptitle(
        "Local CPU Baseline Performance vs. Oracle Ceiling (n=15 Test Split, Zero Fabricated VLM Runs)",
        fontsize=12.5,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.08, 1, 0.93])
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest


def plot_lora_vram_comparison(
    out_path: str | Path = "docs/assets/lora_vram_comparison.png",
) -> Path:
    """Stacked VRAM breakdown comparing Full FT vs LoRA r=16 vs QLoRA r=16 across 3 compact VLMs."""
    matrix = build_vram_matrix(
        batch_size=2, seq_len=1024, image_tokens=512, gradient_checkpointing=True
    )
    # Filter to T4-16GB view (total VRAM is hardware-independent; reference lines show GPU limits)
    rows = [
        r
        for r in matrix
        if r.gpu_name == "T4-16GB"
        and ((r.method == "full_ft") or (r.method in ("lora", "qlora") and r.lora_rank == 16))
    ]
    models = ["Qwen2.5-VL-3B-Instruct", "SmolVLM-2B-Instruct", "PaliGemma-3B-Mix-224"]
    short_models = ["Qwen2.5-VL-3B", "SmolVLM-2B", "PaliGemma-3B"]
    methods = [("full_ft", "Full FT"), ("lora", "LoRA\nr=16"), ("qlora", "QLoRA\nr=16")]

    fig, axes = plt.subplots(1, 3, figsize=(13.4, 5.2), sharey=True)
    fig.patch.set_facecolor("white")

    stack_colors = {
        "Base Weights": "#1e3a8a",
        "Optimizer States": "#dc2626",
        "Gradients + Adapters": "#f59e0b",
        "Activations": "#0ea5e9",
        "CUDA Overhead": "#94a3b8",
    }

    max_vram = max(r.total_vram_gb for r in rows) * 1.15
    for ax, m_id, m_short in zip(axes, models, short_models, strict=True):
        m_rows = [r for r in rows if r.model_id == m_id]
        ordered = [next(r for r in m_rows if r.method == mk) for mk, _ in methods]
        x = np.arange(len(methods))
        bottom = np.zeros(len(methods))

        parts = {
            "Base Weights": np.array([r.base_weights_gb for r in ordered]),
            "Optimizer States": np.array([r.optimizer_states_gb for r in ordered]),
            "Gradients + Adapters": np.array(
                [r.gradients_gb + r.adapter_weights_gb for r in ordered]
            ),
            "Activations": np.array([r.activations_gb for r in ordered]),
            "CUDA Overhead": np.array([r.overhead_gb for r in ordered]),
        }

        for label, vals in parts.items():
            ax.bar(
                x,
                vals,
                width=0.58,
                bottom=bottom,
                label=label,
                color=stack_colors[label],
                edgecolor="white",
            )
            bottom += vals

        for i, total in enumerate(bottom):
            ax.text(
                x[i],
                total + 1.0,
                f"{total:.1f} GB",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color="#0f172a",
            )

        ax.axhline(15.0, color="#16a34a", linestyle="--", linewidth=1.4, label="T4 usable (15 GB)")
        ax.axhline(22.5, color="#7c3aed", linestyle=":", linewidth=1.4, label="L4 usable (22.5 GB)")
        ax.set_title(m_short, fontsize=11.5, fontweight="bold", color="#0f172a", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels([ml for _, ml in methods], fontsize=9.5, color="#334155")
        ax.set_ylim(0, max_vram)
        ax.grid(axis="y", linestyle="--", alpha=0.3, color="#94a3b8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.set_axisbelow(True)

    axes[0].set_ylabel("Estimated Peak VRAM (GiB)", fontsize=10, color="#334155")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9)
    fig.suptitle(
        "Analytical VRAM Breakdown: Full FT vs. LoRA vs. QLoRA (bs=2, seq=1024, img_tok=512, Grad Ckpt ON)",
        fontsize=12,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.11, 1, 0.93])
    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=180)
    plt.close(fig)
    return dest
