"""Deterministic synthetic multimodal Chart/Trend/Invoice VQA dataset generator."""

from __future__ import annotations

import json
import random
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from vlm_lora.schemas import SplitType, TaskType, VQASample

CATEGORIES_POOL = [
    ["Q1", "Q2", "Q3", "Q4"],
    ["North", "South", "East", "West"],
    ["Cloud", "Edge", "Mobile", "API"],
    ["Search", "Social", "Email", "Direct"],
    ["Alpha", "Beta", "Gamma", "Delta"],
]

VENDORS = [
    "Horizon Cloud Labs",
    "Vertex Office Supply",
    "Meridian Data Systems",
    "Northstar Logistics",
    "Cobalt Print & Media",
    "Apex Compute Hosting",
    "Redwood Analytics Inc.",
    "Summit Hardware Co.",
]

LINE_ITEMS = [
    "GPU Compute Hours",
    "Managed Storage Tier",
    "API Inference Pack",
    "Monitoring Seat License",
    "Data Egress Allocation",
    "Support Retainer",
]

# Fixed high-contrast bar palette so pixel_color_heuristic can reliably locate bars without metadata
BAR_COLORS = [
    (37, 99, 235),  # blue (#2563eb)
    (16, 185, 129),  # emerald (#10b981)
    (245, 158, 11),  # amber (#f59e0b)
    (239, 68, 68),  # red (#ef4444)
]
BAR_COLOR_NAMES = ["blue", "green", "orange", "red"]

IMG_W, IMG_H = 640, 420
CHART_PLOT_BOX = (85, 75, 590, 345)  # x0, y0, x1, y1
CHART_MAX_Y = 100


def _load_font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "C:/Windows/Fonts/arialbd.ttf" if bold else "C:/Windows/Fonts/arial.ttf",
        "C:/Windows/Fonts/DejaVuSans-Bold.ttf" if bold else "C:/Windows/Fonts/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _assign_splits(n_per_task: int) -> list[SplitType]:
    """Deterministic 50/25/25 split (e.g., 10 train, 5 val, 5 test for n=20)."""
    n_train = n_per_task // 2
    n_val = (n_per_task - n_train) // 2
    n_test = n_per_task - n_train - n_val
    return (["train"] * n_train) + (["val"] * n_val) + (["test"] * n_test)


def _render_bar_chart(
    title: str,
    categories: list[str],
    values: list[int],
    target_idx: int,
    out_path: Path,
) -> None:
    img = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20, bold=True)
    f_label = _load_font(14, bold=False)
    f_small = _load_font(12, bold=False)

    draw.rectangle((0, 0, IMG_W - 1, IMG_H - 1), outline=(226, 232, 240), width=2)
    draw.text((28, 22), title, fill=(15, 23, 42), font=f_title)
    draw.text((28, 48), "Metric scale: 0 to 100 units", fill=(100, 116, 139), font=f_small)

    x0, y0, x1, y1 = CHART_PLOT_BOX
    # Horizontal gridlines
    for tick in [0, 25, 50, 75, 100]:
        ty = int(y1 - (tick / CHART_MAX_Y) * (y1 - y0))
        draw.line((x0, ty, x1, ty), fill=(226, 232, 240), width=1)
        draw.text((x0 - 38, ty - 7), str(tick), fill=(71, 85, 105), font=f_small)

    # Axes
    draw.line((x0, y0, x0, y1), fill=(51, 65, 85), width=2)
    draw.line((x0, y1, x1, y1), fill=(51, 65, 85), width=2)

    n = len(categories)
    slot_w = (x1 - x0) / n
    bar_w = int(slot_w * 0.56)

    for i, (cat, val) in enumerate(zip(categories, values, strict=True)):
        cx = x0 + (i + 0.5) * slot_w
        bx0 = int(cx - bar_w / 2)
        bx1 = int(cx + bar_w / 2)
        bar_h = int((val / CHART_MAX_Y) * (y1 - y0))
        by0 = y1 - bar_h
        color = BAR_COLORS[i % len(BAR_COLORS)]
        draw.rectangle((bx0, by0, bx1, y1 - 1), fill=color)
        draw.text((cx - 12, by0 - 20), str(val), fill=(15, 23, 42), font=f_small)
        draw.text((bx0 + 6, y1 + 10), cat, fill=(30, 41, 59), font=f_label)
        draw.text(
            (bx0 + 6, y1 + 30),
            f"({BAR_COLOR_NAMES[i]})",
            fill=(100, 116, 139),
            font=f_small,
        )

    # Subtle target indicator legend at bottom
    target_color = BAR_COLOR_NAMES[target_idx]
    draw.text(
        (28, IMG_H - 28),
        f"Query target bar: {categories[target_idx]} ({target_color})",
        fill=(71, 85, 105),
        font=f_small,
    )
    img.save(out_path)


def _render_trend_chart(
    title: str,
    series: list[float],
    trend: str,
    delta_pct: float,
    out_path: Path,
) -> None:
    img = Image.new("RGB", (IMG_W, IMG_H), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(20, bold=True)
    f_kpi = _load_font(28, bold=True)
    f_label = _load_font(14, bold=False)
    f_small = _load_font(12, bold=False)

    palette = {
        "increasing": (16, 185, 129),  # emerald green
        "decreasing": (239, 68, 68),  # red
        "flat": (100, 116, 139),  # slate gray
    }
    accent = palette[trend]

    draw.rectangle((0, 0, IMG_W - 1, IMG_H - 1), outline=(226, 232, 240), width=2)
    # Accent bar at top (visual cue used by VLMs & color baselines)
    draw.rectangle((0, 0, IMG_W - 1, 8), fill=accent)

    draw.text((28, 22), title, fill=(15, 23, 42), font=f_title)
    sign = "+" if delta_pct > 0 else ""
    draw.text((28, 52), f"{series[-1]:.1f}", fill=(15, 23, 42), font=f_kpi)
    draw.text((135, 62), f"{sign}{delta_pct:.1f}% vs period 1", fill=accent, font=f_label)

    x0, y0, x1, y1 = 80, 115, 590, 345
    min_v = max(0.0, min(series) - 12.0)
    max_v = max(series) + 12.0
    span = max(max_v - min_v, 1.0)

    for i in range(5):
        frac = i / 4
        ty = int(y1 - frac * (y1 - y0))
        val_lbl = min_v + frac * span
        draw.line((x0, ty, x1, ty), fill=(226, 232, 240), width=1)
        draw.text((x0 - 44, ty - 7), f"{val_lbl:.0f}", fill=(71, 85, 105), font=f_small)

    draw.line((x0, y0, x0, y1), fill=(51, 65, 85), width=2)
    draw.line((x0, y1, x1, y1), fill=(51, 65, 85), width=2)

    pts: list[tuple[int, int]] = []
    for i, val in enumerate(series):
        px = int(x0 + (i / (len(series) - 1)) * (x1 - x0))
        py = int(y1 - ((val - min_v) / span) * (y1 - y0))
        pts.append((px, py))

    # Draw line segments + markers
    for i in range(len(pts) - 1):
        draw.line((pts[i][0], pts[i][1], pts[i + 1][0], pts[i + 1][1]), fill=accent, width=4)
    for i, (px, py) in enumerate(pts):
        draw.ellipse(
            (px - 6, py - 6, px + 6, py + 6), fill=accent, outline=(255, 255, 255), width=2
        )
        draw.text((px - 10, y1 + 12), f"P{i + 1}", fill=(30, 41, 59), font=f_label)
        draw.text((px - 16, py - 24), f"{series[i]:.1f}", fill=(15, 23, 42), font=f_small)

    draw.text(
        (28, IMG_H - 28),
        "Identify overall direction (increasing / decreasing / flat) and delta_pct.",
        fill=(100, 116, 139),
        font=f_small,
    )
    img.save(out_path)


def _render_invoice(
    vendor: str,
    invoice_id: str,
    date_str: str,
    items: list[tuple[str, int, float]],
    subtotal: float,
    tax: float,
    total: float,
    out_path: Path,
) -> None:
    img = Image.new("RGB", (IMG_W, IMG_H), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    f_title = _load_font(22, bold=True)
    f_sub = _load_font(14, bold=True)
    f_body = _load_font(13, bold=False)
    f_total = _load_font(17, bold=True)

    # White paper card
    draw.rectangle(
        (28, 20, IMG_W - 28, IMG_H - 20), fill=(255, 255, 255), outline=(203, 213, 225), width=2
    )
    # Header banner
    draw.rectangle((28, 20, IMG_W - 28, 86), fill=(15, 23, 42))
    draw.text((48, 38), vendor, fill=(255, 255, 255), font=f_title)
    draw.text((IMG_W - 155, 42), "INVOICE", fill=(148, 163, 184), font=f_sub)

    # Meta row
    draw.text((48, 104), f"Invoice ID: {invoice_id}", fill=(30, 41, 59), font=f_sub)
    draw.text((380, 104), f"Date: {date_str}", fill=(71, 85, 105), font=f_body)
    draw.line((48, 132, IMG_W - 48, 132), fill=(226, 232, 240), width=1)

    # Table header
    draw.rectangle((48, 144, IMG_W - 48, 172), fill=(241, 245, 249))
    draw.text((58, 151), "Description", fill=(51, 65, 85), font=f_sub)
    draw.text((350, 151), "Qty", fill=(51, 65, 85), font=f_sub)
    draw.text((415, 151), "Unit Price", fill=(51, 65, 85), font=f_sub)
    draw.text((515, 151), "Amount", fill=(51, 65, 85), font=f_sub)

    y = 186
    for desc, qty, unit_price in items:
        amt = qty * unit_price
        draw.text((58, y), desc, fill=(30, 41, 59), font=f_body)
        draw.text((356, y), str(qty), fill=(30, 41, 59), font=f_body)
        draw.text((418, y), f"${unit_price:,.2f}", fill=(30, 41, 59), font=f_body)
        draw.text((515, y), f"${amt:,.2f}", fill=(15, 23, 42), font=f_body)
        draw.line((48, y + 26, IMG_W - 48, y + 26), fill=(241, 245, 249), width=1)
        y += 34

    # Totals box
    draw.text((395, 296), "Subtotal:", fill=(71, 85, 105), font=f_body)
    draw.text((510, 296), f"${subtotal:,.2f}", fill=(30, 41, 59), font=f_body)
    draw.text((395, 320), "Tax (8%):", fill=(71, 85, 105), font=f_body)
    draw.text((510, 320), f"${tax:,.2f}", fill=(30, 41, 59), font=f_body)
    draw.rectangle(
        (385, 346, IMG_W - 48, 384), fill=(239, 246, 255), outline=(37, 99, 235), width=1
    )
    draw.text((398, 355), "TOTAL:", fill=(29, 78, 216), font=f_total)
    draw.text((495, 355), f"${total:,.2f}", fill=(15, 23, 42), font=f_total)

    img.save(out_path)


def generate_dataset(
    output_dir: str | Path = "data",
    n_per_task: int = 20,
    seed: int = 42,
) -> list[VQASample]:
    """Generate synthetic multimodal VQA PNGs and JSONL manifest."""
    rng = random.Random(seed)
    out_dir = Path(output_dir)
    images_dir = out_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    splits = _assign_splits(n_per_task)
    samples: list[VQASample] = []

    # Task 1: Bar chart value extraction
    for i in range(n_per_task):
        sample_id = f"bar_{i:03d}"
        split = splits[i]
        categories = CATEGORIES_POOL[i % len(CATEGORIES_POOL)]
        values = [rng.randint(18, 95) for _ in range(len(categories))]
        target_idx = rng.randint(0, len(categories) - 1)
        target_cat = categories[target_idx]
        target_val = values[target_idx]
        title = f"Regional Metric Summary #{i + 1}"
        img_rel = f"images/{sample_id}.png"
        _render_bar_chart(title, categories, values, target_idx, out_dir / img_rel)

        answer = {"category": target_cat, "value": target_val}
        question = (
            f"Read the bar chart and return JSON with the exact numeric value for "
            f"category '{target_cat}' ({BAR_COLOR_NAMES[target_idx]} bar). "
            f'Schema: {{"category": string, "value": integer}}.'
        )
        samples.append(
            VQASample(
                sample_id=sample_id,
                task="bar_chart_value",
                split=split,
                image_path=str(out_dir / img_rel).replace("\\", "/"),
                question=question,
                expected_keys=["category", "value"],
                answer=answer,
                answer_text=json.dumps(answer, sort_keys=True),
                metadata={
                    "target_color": BAR_COLOR_NAMES[target_idx],
                    "target_index": target_idx,
                    "categories": categories,
                },
            )
        )

    # Task 2: Trend / comparison reasoning
    trend_cycle = ["increasing", "decreasing", "flat"]
    for i in range(n_per_task):
        sample_id = f"trend_{i:03d}"
        split = splits[i]
        trend = trend_cycle[i % 3]
        base = round(rng.uniform(45.0, 75.0), 1)
        if trend == "increasing":
            steps = [rng.uniform(4.0, 10.0) for _ in range(4)]
        elif trend == "decreasing":
            steps = [-rng.uniform(4.0, 10.0) for _ in range(4)]
        else:
            steps = [rng.uniform(-1.2, 1.2) for _ in range(4)]
        series = [base]
        for s in steps:
            series.append(round(max(10.0, series[-1] + s), 1))
        delta_pct = round(((series[-1] - series[0]) / series[0]) * 100.0, 1)
        # Ensure flat stays within +-3%
        if trend == "flat" and abs(delta_pct) > 2.5:
            series[-1] = round(series[0] * (1.0 + rng.uniform(-0.015, 0.015)), 1)
            delta_pct = round(((series[-1] - series[0]) / series[0]) * 100.0, 1)

        title = f"KPI Trend Monitor #{i + 1}"
        img_rel = f"images/{sample_id}.png"
        _render_trend_chart(title, series, trend, delta_pct, out_dir / img_rel)

        answer = {"trend": trend, "delta_pct": delta_pct}
        question = (
            "Analyze the KPI trend chart from P1 to P5. Return JSON with overall direction "
            "('increasing', 'decreasing', or 'flat') and percentage change delta_pct. "
            'Schema: {"trend": string, "delta_pct": number}.'
        )
        samples.append(
            VQASample(
                sample_id=sample_id,
                task="trend_comparison",
                split=split,
                image_path=str(out_dir / img_rel).replace("\\", "/"),
                question=question,
                expected_keys=["trend", "delta_pct"],
                answer=answer,
                answer_text=json.dumps(answer, sort_keys=True),
                metadata={"n_periods": len(series)},
            )
        )

    # Task 3: Structured invoice / receipt extraction
    for i in range(n_per_task):
        sample_id = f"inv_{i:03d}"
        split = splits[i]
        vendor = VENDORS[i % len(VENDORS)]
        invoice_id = f"INV-2026-{1040 + i}"
        month = (i % 12) + 1
        day = (i % 25) + 1
        date_str = f"2026-{month:02d}-{day:02d}"
        chosen_descs = rng.sample(LINE_ITEMS, k=3)
        items = [(d, rng.randint(1, 5), round(rng.uniform(45.0, 290.0), 2)) for d in chosen_descs]
        subtotal = round(sum(q * p for _, q, p in items), 2)
        tax = round(subtotal * 0.08, 2)
        total = round(subtotal + tax, 2)
        img_rel = f"images/{sample_id}.png"
        _render_invoice(
            vendor, invoice_id, date_str, items, subtotal, tax, total, out_dir / img_rel
        )

        answer = {"vendor": vendor, "invoice_id": invoice_id, "total": total}
        question = (
            "Extract key invoice fields as JSON: vendor name, invoice_id, and total amount. "
            'Schema: {"vendor": string, "invoice_id": string, "total": number}.'
        )
        samples.append(
            VQASample(
                sample_id=sample_id,
                task="invoice_extraction",
                split=split,
                image_path=str(out_dir / img_rel).replace("\\", "/"),
                question=question,
                expected_keys=["vendor", "invoice_id", "total"],
                answer=answer,
                answer_text=json.dumps(answer, sort_keys=True),
                metadata={"currency": "USD", "line_count": len(items)},
            )
        )

    manifest_path = out_dir / "dataset.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for sample in samples:
            f.write(sample.model_dump_json() + "\n")

    # Save per-split files for convenient Colab notebook loading
    for sp in ("train", "val", "test"):
        sp_path = out_dir / f"{sp}.jsonl"
        with sp_path.open("w", encoding="utf-8") as f:
            for sample in samples:
                if sample.split == sp:
                    f.write(sample.model_dump_json() + "\n")

    return samples


def load_dataset(
    manifest_path: str | Path = "data/dataset.jsonl", split: SplitType | None = None
) -> list[VQASample]:
    """Load VQA samples from a JSONL manifest, optionally filtering by split."""
    path = Path(manifest_path)
    samples: list[VQASample] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = VQASample.model_validate_json(line)
            if split is None or item.split == split:
                samples.append(item)
    return samples


def render_sample_grid(
    samples: list[VQASample],
    out_path: str | Path = "docs/assets/sample_multimodal_grid.png",
) -> Path:
    """Create a 3x2 showcase grid featuring two samples from each task."""
    tasks: list[TaskType] = ["bar_chart_value", "trend_comparison", "invoice_extraction"]
    picked: list[VQASample] = []
    for t in tasks:
        t_items = [s for s in samples if s.task == t]
        picked.extend(t_items[:2])

    tile_w, tile_h = 480, 315
    pad = 20
    header_h = 64
    canvas_w = pad * 3 + tile_w * 2
    canvas_h = header_h + pad * 4 + tile_h * 3
    canvas = Image.new("RGB", (canvas_w, canvas_h), (241, 245, 249))
    draw = ImageDraw.Draw(canvas)

    f_hdr = _load_font(22, bold=True)
    f_sub = _load_font(13, bold=False)
    draw.text(
        (pad, 16),
        "Synthetic Multimodal VQA Benchmark — Sample Grid (60 Items, 3 Tasks)",
        fill=(15, 23, 42),
        font=f_hdr,
    )
    draw.text(
        (pad, 43),
        "Left/Right columns show representative examples from train/val/test splits.",
        fill=(71, 85, 105),
        font=f_sub,
    )

    for idx, sample in enumerate(picked):
        row = idx // 2
        col = idx % 2
        x = pad + col * (tile_w + pad)
        y = header_h + pad + row * (tile_h + pad)
        img = Image.open(sample.image_path).convert("RGB").resize((tile_w, tile_h - 24))
        draw.rectangle(
            (x - 2, y - 2, x + tile_w + 2, y + tile_h + 2),
            fill=(255, 255, 255),
            outline=(203, 213, 225),
        )
        canvas.paste(img, (x, y + 24))
        label = f"{sample.task} | {sample.sample_id} ({sample.split})"
        ans_preview = sample.answer_text
        if len(ans_preview) > 46:
            ans_preview = ans_preview[:43] + "..."
        draw.text(
            (x + 8, y + 5),
            f"{label} -> {ans_preview}",
            fill=(30, 41, 59),
            font=_load_font(10, bold=True),
        )

    dest = Path(out_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(dest)
    return dest
