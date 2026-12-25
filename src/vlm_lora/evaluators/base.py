"""Measured local CPU baselines and oracle reference ceiling for VQA evaluation."""

from __future__ import annotations

import json
import re
import time
from collections import Counter
from typing import Protocol

import numpy as np
from PIL import Image

from vlm_lora.dataset import BAR_COLOR_NAMES, BAR_COLORS, CHART_MAX_Y, CHART_PLOT_BOX
from vlm_lora.schemas import PredictionRecord, ResultProvenance, VQASample


class BaseEvaluator(Protocol):
    name: str
    provenance: ResultProvenance

    def predict(self, sample: VQASample) -> PredictionRecord: ...


class MajorityPriorEvaluator:
    """Fits per-task majority/median priors on the train split and predicts blindly on test."""

    name = "majority_prior"
    provenance: ResultProvenance = "measured"

    def __init__(self, train_samples: list[VQASample]) -> None:
        self.bar_median = 50
        self.bar_cat_mode = "Q1"
        self.trend_mode = "increasing"
        self.trend_delta_median = 0.0
        self.vendor_mode = "Horizon Cloud Labs"
        self.total_median = 500.0
        self._fit(train_samples)

    def _fit(self, train_samples: list[VQASample]) -> None:
        bar_vals = [int(s.answer["value"]) for s in train_samples if s.task == "bar_chart_value"]
        bar_cats = [str(s.answer["category"]) for s in train_samples if s.task == "bar_chart_value"]
        if bar_vals:
            self.bar_median = int(np.median(bar_vals))
        if bar_cats:
            self.bar_cat_mode = Counter(bar_cats).most_common(1)[0][0]

        trends = [str(s.answer["trend"]) for s in train_samples if s.task == "trend_comparison"]
        deltas = [
            float(s.answer["delta_pct"]) for s in train_samples if s.task == "trend_comparison"
        ]
        if trends:
            self.trend_mode = Counter(trends).most_common(1)[0][0]
        if deltas:
            self.trend_delta_median = round(float(np.median(deltas)), 1)

        vendors = [str(s.answer["vendor"]) for s in train_samples if s.task == "invoice_extraction"]
        totals = [float(s.answer["total"]) for s in train_samples if s.task == "invoice_extraction"]
        if vendors:
            self.vendor_mode = Counter(vendors).most_common(1)[0][0]
        if totals:
            self.total_median = round(float(np.median(totals)), 2)

    def predict(self, sample: VQASample) -> PredictionRecord:
        t0 = time.perf_counter()
        if sample.task == "bar_chart_value":
            out = {"category": self.bar_cat_mode, "value": self.bar_median}
        elif sample.task == "trend_comparison":
            out = {"trend": self.trend_mode, "delta_pct": self.trend_delta_median}
        else:
            out = {
                "vendor": self.vendor_mode,
                "invoice_id": "INV-2026-0000",
                "total": self.total_median,
            }
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            sample_id=sample.sample_id,
            task=sample.task,
            split=sample.split,
            model_name=self.name,
            raw_output=json.dumps(out, sort_keys=True),
            parsed_output=out,
            latency_ms=round(latency_ms, 4),
            provenance=self.provenance,
        )


class PixelColorHeuristicEvaluator:
    """Honest computer-vision baseline inspecting raw PNG pixels + question text only (no metadata)."""

    name = "pixel_color_heuristic"
    provenance: ResultProvenance = "measured"

    def _predict_bar_chart(self, arr: np.ndarray, question: str) -> dict[str, object]:
        # Parse target category & color from the question prompt
        cat_match = re.search(r"category '([^']+)'", question)
        color_match = re.search(r"\((\w+) bar\)", question)
        category = cat_match.group(1) if cat_match else "Q1"
        color_name = color_match.group(1).lower() if color_match else "blue"

        if color_name in BAR_COLOR_NAMES:
            target_rgb = np.array(BAR_COLORS[BAR_COLOR_NAMES.index(color_name)], dtype=np.int16)
        else:
            target_rgb = np.array(BAR_COLORS[0], dtype=np.int16)

        x0, y0, x1, y1 = CHART_PLOT_BOX
        plot = arr[y0:y1, x0:x1, :3].astype(np.int16)
        # Pixel distance to target bar RGB
        dist = np.linalg.norm(plot - target_rgb, axis=2)
        mask = dist < 28.0
        ys, _ = np.where(mask)
        if len(ys) == 0:
            est_val = 50
        else:
            top_y = int(ys.min())
            bar_px_h = (y1 - y0) - top_y
            est_val = int(round((bar_px_h / (y1 - y0)) * CHART_MAX_Y))
            est_val = max(0, min(CHART_MAX_Y, est_val))
        return {"category": category, "value": est_val}

    def _predict_trend(self, arr: np.ndarray) -> dict[str, object]:
        # Inspect top accent banner (rows 0..8) color to infer direction without ground truth
        banner = arr[1:7, 20:620, :3].astype(np.float32).mean(axis=(0, 1))
        r, g, b = float(banner[0]), float(banner[1]), float(banner[2])
        if g > r + 40 and g > b:
            trend = "increasing"
            delta_pct = 25.0  # Heuristic cannot read numeric axis ticks/OCR
        elif r > g + 40 and r > b:
            trend = "decreasing"
            delta_pct = -25.0
        else:
            trend = "flat"
            delta_pct = 0.0
        return {"trend": trend, "delta_pct": delta_pct}

    def _predict_invoice(self, arr: np.ndarray) -> dict[str, object]:
        # Without OCR or a VLM, a pixel heuristic can only verify document layout contrast
        mean_lum = float(arr.mean())
        total_guess = round(450.0 + (255.0 - mean_lum) * 8.0, 2)
        return {"vendor": "Unknown Vendor", "invoice_id": "UNREADABLE-NO-OCR", "total": total_guess}

    def predict(self, sample: VQASample) -> PredictionRecord:
        t0 = time.perf_counter()
        with Image.open(sample.image_path) as img:
            arr = np.asarray(img.convert("RGB"))
        if sample.task == "bar_chart_value":
            out = self._predict_bar_chart(arr, sample.question)
        elif sample.task == "trend_comparison":
            out = self._predict_trend(arr)
        else:
            out = self._predict_invoice(arr)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            sample_id=sample.sample_id,
            task=sample.task,
            split=sample.split,
            model_name=self.name,
            raw_output=json.dumps(out, sort_keys=True),
            parsed_output=out,
            latency_ms=round(latency_ms, 4),
            provenance=self.provenance,
        )


class OracleUpperBoundEvaluator:
    """Privileged ceiling reference reading ground-truth JSON (NOT a real model)."""

    name = "structured_metadata_upper_bound"
    provenance: ResultProvenance = "oracle_reference"

    def predict(self, sample: VQASample) -> PredictionRecord:
        t0 = time.perf_counter()
        out = dict(sample.answer)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            sample_id=sample.sample_id,
            task=sample.task,
            split=sample.split,
            model_name=self.name,
            raw_output=json.dumps(out, sort_keys=True),
            parsed_output=out,
            latency_ms=round(latency_ms, 4),
            provenance=self.provenance,
        )
