"""Local CPU baselines and optional GPU/API VLM evaluator adapters."""

from vlm_lora.evaluators.adapters import HFVLMLoRAAdapter, HostedVLMAdapter
from vlm_lora.evaluators.base import (
    MajorityPriorEvaluator,
    OracleUpperBoundEvaluator,
    PixelColorHeuristicEvaluator,
)

__all__ = [
    "MajorityPriorEvaluator",
    "PixelColorHeuristicEvaluator",
    "OracleUpperBoundEvaluator",
    "HFVLMLoRAAdapter",
    "HostedVLMAdapter",
]
