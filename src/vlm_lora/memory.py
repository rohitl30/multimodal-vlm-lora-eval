"""Analytical parameter & VRAM estimator for Full FT, LoRA, and QLoRA on open VLMs."""

from __future__ import annotations

from dataclasses import dataclass

from vlm_lora.schemas import VRAMPlanRequest, VRAMPlanResult


@dataclass(frozen=True)
class VLMModelSpec:
    model_id: str
    lm_params_b: float
    vision_params_b: float
    num_layers: int
    hidden_size: int
    intermediate_size: int
    kv_heads: int
    num_heads: int

    @property
    def total_params_b(self) -> float:
        return round(self.lm_params_b + self.vision_params_b, 3)


MODEL_CATALOG: dict[str, VLMModelSpec] = {
    "Qwen2.5-VL-3B-Instruct": VLMModelSpec(
        model_id="Qwen2.5-VL-3B-Instruct",
        lm_params_b=3.09,
        vision_params_b=0.66,
        num_layers=36,
        hidden_size=2048,
        intermediate_size=11008,
        kv_heads=2,
        num_heads=16,
    ),
    "SmolVLM-2B-Instruct": VLMModelSpec(
        model_id="SmolVLM-2B-Instruct",
        lm_params_b=1.71,
        vision_params_b=0.54,
        num_layers=24,
        hidden_size=2048,
        intermediate_size=8192,
        kv_heads=32,
        num_heads=32,
    ),
    "PaliGemma-3B-Mix-224": VLMModelSpec(
        model_id="PaliGemma-3B-Mix-224",
        lm_params_b=2.50,
        vision_params_b=0.42,
        num_layers=18,
        hidden_size=2048,
        intermediate_size=16384,
        kv_heads=1,
        num_heads=8,
    ),
}

GPU_CATALOG: dict[str, float] = {
    "T4-16GB": 15.0,  # ~15.0 GiB usable on Colab T4
    "L4-24GB": 22.5,  # ~22.5 GiB usable on Colab/Cloud L4
    "A100-40GB": 39.2,
    "A100-80GB": 79.0,
}


def compute_lora_trainable_params(spec: VLMModelSpec, rank: int) -> int:
    """Exact trainable LoRA params for q,k,v,o,gate,up,down projections in the LM."""
    if rank <= 0:
        return 0
    head_dim = spec.hidden_size // spec.num_heads
    kv_dim = spec.kv_heads * head_dim
    # Each linear layer W (out, in) gets A (r, in) + B (out, r) = r * (in + out)
    per_layer = (
        rank * (spec.hidden_size + spec.hidden_size)  # q_proj
        + rank * (spec.hidden_size + kv_dim)  # k_proj
        + rank * (spec.hidden_size + kv_dim)  # v_proj
        + rank * (spec.hidden_size + spec.hidden_size)  # o_proj
        + rank * (spec.hidden_size + spec.intermediate_size)  # gate_proj
        + rank * (spec.hidden_size + spec.intermediate_size)  # up_proj
        + rank * (spec.intermediate_size + spec.hidden_size)  # down_proj
    )
    return per_layer * spec.num_layers


def estimate_vram(req: VRAMPlanRequest) -> VRAMPlanResult:
    """Compute analytical VRAM breakdown (GiB) for training a compact open VLM."""
    if req.model_id not in MODEL_CATALOG:
        raise ValueError(f"Unknown model_id '{req.model_id}'. Choose from: {list(MODEL_CATALOG)}")
    if req.gpu_name not in GPU_CATALOG:
        raise ValueError(f"Unknown gpu_name '{req.gpu_name}'. Choose from: {list(GPU_CATALOG)}")

    spec = MODEL_CATALOG[req.model_id]
    gpu_vram_gb = GPU_CATALOG[req.gpu_name]
    total_params = spec.total_params_b * 1e9
    gib = 1024**3

    if req.method == "full_ft":
        rank = 0
        trainable_params = int(total_params)
        base_bytes = total_params * 2.0  # bf16 weights
        adapter_bytes = 0.0
        # Standard mixed-precision AdamW: fp32 master (4B) + m (4B) + v (4B) = 12 B/param
        optimizer_bytes = trainable_params * 12.0
        grad_bytes = trainable_params * 2.0  # bf16 grads
    elif req.method == "lora":
        rank = req.lora_rank if req.lora_rank > 0 else 16
        trainable_params = compute_lora_trainable_params(spec, rank)
        base_bytes = total_params * 2.0  # frozen bf16 weights
        adapter_bytes = trainable_params * 4.0  # fp32 adapter master weights
        optimizer_bytes = trainable_params * 8.0  # AdamW m + v in fp32
        grad_bytes = trainable_params * 4.0
    elif req.method == "qlora":
        rank = req.lora_rank if req.lora_rank > 0 else 16
        trainable_params = compute_lora_trainable_params(spec, rank)
        # 4-bit NF4 base LM (~0.5625 B/param w/ double quantization) + bf16 vision tower kept accurate
        base_bytes = (spec.lm_params_b * 1e9 * 0.5625) + (spec.vision_params_b * 1e9 * 2.0)
        adapter_bytes = trainable_params * 2.0  # bf16 LoRA params
        optimizer_bytes = trainable_params * 2.0  # paged_adamw_8bit (m + v = 2 B/param)
        grad_bytes = trainable_params * 2.0
    else:
        raise ValueError(f"Unsupported method '{req.method}'")

    # Activation memory scales with batch_size * (seq_len + image_tokens) * hidden_size * layers
    effective_tokens = req.seq_len + req.image_tokens
    if req.gradient_checkpointing:
        # Checkpointed activations store ~2 bytes * 2.5x hidden per layer + logits + vision patches
        act_bytes = (
            req.batch_size * effective_tokens * spec.hidden_size * spec.num_layers * 0.45
            + req.batch_size * effective_tokens * 152064 * 0.08  # chunked CE overhead estimate
            + req.batch_size * req.image_tokens * spec.hidden_size * 4.0
        )
    else:
        act_bytes = (
            req.batch_size * effective_tokens * spec.hidden_size * spec.num_layers * 3.8
            + req.batch_size * req.image_tokens * spec.hidden_size * 12.0
        )

    overhead_gb = 1.25  # CUDA context + PyTorch allocator fragmentation
    base_weights_gb = base_bytes / gib
    adapter_weights_gb = adapter_bytes / gib
    optimizer_states_gb = optimizer_bytes / gib
    gradients_gb = grad_bytes / gib
    activations_gb = act_bytes / gib

    total_vram_gb = (
        base_weights_gb
        + adapter_weights_gb
        + optimizer_states_gb
        + gradients_gb
        + activations_gb
        + overhead_gb
    )
    headroom_gb = gpu_vram_gb - total_vram_gb
    if headroom_gb >= 1.5:
        status = "FIT"
        fits = True
    elif headroom_gb >= 0.0:
        status = "TIGHT"
        fits = True
    else:
        status = "OOM"
        fits = False

    return VRAMPlanResult(
        model_id=spec.model_id,
        total_params_b=spec.total_params_b,
        lm_params_b=spec.lm_params_b,
        vision_params_b=spec.vision_params_b,
        method=req.method,
        lora_rank=rank,
        trainable_params_m=round(trainable_params / 1e6, 2),
        trainable_pct=round((trainable_params / total_params) * 100.0, 3),
        batch_size=req.batch_size,
        seq_len=req.seq_len,
        image_tokens=req.image_tokens,
        gradient_checkpointing=req.gradient_checkpointing,
        base_weights_gb=round(base_weights_gb, 2),
        adapter_weights_gb=round(adapter_weights_gb, 2),
        optimizer_states_gb=round(optimizer_states_gb, 2),
        gradients_gb=round(gradients_gb, 2),
        activations_gb=round(activations_gb, 2),
        overhead_gb=round(overhead_gb, 2),
        total_vram_gb=round(total_vram_gb, 2),
        gpu_name=req.gpu_name,
        gpu_vram_gb=gpu_vram_gb,
        headroom_gb=round(headroom_gb, 2),
        fits=fits,
        status=status,
    )


def build_vram_matrix(
    batch_size: int = 2,
    seq_len: int = 1024,
    image_tokens: int = 512,
    gradient_checkpointing: bool = True,
) -> list[VRAMPlanResult]:
    """Generate the full comparison matrix across all models, methods, and target GPUs."""
    configs: list[tuple[str, int]] = [
        ("full_ft", 0),
        ("lora", 8),
        ("lora", 16),
        ("lora", 32),
        ("qlora", 8),
        ("qlora", 16),
        ("qlora", 32),
    ]
    rows: list[VRAMPlanResult] = []
    for model_id in MODEL_CATALOG:
        for method, rank in configs:
            for gpu_name in ("T4-16GB", "L4-24GB", "A100-40GB"):
                req = VRAMPlanRequest(
                    model_id=model_id,
                    method=method,  # type: ignore[arg-type]
                    lora_rank=rank,
                    batch_size=batch_size,
                    seq_len=seq_len,
                    image_tokens=image_tokens,
                    gradient_checkpointing=gradient_checkpointing,
                    gpu_name=gpu_name,
                )
                rows.append(estimate_vram(req))
    return rows
