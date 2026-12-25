"""Optional GPU (HuggingFace PEFT LoRA) and hosted API VLM adapters."""

from __future__ import annotations

import base64
import os
import time
from pathlib import Path

from vlm_lora.metrics import extract_json_object
from vlm_lora.schemas import PredictionRecord, ResultProvenance, VQASample


class HFVLMLoRAAdapter:
    """Lazy-loading adapter for Qwen2.5-VL-3B-Instruct (base or PEFT LoRA adapter on CUDA)."""

    provenance: ResultProvenance = "measured"

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-3B-Instruct",
        adapter_path: str | None = None,
        load_in_4bit: bool = True,
        max_new_tokens: int = 128,
    ) -> None:
        self.model_id = model_id
        self.adapter_path = adapter_path
        self.load_in_4bit = load_in_4bit
        self.max_new_tokens = max_new_tokens
        suffix = f"+lora({Path(adapter_path).name})" if adapter_path else "+zeroshot"
        self.name = f"{model_id.split('/')[-1]}{suffix}"
        self._model = None
        self._processor = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        try:
            import torch
            from peft import PeftModel
            from transformers import (
                AutoProcessor,
                BitsAndBytesConfig,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as exc:
            raise RuntimeError(
                "GPU dependencies missing. Install with: pip install -e '.[gpu]' "
                "or run notebooks/01_qwen25_vl_3b_qlora_colab.ipynb on Colab T4/L4."
            ) from exc

        bnb_cfg = (
            BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
            )
            if self.load_in_4bit
            else None
        )
        self._processor = AutoProcessor.from_pretrained(self.model_id)
        base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            quantization_config=bnb_cfg,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self._model = (
            PeftModel.from_pretrained(base, self.adapter_path) if self.adapter_path else base
        )
        self._model.eval()

    def predict(self, sample: VQASample) -> PredictionRecord:
        self._ensure_loaded()
        from PIL import Image

        t0 = time.perf_counter()
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": sample.question},
                ],
            }
        ]
        prompt = self._processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image = Image.open(sample.image_path).convert("RGB")
        inputs = self._processor(text=[prompt], images=[image], return_tensors="pt").to(
            self._model.device
        )
        output_ids = self._model.generate(
            **inputs, max_new_tokens=self.max_new_tokens, do_sample=False
        )
        gen_ids = output_ids[:, inputs["input_ids"].shape[1] :]
        raw = self._processor.batch_decode(gen_ids, skip_special_tokens=True)[0].strip()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            sample_id=sample.sample_id,
            task=sample.task,
            split=sample.split,
            model_name=self.name,
            raw_output=raw,
            parsed_output=extract_json_object(raw),
            latency_ms=round(latency_ms, 2),
            provenance=self.provenance,
        )


class HostedVLMAdapter:
    """Optional API adapter for Gemini or OpenAI vision models (requires env API key)."""

    provenance: ResultProvenance = "measured"

    def __init__(self, provider: str = "gemini", model: str = "gemini-2.5-flash") -> None:
        self.provider = provider.lower()
        self.model = model
        self.name = f"{self.provider}:{self.model}"

    def _encode_image_b64(self, image_path: str) -> str:
        return base64.b64encode(Path(image_path).read_bytes()).decode("utf-8")

    def predict(self, sample: VQASample) -> PredictionRecord:
        t0 = time.perf_counter()
        if self.provider == "gemini":
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "GEMINI_API_KEY is not set. Copy .env.example to .env and configure it."
                )
            from google import genai
            from PIL import Image

            client = genai.Client(api_key=api_key)
            resp = client.models.generate_content(
                model=self.model,
                contents=[Image.open(sample.image_path).convert("RGB"), sample.question],
            )
            raw = (resp.text or "").strip()
        elif self.provider == "openai":
            api_key = os.getenv("OPENAI_API_KEY")
            if not api_key:
                raise RuntimeError(
                    "OPENAI_API_KEY is not set. Copy .env.example to .env and configure it."
                )
            from openai import OpenAI

            client = OpenAI(api_key=api_key)
            b64 = self._encode_image_b64(sample.image_path)
            resp = client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": sample.question},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/png;base64,{b64}"},
                            },
                        ],
                    }
                ],
                temperature=0.0,
            )
            raw = (resp.choices[0].message.content or "").strip()
        else:
            raise ValueError(f"Unsupported provider '{self.provider}'. Use 'gemini' or 'openai'.")

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return PredictionRecord(
            sample_id=sample.sample_id,
            task=sample.task,
            split=sample.split,
            model_name=self.name,
            raw_output=raw,
            parsed_output=extract_json_object(raw),
            latency_ms=round(latency_ms, 2),
            provenance=self.provenance,
        )
