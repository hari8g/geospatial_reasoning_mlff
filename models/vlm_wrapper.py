"""
models/vlm_wrapper.py

Async wrapper for Qwen2.5-VL-7B-Instruct (or any HuggingFace VLM).

Key features:
  - Thread-pool execution (HF models are synchronous)
  - Hard timeout enforcement (critical for 800ms SLA)
  - Mock generation for testing without GPU
  - Multi-turn conversation history management
"""

from __future__ import annotations

import asyncio
import base64
import json
import time
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from typing import Any, Dict, List, Optional

import numpy as np


class VLMWrapper:
    """
    Async wrapper for Qwen2.5-VL or compatible HuggingFace VLM.

    Usage:
        vlm = VLMWrapper("Qwen/Qwen2.5-VL-7B-Instruct")
        await vlm.load()
        response = await vlm.generate_async(conversation)
    """

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        device: str = "cuda:0",
        max_new_tokens: int = 2048,
        temperature: float = 0.1,
        torch_dtype: str = "bfloat16",
        timeout_ms: int = 600,
        mock_mode: bool = False,        # Use mock generation (no GPU)
    ):
        self.model_id = model_id
        self.device = device
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.torch_dtype = torch_dtype
        self.timeout_ms = timeout_ms
        self.mock_mode = mock_mode

        self.model = None
        self.processor = None
        self._executor = ThreadPoolExecutor(max_workers=4)

    async def load(self):
        """Load model weights. Call once at startup."""
        if self.mock_mode:
            print(f"[VLMWrapper] Mock mode — no GPU required")
            return

        print(f"[VLMWrapper] Loading {self.model_id} on {self.device}...")
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(self._executor, self._load_sync)
        print(f"[VLMWrapper] Model loaded")

    def _load_sync(self):
        import torch
        from transformers import Qwen2VLForConditionalGeneration, AutoProcessor

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        dtype = dtype_map.get(self.torch_dtype, torch.bfloat16)

        self.processor = AutoProcessor.from_pretrained(
            self.model_id, trust_remote_code=True
        )
        self.model = Qwen2VLForConditionalGeneration.from_pretrained(
            self.model_id,
            torch_dtype=dtype,
            device_map=self.device,
            trust_remote_code=True,
        )
        self.model.eval()

    async def generate_async(
        self,
        conversation: List[Dict[str, Any]],
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """
        Async generation with hard timeout enforcement.

        If generation exceeds timeout_ms, returns a low-confidence
        fallback JSON so the transaction can be escalated rather than hung.
        """
        if self.mock_mode:
            return self._mock_generate(conversation)

        loop = asyncio.get_event_loop()
        task = loop.run_in_executor(
            self._executor,
            self._generate_sync,
            conversation,
            max_new_tokens or self.max_new_tokens,
        )
        try:
            return await asyncio.wait_for(task, timeout=self.timeout_ms / 1000.0)
        except asyncio.TimeoutError:
            return json.dumps({
                "plate_number": None, "plate_confidence": 0.0,
                "plate_source_cam": None, "vehicle_class": None,
                "class_confidence": 0.0, "class_source_cam": None,
                "axle_count": None, "axle_source_cam": None,
                "overall_confidence": 0.0,
                "discrepancies": ["generation_timeout"],
                "reasoning_summary": f"VLM generation timed out after {self.timeout_ms}ms.",
            })

    def _generate_sync(
        self,
        conversation: List[Dict[str, Any]],
        max_new_tokens: int,
    ) -> str:
        import torch
        from PIL import Image as PILImage

        messages = []
        for turn in conversation:
            role = turn["role"]
            text = turn.get("content", "")
            images = turn.get("images", [])

            content_parts = []
            for img in images:
                if img is None:
                    continue
                if isinstance(img, np.ndarray):
                    pil_img = PILImage.fromarray(img.astype(np.uint8))
                    content_parts.append({"type": "image", "image": pil_img})
                elif hasattr(img, "mode"):
                    content_parts.append({"type": "image", "image": img})
            content_parts.append({"type": "text", "text": text})
            messages.append({"role": role, "content": content_parts})

        text_input = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        all_images = []
        for turn in conversation:
            for img in turn.get("images", []):
                if img is None:
                    continue
                if isinstance(img, np.ndarray):
                    from PIL import Image as PILImage
                    all_images.append(PILImage.fromarray(img.astype(np.uint8)))
                elif hasattr(img, "mode"):
                    all_images.append(img)

        inputs = self.processor(
            text=[text_input],
            images=all_images if all_images else None,
            return_tensors="pt",
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=self.temperature,
                do_sample=self.temperature > 0,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )

        input_len = inputs["input_ids"].shape[1]
        new_tokens = output_ids[0][input_len:]
        return self.processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

    def _mock_generate(self, conversation: List[Dict[str, Any]]) -> str:
        """
        Deterministic mock generation for testing without GPU.
        Inspects the conversation to return contextually appropriate JSON.
        """
        last_user = next(
            (t.get("content", "") for t in reversed(conversation)
             if t.get("role") == "user"), ""
        )
        content_lower = last_user.lower()

        # Final answer request
        if any(k in content_lower for k in ["identify", "classify", "final", "answer"]):
            return json.dumps({
                "plate_number": "MH12AB3456",
                "plate_confidence": 0.92,
                "plate_source_cam": "CAM_L1_FRONT",
                "vehicle_class": 2,
                "class_confidence": 0.94,
                "class_source_cam": "CAM_L1_SIDE_L",
                "axle_count": 2,
                "axle_source_cam": "CAM_L1_SIDE_L",
                "overall_confidence": 0.92,
                "discrepancies": [],
                "reasoning_summary": (
                    "Front camera clearly shows 2-axle passenger vehicle. "
                    "Plate MH12AB3456 confirmed from CAM_L1_FRONT. "
                    "No discrepancies with sensor data."
                ),
            })

        # Axle count sub-task
        if "axle" in content_lower and "count" in content_lower:
            return '{"axle_count": 2, "lift_axle": false, "confidence": 0.91}'

        # Plate sub-task
        if "plate" in content_lower and "read" in content_lower:
            return '{"plate": "MH12AB3456", "confidence": 0.93}'

        # Vehicle count (convoy)
        if "how many vehicle" in content_lower:
            return '{"count": 1}'

        # Trailer detection
        if "trailer" in content_lower:
            return '{"trailer_detected": false}'

        # BEV query (reasoning step)
        return (
            "I can see a 2-axle vehicle approaching. "
            "The front camera shows a partial plate reading. "
            'Let me request the zoom camera: {"bev_query": {"camera": "CAM_L1_PLATE_ZOOM_F", '
            '"x": 1.8, "y": -7.5, "r": 180.0, "reason": "plate confirmation"}}'
        )


class MockVLM(VLMWrapper):
    """Convenience subclass for testing."""
    def __init__(self):
        super().__init__(mock_mode=True)

    async def load(self):
        pass  # No-op
