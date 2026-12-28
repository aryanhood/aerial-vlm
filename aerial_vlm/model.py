from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from aerial_vlm.schema import SYSTEM_PROMPT, USER_PROMPT, AerialCountOutput, parse_output


@dataclass
class ModelConfig:
    model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    adapter_path: str | None = None
    load_in_4bit: bool = True
    resize_max_dim: int = 1024
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28
    max_new_tokens: int = 128
    attn_implementation: str = "sdpa"


def prepare_image(image: Image.Image, max_dim: int = 1024) -> Image.Image:
    if max_dim <= 0:
        raise ValueError("max_dim must be positive.")
    rgb = image.copy() if image.mode == "RGB" else image.convert("RGB")
    rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    return rgb


def build_messages() -> list[dict[str, Any]]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": USER_PROMPT},
            ],
        },
    ]


def build_bnb_config() -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    # T4 (Turing sm_75) has no native bf16 tensor cores; compute in fp16.
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


class AerialVLM:
    def __init__(self, config: ModelConfig | None = None) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2VLForConditionalGeneration

        self.config = config or ModelConfig()
        self.processor = AutoProcessor.from_pretrained(
            self.config.model_id,
            min_pixels=self.config.min_pixels,
            max_pixels=self.config.max_pixels,
        )

        load_kwargs: dict[str, Any] = {
            "device_map": "auto",
            "attn_implementation": self.config.attn_implementation,
        }
        if self.config.load_in_4bit:
            load_kwargs["quantization_config"] = build_bnb_config()
        else:
            load_kwargs["torch_dtype"] = torch.float16

        model = Qwen2VLForConditionalGeneration.from_pretrained(self.config.model_id, **load_kwargs)
        if self.config.adapter_path:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, self.config.adapter_path)

        model.eval()
        self.model = model

    def predict_raw(self, image: Image.Image) -> str:
        import torch

        rgb = prepare_image(image, max_dim=self.config.resize_max_dim)
        prompt = self.processor.apply_chat_template(
            build_messages(), tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(
            text=[prompt],
            images=[rgb],
            padding=True,
            return_tensors="pt",
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}

        with torch.inference_mode():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.config.max_new_tokens,
                do_sample=False,
            )

        prompt_len = inputs["input_ids"].shape[1]
        generated_ids = output_ids[:, prompt_len:]
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

    def analyze(self, image: Image.Image | str | Path) -> tuple[AerialCountOutput, str]:
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                raw = self.predict_raw(img)
        else:
            raw = self.predict_raw(image)
        return parse_output(raw), raw
