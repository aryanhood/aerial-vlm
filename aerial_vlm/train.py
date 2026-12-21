from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from aerial_vlm.data import assert_no_leakage
from aerial_vlm.model import build_bnb_config, build_messages, prepare_image


@dataclass
class TrainConfig:
    train_jsonl: Path
    output_dir: Path
    manifest_path: Path = Path("eval/visdrone_subset_36.json")
    model_id: str = "Qwen/Qwen2-VL-2B-Instruct"
    epochs: int = 2
    lr: float = 2e-4
    batch_size: int = 1
    grad_accum: int = 8
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    resize_max_dim: int = 1024
    min_pixels: int = 256 * 28 * 28
    max_pixels: int = 512 * 28 * 28
    seed: int = 42


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def mask_prompt_labels(
    input_ids: torch.Tensor,
    prompt_lengths: list[int],
    pad_token_id: int | None,
    ignore_token_ids: set[int] | None = None,
) -> torch.Tensor:
    """Mask prompt prefix, padding, and vision tokens with -100 so loss only hits JSON tokens."""
    labels = input_ids.clone()
    for row_idx, prompt_len in enumerate(prompt_lengths):
        if prompt_len > 0:
            labels[row_idx, :prompt_len] = -100
    if pad_token_id is not None:
        labels[labels == pad_token_id] = -100
    if ignore_token_ids:
        for tok_id in ignore_token_ids:
            labels[labels == tok_id] = -100
    return labels


class VisDroneDataset(Dataset[dict[str, Any]]):
    def __init__(self, jsonl_path: Path) -> None:
        self.records: list[dict[str, Any]] = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]


class VLMDataCollator:
    def __init__(self, processor: Any, resize_max_dim: int = 1024) -> None:
        self.processor = processor
        self.resize_max_dim = resize_max_dim
        tok = processor.tokenizer
        self.pad_token_id = tok.pad_token_id
        self.ignore_token_ids = {
            tok.convert_tokens_to_ids(t)
            for t in ("<|image_pad|>", "<|vision_start|>", "<|vision_end|>")
            if t in tok.get_vocab()
        }

    def __call__(self, batch: list[dict[str, Any]]) -> dict[str, Any]:
        images: list[Image.Image] = []
        prompt_texts: list[str] = []
        full_texts: list[str] = []

        base_messages = build_messages()
        prompt_text = self.processor.apply_chat_template(
            base_messages, tokenize=False, add_generation_prompt=True
        )

        for sample in batch:
            with Image.open(sample["image_path"]) as img:
                images.append(prepare_image(img, max_dim=self.resize_max_dim))

            target_json = json.dumps(sample["target"], separators=(",", ":"))
            full_messages = [
                *base_messages,
                {"role": "assistant", "content": [{"type": "text", "text": target_json}]},
            ]
            full_text = self.processor.apply_chat_template(
                full_messages, tokenize=False, add_generation_prompt=False
            )
            prompt_texts.append(prompt_text)
            full_texts.append(full_text)

        prompt_inputs = self.processor(
            text=prompt_texts, images=images, padding=True, return_tensors="pt"
        )
        prompt_lengths = [int(mask.sum().item()) for mask in prompt_inputs["attention_mask"]]

        full_inputs = self.processor(
            text=full_texts, images=images, padding=True, return_tensors="pt"
        )
        full_inputs["labels"] = mask_prompt_labels(
            full_inputs["input_ids"],
            prompt_lengths=prompt_lengths,
            pad_token_id=self.pad_token_id,
            ignore_token_ids=self.ignore_token_ids,
        )
        return dict(full_inputs)


def train(cfg: TrainConfig) -> Path:
    train_ds = VisDroneDataset(cfg.train_jsonl)
    assert_no_leakage((r["image_name"] for r in train_ds.records), cfg.manifest_path)

    set_seed(cfg.seed)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoProcessor,
        Qwen2VLForConditionalGeneration,
        Trainer,
        TrainingArguments,
    )

    processor = AutoProcessor.from_pretrained(
        cfg.model_id,
        min_pixels=cfg.min_pixels,
        max_pixels=cfg.max_pixels,
    )
    if processor.tokenizer.pad_token is None:
        processor.tokenizer.pad_token = processor.tokenizer.eos_token
    processor.tokenizer.padding_side = "right"

    model = Qwen2VLForConditionalGeneration.from_pretrained(
        cfg.model_id,
        quantization_config=build_bnb_config(),
        device_map="auto",
        attn_implementation="sdpa",
    )
    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )
    model.config.use_cache = False

    lora_cfg = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_cfg)

    steps_per_epoch = max(1, len(train_ds) // max(1, cfg.batch_size * cfg.grad_accum))
    warmup_steps = max(1, int(0.05 * steps_per_epoch * cfg.epochs))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    args = TrainingArguments(
        output_dir=str(cfg.output_dir),
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        learning_rate=cfg.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=10,
        save_strategy="epoch",
        fp16=True,
        bf16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        remove_unused_columns=False,
        seed=cfg.seed,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        data_collator=VLMDataCollator(processor, resize_max_dim=cfg.resize_max_dim),
    )
    trainer.train()

    model.save_pretrained(cfg.output_dir)
    processor.save_pretrained(cfg.output_dir)

    serializable = {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()}
    (cfg.output_dir / "train_config.json").write_text(
        json.dumps(serializable, indent=2), encoding="utf-8"
    )
    return cfg.output_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="QLoRA fine-tune Qwen2-VL-2B on VisDrone.")
    parser.add_argument("--train-jsonl", type=Path, default=Path("data/train_300.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("eval/visdrone_subset_36.json"))
    parser.add_argument(
        "--output-dir", type=Path, default=Path("checkpoints/qwen2vl-visdrone-lora")
    )
    parser.add_argument("--model-id", default="Qwen/Qwen2-VL-2B-Instruct")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out = train(
        TrainConfig(
            train_jsonl=args.train_jsonl,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            model_id=args.model_id,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            lora_r=args.lora_r,
            seed=args.seed,
        )
    )
    print(f"Saved QLoRA adapter to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
