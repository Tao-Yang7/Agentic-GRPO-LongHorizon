from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.sft.training_data import (
    QwenSFTDataCollator,
    QwenSFTMessageDataset,
    QwenSFTTokenizedCollator,
    QwenSFTTokenizedDataset,
)
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, load_yaml, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3.train")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_hf_stack() -> dict[str, Any]:
    # RTX 40-series multi-GPU communication can trip Accelerate/NCCL checks even
    # for simple single-device trainer setups. Keep the workaround local here.
    os.environ.setdefault("NCCL_P2P_DISABLE", "1")
    os.environ.setdefault("NCCL_IB_DISABLE", "1")
    try:
        import torch
        from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise ImportError(
            "Stage 3 requires transformers, peft, accelerate, and bitsandbytes. "
            "Please install or repair them before training. "
            f"Original import error: {exc}"
        ) from exc
    return {
        "torch": torch,
        "LoraConfig": LoraConfig,
        "TaskType": TaskType,
        "get_peft_model": get_peft_model,
        "prepare_model_for_kbit_training": prepare_model_for_kbit_training,
        "AutoModelForCausalLM": AutoModelForCausalLM,
        "AutoTokenizer": AutoTokenizer,
        "BitsAndBytesConfig": BitsAndBytesConfig,
        "Trainer": Trainer,
        "TrainingArguments": TrainingArguments,
        "set_seed": set_seed,
    }


def pick_dtype(torch_mod: Any, config: dict[str, Any]) -> Any:
    if config.get("bf16", False):
        return torch_mod.bfloat16
    if config.get("fp16", False):
        return torch_mod.float16
    return torch_mod.float32


def load_rows(path: Path, sample_limit: int | None) -> list[dict[str, Any]]:
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected list/jsonl rows at {path}")
    rows = [row for row in data if isinstance(row, dict)]
    if sample_limit is not None:
        rows = rows[:sample_limit]
    return rows


def infer_data_format(rows: list[dict[str, Any]], config: dict[str, Any]) -> str:
    fmt = str(config.get("input_format", "auto")).lower()
    if fmt in {"messages", "tokenized"}:
        return fmt
    if not rows:
        return "messages"
    first = rows[0]
    if all(k in first for k in ("input_ids", "attention_mask", "labels")):
        return "tokenized"
    return "messages"


def build_model_and_tokenizer(config: dict[str, Any], hf: dict[str, Any]) -> tuple[Any, Any]:
    torch_mod = hf["torch"]
    AutoTokenizer = hf["AutoTokenizer"]
    AutoModelForCausalLM = hf["AutoModelForCausalLM"]
    BitsAndBytesConfig = hf["BitsAndBytesConfig"]
    LoraConfig = hf["LoraConfig"]
    TaskType = hf["TaskType"]
    get_peft_model = hf["get_peft_model"]
    prepare_model_for_kbit_training = hf["prepare_model_for_kbit_training"]

    model_name = str(config["model_name_or_path"])
    dtype = pick_dtype(torch_mod, config)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    tuning_method = str(config.get("tuning_method", "qlora")).lower()
    model_kwargs: dict[str, Any] = {
        "trust_remote_code": True,
        "torch_dtype": dtype,
    }

    if tuning_method == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(config.get("bnb_4bit_quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(config.get("bnb_4bit_use_double_quant", True)),
            bnb_4bit_compute_dtype=dtype,
        )

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)
    model.config.use_cache = False

    if config.get("gradient_checkpointing", False):
        model.gradient_checkpointing_enable()

    if tuning_method == "qlora":
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        )

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        inference_mode=False,
        r=int(config.get("lora_r", 16)),
        lora_alpha=int(config.get("lora_alpha", 32)),
        lora_dropout=float(config.get("lora_dropout", 0.05)),
        target_modules=list(config.get("target_modules", [])),
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    return model, tokenizer


def count_trainable_parameters(model: Any) -> dict[str, int]:
    trainable = 0
    total = 0
    for param in model.parameters():
        num = param.numel()
        total += num
        if param.requires_grad:
            trainable += num
    return {"trainable_params": trainable, "total_params": total}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Qwen LoRA/QLoRA SFT on Stage 2.5 data.")
    parser.add_argument("--config", type=Path, required=True, help="Stage 3 YAML config.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(resolve_from_root(args.config))
    hf = load_hf_stack()
    hf["set_seed"](int(config.get("seed", 42)))
    random.seed(int(config.get("seed", 42)))

    input_path = resolve_from_root(config["input_messages"])
    output_dir = ensure_dir(resolve_from_root(config["output_dir"]))
    debug_dir = ensure_dir(resolve_from_root(config["debug_dir"]))
    sample_limit = config.get("sample_limit")
    sample_limit = int(sample_limit) if sample_limit is not None else None
    rows = load_rows(input_path, sample_limit)
    if not rows:
        raise ValueError(f"No training rows found in {input_path}")

    model, tokenizer = build_model_and_tokenizer(config, hf)
    param_stats = count_trainable_parameters(model)
    logger.info(
        f"Model ready with {param_stats['trainable_params']} trainable params / {param_stats['total_params']} total params."
    )

    input_format = infer_data_format(rows, config)
    if input_format == "tokenized":
        dataset = QwenSFTTokenizedDataset(rows)
        pad_token_id = tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = tokenizer.eos_token_id or 0
        collator = QwenSFTTokenizedCollator(pad_token_id=pad_token_id)
        logger.info("Using tokenized dataset mode (precomputed labels).")
    else:
        dataset = QwenSFTMessageDataset(rows)
        collator = QwenSFTDataCollator(
            tokenizer=tokenizer,
            max_length=int(config.get("max_length", 16384)),
            truncate_long_examples=bool(config.get("truncate_long_examples", False)),
        )
        logger.info("Using messages dataset mode (runtime mask building).")

    TrainingArguments = hf["TrainingArguments"]
    Trainer = hf["Trainer"]
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        per_device_train_batch_size=int(config.get("per_device_train_batch_size", 1)),
        gradient_accumulation_steps=int(config.get("gradient_accumulation_steps", 1)),
        learning_rate=float(config.get("learning_rate", 2e-4)),
        weight_decay=float(config.get("weight_decay", 0.0)),
        num_train_epochs=float(config.get("num_train_epochs", 1)),
        max_steps=int(config.get("max_steps", -1)),
        warmup_ratio=float(config.get("warmup_ratio", 0.03)),
        logging_steps=int(config.get("logging_steps", 1)),
        save_steps=int(config.get("save_steps", 50)),
        save_total_limit=int(config.get("save_total_limit", 2)),
        bf16=bool(config.get("bf16", False)),
        fp16=bool(config.get("fp16", False)),
        gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        remove_unused_columns=False,
        report_to=str(config.get("report_to", "none")),
        ddp_find_unused_parameters=bool(config.get("ddp_find_unused_parameters", False)),
        logging_first_step=True,
        save_only_model=bool(config.get("save_only_model", False)),
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    train_result = trainer.train()
    trainer.save_model()
    tokenizer.save_pretrained(output_dir)

    metrics = dict(train_result.metrics)
    trainer.log_metrics("train", metrics)
    trainer.save_metrics("train", metrics)
    trainer.save_state()

    save_json(
        {
            "config": config,
            "input_format": input_format,
            "num_examples": len(rows),
            "param_stats": param_stats,
            "metrics": metrics,
            "output_dir": str(output_dir),
            "debug_dir": str(debug_dir),
        },
        output_dir / "training_meta.json",
    )
    logger.info(f"Saved training outputs to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
