from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.sft.mask_builder import build_render_twice_diff_mask
from agentic_grpo_lh.sft.message_normalizer import normalize_messages_for_qwen
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, load_yaml, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2_5.build")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_tokenizer(model_name_or_path: str) -> Any:
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Stage 2.5 requires a working transformers installation. "
            "Please install or repair it with pip install transformers accelerate. "
            f"Original import error: {exc}"
        ) from exc
    return AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)


def render_summary_md(summary: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# Stage 2.5 Qwen SFT Format Summary",
            "",
            "| item | value |",
            "|---|---|",
            f"| num_examples | {summary.get('num_examples', 0)} |",
            f"| num_tokenized_success | {summary.get('num_tokenized_success', 0)} |",
            f"| num_tokenized_failed | {summary.get('num_tokenized_failed', 0)} |",
            f"| avg_tokens | {summary.get('avg_tokens', 0.0):.2f} |",
            f"| max_tokens | {summary.get('max_tokens', 0)} |",
            f"| avg_assistant_tokens | {summary.get('avg_assistant_tokens', 0.0):.2f} |",
            f"| avg_assistant_token_ratio | {summary.get('avg_assistant_token_ratio', 0.0):.4f} |",
            f"| num_over_length | {summary.get('num_over_length', 0)} |",
            f"| num_zero_mask | {summary.get('num_zero_mask', 0)} |",
            f"| warnings_count | {summary.get('warnings_count', 0)} |",
            f"| max_length | {summary.get('max_length', 0)} |",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Qwen SFT format and assistant-only mask previews.")
    parser.add_argument("--config", type=Path, required=True, help="Stage 2.5 YAML config.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_yaml(resolve_from_root(args.config))
    input_path = resolve_from_root(config["input_sft_messages"])
    output_dir = ensure_dir(resolve_from_root(config["output_dir"]))
    debug_dir = ensure_dir(resolve_from_root(config["debug_dir"]))
    max_length = int(config.get("max_length", 16384))
    truncate_long_examples = bool(config.get("truncate_long_examples", False))

    tokenizer = load_tokenizer(str(config["model_name_or_path"]))
    rows = load_json_or_jsonl(input_path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSONL/list input at {input_path}")

    qwen_messages_rows: list[dict[str, Any]] = []
    preview_rows: list[dict[str, Any]] = []
    error_rows: list[dict[str, Any]] = []

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            error_rows.append({"index": idx, "error": "non-dict-row"})
            continue
        try:
            normalized_messages = normalize_messages_for_qwen(row.get("messages", []))
            qwen_row = {
                "source": row.get("source"),
                "env": row.get("env"),
                "task_id": row.get("task_id"),
                "trial_id": row.get("trial_id"),
                "model": row.get("model"),
                "success": row.get("success"),
                "reward": row.get("reward"),
                "messages": normalized_messages,
                "metadata": row.get("metadata", {}),
            }
            metadata = row.get("metadata", {})
            target_assistant_indices = None
            if isinstance(metadata, dict):
                candidate_indices = metadata.get("target_assistant_turn_indices")
                if isinstance(candidate_indices, list) and all(isinstance(x, int) for x in candidate_indices):
                    target_assistant_indices = list(candidate_indices)
            preview = build_render_twice_diff_mask(
                tokenizer,
                normalized_messages,
                max_length=max_length,
                truncate_long_examples=truncate_long_examples,
                target_assistant_indices=target_assistant_indices,
            )
            preview_row = {
                "task_id": row.get("task_id"),
                "trial_id": row.get("trial_id"),
                "input_ids": preview["input_ids"],
                "attention_mask": preview["attention_mask"],
                "assistant_loss_mask": preview["assistant_loss_mask"],
                "labels": preview["labels"],
                "debug": preview["debug"],
            }
            qwen_messages_rows.append(qwen_row)
            preview_rows.append(preview_row)
        except Exception as exc:
            error_rows.append(
                {
                    "task_id": row.get("task_id"),
                    "trial_id": row.get("trial_id"),
                    "error": str(exc),
                }
            )
            logger.warning(f"Failed to build sample {row.get('task_id')} / {row.get('trial_id')}: {exc}")

    num_examples = len(rows)
    tokenized_success = len(preview_rows)
    tokenized_failed = len(error_rows)
    token_counts = [row["debug"]["num_tokens"] for row in preview_rows]
    assistant_counts = [row["debug"]["num_assistant_tokens"] for row in preview_rows]
    assistant_ratios = [row["debug"]["assistant_token_ratio"] for row in preview_rows]
    warning_count = sum(len(row["debug"].get("warnings", [])) for row in preview_rows)
    num_over_length = sum(1 for row in preview_rows if row["debug"].get("over_length"))
    num_zero_mask = sum(1 for row in preview_rows if row["debug"].get("num_assistant_tokens", 0) == 0)

    summary = {
        "num_examples": num_examples,
        "num_tokenized_success": tokenized_success,
        "num_tokenized_failed": tokenized_failed,
        "avg_tokens": mean(token_counts) if token_counts else 0.0,
        "max_tokens": max(token_counts) if token_counts else 0,
        "avg_assistant_tokens": mean(assistant_counts) if assistant_counts else 0.0,
        "avg_assistant_token_ratio": mean(assistant_ratios) if assistant_ratios else 0.0,
        "num_over_length": num_over_length,
        "num_zero_mask": num_zero_mask,
        "warnings_count": warning_count,
        "max_length": max_length,
        "config": config,
    }

    save_jsonl(qwen_messages_rows, output_dir / "qwen_sft_messages.jsonl")
    save_jsonl(preview_rows, output_dir / "qwen_sft_tokenized_preview.jsonl")
    save_jsonl(error_rows, output_dir / "qwen_sft_errors.jsonl")
    save_json(summary, output_dir / "qwen_sft_format_summary.json")
    (output_dir / "qwen_sft_format_summary.md").write_text(render_summary_md(summary), encoding="utf-8")

    logger.info(f"Saved normalized Qwen messages to {output_dir / 'qwen_sft_messages.jsonl'}")
    logger.info(f"Saved tokenized preview to {output_dir / 'qwen_sft_tokenized_preview.jsonl'}")
    logger.info(f"Saved error rows to {output_dir / 'qwen_sft_errors.jsonl'}")
    logger.info(f"Saved format summary to {output_dir / 'qwen_sft_format_summary.json'}")
    logger.info(f"Debug directory reserved at {debug_dir}")
    logger.info(f"Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
