from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import load_json_or_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.expansion.inspect")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_rows_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        return []
    return [row for row in data if isinstance(row, dict)]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Stage 2 expansion outputs.")
    parser.add_argument("--stage2-dir", type=Path, required=True, help="Expanded Stage 2 directory.")
    parser.add_argument("--qwen-dir", type=Path, required=True, help="Expanded Stage 2.5 Qwen directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stage2_dir = resolve_from_root(args.stage2_dir)
    qwen_dir = resolve_from_root(args.qwen_dir)

    teacher_success = load_rows_if_exists(stage2_dir / "teacher_success_trajectories.jsonl")
    teacher_failed = load_rows_if_exists(stage2_dir / "teacher_failed_trajectories.jsonl")
    sft_messages = load_rows_if_exists(stage2_dir / "sft_messages.jsonl")
    qwen_preview = load_rows_if_exists(qwen_dir / "qwen_sft_tokenized_preview.jsonl")
    qwen_errors = load_rows_if_exists(qwen_dir / "qwen_sft_errors.jsonl")
    qwen_summary = load_json_or_jsonl(qwen_dir / "qwen_sft_format_summary.json") if (qwen_dir / "qwen_sft_format_summary.json").exists() else {}

    avg_tokens = qwen_summary.get("avg_tokens", 0.0) if isinstance(qwen_summary, dict) else 0.0
    max_tokens = qwen_summary.get("max_tokens", 0) if isinstance(qwen_summary, dict) else 0
    avg_assistant_token_ratio = qwen_summary.get("avg_assistant_token_ratio", 0.0) if isinstance(qwen_summary, dict) else 0.0
    num_zero_mask = qwen_summary.get("num_zero_mask", 0) if isinstance(qwen_summary, dict) else 0
    num_over_length = qwen_summary.get("num_over_length", 0) if isinstance(qwen_summary, dict) else 0

    logger.info(f"teacher_success count: {len(teacher_success)}")
    logger.info(f"teacher_failed count: {len(teacher_failed)}")
    logger.info(f"sft_messages count: {len(sft_messages)}")
    logger.info(f"qwen tokenized preview count: {len(qwen_preview)}")
    logger.info(f"qwen errors count: {len(qwen_errors)}")
    logger.info(f"avg_tokens: {avg_tokens}")
    logger.info(f"max_tokens: {max_tokens}")
    logger.info(f"avg_assistant_token_ratio: {avg_assistant_token_ratio}")
    logger.info(f"num_zero_mask: {num_zero_mask}")
    logger.info(f"num_over_length: {num_over_length}")

    report_path = stage2_dir / "data_expansion_inspection.md"
    lines = [
        "# Data Expansion Inspection",
        "",
        "| item | value |",
        "|---|---|",
        f"| teacher_success | {len(teacher_success)} |",
        f"| teacher_failed | {len(teacher_failed)} |",
        f"| sft_messages | {len(sft_messages)} |",
        f"| tokenized_preview | {len(qwen_preview)} |",
        f"| qwen_errors | {len(qwen_errors)} |",
        f"| avg_tokens | {avg_tokens} |",
        f"| max_tokens | {max_tokens} |",
        f"| avg_assistant_token_ratio | {avg_assistant_token_ratio} |",
        f"| num_zero_mask | {num_zero_mask} |",
        f"| num_over_length | {num_over_length} |",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Saved inspection report to {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
