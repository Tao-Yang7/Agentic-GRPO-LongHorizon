from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2_5.inspect")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def try_load_tokenizer(model_name_or_path: str) -> Any | None:
    try:
        from transformers import AutoTokenizer
    except ImportError:
        return None
    try:
        return AutoTokenizer.from_pretrained(model_name_or_path, trust_remote_code=True)
    except Exception:
        return None


def role_sequence(messages: list[dict[str, Any]]) -> list[str]:
    return [str(message.get("role")) for message in messages if isinstance(message, dict)]


def decode_masked_segments(tokenizer: Any, input_ids: list[int], mask: list[int]) -> str:
    masked_ids = [token_id for token_id, keep in zip(input_ids, mask) if keep == 1]
    if not masked_ids:
        return ""
    return tokenizer.decode(masked_ids[:300], skip_special_tokens=False)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Qwen SFT tokenized preview and assistant masks.")
    parser.add_argument("--input", type=Path, required=True, help="qwen_sft_tokenized_preview.jsonl path.")
    parser.add_argument("--messages", type=Path, required=True, help="qwen_sft_messages.jsonl path.")
    parser.add_argument("--output-md", type=Path, required=True, help="Markdown report path.")
    parser.add_argument("--limit", type=int, default=3, help="Number of samples to inspect.")
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="Qwen/Qwen2.5-7B-Instruct",
        help="Optional tokenizer path for decoding snippets.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    preview_path = resolve_from_root(args.input)
    messages_path = resolve_from_root(args.messages)
    output_md = resolve_from_root(args.output_md)

    preview_rows = load_json_or_jsonl(preview_path)
    message_rows = load_json_or_jsonl(messages_path)
    if not isinstance(preview_rows, list) or not isinstance(message_rows, list):
        raise ValueError("Expected JSONL/list inputs for preview and messages.")

    preview_by_key = {
        (str(row.get("task_id")), str(row.get("trial_id"))): row
        for row in preview_rows
        if isinstance(row, dict)
    }
    tokenizer = try_load_tokenizer(args.model_name_or_path)
    if tokenizer is None:
        logger.warning("Tokenizer not available for decode preview; report will contain statistics only.")

    lines = [
        "# Stage 2.5 Qwen SFT Mask Inspection",
        "",
        "System/user/tool tokens should not dominate the assistant loss mask. Assistant content and tool-call tokens should be covered by the mask.",
        "",
    ]

    count = 0
    for row in message_rows:
        if not isinstance(row, dict):
            continue
        key = (str(row.get("task_id")), str(row.get("trial_id")))
        preview = preview_by_key.get(key)
        if preview is None:
            continue
        debug = preview.get("debug", {})
        messages = row.get("messages", [])
        metadata = row.get("metadata", {})

        lines.extend(
            [
                f"## Task {row.get('task_id')} Trial {row.get('trial_id')}",
                "",
                f"- num_tokens: {debug.get('num_tokens')}",
                f"- num_assistant_tokens: {debug.get('num_assistant_tokens')}",
                f"- assistant_token_ratio: {debug.get('assistant_token_ratio')}",
                f"- warnings: {debug.get('warnings', [])}",
                f"- role_sequence: {role_sequence(messages)}",
                f"- tool_sequence: {metadata.get('tool_sequence', [])}",
                "",
            ]
        )

        if tokenizer is not None:
            input_ids = list(preview.get("input_ids", []))
            mask = list(preview.get("assistant_loss_mask", []))
            lines.extend(
                [
                    "### Decoded Prefix",
                    "",
                    "```text",
                    tokenizer.decode(input_ids[:300], skip_special_tokens=False),
                    "```",
                    "",
                    "### Decoded Assistant-Masked Tokens",
                    "",
                    "```text",
                    decode_masked_segments(tokenizer, input_ids, mask),
                    "```",
                    "",
                ]
            )
        count += 1
        if count >= args.limit:
            break

    ensure_dir(output_md.parent)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Saved inspection markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
