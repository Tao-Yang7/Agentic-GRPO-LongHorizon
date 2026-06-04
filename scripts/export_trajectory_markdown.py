from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.export_md")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def safe_name(value: Any) -> str:
    text = "none" if value is None else str(value)
    return "".join(ch if ch.isalnum() or ch in {"-", "_"} else "_" for ch in text)


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2)


def truncate_text(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    omitted = len(text) - max_chars
    return f"{text[:max_chars]}\n\n...[truncated {omitted} characters]"


def message_role(message: dict[str, Any]) -> str:
    role = str(message.get("role") or "unknown").upper()
    if role in {"USER", "ASSISTANT", "TOOL", "SYSTEM"}:
        return role
    return role


def format_tool_call(tool_call: Any) -> str:
    if not isinstance(tool_call, dict):
        return f"### TOOL CALL\n\n```json\n{as_text(tool_call)}\n```\n"

    function = tool_call.get("function")
    if isinstance(function, dict):
        name = function.get("name") or tool_call.get("name") or "<unknown>"
        arguments = function.get("arguments")
    else:
        name = tool_call.get("name") or tool_call.get("tool_name") or "<unknown>"
        arguments = tool_call.get("arguments") or tool_call.get("args")

    return (
        "### TOOL CALL\n\n"
        f"**name:** `{name}`\n\n"
        "**arguments:**\n\n"
        f"```json\n{as_text(arguments)}\n```\n"
    )


def format_message(message: Any, index: int, max_tool_chars: int) -> str:
    if not isinstance(message, dict):
        return f"## MESSAGE {index}\n\n```json\n{as_text(message)}\n```\n"

    role = message_role(message)
    parts = [f"## {role}", ""]
    content = as_text(message.get("content"))
    if role == "TOOL":
        content = truncate_text(content, max_tool_chars)

    if content:
        parts.extend([content, ""])

    tool_calls = message.get("tool_calls")
    if isinstance(tool_calls, list):
        for tool_call in tool_calls:
            parts.append(format_tool_call(tool_call))

    function_call = message.get("function_call")
    if function_call:
        parts.append(format_tool_call({"function": function_call}))

    return "\n".join(parts).rstrip() + "\n"


def episode_markdown(row: dict[str, Any], max_tool_chars: int) -> str:
    header = [
        "# Trajectory Report",
        "",
        f"- task_id: `{row.get('task_id')}`",
        f"- trial_id: `{row.get('trial_id')}`",
        f"- reward: `{row.get('reward')}`",
        f"- success: `{row.get('success')}`",
        f"- num_turns: `{row.get('num_turns')}`",
        f"- num_tool_calls: `{row.get('num_tool_calls')}`",
        f"- raw_file: `{row.get('raw_file')}`",
        "",
        "## Final Response",
        "",
        as_text(row.get("final_response")) or "<empty>",
        "",
        "# Messages",
        "",
    ]

    messages = row.get("messages") or row.get("trajectory") or row.get("traj") or []
    if not isinstance(messages, list):
        messages = []

    body = [format_message(message, idx, max_tool_chars) for idx, message in enumerate(messages)]
    return "\n".join(header + body)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export normalized trajectories to markdown reports.")
    parser.add_argument("--input", type=Path, required=True, help="Path to trajectories.jsonl.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Directory for markdown reports.")
    parser.add_argument("--max-tool-chars", type=int, default=2000, help="Max characters for tool observations.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_from_root(args.input)
    output_dir = ensure_dir(resolve_from_root(args.output_dir))

    rows = load_json_or_jsonl(input_path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a JSONL/list input at {input_path}")

    index_rows: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            logger.warning(f"Skipping non-dict row {idx} in {input_path}")
            continue
        try:
            task_id = safe_name(row.get("task_id"))
            trial_id = safe_name(row.get("trial_id"))
            report_name = f"task_{task_id}_trial_{trial_id}.md"
            report_path = output_dir / report_name
            report_path.write_text(episode_markdown(row, args.max_tool_chars), encoding="utf-8")
            index_rows.append(
                {
                    "task_id": row.get("task_id"),
                    "trial_id": row.get("trial_id"),
                    "success": row.get("success"),
                    "reward": row.get("reward"),
                    "num_turns": row.get("num_turns"),
                    "num_tool_calls": row.get("num_tool_calls"),
                    "report_path": report_name,
                }
            )
        except Exception as exc:
            logger.warning(f"Skipping row {idx}: {exc}")

    index_lines = [
        "# Trajectory Reports",
        "",
        "| task_id | trial_id | success | reward | num_turns | num_tool_calls | report_path |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in index_rows:
        index_lines.append(
            "| {task_id} | {trial_id} | {success} | {reward} | {num_turns} | {num_tool_calls} | [{report_path}]({report_path}) |".format(
                **row
            )
        )
    (output_dir / "index.md").write_text("\n".join(index_lines) + "\n", encoding="utf-8")
    logger.info(f"Exported {len(index_rows)} markdown reports to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
