from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import AIRLINE_WRITE_TOOLS
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("sft.integrity")


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def _assistant_tool_calls(messages: list[dict[str, Any]]) -> tuple[int, list[str], int]:
    count = 0
    seq: list[str] = []
    tool_related_messages_count = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        if role in {"assistant", "tool"}:
            tool_related_messages_count += 1
        if role != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            count += len(tool_calls)
            for tool_call in tool_calls:
                if not isinstance(tool_call, dict):
                    continue
                function = tool_call.get("function")
                if isinstance(function, dict) and function.get("name"):
                    seq.append(str(function["name"]))
                elif tool_call.get("name"):
                    seq.append(str(tool_call["name"]))
    return count, seq, tool_related_messages_count


def _all_tool_messages_valid(messages: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    warnings: list[str] = []
    ok = True
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).lower() != "tool":
            continue
        for key in ("tool_call_id", "name", "content"):
            if key not in message:
                warnings.append(f"tool_message_missing_{key}@{idx}")
                ok = False
    return ok, warnings


def _assistant_tool_content_ok(messages: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    warnings: list[str] = []
    ok = True
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).lower() != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            continue
        content = message.get("content")
        if content != "":
            ok = False
            warnings.append(f"assistant_tool_call_content_not_empty@{idx}")
    return ok, warnings


def _write_actions_valid(sample: dict[str, Any]) -> tuple[bool, list[str]]:
    warnings: list[str] = []
    ok = True
    write_actions = sample.get("metadata", {}).get("write_actions", [])
    if not isinstance(write_actions, list):
        return False, ["write_actions_not_list"]
    for idx, action in enumerate(write_actions):
        if not isinstance(action, dict):
            ok = False
            warnings.append(f"write_action_not_dict@{idx}")
            continue
        tool_name = action.get("tool_name")
        if tool_name not in AIRLINE_WRITE_TOOLS:
            ok = False
            warnings.append(f"write_action_not_write_tool@{idx}:{tool_name}")
    return ok, warnings


def _target_supervision_valid(sample: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    metadata = sample.get("metadata", {})
    if not isinstance(metadata, dict):
        return False, ["metadata_not_dict"]
    sample_type = metadata.get("sample_type")
    target_indices = metadata.get("target_assistant_turn_indices")
    if sample_type in {None, "full"}:
        return True, []
    if not isinstance(target_indices, list) or not target_indices:
        return False, ["missing_target_assistant_turn_indices"]
    assistant_positions = {
        idx for idx, message in enumerate(messages) if isinstance(message, dict) and str(message.get("role", "")).lower() == "assistant"
    }
    warnings: list[str] = []
    ok = True
    for idx in target_indices:
        if not isinstance(idx, int):
            ok = False
            warnings.append("target_assistant_turn_index_not_int")
            continue
        if idx not in assistant_positions:
            ok = False
            warnings.append(f"target_assistant_turn_index_not_assistant@{idx}")
    return ok, warnings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Stage2/Stage2.5 SFT message integrity.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_path(args.input)
    out_json = resolve_path(args.output_json)
    out_md = resolve_path(args.output_md)
    ensure_dir(out_json.parent)
    ensure_dir(out_md.parent)

    rows = load_json_or_jsonl(input_path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected list/jsonl at {input_path}")

    label_counter: Counter[str] = Counter()
    sample_reports: list[dict[str, Any]] = []
    warnings_global: list[str] = []

    for idx, sample in enumerate(rows):
        if not isinstance(sample, dict):
            warnings_global.append(f"row_{idx}_not_dict")
            continue
        try:
            task_id = sample.get("task_id")
            trial_id = sample.get("trial_id")
            success = sample.get("success")
            reward = sample.get("reward")
            messages = sample.get("messages", [])
            if not isinstance(messages, list):
                messages = []
            metadata = sample.get("metadata", {})
            if not isinstance(metadata, dict):
                metadata = {}

            actual_calls, tool_seq_actual, tool_related_count = _assistant_tool_calls(messages)
            metadata_num_tool_calls = metadata.get("num_tool_calls")
            metadata_tool_seq = metadata.get("tool_sequence", [])
            metadata_tool_names = [
                str(x.get("tool_name"))
                for x in metadata_tool_seq
                if isinstance(x, dict) and x.get("tool_name") is not None
            ] if isinstance(metadata_tool_seq, list) else []

            write_ok, write_warnings = _write_actions_valid(sample)
            content_ok, content_warnings = _assistant_tool_content_ok(messages)
            tool_msg_ok, tool_msg_warnings = _all_tool_messages_valid(messages)
            target_ok, target_warnings = _target_supervision_valid(sample, messages)

            row_warnings: list[str] = []
            row_warnings.extend(write_warnings)
            row_warnings.extend(content_warnings)
            row_warnings.extend(tool_msg_warnings)
            row_warnings.extend(target_warnings)

            mismatch_num_tool_calls = (
                isinstance(metadata_num_tool_calls, int) and metadata_num_tool_calls != actual_calls
            )
            mismatch_tool_sequence = bool(metadata_tool_names) and (metadata_tool_names != tool_seq_actual)
            if mismatch_num_tool_calls:
                row_warnings.append("num_tool_calls_mismatch")
            if mismatch_tool_sequence:
                row_warnings.append("tool_sequence_mismatch")
            if task_id is None:
                row_warnings.append("missing_task_id")
            if success is None or reward is None:
                row_warnings.append("missing_success_or_reward")

            for label in row_warnings:
                label_counter[label] += 1

            sample_reports.append(
                {
                    "index": idx,
                    "task_id": task_id,
                    "trial_id": trial_id,
                    "warnings": row_warnings,
                    "checks": {
                        "metadata_num_tool_calls": metadata_num_tool_calls,
                        "actual_assistant_tool_calls": actual_calls,
                        "tool_related_messages_count": tool_related_count,
                        "metadata_tool_sequence_names": metadata_tool_names,
                        "actual_tool_sequence_names": tool_seq_actual,
                        "write_actions_valid": write_ok,
                        "assistant_tool_call_content_empty": content_ok,
                        "tool_messages_have_tool_call_id_name_content": tool_msg_ok,
                        "target_supervision_valid": target_ok,
                    },
                }
            )
        except Exception as exc:
            warnings_global.append(f"row_{idx}_exception:{exc}")
            continue

    total = len(sample_reports)
    with_warnings = sum(1 for row in sample_reports if row.get("warnings"))
    report = {
        "input": str(input_path),
        "total_samples": total,
        "samples_with_warnings": with_warnings,
        "warning_counts": dict(sorted(label_counter.items())),
        "global_warnings": warnings_global,
        "samples": sample_reports,
    }
    save_json(report, out_json)

    lines = [
        "# SFT Message Integrity Report",
        "",
        f"- input: {input_path}",
        f"- total_samples: {total}",
        f"- samples_with_warnings: {with_warnings}",
        "",
        "## Warning Counts",
        "",
        "| warning | count |",
        "|---|---:|",
    ]
    for key, value in sorted(label_counter.items()):
        lines.append(f"| {key} | {value} |")
    if not label_counter:
        lines.append("| (none) | 0 |")

    mismatch_examples = [
        sample
        for sample in sample_reports
        if "num_tool_calls_mismatch" in sample.get("warnings", [])
    ][:10]
    if mismatch_examples:
        lines.extend(
            [
                "",
                "## num_tool_calls Mismatch Examples",
                "",
                "| idx | task_id | trial_id | metadata_num_tool_calls | actual_assistant_tool_calls | tool_related_messages_count |",
                "|---:|---|---|---:|---:|---:|",
            ]
        )
        for sample in mismatch_examples:
            checks = sample["checks"]
            lines.append(
                f"| {sample['index']} | {sample.get('task_id')} | {sample.get('trial_id')} | "
                f"{checks.get('metadata_num_tool_calls')} | {checks.get('actual_assistant_tool_calls')} | "
                f"{checks.get('tool_related_messages_count')} |"
            )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    logger.info(f"Saved integrity report JSON to {out_json}")
    logger.info(f"Saved integrity report Markdown to {out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
