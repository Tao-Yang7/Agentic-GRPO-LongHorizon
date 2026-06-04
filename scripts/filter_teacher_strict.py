from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json, save_jsonl


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_task_ids(value: str | None) -> list[str]:
    if not value:
        return []
    return [x.strip() for x in value.split(",") if x.strip()]


def assistant_tool_call_count(messages: list[Any]) -> int:
    count = 0
    for message in messages:
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).lower() != "assistant":
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            count += len(tool_calls)
    return count


def tool_sequence_signature(row: dict[str, Any]) -> str:
    seq = row.get("tool_sequence", [])
    if not isinstance(seq, list):
        return "[]"
    names = [str(item.get("tool_name", "")) for item in seq if isinstance(item, dict)]
    return "|".join(names)


def turn_bucket(num_turns: int) -> str:
    if num_turns <= 18:
        return "short"
    if num_turns <= 32:
        return "mid"
    return "long"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Strict filter + seen-coverage + diversity sampling for teacher SFT data.")
    parser.add_argument("--quality-json", type=Path, required=True, help="teacher_quality_report.json path")
    parser.add_argument("--high-quality-jsonl", type=Path, required=True, help="high_quality_teacher_success.jsonl path")
    parser.add_argument("--sft-messages", type=Path, required=True, help="source sft_messages.jsonl path")
    parser.add_argument("--output-dir", type=Path, required=True, help="output directory")
    parser.add_argument(
        "--target-task-ids",
        type=str,
        default="",
        help="Comma-separated task ids that must be covered, e.g. 1,4,6,7,12,13,15,16,17,18",
    )
    parser.add_argument("--min-per-task", type=int, default=1, help="Minimum kept samples per target task.")
    parser.add_argument("--max-per-task", type=int, default=3, help="Maximum kept samples per task after diversity sampling.")
    parser.add_argument(
        "--empty-assistant-content-on-tool-calls",
        action="store_true",
        help="If set, force assistant content='' when assistant has tool_calls.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    quality_path = resolve_from_root(args.quality_json)
    high_path = resolve_from_root(args.high_quality_jsonl)
    sft_path = resolve_from_root(args.sft_messages)
    output_dir = ensure_dir(resolve_from_root(args.output_dir))
    target_tasks = set(parse_task_ids(args.target_task_ids))

    quality = load_json_or_jsonl(quality_path)
    high_rows = load_json_or_jsonl(high_path)
    sft_rows = load_json_or_jsonl(sft_path)
    if not isinstance(quality, dict):
        raise ValueError(f"Expected dict quality report: {quality_path}")
    if not isinstance(high_rows, list) or not isinstance(sft_rows, list):
        raise ValueError("Expected list rows for high quality and sft messages.")

    p75_turns = float(quality.get("thresholds", {}).get("p75_turns", 1e9))
    p75_tools = float(quality.get("thresholds", {}).get("p75_tool_calls", 1e9))

    # Stage A: strict quality filter
    strict_rows: list[dict[str, Any]] = []
    for row in high_rows:
        if not isinstance(row, dict):
            continue
        if bool(row.get("has_policy_violation", False)):
            continue
        if bool(row.get("has_write_before_confirmation", False)):
            continue
        if int(row.get("repeated_write_actions", 0)) > 0:
            continue
        if int(row.get("num_turns", 0)) > p75_turns:
            continue
        if int(row.get("num_tool_calls", 0)) > p75_tools:
            continue
        strict_rows.append(row)

    # Index SFT rows by (task, trial)
    sft_map: dict[tuple[str, str], dict[str, Any]] = {}
    task_sft_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in sft_rows:
        if not isinstance(row, dict):
            continue
        task_id = str(row.get("task_id"))
        trial_id = str(row.get("trial_id"))
        sft_map[(task_id, trial_id)] = row
        task_sft_map[task_id].append(row)

    # Attach source SFT row and diversity attrs
    enriched: list[dict[str, Any]] = []
    for row in strict_rows:
        task_id = str(row.get("task_id"))
        trial_id = str(row.get("trial_id"))
        src = sft_map.get((task_id, trial_id))
        if src is None:
            # fallback to task-only first row
            candidates = task_sft_map.get(task_id, [])
            src = candidates[0] if candidates else None
        if src is None:
            continue

        messages = src.get("messages", [])
        num_assistant_tc = assistant_tool_call_count(messages if isinstance(messages, list) else [])
        enriched.append(
            {
                "task_id": task_id,
                "trial_id": trial_id,
                "num_turns": int(row.get("num_turns", 0)),
                "num_tool_calls": int(row.get("num_tool_calls", 0)),
                "num_assistant_tool_calls": num_assistant_tc,
                "tool_sig": tool_sequence_signature(row),
                "turn_bucket": turn_bucket(int(row.get("num_turns", 0))),
                "quality_score": float(row.get("quality_score", 0.0)),
                "teacher_row": row,
                "sft_row": src,
            }
        )

    # Group by task then diversity sample
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        by_task[row["task_id"]].append(row)

    selected: list[dict[str, Any]] = []
    coverage: dict[str, int] = {}
    missing_target_tasks: list[str] = []
    for task_id, rows in by_task.items():
        rows = sorted(rows, key=lambda x: x["quality_score"], reverse=True)

        picked: list[dict[str, Any]] = []
        seen_sig: set[tuple[str, str]] = set()
        for row in rows:
            sig = (str(row["tool_sig"]), str(row["turn_bucket"]))
            if sig in seen_sig:
                continue
            picked.append(row)
            seen_sig.add(sig)
            if len(picked) >= max(1, args.max_per_task):
                break

        # If still not enough for target task, fill by quality
        if task_id in target_tasks and len(picked) < max(1, args.min_per_task):
            for row in rows:
                if row in picked:
                    continue
                picked.append(row)
                if len(picked) >= max(1, args.min_per_task):
                    break

        coverage[task_id] = len(picked)
        selected.extend(picked)

    for task_id in sorted(target_tasks):
        if coverage.get(task_id, 0) < max(1, args.min_per_task):
            missing_target_tasks.append(task_id)

    # Deduplicate selected rows by (task, trial)
    selected_keys: set[tuple[str, str]] = set()
    strict_teacher_rows: list[dict[str, Any]] = []
    strict_sft_rows: list[dict[str, Any]] = []
    for row in selected:
        key = (row["task_id"], row["trial_id"])
        if key in selected_keys:
            continue
        selected_keys.add(key)
        strict_teacher_rows.append(row["teacher_row"])
        sft_row = row["sft_row"]
        if args.empty_assistant_content_on_tool_calls:
            copied = json.loads(json.dumps(sft_row, ensure_ascii=False))
            for msg in copied.get("messages", []):
                if (
                    isinstance(msg, dict)
                    and str(msg.get("role", "")).lower() == "assistant"
                    and isinstance(msg.get("tool_calls"), list)
                    and msg.get("tool_calls")
                ):
                    msg["content"] = ""
            sft_row = copied
        strict_sft_rows.append(sft_row)

    summary = {
        "input_high_quality": len([r for r in high_rows if isinstance(r, dict)]),
        "strict_teacher_count": len(strict_teacher_rows),
        "strict_sft_count": len(strict_sft_rows),
        "p75_turns": p75_turns,
        "p75_tool_calls": p75_tools,
        "target_task_ids": sorted(target_tasks),
        "task_coverage": dict(sorted(coverage.items(), key=lambda x: (not x[0].isdigit(), int(x[0]) if x[0].isdigit() else x[0]))),
        "missing_target_tasks": missing_target_tasks,
        "min_per_task": args.min_per_task,
        "max_per_task": args.max_per_task,
        "empty_assistant_content_on_tool_calls": bool(args.empty_assistant_content_on_tool_calls),
    }

    save_jsonl(strict_teacher_rows, output_dir / "strict_high_quality_teacher_success.jsonl")
    save_jsonl(strict_sft_rows, output_dir / "strict_filtered_sft_messages.jsonl")
    save_json(summary, output_dir / "strict_filter_summary.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
