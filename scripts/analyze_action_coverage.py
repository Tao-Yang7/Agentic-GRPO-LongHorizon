from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import AIRLINE_WRITE_TOOLS, extract_write_actions
from agentic_grpo_lh.utils.io import load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.action_coverage")


def resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_cases(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return [x for x in data["cases"] if isinstance(x, dict)]
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        rows: list[dict[str, Any]] = []
        for task_id, value in data.items():
            if isinstance(value, dict):
                row = dict(value)
                row.setdefault("task_id", task_id)
                rows.append(row)
        return rows
    return []


def parse_expected(case: dict[str, Any]) -> list[dict[str, Any]]:
    expected = case.get("expected_actions") or case.get("missing_expected_action") or []
    if not isinstance(expected, list):
        return []
    out = []
    for item in expected:
        if not isinstance(item, dict):
            continue
        tool_name = item.get("tool_name") or item.get("name")
        kwargs = item.get("arguments") or item.get("kwargs") or {}
        if tool_name:
            out.append({"tool_name": str(tool_name), "arguments": kwargs if isinstance(kwargs, dict) else {}})
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze write-action coverage against action-level diff.")
    parser.add_argument("--teacher-trajectories", type=Path, required=True, help="teacher_success_trajectories.jsonl")
    parser.add_argument("--action-diff", type=Path, required=True, help="action-level diff json/jsonl")
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    teacher_path = resolve(args.teacher_trajectories)
    diff_path = resolve(args.action_diff)
    out_path = resolve(args.output_json)

    teacher_rows = load_json_or_jsonl(teacher_path)
    if not isinstance(teacher_rows, list):
        teacher_rows = []
    diff_rows = parse_cases(load_json_or_jsonl(diff_path))

    teacher_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in teacher_rows:
        if isinstance(row, dict) and row.get("task_id") is not None:
            teacher_by_task[str(row.get("task_id"))].append(row)

    per_task: list[dict[str, Any]] = []
    missing_counter: Counter[str] = Counter()
    wrong_counter: Counter[str] = Counter()
    extra_counter: Counter[str] = Counter()
    arg_mismatch_counter: Counter[str] = Counter()
    no_write_action_count = 0
    task_hit_rates: list[float] = []

    for case in diff_rows:
        task_id = str(case.get("task_id"))
        expected = parse_expected(case)
        teacher_candidates = teacher_by_task.get(task_id, [])
        actual_write: list[dict[str, Any]] = []
        if teacher_candidates:
            actual_write = extract_write_actions(teacher_candidates[0], write_tools=AIRLINE_WRITE_TOOLS)

        actual_tools = [str(a.get("tool_name")) for a in actual_write if a.get("tool_name")]
        expected_tools = [str(e.get("tool_name")) for e in expected if e.get("tool_name")]
        missing = [tool for tool in expected_tools if tool not in actual_tools]
        extra = [tool for tool in actual_tools if tool not in expected_tools] if expected_tools else []

        hit = 0
        for tool in expected_tools:
            if tool in actual_tools:
                hit += 1
        hit_rate = hit / len(expected_tools) if expected_tools else 1.0
        task_hit_rates.append(hit_rate)

        if case.get("no_write_action"):
            no_write_action_count += 1
        for tool in missing:
            missing_counter[tool] += 1
        for tool in extra:
            extra_counter[tool] += 1
        if case.get("wrong_write_action"):
            for tool in expected_tools:
                wrong_counter[tool] += 1
        if case.get("has_argument_mismatch") or case.get("argument_mismatch"):
            for tool in expected_tools:
                arg_mismatch_counter[tool] += 1

        per_task.append(
            {
                "task_id": task_id,
                "expected_write_tools": expected_tools,
                "actual_write_tools_from_teacher": actual_tools,
                "missing_expected_tools": missing,
                "extra_actual_tools": extra,
                "expected_hit_rate": hit_rate,
                "flags": {
                    "no_write_action": bool(case.get("no_write_action")),
                    "wrong_write_action": bool(case.get("wrong_write_action")),
                    "has_missing_expected": bool(case.get("has_missing_expected") or len(missing) > 0),
                    "has_extra_write": bool(case.get("has_extra_write") or len(extra) > 0),
                    "has_argument_mismatch": bool(case.get("has_argument_mismatch") or case.get("argument_mismatch")),
                },
            }
        )

    summary = {
        "teacher_trajectories": str(teacher_path),
        "action_diff": str(diff_path),
        "num_diff_cases": len(diff_rows),
        "num_tasks_with_teacher_data": len(teacher_by_task),
        "avg_expected_hit_rate": mean(task_hit_rates) if task_hit_rates else 0.0,
        "no_write_action_count": no_write_action_count,
        "missing_expected_tool_counts": dict(sorted(missing_counter.items())),
        "wrong_write_tool_counts": dict(sorted(wrong_counter.items())),
        "extra_write_tool_counts": dict(sorted(extra_counter.items())),
        "argument_mismatch_tool_counts": dict(sorted(arg_mismatch_counter.items())),
        "per_task": per_task,
    }
    save_json(summary, out_path)
    logger.info(f"Saved action coverage report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

