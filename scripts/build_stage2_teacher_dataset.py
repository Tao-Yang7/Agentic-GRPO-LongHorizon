from __future__ import annotations

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import extract_tool_calls, extract_write_actions
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.builder")

IMPROVEMENT_TARGET_MAP: dict[str, str] = {
    "baggage_rule_error": "baggage_rule_execution",
    "payment_miscalculation": "payment_argument_precision",
    "wrong_tool_argument": "write_action_argument_precision",
    "over_execution": "task_boundary_control",
    "policy_violation": "confirmation_before_write",
    "partial_completion": "multi_step_completion",
    "multi_reservation_planning_failure": "multi_reservation_coverage",
    "wrong_tool_sequence": "tool_sequence_planning",
    "argument_mismatch": "write_action_argument_precision",
    "missing_expected_action": "multi_step_completion",
    "extra_write_action": "task_boundary_control",
}


def resolve_from_root(path_value: str | Path | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def infer_model(path: Path, default: str) -> str:
    lower = str(path).lower()
    if "gpt4o_mini" in lower or "gpt-4o-mini" in lower:
        return "gpt-4o-mini"
    if "gpt4o" in lower or "gpt-4o" in lower:
        return "gpt-4o"
    return default


def is_success(row: dict[str, Any]) -> bool:
    if isinstance(row.get("success"), bool):
        return row["success"]
    reward = row.get("reward")
    return reward == 1 or reward == 1.0


def load_rows(path: Path) -> list[dict[str, Any]]:
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected list/jsonl rows at {path}")
    rows: list[dict[str, Any]] = []
    for idx, row in enumerate(data):
        if not isinstance(row, dict):
            logger.warning(f"Skipping non-dict row {idx} in {path}")
            continue
        rows.append(row)
    return rows


def normalize_case_entries(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        if isinstance(data.get("cases"), list):
            return [row for row in data["cases"] if isinstance(row, dict)]
        rows: list[dict[str, Any]] = []
        for key, value in data.items():
            if key in {"summary", "metadata", "config"}:
                continue
            if isinstance(value, dict):
                row = dict(value)
                row.setdefault("task_id", key)
                rows.append(row)
        return rows
    if isinstance(data, list):
        return [row for row in data if isinstance(row, dict)]
    return []


def index_labels_by_task(path: Path | None, label_field: str, warnings: list[str]) -> dict[str, list[str]]:
    if path is None:
        warnings.append(f"{label_field} input not provided.")
        return {}
    if not path.exists():
        warnings.append(f"{label_field} file not found: {path}")
        return {}

    try:
        rows = normalize_case_entries(load_json_or_jsonl(path))
    except Exception as exc:
        warnings.append(f"Failed to load {label_field} from {path}: {exc}")
        return {}

    by_task: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        task_id = str(row.get("task_id"))
        values = row.get(label_field, [])
        if isinstance(values, list):
            by_task[task_id].update(str(value) for value in values)
    return {task_id: sorted(values) for task_id, values in by_task.items()}


def shorten_action(action: dict[str, Any]) -> dict[str, Any]:
    out = {
        "turn_idx": action.get("turn_idx"),
        "tool_name": action.get("tool_name"),
        "arguments": action.get("arguments"),
    }
    if "raw_arguments" in action:
        out["raw_arguments"] = action.get("raw_arguments")
    return out


def build_teacher_row(row: dict[str, Any], env: str, teacher_model: str) -> dict[str, Any]:
    tool_sequence = [shorten_action(action) for action in extract_tool_calls(row)]
    write_actions = [shorten_action(action) for action in extract_write_actions(row)]
    return {
        "source": "gpt-4o_teacher",
        "env": env,
        "task_id": str(row.get("task_id")),
        "trial_id": row.get("trial_id"),
        "success": is_success(row),
        "reward": row.get("reward"),
        "messages": row.get("messages") or row.get("traj") or row.get("trajectory") or [],
        "tool_sequence": tool_sequence,
        "write_actions": write_actions,
        "num_turns": row.get("num_turns"),
        "num_tool_calls": row.get("num_tool_calls"),
        "teacher_model": teacher_model,
    }


def build_student_row(
    row: dict[str, Any],
    env: str,
    student_model: str,
    failure_labels: list[str],
    action_diff_labels: list[str],
) -> dict[str, Any]:
    tool_sequence = [shorten_action(action) for action in extract_tool_calls(row)]
    write_actions = [shorten_action(action) for action in extract_write_actions(row)]
    success = is_success(row)
    return {
        "source": "gpt-4o-mini_student",
        "env": env,
        "task_id": str(row.get("task_id")),
        "trial_id": row.get("trial_id"),
        "success": success,
        "student_success": success,
        "reward": row.get("reward"),
        "messages": row.get("messages") or row.get("traj") or row.get("trajectory") or [],
        "tool_sequence": tool_sequence,
        "write_actions": write_actions,
        "num_turns": row.get("num_turns"),
        "num_tool_calls": row.get("num_tool_calls"),
        "student_model": student_model,
        "failure_labels": sorted(set(failure_labels)),
        "action_diff_labels": sorted(set(action_diff_labels)),
    }


def improvement_targets(failure_labels: list[str], action_diff_labels: list[str]) -> list[str]:
    labels = list(failure_labels) + list(action_diff_labels)
    targets = {IMPROVEMENT_TARGET_MAP.get(label, "unknown") for label in labels}
    return sorted(targets) if targets else ["unknown"]


def build_pair_row(
    teacher: dict[str, Any],
    student: dict[str, Any],
    env: str,
    teacher_model: str,
    student_model: str,
) -> dict[str, Any]:
    failure_labels = [str(label) for label in student.get("failure_labels", [])]
    action_diff_labels = [str(label) for label in student.get("action_diff_labels", [])]
    return {
        "task_id": str(teacher.get("task_id")),
        "env": env,
        "teacher_model": teacher_model,
        "student_model": student_model,
        "teacher_success": bool(teacher.get("success")),
        "student_success": bool(student.get("success")),
        "teacher_reward": teacher.get("reward"),
        "student_reward": student.get("reward"),
        "teacher_num_turns": teacher.get("num_turns"),
        "student_num_turns": student.get("num_turns"),
        "teacher_num_tool_calls": teacher.get("num_tool_calls"),
        "student_num_tool_calls": student.get("num_tool_calls"),
        "teacher_tool_sequence": teacher.get("tool_sequence", []),
        "student_tool_sequence": student.get("tool_sequence", []),
        "teacher_write_actions": teacher.get("write_actions", []),
        "student_write_actions": student.get("write_actions", []),
        "failure_labels": failure_labels,
        "action_diff_labels": action_diff_labels,
        "improvement_targets": improvement_targets(failure_labels, action_diff_labels),
    }


def first_preferred_student(rows: list[dict[str, Any]]) -> dict[str, Any]:
    failures = [row for row in rows if not bool(row.get("success"))]
    if failures:
        return failures[0]
    return rows[0]


def avg_numeric(rows: list[dict[str, Any]], key: str) -> float:
    values = [row.get(key) for row in rows if isinstance(row.get(key), (int, float))]
    return mean(values) if values else 0.0


def sorted_task_ids(rows: list[dict[str, Any]]) -> list[str]:
    task_ids = {str(row.get("task_id")) for row in rows if row.get("task_id") is not None}
    return sorted(task_ids, key=lambda value: (not value.isdigit(), int(value) if value.isdigit() else value))


def teacher_sft_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "source": "gpt-4o_teacher_success",
            "env": row.get("env"),
            "task_id": row.get("task_id"),
            "trial_id": row.get("trial_id"),
            "model": row.get("teacher_model"),
            "success": row.get("success"),
            "reward": row.get("reward"),
            "messages": row.get("messages", []),
            "metadata": {
                "num_turns": row.get("num_turns"),
                "num_tool_calls": row.get("num_tool_calls"),
                "tool_sequence": row.get("tool_sequence", []),
                "write_actions": row.get("write_actions", []),
            },
        }
        for row in rows
    ]


def render_summary_md(summary: dict[str, Any]) -> str:
    teacher_only = bool(summary.get("teacher_only", False))
    counts = [
        ("teacher_only", teacher_only),
        ("num_teacher_trajectories", summary.get("num_teacher_trajectories", 0)),
        ("num_teacher_success", summary.get("num_teacher_success", 0)),
        ("num_sft_candidates", summary.get("num_sft_candidates", 0)),
    ]
    if teacher_only:
        counts.extend(
            [
                ("num_teacher_failed", summary.get("num_teacher_failed", 0)),
                ("teacher_success_rate", summary.get("teacher_success_rate", 0.0)),
            ]
        )
    else:
        counts.extend(
            [
                ("num_student_trajectories", summary.get("num_student_trajectories", 0)),
                ("num_student_failures", summary.get("num_student_failures", 0)),
                ("num_pairs", summary.get("num_pairs", 0)),
            ]
        )

    lines = [
        "# Stage 2 Teacher Trajectory Dataset Summary",
        "",
        "## Purpose",
        "",
        "Stage 2 uses gpt-4o successful trajectories as teacher data and optionally pairs them with gpt-4o-mini failed trajectories to prepare SFT/repaired data for smaller tool-use agents.",
        "",
        "## Dataset Counts",
        "",
        "| item | count |",
        "|---|---|",
    ]
    for item, count in counts:
        lines.append(f"| {item} | {count} |")

    if teacher_only:
        lines.extend(
            [
                "",
                "## Teacher Overview",
                "",
                "| metric | teacher |",
                "|---|---|",
                f"| avg_turns | {summary.get('avg_turns', 0.0):.2f} |",
                f"| avg_tool_calls | {summary.get('avg_tool_calls', 0.0):.2f} |",
                "",
                "## Task Coverage",
                "",
                f"- task_ids_success: {summary.get('task_ids_success', [])}",
                f"- task_ids_failed: {summary.get('task_ids_failed', [])}",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "",
                "## Teacher vs Student Comparison",
                "",
                "| metric | teacher | student |",
                "|---|---|---|",
                f"| avg_turns | {summary.get('teacher_avg_turns', 0.0):.2f} | {summary.get('student_avg_turns', 0.0):.2f} |",
                f"| avg_tool_calls | {summary.get('teacher_avg_tool_calls', 0.0):.2f} | {summary.get('student_avg_tool_calls', 0.0):.2f} |",
                "",
                "## Improvement Targets",
                "",
                "| target | count |",
                "|---|---|",
            ]
        )
        for target, count in summary.get("improvement_target_counts", {}).items():
            lines.append(f"| {target} | {count} |")

    lines.extend(
        [
            "",
            "## Interpretation",
            "",
            "- gpt-4o success trajectories can be used as teacher demonstrations.",
            "- gpt-4o-mini failures reveal targets such as tool argument precision, confirmation-before-write, boundary control, and multi-reservation coverage.",
            "- This dataset is not yet tokenized; Stage 2.5 builds assistant-only loss masks and model-specific chat templates.",
        ]
    )

    warnings = summary.get("warnings", [])
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build Stage 2 teacher/student trajectory datasets.")
    parser.add_argument("--teacher-trajectories", type=Path, required=True, help="Teacher trajectories JSONL path.")
    parser.add_argument("--student-trajectories", type=Path, default=None, help="Optional student trajectories JSONL path.")
    parser.add_argument("--student-diagnosis", type=Path, default=None, help="Optional failure_diagnosis.json path.")
    parser.add_argument("--student-action-diff", type=Path, default=None, help="Optional action_diff.json path.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output dataset directory.")
    parser.add_argument("--teacher-only", action="store_true", help="Build teacher-only dataset without student pairing.")
    return parser.parse_args()


def build_teacher_only(
    teacher_rows: list[dict[str, Any]],
    teacher_model: str,
    env: str,
    output_dir: Path,
    warnings: list[str],
) -> dict[str, Any]:
    teacher_success_rows = [row for row in teacher_rows if is_success(row)]
    teacher_failed_rows = [row for row in teacher_rows if not is_success(row)]

    teacher_records: list[dict[str, Any]] = []
    teacher_failed_records: list[dict[str, Any]] = []
    for idx, row in enumerate(teacher_success_rows):
        try:
            teacher_records.append(build_teacher_row(row, env, teacher_model))
        except Exception as exc:
            logger.warning(f"Skipping teacher success row {idx}: {exc}")
    for idx, row in enumerate(teacher_failed_rows):
        try:
            teacher_failed_records.append(build_teacher_row(row, env, teacher_model))
        except Exception as exc:
            logger.warning(f"Skipping teacher failed row {idx}: {exc}")

    sft_candidates = teacher_sft_candidates(teacher_records)
    save_jsonl(teacher_records, output_dir / "teacher_success_trajectories.jsonl")
    save_jsonl(teacher_failed_records, output_dir / "teacher_failed_trajectories.jsonl")
    save_jsonl([], output_dir / "student_failure_trajectories.jsonl")
    save_jsonl([], output_dir / "teacher_student_pairs.jsonl")
    save_jsonl(sft_candidates, output_dir / "sft_messages.jsonl")

    summary = {
        "teacher_only": True,
        "num_teacher_trajectories": len(teacher_rows),
        "num_teacher_success": len(teacher_records),
        "num_teacher_failed": len(teacher_failed_records),
        "teacher_success_rate": (len(teacher_records) / len(teacher_rows)) if teacher_rows else 0.0,
        "num_sft_candidates": len(sft_candidates),
        "avg_turns": avg_numeric(teacher_records, "num_turns"),
        "avg_tool_calls": avg_numeric(teacher_records, "num_tool_calls"),
        "task_ids_success": sorted_task_ids(teacher_records),
        "task_ids_failed": sorted_task_ids(teacher_failed_records),
        "warnings": warnings,
    }
    save_json(summary, output_dir / "stage2_dataset_summary.json")
    (output_dir / "stage2_dataset_summary.md").write_text(render_summary_md(summary), encoding="utf-8")
    return summary


def build_teacher_student(
    teacher_rows: list[dict[str, Any]],
    student_rows: list[dict[str, Any]],
    teacher_model: str,
    student_model: str,
    env: str,
    output_dir: Path,
    warnings: list[str],
    diagnosis_path: Path | None,
    action_diff_path: Path | None,
) -> dict[str, Any]:
    failure_labels_by_task = index_labels_by_task(diagnosis_path, "diagnosis_labels", warnings)
    action_diff_labels_by_task = index_labels_by_task(action_diff_path, "diff_labels", warnings)

    teacher_success_rows = [row for row in teacher_rows if is_success(row)]
    student_failures = [row for row in student_rows if not is_success(row)]

    teacher_records: list[dict[str, Any]] = []
    for idx, row in enumerate(teacher_success_rows):
        try:
            teacher_records.append(build_teacher_row(row, env, teacher_model))
        except Exception as exc:
            logger.warning(f"Skipping teacher row {idx}: {exc}")

    student_records: list[dict[str, Any]] = []
    for idx, row in enumerate(student_rows):
        try:
            task_id = str(row.get("task_id"))
            student_records.append(
                build_student_row(
                    row,
                    env,
                    student_model,
                    failure_labels_by_task.get(task_id, []),
                    action_diff_labels_by_task.get(task_id, []),
                )
            )
        except Exception as exc:
            logger.warning(f"Skipping student row {idx}: {exc}")

    teacher_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in teacher_records:
        teacher_by_task[str(row.get("task_id"))].append(row)

    student_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in student_records:
        student_by_task[str(row.get("task_id"))].append(row)

    pairs: list[dict[str, Any]] = []
    for task_id, teacher_candidates in teacher_by_task.items():
        student_candidates = student_by_task.get(task_id, [])
        if not teacher_candidates or not student_candidates:
            continue
        try:
            teacher = teacher_candidates[0]
            student = first_preferred_student(student_candidates)
            pairs.append(build_pair_row(teacher, student, env, teacher_model, student_model))
        except Exception as exc:
            logger.warning(f"Skipping pair for task {task_id}: {exc}")

    sft_candidates = teacher_sft_candidates(teacher_records)
    improvement_counter: Counter[str] = Counter()
    for pair in pairs:
        improvement_counter.update(str(target) for target in pair.get("improvement_targets", []))

    failure_label_counts: Counter[str] = Counter()
    action_diff_label_counts: Counter[str] = Counter()
    for row in student_records:
        failure_label_counts.update(str(label) for label in row.get("failure_labels", []))
        action_diff_label_counts.update(str(label) for label in row.get("action_diff_labels", []))

    summary = {
        "teacher_only": False,
        "num_teacher_trajectories": len(teacher_rows),
        "num_teacher_success": len(teacher_records),
        "num_student_trajectories": len(student_rows),
        "num_student_failures": len(student_failures),
        "num_pairs": len(pairs),
        "num_sft_candidates": len(sft_candidates),
        "teacher_avg_turns": avg_numeric(teacher_records, "num_turns"),
        "student_avg_turns": avg_numeric(student_records, "num_turns"),
        "teacher_avg_tool_calls": avg_numeric(teacher_records, "num_tool_calls"),
        "student_avg_tool_calls": avg_numeric(student_records, "num_tool_calls"),
        "improvement_target_counts": dict(sorted(improvement_counter.items())),
        "failure_label_counts": dict(sorted(failure_label_counts.items())),
        "action_diff_label_counts": dict(sorted(action_diff_label_counts.items())),
        "warnings": warnings,
    }

    save_jsonl(teacher_records, output_dir / "teacher_success_trajectories.jsonl")
    save_jsonl(student_records, output_dir / "student_failure_trajectories.jsonl")
    save_jsonl(pairs, output_dir / "teacher_student_pairs.jsonl")
    save_jsonl(sft_candidates, output_dir / "sft_messages.jsonl")
    save_json(summary, output_dir / "stage2_dataset_summary.json")
    (output_dir / "stage2_dataset_summary.md").write_text(render_summary_md(summary), encoding="utf-8")
    return summary


def main() -> int:
    args = parse_args()
    teacher_path = resolve_from_root(args.teacher_trajectories)
    student_path = resolve_from_root(args.student_trajectories)
    diagnosis_path = resolve_from_root(args.student_diagnosis)
    action_diff_path = resolve_from_root(args.student_action_diff)
    output_dir = ensure_dir(resolve_from_root(args.output_dir))

    warnings: list[str] = []
    teacher_model = infer_model(teacher_path, "gpt-4o")
    env = "airline"
    teacher_rows = load_rows(teacher_path)

    if args.teacher_only:
        summary = build_teacher_only(teacher_rows, teacher_model, env, output_dir, warnings)
        logger.info(f"Saved teacher-only dataset to {output_dir}")
        logger.info(f"Summary: {summary}")
        return 0

    if student_path is None:
        raise ValueError("--student-trajectories is required unless --teacher-only is set.")

    student_model = infer_model(student_path, "gpt-4o-mini")
    student_rows = load_rows(student_path)
    summary = build_teacher_student(
        teacher_rows=teacher_rows,
        student_rows=student_rows,
        teacher_model=teacher_model,
        student_model=student_model,
        env=env,
        output_dir=output_dir,
        warnings=warnings,
        diagnosis_path=diagnosis_path,
        action_diff_path=action_diff_path,
    )
    logger.info(f"Saved teacher/student dataset to {output_dir}")
    logger.info(f"Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
