from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import extract_tool_calls, extract_write_actions
from agentic_grpo_lh.auditor.policy_auditor import audit_episode_policy
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.diagnose")


def resolve_from_root(path_value: str | Path | None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def short_action(action: dict[str, Any]) -> dict[str, Any]:
    return {
        "turn_idx": action.get("turn_idx"),
        "tool_name": action.get("tool_name"),
        "arguments": action.get("arguments"),
    }


def load_manual_labels(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None:
        return {}
    if not path.exists():
        raise FileNotFoundError(f"Manual labels file not found: {path}")
    data = load_json_or_jsonl(path)
    if not isinstance(data, dict):
        raise ValueError(f"Manual labels must be a JSON object: {path}")
    return data


def text_blob(row: dict[str, Any]) -> str:
    messages = row.get("messages") or row.get("traj") or row.get("trajectory") or []
    chunks: list[str] = [str(row.get("final_response") or "")]
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            if str(message.get("role", "")).lower() == "system":
                continue
            chunks.append(str(message.get("content") or ""))
    return "\n".join(chunks).lower()


def diagnose_episode(row: dict[str, Any], manual_labels: dict[str, dict[str, Any]]) -> dict[str, Any]:
    labels: set[str] = set()
    notes: list[str] = []
    tool_calls = extract_tool_calls(row)
    write_actions = extract_write_actions(row)
    policy = audit_episode_policy(row)
    policy_summary = policy.get("summary", {})

    if policy_summary.get("has_write_before_confirmation"):
        labels.add("policy_violation")
        notes.append("Write action was called before explicit user confirmation.")
    if policy_summary.get("has_repeated_write_action"):
        labels.update({"repeated_write_action", "wrong_tool_sequence"})
        notes.append("A write action was repeated with identical arguments.")
    if row.get("num_tool_calls") == 0 and row.get("success") is False:
        labels.add("premature_final_response")
        notes.append("Episode failed without tool calls.")
    if isinstance(row.get("num_tool_calls"), int) and row["num_tool_calls"] > 15:
        labels.add("too_many_tool_calls")
        notes.append(f"Episode used {row['num_tool_calls']} tool calls.")
    if not write_actions and row.get("reward") == 0:
        labels.add("partial_completion" if tool_calls else "premature_final_response")
        notes.append("No write action was completed in a failed episode.")

    blob = text_blob(row)
    if any(term in blob for term in ("error:", "invalid", "exception", "schema", "does not add up")):
        labels.add("invalid_tool_call")
        notes.append("Trajectory contains error-like tool observations.")

    task_id = str(row.get("task_id"))
    manual = manual_labels.get(task_id, {})
    if manual:
        labels.update(str(label) for label in manual.get("labels", []))
        if manual.get("notes"):
            notes.append(str(manual["notes"]))

    if write_actions and row.get("reward") == 0 and not labels:
        labels.add("unknown")
        notes.append("Write actions occurred but no rule identified a specific cause.")
    if not labels:
        labels.add("unknown")

    return {
        "task_id": row.get("task_id"),
        "trial_id": row.get("trial_id"),
        "reward": row.get("reward"),
        "success": row.get("success"),
        "num_turns": row.get("num_turns"),
        "num_tool_calls": row.get("num_tool_calls"),
        "final_response": row.get("final_response"),
        "tool_sequence": [short_action(action) for action in tool_calls],
        "write_action_sequence": [short_action(action) for action in write_actions],
        "diagnosis_labels": sorted(labels),
        "diagnosis_notes": " ".join(notes),
        "policy_violations": policy.get("violations", []),
    }


def write_csv(rows: list[dict[str, Any]], path: Path) -> None:
    ensure_dir(path.parent)
    fieldnames = [
        "task_id",
        "trial_id",
        "reward",
        "success",
        "num_turns",
        "num_tool_calls",
        "final_response",
        "tool_sequence",
        "write_action_sequence",
        "diagnosis_labels",
        "diagnosis_notes",
        "policy_violations",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            csv_row = dict(row)
            csv_row["diagnosis_labels"] = ";".join(row.get("diagnosis_labels", []))
            csv_row["tool_sequence"] = "; ".join(action.get("tool_name", "") for action in row.get("tool_sequence", []))
            csv_row["write_action_sequence"] = "; ".join(action.get("tool_name", "") for action in row.get("write_action_sequence", []))
            csv_row["policy_violations"] = "; ".join(v.get("type", "") for v in row.get("policy_violations", []))
            writer.writerow(csv_row)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Diagnose failed Stage 1 episodes.")
    parser.add_argument("--input", type=Path, required=True, help="Path to failed_cases.jsonl.")
    parser.add_argument("--output-json", type=Path, required=True, help="Path to write JSON diagnosis.")
    parser.add_argument("--output-csv", type=Path, required=True, help="Path to write CSV diagnosis.")
    parser.add_argument("--manual-labels", type=Path, default=None, help="Optional manual labels JSON.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_from_root(args.input)
    output_json = resolve_from_root(args.output_json)
    output_csv = resolve_from_root(args.output_csv)
    manual_labels = load_manual_labels(resolve_from_root(args.manual_labels))

    rows = load_json_or_jsonl(input_path)
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSONL/list input at {input_path}")

    cases: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            logger.warning(f"Skipping non-dict row {idx} in {input_path}")
            continue
        try:
            cases.append(diagnose_episode(row, manual_labels))
        except Exception as exc:
            logger.warning(f"Skipping failed case {idx}: {exc}")

    label_counts: Counter[str] = Counter()
    policy_violation_count = 0
    repeated_write_action_count = 0
    for case in cases:
        label_counts.update(case.get("diagnosis_labels", []))
        violation_types = {v.get("type") for v in case.get("policy_violations", [])}
        if "write_before_confirmation" in violation_types:
            policy_violation_count += 1
        if "repeated_write_action" in violation_types:
            repeated_write_action_count += 1

    turns = [case["num_turns"] for case in cases if isinstance(case.get("num_turns"), int)]
    tool_calls = [case["num_tool_calls"] for case in cases if isinstance(case.get("num_tool_calls"), int)]
    summary = {
        "total_failed_cases": len(cases),
        "label_counts": dict(sorted(label_counts.items())),
        "avg_turns": mean(turns) if turns else 0.0,
        "avg_tool_calls": mean(tool_calls) if tool_calls else 0.0,
        "policy_violation_count": policy_violation_count,
        "repeated_write_action_count": repeated_write_action_count,
    }

    save_json({"cases": cases, "summary": summary}, output_json)
    write_csv(cases, output_csv)
    logger.info(f"Saved failure diagnosis JSON to {output_json}")
    logger.info(f"Saved failure diagnosis CSV to {output_csv}")
    logger.info(f"Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
