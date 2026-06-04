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

from agentic_grpo_lh.auditor.action_extractor import extract_write_actions
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.action_diff")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def payment_map(arguments: dict[str, Any]) -> dict[str, float]:
    payments = arguments.get("payment_methods") or arguments.get("payment") or {}
    if isinstance(payments, dict):
        return {str(k): float(v) for k, v in payments.items() if isinstance(v, (int, float))}
    if isinstance(payments, list):
        out: dict[str, float] = {}
        for payment in payments:
            if isinstance(payment, dict) and payment.get("payment_id") and isinstance(payment.get("amount"), (int, float)):
                out[str(payment["payment_id"])] = float(payment["amount"])
        return out
    return {}


def argument_mismatches(expected: dict[str, Any], actual: dict[str, Any]) -> list[str]:
    notes: list[str] = []
    exp_args = expected.get("arguments", {})
    act_args = actual.get("arguments", {})
    if not isinstance(exp_args, dict) or not isinstance(act_args, dict):
        return notes

    for key in ("reservation_id", "total_baggages", "nonfree_baggages"):
        if key in exp_args and exp_args.get(key) != act_args.get(key):
            notes.append(f"{key}: expected {exp_args.get(key)}, actual {act_args.get(key)}")

    if "payment" in exp_args:
        actual_payment = payment_map(act_args)
        for payment_id, amount in exp_args["payment"].items():
            if actual_payment.get(payment_id) != float(amount):
                notes.append(f"payment {payment_id}: expected {amount}, actual {actual_payment.get(payment_id)}")
    return notes


def compare_case(row: dict[str, Any], expected_cfg: dict[str, Any]) -> dict[str, Any]:
    task_id = str(row.get("task_id"))
    actual = extract_write_actions(row)
    expected_actions = expected_cfg.get("expected_actions", [])
    labels: set[str] = set()
    notes: list[str] = []

    expected_names = [action.get("tool_name") for action in expected_actions if isinstance(action, dict)]
    actual_names = [action.get("tool_name") for action in actual]

    for expected in expected_actions:
        if not isinstance(expected, dict):
            continue
        tool_name = expected.get("tool_name")
        matches = [action for action in actual if action.get("tool_name") == tool_name]
        if not matches:
            labels.add("missing_expected_action")
            notes.append(f"Missing expected action {tool_name}.")
            continue

        exp_args = expected.get("arguments", {})
        if isinstance(exp_args, dict) and isinstance(exp_args.get("expected_count"), int):
            if len(matches) < exp_args["expected_count"]:
                labels.add("partial_completion")
                notes.append(f"{tool_name}: expected {exp_args['expected_count']} calls, actual {len(matches)}.")
            continue

        mismatch_notes = argument_mismatches(expected, matches[-1])
        if mismatch_notes:
            labels.add("argument_mismatch")
            notes.extend(mismatch_notes)

    for name in actual_names:
        if name not in expected_names:
            labels.add("extra_write_action")
            notes.append(f"Unexpected write action {name}.")

    return {
        "task_id": row.get("task_id"),
        "expected_actions": expected_actions,
        "actual_write_actions": [
            {
                "turn_idx": action.get("turn_idx"),
                "tool_name": action.get("tool_name"),
                "arguments": action.get("arguments"),
            }
            for action in actual
        ],
        "diff_labels": sorted(labels),
        "diff_notes": notes,
        "manual_notes": expected_cfg.get("notes"),
        "expected_output": expected_cfg.get("expected_output"),
    }


def render_md(cases: list[dict[str, Any]]) -> str:
    lines = ["# Expected vs Actual Action Diff", ""]
    for case in cases:
        lines.extend(
            [
                f"## Task {case.get('task_id')}",
                "",
                f"- diff_labels: `{', '.join(case.get('diff_labels', [])) or 'none'}`",
                f"- notes: {case.get('manual_notes') or ''}",
                "",
                "### Expected",
                "",
                "```json",
                json.dumps(case.get("expected_actions"), ensure_ascii=False, indent=2),
                "```",
                "",
                "### Actual Write Actions",
                "",
                "```json",
                json.dumps(case.get("actual_write_actions"), ensure_ascii=False, indent=2),
                "```",
                "",
                "### Diff Notes",
                "",
            ]
        )
        for note in case.get("diff_notes", []):
            lines.append(f"- {note}")
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare expected and actual write actions.")
    parser.add_argument("--input", type=Path, required=True, help="Path to failed_cases.jsonl.")
    parser.add_argument("--manual-expected", type=Path, required=True, help="Manual expected actions JSON.")
    parser.add_argument("--output-json", type=Path, required=True, help="Path to action diff JSON.")
    parser.add_argument("--output-md", type=Path, required=True, help="Path to action diff markdown.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = load_json_or_jsonl(resolve_from_root(args.input))
    expected = load_json_or_jsonl(resolve_from_root(args.manual_expected))
    if not isinstance(rows, list):
        raise ValueError("Input must be JSONL/list")
    if not isinstance(expected, dict):
        raise ValueError("Manual expected actions must be a JSON object")

    cases: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            logger.warning(f"Skipping non-dict row {idx}")
            continue
        try:
            cases.append(compare_case(row, expected.get(str(row.get("task_id")), {})))
        except Exception as exc:
            logger.warning(f"Skipping row {idx}: {exc}")

    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)
    save_json({"cases": cases}, output_json)
    ensure_dir(output_md.parent)
    output_md.write_text(render_md(cases), encoding="utf-8")
    logger.info(f"Saved action diff JSON to {output_json}")
    logger.info(f"Saved action diff markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
