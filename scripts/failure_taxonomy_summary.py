from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.taxonomy")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def main_labels(labels: list[str]) -> list[str]:
    priority = [
        "baggage_rule_error",
        "payment_miscalculation",
        "over_execution",
        "wrong_date_context",
        "multi_reservation_planning_failure",
        "policy_violation",
        "wrong_tool_argument",
        "partial_completion",
    ]
    selected = [label for label in priority if label in labels]
    return selected[:4] or labels[:4]


def render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 1.5 Failure Taxonomy Summary",
        "",
        "## Overall Findings",
        "",
        "- Baseline environment and tool-calling loop are working.",
        "- Failures are mainly caused by tool argument precision, domain rule execution, task boundary control, and long-horizon multi-step planning.",
        "",
        "## Label Distribution",
        "",
        "| label | count |",
        "|---|---|",
    ]
    for label, count in summary["label_distribution"].items():
        lines.append(f"| {label} | {count} |")

    lines.extend(["", "## Per-task Diagnosis", ""])
    for task_id, task in summary["per_task"].items():
        lines.extend(
            [
                f"### Task {task_id}",
                "",
                f"- main labels: {', '.join(task.get('main_labels', []))}",
                f"- expected: {task.get('expected')}",
                f"- actual: {task.get('actual')}",
                f"- key issue: {task.get('key_issue')}",
                "",
            ]
        )

    lines.extend(
        [
            "## Implications for Next Stages",
            "",
            "- Stage 2 SFT data should include repaired trajectories for baggage/payment calculation, action boundary control, and multi-reservation planning.",
            "- Stage 3 PRM-Lite can reward correct write-action arguments, user confirmation before write tools, and multi-item coverage.",
            "",
        ]
    )
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Stage 1.5 failure taxonomy.")
    parser.add_argument("--diagnosis", type=Path, required=True, help="failure_diagnosis.json path.")
    parser.add_argument("--action-diff", type=Path, required=True, help="action_diff.json path.")
    parser.add_argument("--output-json", type=Path, required=True, help="Output summary JSON.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output summary markdown.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    diagnosis = load_json_or_jsonl(resolve_from_root(args.diagnosis))
    action_diff = load_json_or_jsonl(resolve_from_root(args.action_diff))
    cases = diagnosis.get("cases", []) if isinstance(diagnosis, dict) else []
    diffs = action_diff.get("cases", []) if isinstance(action_diff, dict) else []
    diff_by_task = {str(case.get("task_id")): case for case in diffs if isinstance(case, dict)}

    label_counts: Counter[str] = Counter()
    per_task: dict[str, Any] = {}
    for case in cases:
        if not isinstance(case, dict):
            continue
        task_id = str(case.get("task_id"))
        labels = [str(label) for label in case.get("diagnosis_labels", [])]
        label_counts.update(labels)
        diff = diff_by_task.get(task_id, {})
        diff_labels = [str(label) for label in diff.get("diff_labels", [])]
        label_counts.update(diff_labels)
        all_labels = labels + diff_labels
        per_task[task_id] = {
            "main_labels": main_labels(all_labels),
            "expected": diff.get("expected_actions"),
            "actual": diff.get("actual_write_actions"),
            "key_issue": (case.get("diagnosis_notes") or " ".join(diff.get("diff_notes", [])))[:1000],
        }

    summary = {
        "overall_findings": [
            "Baseline environment and tool-calling loop are working.",
            "Failures are mainly caused by tool argument precision, domain rule execution, task boundary control, and long-horizon multi-step planning.",
        ],
        "label_distribution": dict(sorted(label_counts.items())),
        "per_task": per_task,
        "implications": [
            "Stage 2 SFT data should include repaired trajectories for baggage/payment calculation, action boundary control, and multi-reservation planning.",
            "Stage 3 PRM-Lite can reward correct write-action arguments, user confirmation before write tools, and multi-item coverage.",
        ],
    }

    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)
    save_json(summary, output_json)
    ensure_dir(output_md.parent)
    output_md.write_text(render_md(summary), encoding="utf-8")
    logger.info(f"Saved taxonomy summary JSON to {output_json}")
    logger.info(f"Saved taxonomy summary markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
