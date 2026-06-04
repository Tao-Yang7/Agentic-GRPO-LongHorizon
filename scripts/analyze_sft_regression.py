from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.regression")

TARGET_LABELS = [
    "too_many_tool_calls",
    "repeated_write_action",
    "policy_violation",
    "over_execution",
    "partial_completion",
]


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def read_json(path: Path, warnings: list[str]) -> dict[str, Any]:
    if not path.exists():
        warnings.append(f"missing file: {path}")
        return {}
    try:
        data = load_json_or_jsonl(path)
        if isinstance(data, dict):
            return data
        warnings.append(f"unexpected format (not dict): {path}")
        return {}
    except Exception as exc:
        warnings.append(f"failed to read {path}: {exc}")
        return {}


def get_failure_label_counts(eval_dir: Path, warnings: list[str]) -> dict[str, int]:
    diagnosis_path = eval_dir / "failure_diagnosis.json"
    diagnosis = read_json(diagnosis_path, warnings)
    label_counts = diagnosis.get("summary", {}).get("label_counts", {})
    if not isinstance(label_counts, dict):
        return {}
    return {str(k): int(v) for k, v in label_counts.items() if isinstance(v, (int, float))}


def get_metrics(eval_dir: Path, warnings: list[str]) -> dict[str, float]:
    summary = read_json(eval_dir / "summary.json", warnings)
    return {
        "total_episodes": float(summary.get("total_episodes", 0)),
        "success_rate": float(summary.get("success_rate", 0.0)),
        "avg_turns": float(summary.get("avg_turns", 0.0)),
        "avg_tool_calls": float(summary.get("avg_tool_calls", 0.0)),
    }


def render_md(report: dict[str, Any]) -> str:
    base = report["base_metrics"]
    sft = report["sft_metrics"]
    delta = report["delta_metrics"]
    lines = [
        "# SFT Regression Analysis",
        "",
        "| metric | base | sft | delta |",
        "|---|---:|---:|---:|",
        f"| success_rate | {base['success_rate']:.4f} | {sft['success_rate']:.4f} | {delta['success_rate']:+.4f} |",
        f"| avg_turns | {base['avg_turns']:.2f} | {sft['avg_turns']:.2f} | {delta['avg_turns']:+.2f} |",
        f"| avg_tool_calls | {base['avg_tool_calls']:.2f} | {sft['avg_tool_calls']:.2f} | {delta['avg_tool_calls']:+.2f} |",
        "",
        "## Target Failure Labels",
        "",
        "| label | base | sft | delta |",
        "|---|---:|---:|---:|",
    ]
    for label in TARGET_LABELS:
        b = int(report["base_label_counts"].get(label, 0))
        s = int(report["sft_label_counts"].get(label, 0))
        lines.append(f"| {label} | {b} | {s} | {s - b:+d} |")
    lines.extend(["", "## Regression Labels", ""])
    for label in report["regression_labels"]:
        lines.append(f"- {label}")
    if report.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        for warning in report["warnings"]:
            lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze base-vs-sft regression trends from Stage 3.5 outputs.")
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--sft-dir", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    warnings: list[str] = []
    base_dir = resolve_from_root(args.base_dir)
    sft_dir = resolve_from_root(args.sft_dir)
    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)

    base_metrics = get_metrics(base_dir, warnings)
    sft_metrics = get_metrics(sft_dir, warnings)
    base_label_counts = get_failure_label_counts(base_dir, warnings)
    sft_label_counts = get_failure_label_counts(sft_dir, warnings)

    delta_metrics = {
        "success_rate": sft_metrics["success_rate"] - base_metrics["success_rate"],
        "avg_turns": sft_metrics["avg_turns"] - base_metrics["avg_turns"],
        "avg_tool_calls": sft_metrics["avg_tool_calls"] - base_metrics["avg_tool_calls"],
    }

    regression_labels: list[str] = []
    if delta_metrics["success_rate"] <= 0:
        regression_labels.append("no_success_gain")
    if delta_metrics["avg_turns"] > 0:
        regression_labels.append("longer_trajectory")
    if delta_metrics["avg_tool_calls"] > 0:
        regression_labels.append("more_tool_calls")
    if sft_label_counts.get("policy_violation", 0) > base_label_counts.get("policy_violation", 0):
        regression_labels.append("more_policy_violations")
    if sft_label_counts.get("repeated_write_action", 0) > base_label_counts.get("repeated_write_action", 0):
        regression_labels.append("more_repetition")
    if delta_metrics["avg_turns"] > 0 and delta_metrics["avg_tool_calls"] > 0 and sft_label_counts.get("too_many_tool_calls", 0) >= base_label_counts.get("too_many_tool_calls", 0):
        regression_labels.append("possible_tool_loop")

    report = {
        "base_dir": str(base_dir),
        "sft_dir": str(sft_dir),
        "base_metrics": base_metrics,
        "sft_metrics": sft_metrics,
        "delta_metrics": delta_metrics,
        "base_label_counts": {k: int(v) for k, v in base_label_counts.items()},
        "sft_label_counts": {k: int(v) for k, v in sft_label_counts.items()},
        "regression_labels": regression_labels,
        "warnings": warnings,
    }

    save_json(report, output_json)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_md(report), encoding="utf-8")
    logger.info(f"Saved regression analysis JSON to {output_json}")
    logger.info(f"Saved regression analysis markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
