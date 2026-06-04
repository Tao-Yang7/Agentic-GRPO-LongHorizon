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

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1_6.compare")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def read_optional_json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return load_json_or_jsonl(path)
    except Exception:
        return None


def label_counter_from_cases(cases: list[dict[str, Any]], field: str) -> Counter[str]:
    counter: Counter[str] = Counter()
    for case in cases:
        values = case.get(field, [])
        if isinstance(values, list):
            counter.update(str(v) for v in values)
    return counter


def summarize_run(summary_path: Path) -> dict[str, Any]:
    summary = load_json_or_jsonl(summary_path)
    if not isinstance(summary, dict):
        raise ValueError(f"summary must be a JSON object: {summary_path}")

    out_dir = summary_path.parent
    run_meta = read_optional_json(out_dir / "run_meta.json")
    config = run_meta.get("config", {}) if isinstance(run_meta, dict) else {}

    failure_diagnosis = read_optional_json(out_dir / "failure_diagnosis.json")
    action_diff = read_optional_json(out_dir / "action_diff.json")

    diagnosis_cases = failure_diagnosis.get("cases", []) if isinstance(failure_diagnosis, dict) else []
    diff_cases = action_diff.get("cases", []) if isinstance(action_diff, dict) else []

    diag_counts = label_counter_from_cases(
        [case for case in diagnosis_cases if isinstance(case, dict)],
        "diagnosis_labels",
    )
    diff_counts = label_counter_from_cases(
        [case for case in diff_cases if isinstance(case, dict)],
        "diff_labels",
    )

    run_name = out_dir.name
    return {
        "run": run_name,
        "summary_path": str(summary_path),
        "output_dir": str(out_dir),
        "agent_model": config.get("agent_model", "unknown"),
        "user_model": config.get("user_model", "unknown"),
        "env": config.get("env", "unknown"),
        "task_ids": config.get("task_ids", []),
        "num_trials": config.get("num_trials", None),
        "metrics": {
            "total_episodes": summary.get("total_episodes", 0),
            "success_count": summary.get("success_count", 0),
            "failed_count": summary.get("failed_count", 0),
            "success_rate": summary.get("success_rate", 0.0),
            "pass_at_1": summary.get("pass_at_1", 0.0),
            "avg_reward": summary.get("avg_reward", 0.0),
            "avg_turns": summary.get("avg_turns", 0.0),
            "avg_tool_calls": summary.get("avg_tool_calls", 0.0),
        },
        "failure_label_counts": dict(sorted(diag_counts.items())),
        "action_diff_label_counts": dict(sorted(diff_counts.items())),
    }


def metric_table_markdown(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| run | total | success | success_rate | avg_reward | avg_turns | avg_tool_calls |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in runs:
        m = run["metrics"]
        lines.append(
            f"| {run['run']} | {m['total_episodes']} | {m['success_count']} | "
            f"{m['success_rate']:.4f} | {m['avg_reward']:.4f} | {m['avg_turns']:.2f} | {m['avg_tool_calls']:.2f} |"
        )
    return lines


def compared_settings_markdown(runs: list[dict[str, Any]]) -> list[str]:
    lines = [
        "| run | agent_model | user_model | task_ids | num_trials |",
        "|---|---|---|---|---|",
    ]
    for run in runs:
        lines.append(
            f"| {run['run']} | {run['agent_model']} | {run['user_model']} | "
            f"{run['task_ids']} | {run['num_trials']} |"
        )
    return lines


def distribution_table_markdown(label: str, runs: list[dict[str, Any]], key: str) -> list[str]:
    run_names = [run["run"] for run in runs]
    all_labels: set[str] = set()
    for run in runs:
        all_labels.update(run.get(key, {}).keys())

    header = "| " + label + " | " + " | ".join(run_names) + " |"
    divider = "|" + "---|" * (len(run_names) + 1)
    lines = [header, divider]
    for name in sorted(all_labels):
        counts = [str(run.get(key, {}).get(name, 0)) for run in runs]
        lines.append("| " + name + " | " + " | ".join(counts) + " |")
    return lines


def generate_interpretation(runs: list[dict[str, Any]]) -> list[str]:
    if len(runs) < 2:
        return ["- Need at least two runs to generate comparison interpretation."]

    mini = next((r for r in runs if r["agent_model"] == "gpt-4o-mini"), None)
    full = next((r for r in runs if r["agent_model"] == "gpt-4o"), None)
    if mini is None or full is None:
        return ["- Compared runs do not include both gpt-4o-mini and gpt-4o."]

    out: list[str] = []
    mini_sr = float(mini["metrics"]["success_rate"])
    full_sr = float(full["metrics"]["success_rate"])
    mini_tc = float(mini["metrics"]["avg_tool_calls"])
    full_tc = float(full["metrics"]["avg_tool_calls"])

    if full_sr > mini_sr:
        out.append("- gpt-4o has a higher success rate than gpt-4o-mini, so part of the failure likely comes from small-model capability limits.")
    if full_sr <= mini_sr:
        out.append("- gpt-4o does not clearly outperform gpt-4o-mini on success rate, suggesting process and protocol issues are still strong bottlenecks.")
    if full_sr < 0.2 and mini_sr < 0.2:
        out.append("- Both models remain low on success rate, so tau-bench airline still needs stronger policy/process support (prompting, PRM-Lite, repaired trajectories, and GRPO later).")
    if full_sr > mini_sr and full_tc < mini_tc:
        out.append("- gpt-4o uses fewer tool calls while succeeding more, which suggests better planning and action boundary control.")
    if full.get("failure_label_counts", {}).get("policy_violation", 0) > 0:
        out.append("- gpt-4o still shows policy violations, so explicit policy auditing and PRM-Lite signals remain necessary.")
    return out


def render_markdown(runs: list[dict[str, Any]]) -> str:
    lines = ["# Stage 1.6 Model Comparison", "", "## Compared Settings", ""]
    lines.extend(compared_settings_markdown(runs))
    lines.extend(["", "## Metric Comparison", ""])
    lines.extend(metric_table_markdown(runs))
    lines.extend(["", "## Failure Label Comparison", ""])
    lines.extend(distribution_table_markdown("label", runs, "failure_label_counts"))
    lines.extend(["", "## Action Diff Comparison", ""])
    lines.extend(distribution_table_markdown("diff_label", runs, "action_diff_label_counts"))
    lines.extend(["", "## Interpretation", ""])
    lines.extend(generate_interpretation(runs))
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare multiple Stage 1 summary outputs.")
    parser.add_argument("--summary-files", type=Path, nargs="+", required=True, help="List of summary.json files.")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output markdown path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    runs: list[dict[str, Any]] = []
    for summary_file in args.summary_files:
        path = resolve_from_root(summary_file)
        try:
            runs.append(summarize_run(path))
        except Exception as exc:
            logger.warning(f"Skipping summary {path}: {exc}")

    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)
    ensure_dir(output_json.parent)
    ensure_dir(output_md.parent)

    result = {
        "runs": runs,
        "interpretation": generate_interpretation(runs),
    }
    save_json(result, output_json)
    output_md.write_text(render_markdown(runs), encoding="utf-8")
    logger.info(f"Saved model comparison JSON to {output_json}")
    logger.info(f"Saved model comparison markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
