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

logger = get_logger("stage3_5.compare")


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


def summarize(summary_path: Path) -> dict[str, Any]:
    summary = load_json_or_jsonl(summary_path)
    if not isinstance(summary, dict):
        raise ValueError(f"summary must be a JSON object: {summary_path}")
    out_dir = summary_path.parent
    run_meta = read_optional_json(out_dir / "run_meta.json")
    config = run_meta.get("config", {}) if isinstance(run_meta, dict) else {}

    failure_diagnosis = read_optional_json(out_dir / "failure_diagnosis.json")
    action_diff = read_optional_json(out_dir / "action_diff.json")
    diag_cases = failure_diagnosis.get("cases", []) if isinstance(failure_diagnosis, dict) else []
    diff_cases = action_diff.get("cases", []) if isinstance(action_diff, dict) else []

    return {
        "model": config.get("agent_model", out_dir.name),
        "output_dir": str(out_dir),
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
        "failure_label_counts": dict(sorted(label_counter_from_cases([c for c in diag_cases if isinstance(c, dict)], "diagnosis_labels").items())),
        "action_diff_label_counts": dict(sorted(label_counter_from_cases([c for c in diff_cases if isinstance(c, dict)], "diff_labels").items())),
    }


def delta(base: float | int, sft: float | int) -> float | int:
    return sft - base


def render_distribution_table(name: str, base: dict[str, int], sft: dict[str, int]) -> list[str]:
    labels = sorted(set(base) | set(sft))
    lines = [f"| {name} | base | sft | delta |", "|---|---|---|---|"]
    for label in labels:
        base_count = base.get(label, 0)
        sft_count = sft.get(label, 0)
        lines.append(f"| {label} | {base_count} | {sft_count} | {sft_count - base_count} |")
    if len(lines) == 2:
        lines.append("| none | 0 | 0 | 0 |")
    return lines


def generate_interpretation(base_run: dict[str, Any], sft_run: dict[str, Any]) -> list[str]:
    base_metrics = base_run["metrics"]
    sft_metrics = sft_run["metrics"]
    out: list[str] = []
    if sft_metrics["success_rate"] > base_metrics["success_rate"]:
        out.append("- SFT adapter improves success rate over the base Qwen model.")
    if sft_metrics["avg_tool_calls"] < base_metrics["avg_tool_calls"]:
        out.append("- SFT adapter uses fewer tool calls on average, suggesting more efficient planning.")
    if sft_metrics["success_rate"] <= base_metrics["success_rate"] and sft_run["failure_label_counts"] != base_run["failure_label_counts"]:
        out.append("- Overall success did not improve, but the failure label mix changed, which suggests partial behavioral improvement without consistent final success.")
    if sft_metrics["success_rate"] < base_metrics["success_rate"]:
        out.append("- SFT adapter underperforms the base model. This can happen when teacher data is still small, overfit, or tool-calling format alignment is weak.")
    if not out:
        out.append("- Base and SFT runs are very close on these metrics; more data or more targeted evaluation may be needed.")
    return out


def render_markdown(base_run: dict[str, Any], sft_run: dict[str, Any]) -> str:
    base_metrics = base_run["metrics"]
    sft_metrics = sft_run["metrics"]
    lines = [
        "# Stage 3.5 Base vs SFT Adapter Evaluation",
        "",
        "## Compared Runs",
        "",
        "| run | model | output_dir | total | success | success_rate |",
        "|---|---|---|---|---|---|",
        f"| base | {base_run['model']} | {base_run['output_dir']} | {base_metrics['total_episodes']} | {base_metrics['success_count']} | {base_metrics['success_rate']:.4f} |",
        f"| sft | {sft_run['model']} | {sft_run['output_dir']} | {sft_metrics['total_episodes']} | {sft_metrics['success_count']} | {sft_metrics['success_rate']:.4f} |",
        "",
        "## Metric Comparison",
        "",
        "| metric | base | sft | delta |",
        "|---|---|---|---|",
    ]
    for key in ["total_episodes", "success_count", "failed_count", "success_rate", "pass_at_1", "avg_reward", "avg_turns", "avg_tool_calls"]:
        lines.append(f"| {key} | {base_metrics[key]} | {sft_metrics[key]} | {delta(base_metrics[key], sft_metrics[key])} |")
    lines.extend(["", "## Failure Label Comparison", ""])
    lines.extend(render_distribution_table("label", base_run["failure_label_counts"], sft_run["failure_label_counts"]))
    lines.extend(["", "## Action Diff Comparison", ""])
    lines.extend(render_distribution_table("diff_label", base_run["action_diff_label_counts"], sft_run["action_diff_label_counts"]))
    lines.extend(["", "## Interpretation", ""])
    lines.extend(generate_interpretation(base_run, sft_run))
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare Stage 3.5 base vs SFT eval outputs.")
    parser.add_argument("--base-summary", type=Path, required=True, help="Base run summary.json path.")
    parser.add_argument("--sft-summary", type=Path, required=True, help="SFT run summary.json path.")
    parser.add_argument("--output-json", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--output-md", type=Path, required=True, help="Output markdown path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    base_run = summarize(resolve_from_root(args.base_summary))
    sft_run = summarize(resolve_from_root(args.sft_summary))
    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)
    ensure_dir(output_json.parent)
    ensure_dir(output_md.parent)

    result = {
        "base": base_run,
        "sft": sft_run,
        "interpretation": generate_interpretation(base_run, sft_run),
    }
    save_json(result, output_json)
    output_md.write_text(render_markdown(base_run, sft_run), encoding="utf-8")
    logger.info(f"Saved Stage 3.5 comparison JSON to {output_json}")
    logger.info(f"Saved Stage 3.5 comparison markdown to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
