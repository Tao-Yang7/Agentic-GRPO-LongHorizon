from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.summarize_splits")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def to_float(v: Any, default: float = 0.0) -> float:
    try:
        return float(v)
    except Exception:
        return default


def to_int(v: Any, default: int = 0) -> int:
    try:
        return int(v)
    except Exception:
        return default


def get_label_counts(section: dict[str, Any], key: str) -> dict[str, int]:
    value = section.get(key, {})
    if not isinstance(value, dict):
        return {}
    parsed: dict[str, int] = {}
    for k, v in value.items():
        parsed[str(k)] = to_int(v, 0)
    return parsed


def compute_split_metrics(split_name: str, report: dict[str, Any]) -> dict[str, Any]:
    base = report.get("base", {})
    sft = report.get("sft", {})
    base_metrics = base.get("metrics", {}) if isinstance(base, dict) else {}
    sft_metrics = sft.get("metrics", {}) if isinstance(sft, dict) else {}

    base_success_rate = to_float(base_metrics.get("success_rate", 0.0))
    sft_success_rate = to_float(sft_metrics.get("success_rate", 0.0))
    base_turns = to_float(base_metrics.get("avg_turns", 0.0))
    sft_turns = to_float(sft_metrics.get("avg_turns", 0.0))
    base_tool_calls = to_float(base_metrics.get("avg_tool_calls", 0.0))
    sft_tool_calls = to_float(sft_metrics.get("avg_tool_calls", 0.0))

    return {
        "split": split_name,
        "base": {
            "total_episodes": to_int(base_metrics.get("total_episodes", 0)),
            "success_rate": base_success_rate,
            "avg_turns": base_turns,
            "avg_tool_calls": base_tool_calls,
        },
        "sft": {
            "total_episodes": to_int(sft_metrics.get("total_episodes", 0)),
            "success_rate": sft_success_rate,
            "avg_turns": sft_turns,
            "avg_tool_calls": sft_tool_calls,
        },
        "delta": {
            "success_rate": sft_success_rate - base_success_rate,
            "avg_turns": sft_turns - base_turns,
            "avg_tool_calls": sft_tool_calls - base_tool_calls,
        },
        "reward": {
            "base_avg_reward": to_float(base_metrics.get("avg_reward", 0.0)),
            "sft_avg_reward": to_float(sft_metrics.get("avg_reward", 0.0)),
            "delta_avg_reward": to_float(sft_metrics.get("avg_reward", 0.0))
            - to_float(base_metrics.get("avg_reward", 0.0)),
        },
        "base_failure_label_counts": get_label_counts(base, "failure_label_counts"),
        "sft_failure_label_counts": get_label_counts(sft, "failure_label_counts"),
    }


def summarize_interpretation(rows: list[dict[str, Any]]) -> list[str]:
    rows_by_split = {row["split"]: row for row in rows}
    seen = rows_by_split.get("seen")
    heldout = rows_by_split.get("heldout")
    notes: list[str] = []

    if seen and heldout:
        seen_delta = to_float(seen["delta"]["success_rate"])
        heldout_delta = to_float(heldout["delta"]["success_rate"])
        if seen_delta > 0 and heldout_delta <= 0:
            notes.append(
                "Seen split improved while heldout did not; adapter likely learned teacher-seen patterns with limited generalization."
            )
        elif seen_delta <= 0:
            notes.append(
                "Seen split did not improve; current 10-sample teacher SFT data and/or training setup appears insufficient."
            )
        if heldout_delta > 0:
            notes.append(
                "Heldout split improved; adapter shows some generalization beyond teacher-success tasks."
            )

    # over-execution/tool-loop hint
    for row in rows:
        if to_float(row["delta"]["avg_turns"]) > 0 and to_float(row["delta"]["avg_tool_calls"]) > 0:
            notes.append(
                f"{row['split']} split shows higher turns and tool calls under adapter, indicating potential over-execution or tool-loop behavior."
            )

    if not notes:
        notes.append("No clear improvement signal detected yet; gather larger split runs and re-check failure taxonomy deltas.")
    return notes


def render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Split-Level Summary",
        "",
        "## Metrics",
        "",
        "| split | base total | sft total | base success_rate | sft success_rate | delta_success_rate | base avg_reward | sft avg_reward | delta_avg_reward | base avg_turns | sft avg_turns | delta_avg_turns | base avg_tool_calls | sft avg_tool_calls | delta_avg_tool_calls |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary.get("splits", []):
        lines.append(
            f"| {row['split']} | {row['base']['total_episodes']} | {row['sft']['total_episodes']} | "
            f"{row['base']['success_rate']:.4f} | {row['sft']['success_rate']:.4f} | {row['delta']['success_rate']:+.4f} | "
            f"{row['reward']['base_avg_reward']:.4f} | {row['reward']['sft_avg_reward']:.4f} | {row['reward']['delta_avg_reward']:+.4f} | "
            f"{row['base']['avg_turns']:.2f} | {row['sft']['avg_turns']:.2f} | {row['delta']['avg_turns']:+.2f} | "
            f"{row['base']['avg_tool_calls']:.2f} | {row['sft']['avg_tool_calls']:.2f} | {row['delta']['avg_tool_calls']:+.2f} |"
        )
    lines.extend(["", "## Failure Labels", ""])
    for row in summary.get("splits", []):
        lines.append(f"### {row['split']}")
        lines.append("")
        lines.append("| label | base | sft | delta |")
        lines.append("|---|---:|---:|---:|")
        keys = sorted(
            set(row.get("base_failure_label_counts", {}).keys())
            | set(row.get("sft_failure_label_counts", {}).keys())
        )
        if not keys:
            lines.append("| (none) | 0 | 0 | 0 |")
        for key in keys:
            b = int(row.get("base_failure_label_counts", {}).get(key, 0))
            s = int(row.get("sft_failure_label_counts", {}).get(key, 0))
            lines.append(f"| {key} | {b} | {s} | {s - b:+d} |")
        lines.append("")
    if summary.get("warnings"):
        lines.extend(["## Warnings", ""])
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
        lines.append("")
    lines.extend(["", "## Interpretation", ""])
    for note in summary.get("interpretation", []):
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Stage 3.5 sanity/seen/heldout comparison reports.")
    parser.add_argument("--sanity", type=Path, required=True)
    parser.add_argument("--seen", type=Path, required=True)
    parser.add_argument("--heldout", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    sanity_path = resolve_from_root(args.sanity)
    seen_path = resolve_from_root(args.seen)
    heldout_path = resolve_from_root(args.heldout)
    output_json = resolve_from_root(args.output_json)
    output_md = resolve_from_root(args.output_md)

    reports: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    for name, path in {
        "sanity": sanity_path,
        "seen": seen_path,
        "heldout": heldout_path,
    }.items():
        if not path.exists():
            warnings.append(f"{name} comparison file not found: {path}")
            reports[name] = {}
            continue
        try:
            loaded = load_json_or_jsonl(path)
            reports[name] = loaded if isinstance(loaded, dict) else {}
        except Exception as exc:
            warnings.append(f"failed to load {name} comparison file {path}: {exc}")
            reports[name] = {}

    rows = [compute_split_metrics(name, report) for name, report in reports.items()]
    summary = {
        "sources": {
            "sanity": str(sanity_path),
            "seen": str(seen_path),
            "heldout": str(heldout_path),
        },
        "splits": rows,
        "interpretation": summarize_interpretation(rows),
        "warnings": warnings,
    }

    save_json(summary, output_json)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_md(summary), encoding="utf-8")
    logger.info(f"Saved split-level JSON summary to {output_json}")
    logger.info(f"Saved split-level markdown summary to {output_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
