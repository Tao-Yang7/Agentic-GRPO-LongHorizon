from __future__ import annotations

import argparse
import json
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
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.teacher_quality")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def is_success(row: dict[str, Any]) -> bool:
    if isinstance(row.get("success"), bool):
        return row["success"]
    reward = row.get("reward")
    return reward == 1 or reward == 1.0


def normalized_messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    messages = row.get("messages") or row.get("traj") or row.get("trajectory") or []
    return messages if isinstance(messages, list) else []


def stable_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    except Exception:
        return str(value)


def count_repeated_actions(actions: list[dict[str, Any]]) -> int:
    key_counts: Counter[str] = Counter()
    for action in actions:
        key = f"{action.get('tool_name')}::{stable_json(action.get('arguments'))}"
        key_counts[key] += 1
    return sum(max(0, count - 1) for count in key_counts.values())


def infer_num_turns(row: dict[str, Any], messages: list[dict[str, Any]]) -> int:
    value = row.get("num_turns")
    if isinstance(value, int):
        return value
    return len(messages)


def infer_num_tool_calls(row: dict[str, Any], tool_calls: list[dict[str, Any]]) -> int:
    value = row.get("num_tool_calls")
    if isinstance(value, int):
        return value
    return len(tool_calls)


def final_response_text(row: dict[str, Any], messages: list[dict[str, Any]]) -> str:
    value = row.get("final_response")
    if isinstance(value, str):
        return value
    for message in reversed(messages):
        if not isinstance(message, dict):
            continue
        if str(message.get("role", "")).lower() == "assistant":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if content is None:
                continue
            return str(content)
    return ""


def percentile(values: list[int], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    rank = (len(ordered) - 1) * p
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def over_execution_hint(final_response: str, num_turns: int, num_tool_calls: int, p75_turns: float, p75_tools: float) -> bool:
    text = final_response.lower()
    phrase_hit = any(
        phrase in text
        for phrase in (
            "anything else",
            "i also",
            "in addition",
            "additionally",
            "let me also",
            "i can also",
        )
    )
    return phrase_hit or num_turns > p75_turns or num_tool_calls > p75_tools


def infer_task_type(tool_names: list[str], write_names: list[str]) -> str:
    names = set(tool_names) | set(write_names)
    if "book_reservation" in names:
        return "book"
    if "cancel_reservation" in names:
        return "cancel"
    if "update_reservation_flights" in names:
        return "update_flights"
    if "update_reservation_baggages" in names:
        return "update_baggages"
    if "update_reservation_passengers" in names:
        return "update_passengers"
    if "send_certificate" in names:
        return "transfer"
    update_count = sum(
        1
        for n in ("update_reservation_flights", "update_reservation_baggages", "update_reservation_passengers")
        if n in names
    )
    if update_count >= 2:
        return "multi_object"
    return "unknown"


def build_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# Teacher Data Quality Report",
        "",
        "## Overview",
        "",
        f"- total teacher samples: {report.get('total_samples', 0)}",
        f"- teacher success count: {report.get('teacher_success_count', 0)}",
        f"- teacher failed count: {report.get('teacher_failed_count', 0)}",
        f"- high quality: {report.get('tier_counts', {}).get('high_quality', 0)}",
        f"- normal quality: {report.get('tier_counts', {}).get('normal_quality', 0)}",
        f"- low quality: {report.get('tier_counts', {}).get('low_quality', 0)}",
        f"- excluded: {report.get('tier_counts', {}).get('excluded', 0)}",
        "",
        "## Tier Stats",
        "",
        "| tier | count | avg_turns | avg_tool_calls |",
        "|---|---:|---:|---:|",
    ]
    for tier in ("high_quality", "normal_quality", "low_quality", "excluded"):
        stats = report.get("tier_stats", {}).get(tier, {})
        lines.append(
            f"| {tier} | {stats.get('count', 0)} | "
            f"{stats.get('avg_turns', 0.0):.2f} | {stats.get('avg_tool_calls', 0.0):.2f} |"
        )

    lines.extend(["", "## Distributions", ""])
    lines.append(f"- success task_ids: {report.get('success_task_ids', [])}")
    lines.append(f"- task_id distribution: {report.get('task_id_distribution', {})}")
    lines.append(f"- task_type distribution: {report.get('task_type_distribution', {})}")
    lines.append(f"- tool_name distribution: {report.get('tool_name_distribution', {})}")
    lines.append(f"- write_action distribution: {report.get('write_action_distribution', {})}")

    lines.extend(
        [
            "",
            "## Worst 5 Samples",
            "",
            "| task_id | trial_id | quality_score | num_turns | num_tool_calls | repeated_write_actions | notes |",
            "|---|---|---:|---:|---:|---:|---|",
        ]
    )
    for row in report.get("worst_samples", []):
        lines.append(
            f"| {row.get('task_id')} | {row.get('trial_id')} | {row.get('quality_score', 0.0):.2f} | "
            f"{row.get('num_turns', 0)} | {row.get('num_tool_calls', 0)} | {row.get('repeated_write_actions', 0)} | "
            f"{'; '.join(row.get('penalty_reasons', []))} |"
        )

    lines.extend(["", "## Repeated Action Examples", ""])
    repeated = report.get("repeated_examples", {})
    lines.append(f"- repeated_tool_calls examples: {repeated.get('tool_calls', [])}")
    lines.append(f"- repeated_write_actions examples: {repeated.get('write_actions', [])}")
    lines.extend(["", "## Recommendation", ""])
    for item in report.get("recommendations", []):
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze and filter teacher trajectory quality.")
    parser.add_argument("--teacher-trajectories", type=Path, required=True)
    parser.add_argument("--sft-messages", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--tool-call-p75-filter", action="store_true")
    parser.add_argument("--turn-p75-filter", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    teacher_path = resolve_from_root(args.teacher_trajectories)
    sft_path = resolve_from_root(args.sft_messages)
    output_dir = ensure_dir(resolve_from_root(args.output_dir))

    teacher_rows = load_json_or_jsonl(teacher_path)
    sft_rows = load_json_or_jsonl(sft_path)
    if not isinstance(teacher_rows, list):
        raise ValueError(f"Expected list/jsonl in teacher trajectories: {teacher_path}")
    if not isinstance(sft_rows, list):
        raise ValueError(f"Expected list/jsonl in sft messages: {sft_path}")

    prepared: list[dict[str, Any]] = []
    for idx, row in enumerate(teacher_rows):
        if not isinstance(row, dict):
            logger.warning(f"Skipping non-dict teacher row at index {idx}")
            continue
        try:
            messages = normalized_messages(row)
            tool_calls = extract_tool_calls(row)
            write_actions = extract_write_actions(row)
            audit = audit_episode_policy(row)
            summary = audit.get("summary", {}) if isinstance(audit, dict) else {}
            violations = audit.get("violations", []) if isinstance(audit, dict) else []

            num_turns = infer_num_turns(row, messages)
            num_tool_calls = infer_num_tool_calls(row, tool_calls)
            final_response = final_response_text(row, messages)
            final_response_len = len(final_response)
            repeated_tool_calls = count_repeated_actions(tool_calls)
            repeated_write_actions = count_repeated_actions(write_actions)
            violation_types = {
                str(v.get("type"))
                for v in violations
                if isinstance(v, dict) and v.get("type") is not None
            }
            prepared.append(
                {
                    "index": idx,
                    "task_id": str(row.get("task_id")),
                    "trial_id": row.get("trial_id"),
                    "success": is_success(row),
                    "reward": row.get("reward"),
                    "messages": messages,
                    "tool_sequence": [
                        {
                            "turn_idx": action.get("turn_idx"),
                            "tool_name": action.get("tool_name"),
                            "arguments": action.get("arguments"),
                        }
                        for action in tool_calls
                    ],
                    "write_actions": [
                        {
                            "turn_idx": action.get("turn_idx"),
                            "tool_name": action.get("tool_name"),
                            "arguments": action.get("arguments"),
                        }
                        for action in write_actions
                    ],
                    "num_turns": num_turns,
                    "num_tool_calls": num_tool_calls,
                    "num_write_actions": len(write_actions),
                    "repeated_tool_calls": repeated_tool_calls,
                    "repeated_write_actions": repeated_write_actions,
                    "has_policy_violation": bool(summary.get("num_violations", 0) > 0),
                    "has_write_before_confirmation": "write_before_confirmation" in violation_types or bool(summary.get("has_write_before_confirmation", False)),
                    "violation_types": sorted(violation_types),
                    "final_response": final_response,
                    "final_response_len": final_response_len,
                    "task_type": infer_task_type(
                        [str(a.get("tool_name")) for a in tool_calls if a.get("tool_name")],
                        [str(a.get("tool_name")) for a in write_actions if a.get("tool_name")],
                    ),
                }
            )
        except Exception as exc:
            logger.warning(f"Failed to parse teacher row {idx}: {exc}")
            continue

    turns = [row["num_turns"] for row in prepared]
    tools = [row["num_tool_calls"] for row in prepared]
    final_lens = [row["final_response_len"] for row in prepared]
    p75_turns = percentile(turns, 0.75)
    p75_tools = percentile(tools, 0.75)
    p90_final_response_len = percentile(final_lens, 0.90)

    high_quality: list[dict[str, Any]] = []
    normal_quality: list[dict[str, Any]] = []
    low_quality: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    score_rows: list[dict[str, Any]] = []
    for row in prepared:
        score = 1.0
        penalty_reasons: list[str] = []
        success = bool(row.get("success"))
        reward = row.get("reward")
        if not success and reward not in (1, 1.0):
            row["quality_score"] = 0.0
            row["quality_tier"] = "excluded"
            row["penalty_reasons"] = ["reward_not_success"]
            excluded.append(row)
            score_rows.append(row)
            continue

        if row["repeated_write_actions"] > 0:
            score -= 0.3
            penalty_reasons.append("repeated_write_actions")
        if row["repeated_tool_calls"] > 0:
            score -= 0.2
            penalty_reasons.append("repeated_tool_calls")
        if args.tool_call_p75_filter and row["num_tool_calls"] > p75_tools:
            score -= 0.2
            penalty_reasons.append("tool_calls_gt_p75")
        if args.turn_p75_filter and row["num_turns"] > p75_turns:
            score -= 0.2
            penalty_reasons.append("turns_gt_p75")
        if row["has_write_before_confirmation"]:
            score -= 0.3
            penalty_reasons.append("write_before_confirmation")
        if row["has_policy_violation"]:
            score -= 0.3
            penalty_reasons.append("policy_violation")
        if row["final_response_len"] > p90_final_response_len and row["final_response_len"] > 1200:
            score -= 0.1
            penalty_reasons.append("long_final_response")

        score = max(0.0, min(1.0, score))
        row["quality_score"] = score
        row["penalty_reasons"] = penalty_reasons
        row["has_over_execution_hint"] = over_execution_hint(
            row["final_response"],
            row["num_turns"],
            row["num_tool_calls"],
            p75_turns,
            p75_tools,
        )

        if score >= 0.8 and row["repeated_write_actions"] == 0:
            row["quality_tier"] = "high_quality"
            high_quality.append(row)
        elif score >= 0.5:
            row["quality_tier"] = "normal_quality"
            normal_quality.append(row)
        else:
            row["quality_tier"] = "low_quality"
            low_quality.append(row)
        score_rows.append(row)

    def slim_quality_row(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "task_id": row.get("task_id"),
            "trial_id": row.get("trial_id"),
            "success": row.get("success"),
            "reward": row.get("reward"),
            "quality_score": row.get("quality_score"),
            "quality_tier": row.get("quality_tier"),
            "num_turns": row.get("num_turns"),
            "num_tool_calls": row.get("num_tool_calls"),
            "num_write_actions": row.get("num_write_actions"),
            "repeated_tool_calls": row.get("repeated_tool_calls"),
            "repeated_write_actions": row.get("repeated_write_actions"),
            "has_policy_violation": row.get("has_policy_violation"),
            "has_write_before_confirmation": row.get("has_write_before_confirmation"),
            "has_over_execution_hint": row.get("has_over_execution_hint"),
            "final_response_len": row.get("final_response_len"),
            "tool_sequence": row.get("tool_sequence", []),
            "write_actions": row.get("write_actions", []),
            "penalty_reasons": row.get("penalty_reasons", []),
        }

    high_slim = [slim_quality_row(row) for row in high_quality]
    normal_slim = [slim_quality_row(row) for row in normal_quality]
    low_slim = [slim_quality_row(row) for row in low_quality]

    sft_key_to_row: dict[tuple[str, str], dict[str, Any]] = {}
    task_only_map: dict[str, list[dict[str, Any]]] = {}
    for row in sft_rows:
        if not isinstance(row, dict):
            continue
        task_id = str(row.get("task_id"))
        trial_id = str(row.get("trial_id"))
        sft_key_to_row[(task_id, trial_id)] = row
        task_only_map.setdefault(task_id, []).append(row)

    filtered_sft: list[dict[str, Any]] = []
    used_ids: set[int] = set()
    for row in high_quality + normal_quality:
        key = (str(row.get("task_id")), str(row.get("trial_id")))
        matched = sft_key_to_row.get(key)
        if matched is None:
            candidates = task_only_map.get(str(row.get("task_id")), [])
            matched = candidates[0] if candidates else None
        if matched is None:
            continue
        oid = id(matched)
        if oid in used_ids:
            continue
        used_ids.add(oid)
        filtered_sft.append(matched)

    tier_stats: dict[str, dict[str, Any]] = {}
    for tier_name, rows in (
        ("high_quality", high_quality),
        ("normal_quality", normal_quality),
        ("low_quality", low_quality),
        ("excluded", excluded),
    ):
        tier_stats[tier_name] = {
            "count": len(rows),
            "avg_turns": mean([r["num_turns"] for r in rows]) if rows else 0.0,
            "avg_tool_calls": mean([r["num_tool_calls"] for r in rows]) if rows else 0.0,
            "avg_quality_score": mean([r.get("quality_score", 0.0) for r in rows]) if rows else 0.0,
        }

    worst = sorted(
        [slim_quality_row(row) for row in score_rows if row.get("quality_tier") != "excluded"],
        key=lambda row: row.get("quality_score", 0.0),
    )[:5]

    repeated_tools_examples = [
        {"task_id": row.get("task_id"), "trial_id": row.get("trial_id"), "repeated_tool_calls": row.get("repeated_tool_calls")}
        for row in score_rows
        if row.get("repeated_tool_calls", 0) > 0
    ][:5]
    repeated_writes_examples = [
        {"task_id": row.get("task_id"), "trial_id": row.get("trial_id"), "repeated_write_actions": row.get("repeated_write_actions")}
        for row in score_rows
        if row.get("repeated_write_actions", 0) > 0
    ][:5]

    recommendations: list[str] = []
    if len(high_quality) + len(normal_quality) < max(8, int(len(score_rows) * 0.5)):
        recommendations.append("Filtered set is relatively small; expand teacher rollouts before retraining.")
    else:
        recommendations.append("Filtered set size is acceptable for a cleaner retraining attempt.")
    if len(low_quality) > len(high_quality):
        recommendations.append("Low-quality demonstrations are non-trivial; prioritize cleaning before next SFT run.")
    if any(row.get("has_over_execution_hint") for row in low_quality + normal_quality):
        recommendations.append("Over-execution hints are present; consider stricter response-length and action-boundary controls in SFT curation.")

    tool_name_distribution: Counter[str] = Counter()
    write_action_distribution: Counter[str] = Counter()
    task_type_distribution: Counter[str] = Counter()
    task_id_distribution: Counter[str] = Counter()
    for row in score_rows:
        task_id_distribution[str(row.get("task_id"))] += 1
        task_type_distribution[str(row.get("task_type", "unknown"))] += 1
        for action in row.get("tool_sequence", []):
            tool_name = action.get("tool_name")
            if tool_name:
                tool_name_distribution[str(tool_name)] += 1
        for action in row.get("write_actions", []):
            tool_name = action.get("tool_name")
            if tool_name:
                write_action_distribution[str(tool_name)] += 1

    success_task_ids = sorted({str(row.get("task_id")) for row in score_rows if row.get("success")})

    report = {
        "teacher_trajectories_path": str(teacher_path),
        "sft_messages_path": str(sft_path),
        "filters": {
            "tool_call_p75_filter": bool(args.tool_call_p75_filter),
            "turn_p75_filter": bool(args.turn_p75_filter),
        },
        "thresholds": {
            "p75_turns": p75_turns,
            "p75_tool_calls": p75_tools,
            "p90_final_response_len": p90_final_response_len,
        },
        "total_samples": len(score_rows),
        "teacher_success_count": sum(1 for row in score_rows if row.get("success")),
        "teacher_failed_count": sum(1 for row in score_rows if not row.get("success")),
        "success_task_ids": success_task_ids,
        "task_id_distribution": dict(sorted(task_id_distribution.items())),
        "task_type_distribution": dict(sorted(task_type_distribution.items())),
        "tool_name_distribution": dict(sorted(tool_name_distribution.items())),
        "write_action_distribution": dict(sorted(write_action_distribution.items())),
        "avg_turns": mean([row["num_turns"] for row in score_rows]) if score_rows else 0.0,
        "avg_tool_calls": mean([row["num_tool_calls"] for row in score_rows]) if score_rows else 0.0,
        "repeated_tool_actions_total": sum(int(row.get("repeated_tool_calls", 0)) for row in score_rows),
        "repeated_write_actions_total": sum(int(row.get("repeated_write_actions", 0)) for row in score_rows),
        "suspected_policy_violation_count": sum(1 for row in score_rows if row.get("has_policy_violation")),
        "tier_counts": {
            "high_quality": len(high_quality),
            "normal_quality": len(normal_quality),
            "low_quality": len(low_quality),
            "excluded": len(excluded),
        },
        "tier_stats": tier_stats,
        "num_filtered_sft_messages": len(filtered_sft),
        "worst_samples": worst,
        "repeated_examples": {
            "tool_calls": repeated_tools_examples,
            "write_actions": repeated_writes_examples,
        },
        "recommendations": recommendations,
    }

    save_json(report, output_dir / "teacher_quality_report.json")
    (output_dir / "teacher_quality_report.md").write_text(build_report_md(report), encoding="utf-8")
    save_jsonl(high_slim, output_dir / "high_quality_teacher_success.jsonl")
    save_jsonl(normal_slim, output_dir / "normal_quality_teacher_success.jsonl")
    save_jsonl(low_slim, output_dir / "low_quality_teacher_success.jsonl")
    save_jsonl(filtered_sft, output_dir / "filtered_sft_messages.jsonl")

    logger.info(f"Saved teacher quality report to {output_dir / 'teacher_quality_report.json'}")
    logger.info(f"Saved filtered SFT messages to {output_dir / 'filtered_sft_messages.jsonl'}")
    logger.info(f"Tier counts: {report['tier_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
