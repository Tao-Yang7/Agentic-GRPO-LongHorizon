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

from agentic_grpo_lh.reward.prm_lite import score_episode_prm_lite
from agentic_grpo_lh.utils.io import load_json_or_jsonl, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("prm_lite.score")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def build_case_map(raw: Any, warnings: list[str]) -> dict[str, dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    if isinstance(raw, dict) and isinstance(raw.get("cases"), list):
        cases = [item for item in raw["cases"] if isinstance(item, dict)]
    elif isinstance(raw, list):
        cases = [item for item in raw if isinstance(item, dict)]
    elif isinstance(raw, dict):
        for key, value in raw.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("task_id", key)
                cases.append(item)
    else:
        warnings.append("Unsupported diagnosis/action_diff format; skipping labels.")

    mapping: dict[str, dict[str, Any]] = {}
    for case in cases:
        task_id = str(case.get("task_id", ""))
        trial_id = str(case.get("trial_id", "0"))
        if task_id:
            mapping[f"{task_id}::{trial_id}"] = case
            mapping.setdefault(f"{task_id}::", case)
    return mapping


def find_case(case_map: dict[str, dict[str, Any]], task_id: str, trial_id: str) -> dict[str, Any] | None:
    return case_map.get(f"{task_id}::{trial_id}") or case_map.get(f"{task_id}::")


def render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# PRM-Lite Offline Scoring Summary",
        "",
        f"- num_episodes: `{summary.get('num_episodes', 0)}`",
        f"- avg_final_reward: `{summary.get('avg_final_reward', 0.0):.4f}`",
        f"- avg_process_reward: `{summary.get('avg_process_reward', 0.0):.4f}`",
        f"- avg_total_reward: `{summary.get('avg_total_reward', 0.0):.4f}`",
        "",
        "## Reward Terms",
        "",
        "| term | count |",
        "|---|---:|",
    ]
    terms = summary.get("reward_terms_counts", {})
    if isinstance(terms, dict):
        if not terms:
            lines.append("| (none) | 0 |")
        for key in sorted(terms):
            lines.append(f"| {key} | {int(terms[key])} |")
    if summary.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        for warning in summary["warnings"]:
            lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score trajectories with offline PRM-Lite heuristic rewards.")
    parser.add_argument("--trajectories", type=Path, required=True)
    parser.add_argument("--diagnosis", type=Path, default=None)
    parser.add_argument("--action-diff", type=Path, default=None)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    parser.add_argument("--output-md", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    warnings: list[str] = []
    trajectories_path = resolve_from_root(args.trajectories)
    output_jsonl = resolve_from_root(args.output_jsonl)
    output_summary = resolve_from_root(args.output_summary)
    output_md = resolve_from_root(args.output_md)

    trajectories_raw = load_json_or_jsonl(trajectories_path)
    if not isinstance(trajectories_raw, list):
        raise ValueError(f"Expected list trajectories in {trajectories_path}, got {type(trajectories_raw)}")
    trajectories = [item for item in trajectories_raw if isinstance(item, dict)]

    diagnosis_map: dict[str, dict[str, Any]] = {}
    action_diff_map: dict[str, dict[str, Any]] = {}
    if args.diagnosis:
        diagnosis_path = resolve_from_root(args.diagnosis)
        if diagnosis_path.exists():
            diagnosis_map = build_case_map(load_json_or_jsonl(diagnosis_path), warnings)
        else:
            warnings.append(f"diagnosis file not found: {diagnosis_path}")
    if args.action_diff:
        action_diff_path = resolve_from_root(args.action_diff)
        if action_diff_path.exists():
            action_diff_map = build_case_map(load_json_or_jsonl(action_diff_path), warnings)
        else:
            warnings.append(f"action_diff file not found: {action_diff_path}")

    scored_rows: list[dict[str, Any]] = []
    final_rewards: list[float] = []
    process_rewards: list[float] = []
    total_rewards: list[float] = []
    term_counter: Counter[str] = Counter()

    for episode in trajectories:
        task_id = str(episode.get("task_id", ""))
        trial_id = str(episode.get("trial_id", "0"))
        diagnosis = find_case(diagnosis_map, task_id, trial_id)
        action_diff = find_case(action_diff_map, task_id, trial_id)
        score = score_episode_prm_lite(episode, diagnosis=diagnosis, action_diff=action_diff)
        row = {
            "task_id": task_id,
            "trial_id": trial_id,
            "score": score,
            "episode": {
                "success": episode.get("success"),
                "reward": episode.get("reward"),
                "num_turns": episode.get("num_turns"),
                "num_tool_calls": episode.get("num_tool_calls"),
            },
        }
        scored_rows.append(row)
        final_rewards.append(float(score["final_reward"]))
        process_rewards.append(float(score["process_reward"]))
        total_rewards.append(float(score["total_reward"]))
        for term in score.get("reward_terms", {}).keys():
            term_counter[term] += 1

    save_jsonl(scored_rows, output_jsonl)

    n = max(len(scored_rows), 1)
    summary = {
        "trajectories_path": str(trajectories_path),
        "num_episodes": len(scored_rows),
        "avg_final_reward": sum(final_rewards) / n if scored_rows else 0.0,
        "avg_process_reward": sum(process_rewards) / n if scored_rows else 0.0,
        "avg_total_reward": sum(total_rewards) / n if scored_rows else 0.0,
        "reward_terms_counts": dict(term_counter),
        "warnings": warnings,
    }
    save_json(summary, output_summary)
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text(render_md(summary), encoding="utf-8")
    logger.info(f"Saved PRM-Lite scores to {output_jsonl}")
    logger.info(f"Saved PRM-Lite summary to {output_summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
