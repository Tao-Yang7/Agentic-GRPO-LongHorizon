from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.eval.metrics import compute_basic_stats, compute_pass_hat_k, compute_per_task_results
from agentic_grpo_lh.eval.result_parser import parse_result_file
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.analyze")

GENERATED_NAMES = {
    "run_meta.json",
    "summary.json",
    "failed_cases.jsonl",
    "trajectories.jsonl",
    "inspection.json",
}


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def candidate_files(input_dir: Path) -> list[Path]:
    files = [
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".json", ".jsonl"}
    ]
    return sorted(files)


def describe_top_level(path: Path) -> str:
    try:
        obj = load_json_or_jsonl(path)
    except Exception as exc:
        return f"unreadable: {exc}"
    if isinstance(obj, dict):
        return f"dict keys={list(obj.keys())[:30]}"
    if isinstance(obj, list):
        sample = obj[0] if obj else None
        if isinstance(sample, dict):
            return f"list len={len(obj)}, first keys={list(sample.keys())[:30]}"
        return f"list len={len(obj)}, first type={type(sample).__name__}"
    return type(obj).__name__


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Stage 1 tau-bench output files.")
    parser.add_argument("--input", type=Path, required=True, help="Stage 1 output directory.")
    parser.add_argument("--output", type=Path, required=True, help="Summary JSON output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = resolve_from_root(args.input)
    output_path = resolve_from_root(args.output)
    ensure_dir(output_path.parent)

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    candidates = candidate_files(input_dir)
    logger.info(f"Found {len(candidates)} candidate json/jsonl files:")
    for path in candidates:
        logger.info(f"- {path}: {describe_top_level(path)}")

    parse_targets = [path for path in candidates if path.name not in GENERATED_NAMES]
    episodes: list[dict[str, Any]] = []
    for path in parse_targets:
        episodes.extend(parse_result_file(path))

    if not episodes:
        logger.warning("No recognizable tau-bench episodes were parsed.")
        logger.warning("Please manually inspect the candidate files listed above.")

    summary = compute_basic_stats(episodes)
    pass_hat_k = compute_pass_hat_k(episodes)
    per_task_results = compute_per_task_results(episodes)
    summary["pass_hat_k"] = pass_hat_k
    if any(task["trials"] > 1 for task in per_task_results.values()):
        summary["per_task_results"] = per_task_results
    failed_cases = [row for row in episodes if row.get("success") is False]

    trajectories_path = output_path.parent / "trajectories.jsonl"
    failed_cases_path = output_path.parent / "failed_cases.jsonl"
    save_jsonl(episodes, trajectories_path)
    save_jsonl(failed_cases, failed_cases_path)
    save_json(summary, output_path)

    logger.info(f"Saved normalized trajectories to {trajectories_path}")
    logger.info(f"Saved failed cases to {failed_cases_path}")
    logger.info(f"Saved summary to {output_path}")
    logger.info(f"Summary: {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
