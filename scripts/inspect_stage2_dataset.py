from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import load_json_or_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.inspect")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def load_list_if_exists(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        logger.warning(f"Missing file: {path}")
        return []
    try:
        data = load_json_or_jsonl(path)
    except Exception as exc:
        logger.warning(f"Failed to load {path}: {exc}")
        return []
    if not isinstance(data, list):
        logger.warning(f"Expected list/jsonl rows at {path}")
        return []
    return [row for row in data if isinstance(row, dict)]


def print_sample(prefix: str, row: dict[str, Any], fields: list[str]) -> None:
    logger.info(prefix)
    for field in fields:
        logger.info(f"  {field}: {row.get(field)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect Stage 2 dataset artifacts.")
    parser.add_argument("--stage2-dir", type=Path, required=True, help="Stage 2 data directory.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    stage2_dir = resolve_from_root(args.stage2_dir)
    files = {
        "teacher": stage2_dir / "teacher_success_trajectories.jsonl",
        "student": stage2_dir / "student_failure_trajectories.jsonl",
        "pairs": stage2_dir / "teacher_student_pairs.jsonl",
        "sft": stage2_dir / "sft_messages.jsonl",
        "summary": stage2_dir / "stage2_dataset_summary.json",
    }

    for name, path in files.items():
        if path.exists():
            logger.info(f"OK {name}: {path}")
        else:
            logger.warning(f"MISSING {name}: {path}")

    teacher_rows = load_list_if_exists(files["teacher"])
    student_rows = load_list_if_exists(files["student"])
    pair_rows = load_list_if_exists(files["pairs"])
    sft_rows = load_list_if_exists(files["sft"])

    logger.info(f"teacher_success_trajectories.jsonl count: {len(teacher_rows)}")
    logger.info(f"student_failure_trajectories.jsonl count: {len(student_rows)}")
    logger.info(f"teacher_student_pairs.jsonl count: {len(pair_rows)}")
    logger.info(f"sft_messages.jsonl count: {len(sft_rows)}")

    if teacher_rows:
        print_sample(
            "First teacher sample:",
            teacher_rows[0],
            ["task_id", "success", "reward", "num_turns", "num_tool_calls", "tool_sequence"],
        )
    else:
        logger.warning("No teacher samples available.")

    if pair_rows:
        print_sample(
            "First pair sample:",
            pair_rows[0],
            ["task_id", "teacher_success", "student_success", "failure_labels", "improvement_targets"],
        )
    else:
        logger.warning("No pair samples available.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
