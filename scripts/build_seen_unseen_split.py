from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.split")


def resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build covered/uncovered/unseen split metadata.")
    parser.add_argument("--all-task-ids", type=str, required=True, help="Comma-separated full task ids, e.g. 0,1,...,99")
    parser.add_argument("--teacher-success", type=Path, required=True, help="teacher_success_trajectories.jsonl")
    parser.add_argument("--output-json", type=Path, required=True, help="split json output path")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    all_task_ids = sorted({int(x.strip()) for x in args.all_task_ids.split(",") if x.strip()})
    teacher_path = resolve(args.teacher_success)
    out_path = resolve(args.output_json)
    ensure_dir(out_path.parent)

    rows = load_json_or_jsonl(teacher_path)
    if not isinstance(rows, list):
        rows = []
    success_task_ids = sorted(
        {
            int(r.get("task_id"))
            for r in rows
            if isinstance(r, dict) and r.get("task_id") is not None and (r.get("success") is True or r.get("reward") in (1, 1.0))
        }
    )
    covered_seen = sorted(set(success_task_ids))
    uncovered = sorted(set(all_task_ids) - set(covered_seen))
    split = {
        "all_task_ids": all_task_ids,
        "covered_seen_task_ids": covered_seen,
        "uncovered_or_unseen_task_ids": uncovered,
        "num_all": len(all_task_ids),
        "num_covered_seen": len(covered_seen),
        "num_uncovered_or_unseen": len(uncovered),
    }
    save_json(split, out_path)
    logger.info(f"Saved split to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

