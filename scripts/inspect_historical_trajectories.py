from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.inspect")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def extract_records(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]
    if isinstance(obj, dict):
        for key in ("trajectories", "episodes", "results", "data", "records"):
            value = obj.get(key)
            if isinstance(value, list):
                return [item for item in value if isinstance(item, dict)]
        return [obj]
    return []


def find_messages(record: dict[str, Any]) -> list[Any] | None:
    for key in ("messages", "trajectory", "traj", "conversation", "dialogue"):
        value = record.get(key)
        if isinstance(value, list):
            return value
    return None


def possible_tool_call_fields(record: dict[str, Any]) -> list[str]:
    fields: set[str] = set()
    for key in ("tool_calls", "tools", "actions", "function_call"):
        if key in record:
            fields.add(key)

    messages = find_messages(record)
    if isinstance(messages, list):
        for message in messages:
            if not isinstance(message, dict):
                continue
            for key in ("tool_calls", "tool_call_id", "tool_name", "function_call"):
                if key in message:
                    fields.add(f"messages[].{key}")
    return sorted(fields)


def inspect_record(file_path: Path, record: dict[str, Any]) -> dict[str, Any]:
    messages = find_messages(record)
    return {
        "file_path": str(file_path),
        "top_level_keys": list(record.keys()),
        "messages_length": len(messages) if isinstance(messages, list) else None,
        "has_reward": any(key in record for key in ("reward", "score", "episode_reward")),
        "has_success": any(key in record for key in ("success", "is_success", "succeeded", "passed")),
        "possible_tool_call_fields": possible_tool_call_fields(record),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect tau-bench historical trajectories.")
    parser.add_argument("--tau-bench-dir", type=Path, required=True, help="Path to tau-bench checkout.")
    parser.add_argument("--env", type=str, default="airline", help="Environment name to filter files.")
    parser.add_argument("--limit", type=int, default=3, help="Number of trajectory samples to inspect.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    tau_bench_dir = resolve_from_root(args.tau_bench_dir)
    historical_dir = tau_bench_dir / "historical_trajectories"
    if not historical_dir.exists():
        raise FileNotFoundError(f"historical_trajectories directory not found: {historical_dir}")

    env_lower = args.env.lower()
    candidates = sorted(
        path
        for path in historical_dir.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".json", ".jsonl"}
        and env_lower in str(path).lower()
    )

    logger.info(f"Found {len(candidates)} historical trajectory files for env={args.env}.")
    inspections: list[dict[str, Any]] = []
    for path in candidates:
        if len(inspections) >= args.limit:
            break
        try:
            obj = load_json_or_jsonl(path)
        except Exception as exc:
            logger.warning(f"Skipping unreadable file {path}: {exc}")
            continue
        for record in extract_records(obj):
            inspections.append(inspect_record(path, record))
            logger.info(inspections[-1])
            if len(inspections) >= args.limit:
                break

    output_path = ROOT / "outputs" / "historical_inspection" / "inspection.json"
    ensure_dir(output_path.parent)
    save_json(
        {
            "tau_bench_dir": str(tau_bench_dir),
            "env": args.env,
            "candidate_files": [str(path) for path in candidates],
            "samples": inspections,
        },
        output_path,
    )
    logger.info(f"Saved inspection results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
