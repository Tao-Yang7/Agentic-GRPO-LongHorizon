from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import extract_tool_calls
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, load_yaml, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.collect_bestof")

FORBIDDEN_TEMPLATE_TOKENS = ("</tool_response>", "<tool_response>")
CONTAMINATED_MARKERS = ("[CONTENT_TRUNCATED]",)


def resolve(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect teacher best-of trajectories with contamination filtering.")
    parser.add_argument("--base-config", type=Path, required=True, help="Stage1 run config YAML.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Output directory for collected teacher data.")
    parser.add_argument("--best-of", type=int, default=4, help="num_trials for each task.")
    parser.add_argument(
        "--temperature-schedule",
        type=str,
        default="",
        help='Optional layered sampling schedule, e.g. "0.0:4,0.3:4,0.6:4,0.8:4". '
        "If set, overrides --best-of by summing counts.",
    )
    parser.add_argument("--task-ids", type=str, default="", help="Comma-separated task ids. Empty means use config.task_ids.")
    parser.add_argument("--max-concurrency", type=int, default=2, help="max_concurrency for each task run.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip task run if per-task folder already exists.")
    return parser.parse_args()


def parse_task_ids(arg_value: str, fallback: list[Any]) -> list[int]:
    if arg_value.strip():
        return [int(x.strip()) for x in arg_value.split(",") if x.strip()]
    return [int(x) for x in fallback]


def parse_temperature_schedule(schedule: str, best_of: int) -> list[tuple[float, int]]:
    if not schedule.strip():
        return [(0.0, int(best_of))]
    parts = [x.strip() for x in schedule.split(",") if x.strip()]
    parsed: list[tuple[float, int]] = []
    for part in parts:
        if ":" not in part:
            raise ValueError(f"Invalid schedule part: {part}. Expected temp:count.")
        temp_str, count_str = part.split(":", 1)
        parsed.append((float(temp_str), int(count_str)))
    if sum(c for _, c in parsed) <= 0:
        raise ValueError("temperature schedule total count must be > 0")
    return parsed


def run_cmd(command: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
        return True, completed.stdout
    except subprocess.CalledProcessError as exc:
        detail = "\n".join(part for part in [exc.stdout, exc.stderr] if part)
        return False, detail or str(exc)


def is_success(row: dict[str, Any]) -> bool:
    if isinstance(row.get("success"), bool):
        return row["success"]
    return row.get("reward") in (1, 1.0)


def is_contaminated(row: dict[str, Any]) -> tuple[bool, str]:
    messages = row.get("messages") or []
    for m in messages:
        if not isinstance(m, dict):
            continue
        content = str(m.get("content", "") or "")
        if any(token in content for token in FORBIDDEN_TEMPLATE_TOKENS):
            return True, "forbidden_template_token"
        if any(marker in content for marker in CONTAMINATED_MARKERS):
            return True, "content_truncated_marker"
    return False, ""


def slim(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    out["tool_sequence"] = extract_tool_calls(row)
    out["num_tool_calls"] = out.get("num_tool_calls", len(out["tool_sequence"]))
    out["num_turns"] = out.get("num_turns", len(out.get("messages", [])))
    return out


def main() -> int:
    args = parse_args()
    base_config_path = resolve(args.base_config)
    base_config = load_yaml(base_config_path)
    out_dir = ensure_dir(resolve(args.output_dir))
    task_ids = parse_task_ids(args.task_ids, base_config.get("task_ids", []))
    if not task_ids:
        raise ValueError("No task ids provided.")
    temp_plan = parse_temperature_schedule(args.temperature_schedule, int(args.best_of))
    plan_total = sum(c for _, c in temp_plan)

    run_script = ROOT / "scripts" / "run_stage1_airline.py"
    analyze_script = ROOT / "scripts" / "analyze_stage1_results.py"

    all_success: list[dict[str, Any]] = []
    all_contaminated: list[dict[str, Any]] = []
    per_task_meta: list[dict[str, Any]] = []

    for task_id in task_ids:
        task_dir = ensure_dir(out_dir / f"task_{task_id:04d}")
        task_config_path = task_dir / "task_config.yaml"
        if args.skip_existing and (task_dir / "summary.json").exists():
            logger.info(f"Skip existing task {task_id}")
            continue

        all_task_rows: list[dict[str, Any]] = []
        subrun_meta: list[dict[str, Any]] = []
        subrun_failed = False

        for temp, count in temp_plan:
            if count <= 0:
                continue
            temp_tag = str(temp).replace(".", "p")
            sub_dir = ensure_dir(task_dir / "runs" / f"temp_{temp_tag}")
            sub_cfg_path = sub_dir / "task_config.yaml"

            if args.skip_existing and (sub_dir / "summary.json").exists() and (sub_dir / "trajectories.jsonl").exists():
                rows = load_json_or_jsonl(sub_dir / "trajectories.jsonl")
                if isinstance(rows, list):
                    all_task_rows.extend([r for r in rows if isinstance(r, dict)])
                subrun_meta.append({"temperature": temp, "num_trials": count, "run_success": True, "analyze_success": True, "skipped_existing": True})
                continue

            task_config = dict(base_config)
            task_config["task_ids"] = [task_id]
            task_config["num_trials"] = int(count)
            task_config["temperature"] = float(temp)
            task_config["max_concurrency"] = int(args.max_concurrency)
            task_config["output_dir"] = str(sub_dir)
            sub_cfg_path.write_text(yaml.safe_dump(task_config, sort_keys=False, allow_unicode=True), encoding="utf-8")

            ok_run, detail_run = run_cmd([sys.executable, str(run_script), "--config", str(sub_cfg_path)], ROOT)
            if not ok_run:
                subrun_meta.append({"temperature": temp, "num_trials": count, "run_success": False, "error": detail_run})
                subrun_failed = True
                continue

            ok_analyze, detail_analyze = run_cmd(
                [
                    sys.executable,
                    str(analyze_script),
                    "--input",
                    str(sub_dir),
                    "--output",
                    str(sub_dir / "summary.json"),
                ],
                ROOT,
            )
            if not ok_analyze:
                subrun_meta.append({"temperature": temp, "num_trials": count, "run_success": True, "analyze_success": False, "error": detail_analyze})
                subrun_failed = True
                continue

            rows = load_json_or_jsonl(sub_dir / "trajectories.jsonl") if (sub_dir / "trajectories.jsonl").exists() else []
            if isinstance(rows, list):
                all_task_rows.extend([r for r in rows if isinstance(r, dict)])
            subrun_meta.append({"temperature": temp, "num_trials": count, "run_success": True, "analyze_success": True})

        if not all_task_rows:
            per_task_meta.append({"task_id": task_id, "run_success": False, "error": "no successful subrun trajectories", "subruns": subrun_meta})
            logger.warning(f"task={task_id} run failed")
            continue

        success_rows: list[dict[str, Any]] = []
        contaminated_rows: list[dict[str, Any]] = []
        for row in all_task_rows:
            if not isinstance(row, dict):
                continue
            if not is_success(row):
                continue
            contaminated, reason = is_contaminated(row)
            row = slim(row)
            row["contaminated"] = contaminated
            row["contamination_reason"] = reason
            if contaminated:
                contaminated_rows.append(row)
            else:
                success_rows.append(row)

        save_jsonl(success_rows, task_dir / f"task_{task_id:04d}.jsonl")
        save_jsonl(contaminated_rows, task_dir / f"task_{task_id:04d}_contaminated.jsonl")

        per_task_meta.append(
            {
                "task_id": task_id,
                "run_success": not subrun_failed,
                "analyze_success": not subrun_failed,
                "num_success_clean": len(success_rows),
                "num_success_contaminated": len(contaminated_rows),
                "best_of": int(plan_total),
                "temperature_schedule": [{"temperature": t, "num_trials": c} for t, c in temp_plan],
                "any_success": len(success_rows) > 0,
                "subruns": subrun_meta,
            }
        )
        all_success.extend(success_rows)
        all_contaminated.extend(contaminated_rows)
        logger.info(f"task={task_id} clean_success={len(success_rows)} contaminated={len(contaminated_rows)}")

    save_jsonl(all_success, out_dir / "teacher_success_trajectories.jsonl")
    save_jsonl(all_contaminated, out_dir / "teacher_success_contaminated.jsonl")
    save_json(per_task_meta, out_dir / "per_task_meta.json")

    success_task_ids = sorted({int(r.get("task_id")) for r in all_success if r.get("task_id") is not None})
    summary = {
        "base_config": str(base_config_path),
        "output_dir": str(out_dir),
        "task_ids": task_ids,
        "best_of": int(plan_total),
        "temperature_schedule": [{"temperature": t, "num_trials": c} for t, c in temp_plan],
        "num_tasks_attempted": len(task_ids),
        "num_tasks_with_clean_success": len(success_task_ids),
        "success_task_ids": success_task_ids,
        "num_clean_success_trajectories": len(all_success),
        "num_contaminated_success_trajectories": len(all_contaminated),
    }
    save_json(summary, out_dir / "summary.json")
    logger.info(f"Saved teacher best-of summary to {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
