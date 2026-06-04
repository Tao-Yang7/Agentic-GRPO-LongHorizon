from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, load_yaml, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage2.expansion")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def run_step(command: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(command, cwd=cwd, check=True, capture_output=True, text=True)
        return True, completed.stdout
    except subprocess.CalledProcessError as exc:
        detail = "\n".join(part for part in [exc.stdout, exc.stderr] if part)
        return False, detail or str(exc)


def write_yaml(data: dict[str, Any], path: Path) -> Path:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
    return path


def render_summary_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 2 Data Expansion Run Summary",
        "",
        "| item | value |",
        "|---|---|",
        f"| run_stage1_success | {summary.get('run_stage1_success')} |",
        f"| analyze_success | {summary.get('analyze_success')} |",
        f"| build_stage2_success | {summary.get('build_stage2_success')} |",
        f"| build_qwen_format_success | {summary.get('build_qwen_format_success')} |",
        f"| inspect_qwen_success | {summary.get('inspect_qwen_success')} |",
        f"| num_total_teacher_episodes | {summary.get('num_total_teacher_episodes')} |",
        f"| num_teacher_success | {summary.get('num_teacher_success')} |",
        f"| num_sft_candidates | {summary.get('num_sft_candidates')} |",
        f"| qwen_format_summary_path | {summary.get('qwen_format_summary_path')} |",
        "",
    ]
    warnings = summary.get("warnings", [])
    if warnings:
        lines.extend(["## Warnings", ""])
        for warning in warnings:
            lines.append(f"- {warning}")
        lines.append("")
    if summary.get("error_message"):
        lines.extend(["## Error", "", summary["error_message"], ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 2 teacher data expansion end to end.")
    parser.add_argument("--config", type=Path, required=True, help="Teacher rollout config YAML.")
    parser.add_argument("--stage2-output-dir", type=Path, required=True, help="Expanded Stage 2 output directory.")
    parser.add_argument("--qwen-output-dir", type=Path, required=True, help="Expanded Stage 2.5 Qwen output directory.")
    parser.add_argument("--model-name-or-path", type=str, required=True, help="Model path for Qwen tokenization.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_from_root(args.config)
    expansion_config = load_yaml(config_path)
    rollout_output_dir = resolve_from_root(expansion_config["output_dir"])
    stage2_output_dir = ensure_dir(resolve_from_root(args.stage2_output_dir))
    qwen_output_dir = ensure_dir(resolve_from_root(args.qwen_output_dir))
    debug_suffix = qwen_output_dir.name
    if debug_suffix.startswith("qwen_"):
        debug_suffix = debug_suffix[len("qwen_") :]
    qwen_debug_dir = ensure_dir(qwen_output_dir.parent / f"debug_{debug_suffix}")

    generated_qwen_config = ROOT / "configs" / f"generated_stage2_5_{qwen_output_dir.name}.yaml"
    inspect_md_path = qwen_debug_dir / "qwen_sft_mask_inspection.md"
    run_summary_path = stage2_output_dir / "data_expansion_run_summary.json"
    run_summary_md_path = stage2_output_dir / "data_expansion_run_summary.md"
    warnings: list[str] = []

    summary: dict[str, Any] = {
        "expansion_config": expansion_config,
        "run_stage1_success": False,
        "analyze_success": False,
        "build_stage2_success": False,
        "build_qwen_format_success": False,
        "inspect_qwen_success": False,
        "num_total_teacher_episodes": 0,
        "num_teacher_success": 0,
        "num_sft_candidates": 0,
        "qwen_format_summary_path": str(qwen_output_dir / "qwen_sft_format_summary.json"),
        "warnings": warnings,
        "error_message": "",
    }

    commands = [
        (
            "run_stage1_success",
            [
                sys.executable,
                str(ROOT / "scripts" / "run_stage1_airline.py"),
                "--config",
                str(config_path),
            ],
        ),
        (
            "analyze_success",
            [
                sys.executable,
                str(ROOT / "scripts" / "analyze_stage1_results.py"),
                "--input",
                str(rollout_output_dir),
                "--output",
                str(rollout_output_dir / "summary.json"),
            ],
        ),
        (
            "build_stage2_success",
            [
                sys.executable,
                str(ROOT / "scripts" / "build_stage2_teacher_dataset.py"),
                "--teacher-trajectories",
                str(rollout_output_dir / "trajectories.jsonl"),
                "--teacher-only",
                "--output-dir",
                str(stage2_output_dir),
            ],
        ),
    ]

    for key, command in commands:
        ok, detail = run_step(command, ROOT)
        summary[key] = ok
        if not ok:
            summary["error_message"] = detail
            save_json(summary, run_summary_path)
            run_summary_md_path.write_text(render_summary_md(summary), encoding="utf-8")
            logger.error(detail)
            return 1

    qwen_config = {
        "input_sft_messages": str(stage2_output_dir / "sft_messages.jsonl"),
        "output_dir": str(qwen_output_dir),
        "debug_dir": str(qwen_debug_dir),
        "model_name_or_path": args.model_name_or_path,
        "max_length": 2048,
        "format": "qwen_chat",
        "mask_strategy": "render_twice_diff",
        "include_tool_calls": True,
        "include_tool_observations": True,
        "truncate_long_examples": True,
        "preview_examples": 5,
    }
    write_yaml(qwen_config, generated_qwen_config)

    qwen_commands = [
        (
            "build_qwen_format_success",
            [
                sys.executable,
                str(ROOT / "scripts" / "build_qwen_sft_format.py"),
                "--config",
                str(generated_qwen_config),
            ],
        ),
        (
            "inspect_qwen_success",
            [
                sys.executable,
                str(ROOT / "scripts" / "inspect_qwen_sft_format.py"),
                "--input",
                str(qwen_output_dir / "qwen_sft_tokenized_preview.jsonl"),
                "--messages",
                str(qwen_output_dir / "qwen_sft_messages.jsonl"),
                "--output-md",
                str(inspect_md_path),
                "--limit",
                "5",
                "--model-name-or-path",
                args.model_name_or_path,
            ],
        ),
    ]

    for key, command in qwen_commands:
        ok, detail = run_step(command, ROOT)
        summary[key] = ok
        if not ok:
            summary["error_message"] = detail
            warnings.append(f"{key} failed.")
            break

    stage2_summary_path = stage2_output_dir / "stage2_dataset_summary.json"
    qwen_summary_path = qwen_output_dir / "qwen_sft_format_summary.json"
    if stage2_summary_path.exists():
        stage2_summary = load_json_or_jsonl(stage2_summary_path)
        if isinstance(stage2_summary, dict):
            summary["num_total_teacher_episodes"] = stage2_summary.get("num_teacher_trajectories", 0)
            summary["num_teacher_success"] = stage2_summary.get("num_teacher_success", 0)
            summary["num_sft_candidates"] = stage2_summary.get("num_sft_candidates", 0)
    else:
        warnings.append(f"Missing stage2 summary: {stage2_summary_path}")

    if not qwen_summary_path.exists():
        warnings.append(f"Missing qwen summary: {qwen_summary_path}")

    save_json(summary, run_summary_path)
    run_summary_md_path.write_text(render_summary_md(summary), encoding="utf-8")
    logger.info(f"Saved data expansion summary to {run_summary_path}")
    logger.info(f"Summary: {summary}")
    return 0 if not summary["error_message"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
