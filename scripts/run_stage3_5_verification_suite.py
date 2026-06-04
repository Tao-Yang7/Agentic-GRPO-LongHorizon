from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys as _sys

SRC = ROOT / "src"
if str(SRC) not in _sys.path:
    _sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.verify_suite")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def run_step(cmd: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            return False, (completed.stderr.strip() or completed.stdout.strip() or f"return_code={completed.returncode}")[-4000:]
        return True, ""
    except Exception as exc:
        return False, str(exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the Stage 3.5 verification suite without launching vLLM.")
    parser.add_argument("--name", type=str, required=True, help="Name prefix such as base or sft.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--base-url", type=str, required=True)
    parser.add_argument("--model", type=str, required=True)
    parser.add_argument("--api-key", type=str, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--base-model-path", type=Path, required=True)
    parser.add_argument("--adapter-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Verification Suite Summary",
        "",
        f"- name: `{summary.get('name')}`",
        f"- ready: `{summary.get('ready')}`",
        "",
        "| step | success |",
        "|---|---|",
    ]
    for step, success in summary.get("steps", {}).items():
        lines.append(f"| {step} | {success} |")
    if summary.get("errors"):
        lines.extend(["", "## Errors", ""])
        lines.extend([f"- {item}" for item in summary["errors"]])
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    output_dir = ensure_dir(resolve_from_root(args.output_dir))
    name = args.name
    paths = {
        "env_check": output_dir / f"{name}_environment_check.json",
        "endpoint_check": output_dir / f"{name}_endpoint_check.json",
        "tool_check": output_dir / f"{name}_tool_call_test.json",
        "routing_check": output_dir / f"{name}_routing_validation.json",
        "ready_check": output_dir / f"{name}_ready_report.json",
    }
    steps: dict[str, bool] = {}
    errors: list[str] = []

    commands = [
        ("env_check", [
            sys.executable, str(ROOT / "scripts" / "check_stage3_5_environment.py"),
            "--project-root", str(args.project_root),
            "--base-model-path", str(args.base_model_path),
            "--adapter-path", str(args.adapter_path),
            "--output", str(paths["env_check"]),
        ]),
        ("endpoint_check", [
            sys.executable, str(ROOT / "scripts" / "check_vllm_endpoint.py"),
            "--base-url", args.base_url,
            "--model", args.model,
            "--api-key", args.api_key,
            "--output", str(paths["endpoint_check"]),
        ]),
        ("tool_check", [
            sys.executable, str(ROOT / "scripts" / "test_local_qwen_tool_calling.py"),
            "--base-url", args.base_url,
            "--model", args.model,
            "--api-key", args.api_key,
            "--output", str(paths["tool_check"]),
        ]),
        ("routing_check", [
            sys.executable, str(ROOT / "scripts" / "validate_stage3_5_routing.py"),
            "--config", str(resolve_from_root(args.config)),
            "--output", str(paths["routing_check"]),
        ]),
        ("ready_check", [
            sys.executable, str(ROOT / "scripts" / "stage3_5_verify_ready.py"),
            "--env-check", str(paths["env_check"]),
            "--endpoint-check", str(paths["endpoint_check"]),
            "--tool-check", str(paths["tool_check"]),
            "--routing-check", str(paths["routing_check"]),
            "--output", str(paths["ready_check"]),
        ]),
    ]

    for step_name, cmd in commands:
        ok, err = run_step(cmd, ROOT)
        steps[step_name] = ok
        if not ok:
            errors.append(f"{step_name}: {err}")

    ready = False
    if paths["ready_check"].exists():
        try:
            from agentic_grpo_lh.utils.io import load_json_or_jsonl
            ready_data = load_json_or_jsonl(paths["ready_check"])
            if isinstance(ready_data, dict):
                ready = bool(ready_data.get("ready", False))
        except Exception as exc:
            errors.append(f"ready_check read failed: {exc}")

    summary = {"name": name, "ready": ready, "steps": steps, "errors": errors}
    summary_path = output_dir / "verification_suite_summary.json"
    save_json(summary, summary_path)
    summary_path.with_suffix(".md").write_text(render_md(summary), encoding="utf-8")
    logger.info(f"Saved verification suite summary to {summary_path}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
