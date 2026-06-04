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

logger = get_logger("stage3_5.eval_output_check")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def classify_log_text(text: str) -> list[str]:
    checks = {
        "AuthenticationError": ["authenticationerror", "incorrect api key", "invalid_api_key"],
        "Connection refused": ["connection refused", "apiconnectionerror", "connection error"],
        "model not found": ["model not found", "404", "not found"],
        "tool call parsing error": ["tool", "parse", "parser"],
        "timeout": ["timeout", "timed out"],
        "CUDA OOM": ["cuda out of memory", "oom"],
        "LiteLLM provider error": ["litellm", "provider"],
        "ContextWindowExceededError": ["contextwindowexceedederror", "maximum context length"],
    }
    lower = text.lower()
    found = []
    for name, patterns in checks.items():
        if all(part in lower for part in patterns[:1]) and any(pattern in lower for pattern in patterns):
            found.append(name)
    return found


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Eval Output Check",
        "",
        f"- output_dir: `{result.get('output_dir')}`",
        f"- total_episodes: `{result.get('summary', {}).get('total_episodes')}`",
        f"- blocking_issues: `{len(result.get('blocking_issues', []))}`",
        "",
    ]
    if result.get("blocking_issues"):
        lines.extend(["## Blocking Issues", ""])
        lines.extend([f"- {item}" for item in result["blocking_issues"]])
        lines.append("")
    if result.get("stderr_classification"):
        lines.extend(["## log classification", ""])
        lines.extend([f"- {item}" for item in result["log_classification"]])
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Stage 3.5 eval outputs.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Eval output directory.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = resolve_from_root(args.output_dir)
    output_path = resolve_from_root(args.output)
    blocking: list[str] = []
    checks: dict[str, Any] = {"output_dir_exists": output_dir.exists()}
    files = ["run_meta.json", "run_stdout.log", "run_stderr.log", "summary.json", "trajectories.jsonl", "failed_cases.jsonl"]
    for name in files:
        checks[name] = (output_dir / name).exists()

    summary = {}
    run_meta = {}
    stderr_text = ""
    stdout_text = ""
    if checks["summary.json"]:
        summary = load_json_or_jsonl(output_dir / "summary.json")
        if isinstance(summary, dict) and summary.get("total_episodes", 0) == 0:
            blocking.append("summary.total_episodes == 0")
    else:
        blocking.append("summary.json missing")

    if checks["run_meta.json"]:
        run_meta = load_json_or_jsonl(output_dir / "run_meta.json")
    else:
        blocking.append("run_meta.json missing")

    if checks["run_stderr.log"]:
        stderr_text = (output_dir / "run_stderr.log").read_text(encoding="utf-8", errors="replace")
    if checks["run_stdout.log"]:
        stdout_text = (output_dir / "run_stdout.log").read_text(encoding="utf-8", errors="replace")

    log_classification = classify_log_text("\n".join([stdout_text, stderr_text]))
    if isinstance(summary, dict):
        total_episodes = summary.get("total_episodes", 0) or 0
        avg_turns = summary.get("avg_turns", 0) or 0
        if total_episodes > 0 and avg_turns == 0 and "ContextWindowExceededError" in log_classification:
            blocking.append("All evaluated episodes failed before any turns due to context window overflow.")

    result = {
        "output_dir": str(output_dir),
        "checks": checks,
        "summary": summary if isinstance(summary, dict) else {},
        "run_meta": {
            "effective_model_provider": run_meta.get("effective_model_provider") if isinstance(run_meta, dict) else None,
            "effective_agent_model": run_meta.get("effective_agent_model") if isinstance(run_meta, dict) else None,
            "agent_base_url": run_meta.get("agent_base_url") if isinstance(run_meta, dict) else None,
            "openai_compatible_mode": run_meta.get("openai_compatible_mode") if isinstance(run_meta, dict) else None,
            "return_code": run_meta.get("return_code") if isinstance(run_meta, dict) else None,
            "success": run_meta.get("success") if isinstance(run_meta, dict) else None,
        },
        "log_classification": log_classification,
        "blocking_issues": blocking,
    }
    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_md(result), encoding="utf-8")
    logger.info(f"Saved eval output check to {output_path}")
    return 0 if not blocking else 1


if __name__ == "__main__":
    raise SystemExit(main())
