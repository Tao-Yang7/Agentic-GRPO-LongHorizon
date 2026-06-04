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

logger = get_logger("stage3_5.ready")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Ready Report",
        "",
        f"- ready: `{result.get('ready')}`",
        "",
    ]
    if result.get("blocking_issues"):
        lines.extend(["## Blocking Issues", ""])
        lines.extend([f"- {item}" for item in result["blocking_issues"]])
        lines.append("")
    if result.get("warnings"):
        lines.extend(["## Warnings", ""])
        lines.extend([f"- {item}" for item in result["warnings"]])
        lines.append("")
    lines.extend(["## Recommended Next Command", "", f"`{result.get('recommended_next_command', '')}`", ""])
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize whether Stage 3.5 is ready to run.")
    parser.add_argument("--env-check", type=Path, required=True)
    parser.add_argument("--endpoint-check", type=Path, required=True)
    parser.add_argument("--tool-check", type=Path, required=True)
    parser.add_argument("--routing-check", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    env_check = load_json_or_jsonl(resolve_from_root(args.env_check))
    endpoint_check = load_json_or_jsonl(resolve_from_root(args.endpoint_check))
    tool_check = load_json_or_jsonl(resolve_from_root(args.tool_check))
    routing_check = load_json_or_jsonl(resolve_from_root(args.routing_check))
    output_path = resolve_from_root(args.output)

    blocking: list[str] = []
    warnings: list[str] = []

    if isinstance(env_check, dict) and env_check.get("errors"):
        blocking.extend(str(item) for item in env_check["errors"])
    if isinstance(endpoint_check, dict) and not endpoint_check.get("chat_success", False):
        blocking.append("Endpoint check failed: chat_success=false")
    if isinstance(tool_check, dict) and not tool_check.get("tool_call_success", False):
        blocking.append("Tool-calling smoke test failed: tool_call_success=false")
    if isinstance(routing_check, dict):
        for warning in routing_check.get("warnings", []):
            if "Potential route collision" in str(warning):
                if routing_check.get("severity") == "blocking":
                    blocking.append(str(warning))
                else:
                    warnings.append(str(warning))
            else:
                warnings.append(str(warning))

    ready = len(blocking) == 0
    next_cmd = "python scripts/run_stage3_5_eval.py --configs configs/stage3_5_qwen_base_eval_3tasks.yaml --run-diagnostics"
    result = {
        "ready": ready,
        "blocking_issues": blocking,
        "warnings": warnings,
        "recommended_next_command": next_cmd,
    }
    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_md(result), encoding="utf-8")
    logger.info(f"Saved ready report to {output_path}")
    return 0 if ready else 1


if __name__ == "__main__":
    raise SystemExit(main())
