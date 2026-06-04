from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from run_stage1_airline import build_subprocess_env, build_tau_bench_command, resolve_agent_provider_and_model
from agentic_grpo_lh.utils.io import load_yaml, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.routing")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Routing Validation",
        "",
        f"- effective_model_provider: `{result.get('effective_model_provider')}`",
        f"- effective_agent_model: `{result.get('effective_agent_model')}`",
        f"- agent_base_url: `{result.get('agent_base_url')}`",
        f"- openai_compatible_mode: `{result.get('openai_compatible_mode')}`",
        f"- severity: `{result.get('severity')}`",
        "",
        "## Env Injection",
        "",
        "```json",
        json.dumps(result.get("env_vars_injected", {}), ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    if result.get("warnings"):
        lines.extend(["## Warnings", ""])
        lines.extend([f"- {warning}" for warning in result["warnings"]])
        lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate Stage 3.5 agent/user routing without running tau-bench.")
    parser.add_argument("--config", type=Path, required=True, help="Stage 3.5 eval config path.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_from_root(args.config)
    output_path = resolve_from_root(args.output)
    config = load_yaml(config_path)
    run_py = resolve_from_root(config["tau_bench_dir"]) / "run.py"
    effective_provider, effective_model, openai_compatible_mode = resolve_agent_provider_and_model(config)
    env = build_subprocess_env(config)

    injected = {k: env[k] for k in sorted(env) if any(tag in k for tag in ["HOSTED_VLLM_", "OPENAI_"])}
    warnings: list[str] = []
    severity = "info"

    if str(config.get("agent_provider")) != "openai_compatible":
        warnings.append("agent_provider is not openai_compatible; this validation is less relevant.")
    if not config.get("agent_base_url"):
        warnings.append("agent_base_url is missing.")
        severity = "blocking"
    if str(config.get("user_provider")) != "openai" or str(config.get("user_model")) != "gpt-4o":
        warnings.append("user simulator is not configured as openai/gpt-4o.")

    if any(key in injected for key in ["OPENAI_BASE_URL", "OPENAI_API_BASE"]):
        warnings.append("Potential route collision: OPENAI_BASE_URL may affect both agent and user simulator.")
        severity = "warning"
    else:
        warnings.append("Routing appears isolated.")

    result = {
        "effective_model_provider": effective_provider,
        "effective_agent_model": effective_model,
        "agent_base_url": config.get("agent_base_url"),
        "openai_compatible_mode": openai_compatible_mode,
        "effective_command": build_tau_bench_command(config, run_py),
        "env_vars_injected": injected,
        "warnings": warnings,
        "severity": severity,
    }
    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_md(result), encoding="utf-8")
    logger.info(f"Saved routing validation to {output_path}")
    return 0 if severity != "blocking" else 1


if __name__ == "__main__":
    raise SystemExit(main())
