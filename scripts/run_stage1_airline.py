from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_yaml, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage1.run")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def resolve_agent_provider_and_model(config: dict[str, Any]) -> tuple[str, str, bool]:
    provider = str(config["agent_provider"])
    model = str(config.get("agent_model_for_litellm") or config["agent_model"])
    if provider == "openai_compatible":
        provider = str(config.get("agent_provider_for_litellm") or "hosted_vllm")
        if not config.get("agent_model_for_litellm"):
            model = f"{provider}/{config['agent_model']}"
        return provider, model, True
    return provider, model, False


def build_tau_bench_command(config: dict[str, Any], run_py: Path) -> list[str]:
    task_ids = config.get("task_ids", [])
    if not isinstance(task_ids, list):
        raise ValueError("config.task_ids must be a list, e.g. [0, 1, 2]")

    effective_provider, effective_model, _ = resolve_agent_provider_and_model(config)

    command = [
        sys.executable,
        str(run_py),
        "--agent-strategy",
        str(config["agent_strategy"]),
        "--env",
        str(config["env"]),
        "--model",
        effective_model,
        "--model-provider",
        effective_provider,
        "--user-model",
        str(config["user_model"]),
        "--user-model-provider",
        str(config["user_provider"]),
        "--user-strategy",
        str(config["user_strategy"]),
        "--max-concurrency",
        str(config.get("max_concurrency", 1)),
    ]

    if config.get("temperature") is not None:
        command.extend(["--temperature", str(config["temperature"])])

    if config.get("num_trials") is not None:
        command.extend(["--num-trials", str(config["num_trials"])])

    if task_ids:
        command.append("--task-ids")
        command.extend(str(task_id) for task_id in task_ids)

    return command


def build_subprocess_env(config: dict[str, Any]) -> dict[str, str]:
    env = os.environ.copy()
    effective_provider, effective_model, openai_compatible_mode = resolve_agent_provider_and_model(config)
    if not openai_compatible_mode:
        return env

    base_url = config.get("agent_base_url")
    api_key = str(config.get("agent_api_key", "dummy"))
    if not base_url:
        raise ValueError("agent_base_url is required when agent_provider=openai_compatible")

    provider_upper = effective_provider.upper()
    env[f"{provider_upper}_API_BASE"] = str(base_url)
    env[f"{provider_upper}_API_KEY"] = api_key

    # Only opt into OpenAI-style global env overrides when explicitly requested,
    # because they may also affect the OpenAI-backed user simulator.
    if bool(config.get("openai_compatible_use_openai_env", False)):
        env["OPENAI_API_KEY"] = api_key
        env["OPENAI_BASE_URL"] = str(base_url)
        env["OPENAI_API_BASE"] = str(base_url)

    # If the agent endpoint is local, make sure outbound proxies do not intercept
    # localhost traffic. Otherwise the remote user-simulator proxy setup can route
    # agent requests through the proxy and produce misleading 502 errors.
    parsed = urlparse(str(base_url))
    local_hosts = {"127.0.0.1", "localhost", "0.0.0.0"}
    if parsed.hostname in local_hosts:
        no_proxy_hosts = {"127.0.0.1", "localhost", "0.0.0.0"}
        if parsed.hostname:
            no_proxy_hosts.add(parsed.hostname)
        for key in ("NO_PROXY", "no_proxy"):
            existing = {
                item.strip()
                for item in env.get(key, "").split(",")
                if item.strip()
            }
            env[key] = ",".join(sorted(existing | no_proxy_hosts))
    return env


def is_local_agent_base_url(config: dict[str, Any]) -> bool:
    base_url = config.get("agent_base_url")
    if not base_url:
        return False
    parsed = urlparse(str(base_url))
    return parsed.hostname in {"127.0.0.1", "localhost", "0.0.0.0"}


def snapshot_result_files(tau_bench_dir: Path) -> set[Path]:
    suffixes = {".json", ".jsonl", ".csv", ".pkl", ".pickle"}
    return {
        path.resolve()
        for path in tau_bench_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in suffixes
    }


def collect_new_result_files(before: set[Path], tau_bench_dir: Path, output_dir: Path) -> list[str]:
    after = snapshot_result_files(tau_bench_dir)
    new_files = sorted(after - before)
    copied: list[str] = []
    if not new_files:
        return copied

    results_dir = ensure_dir(output_dir / "tau_bench_results")
    for src in new_files:
        try:
            rel = src.relative_to(tau_bench_dir)
        except ValueError:
            rel = Path(src.name)
        dst = results_dir / rel
        ensure_dir(dst.parent)
        shutil.copy2(src, dst)
        copied.append(str(dst))
    return copied


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 1 tau-bench airline baseline evaluation.")
    parser.add_argument("--config", type=Path, required=True, help="Path to Stage 1 YAML config.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config_path = resolve_from_root(args.config)
    config = load_yaml(config_path)

    tau_bench_dir = resolve_from_root(config["tau_bench_dir"])
    run_py = tau_bench_dir / "run.py"
    output_dir = resolve_from_root(config["output_dir"])
    ensure_dir(output_dir)

    if not tau_bench_dir.exists():
        raise FileNotFoundError(f"tau_bench_dir does not exist: {tau_bench_dir}")
    if not run_py.exists():
        raise FileNotFoundError(f"tau-bench run.py not found: {run_py}")

    command = build_tau_bench_command(config, run_py)
    subprocess_env = build_subprocess_env(config)
    effective_provider, effective_model, openai_compatible_mode = resolve_agent_provider_and_model(config)
    logger.info("Running tau-bench command:")
    logger.info(" ".join(command))

    before_files = snapshot_result_files(tau_bench_dir)
    start_time = utc_now()
    completed = subprocess.run(
        command,
        cwd=tau_bench_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=subprocess_env,
    )
    end_time = utc_now()

    stdout_path = output_dir / "run_stdout.log"
    stderr_path = output_dir / "run_stderr.log"
    stdout_path.write_text(completed.stdout, encoding="utf-8")
    stderr_path.write_text(completed.stderr, encoding="utf-8")

    warnings: list[str] = []
    copied_files: list[str] = []
    try:
        copied_files = collect_new_result_files(before_files, tau_bench_dir, output_dir)
        if not copied_files:
            warnings.append(
                "Could not automatically locate new tau-bench result files. "
                "Check run_stdout.log, run_stderr.log, and the tau-bench directory manually."
            )
    except Exception as exc:
        warnings.append(f"Failed to collect tau-bench result files: {exc}")

    meta = {
        "config": config,
        "command": command,
        "start_time": start_time,
        "end_time": end_time,
        "return_code": completed.returncode,
        "success": completed.returncode == 0,
        "effective_model_provider": effective_provider,
        "effective_agent_model": effective_model,
        "agent_base_url": config.get("agent_base_url"),
        "openai_compatible_mode": openai_compatible_mode,
        "no_proxy_for_local_agent": is_local_agent_base_url(config),
        "stdout_log": str(stdout_path),
        "stderr_log": str(stderr_path),
        "copied_result_files": copied_files,
        "warnings": warnings,
    }
    save_json(meta, output_dir / "run_meta.json")

    if completed.returncode != 0:
        logger.error(f"tau-bench failed with return code {completed.returncode}.")
        logger.error(f"stdout saved to: {stdout_path}")
        logger.error(f"stderr saved to: {stderr_path}")
        if completed.stderr.strip():
            logger.error(completed.stderr.strip()[-4000:])
        return completed.returncode

    if warnings:
        for warning in warnings:
            logger.warning(warning)
    logger.info(f"Stage 1 run finished. Logs and metadata saved to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
