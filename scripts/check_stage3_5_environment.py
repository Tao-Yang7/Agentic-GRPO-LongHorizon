from __future__ import annotations

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.env_check")


def resolve_path(path_value: str | Path | None, project_root: Path | None = None) -> Path | None:
    if path_value is None:
        return None
    path = Path(path_value)
    if path.is_absolute():
        return path
    if project_root is not None:
        return (project_root / path).resolve()
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static environment check for Stage 3.5.")
    parser.add_argument("--project-root", type=Path, required=True, help="Project root path.")
    parser.add_argument("--base-model-path", type=Path, required=True, help="Base model directory.")
    parser.add_argument("--adapter-path", type=Path, required=True, help="Adapter output directory.")
    parser.add_argument("--tau-bench-dir", type=Path, default=None, help="Optional tau-bench directory override.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args()


def tokenizer_files_ok(model_dir: Path) -> bool:
    if (model_dir / "tokenizer.json").exists():
        return True
    return (model_dir / "vocab.json").exists() and (model_dir / "merges.txt").exists()


def render_md(result: dict[str, Any]) -> str:
    lines = [
        "# Stage 3.5 Environment Check",
        "",
        f"- ok: `{result.get('ok')}`",
        "",
        "## Checks",
        "",
        "```json",
        __import__("json").dumps(result.get("checks", {}), ensure_ascii=False, indent=2),
        "```",
        "",
    ]
    if result.get("warnings"):
        lines.extend(["## Warnings", ""])
        lines.extend([f"- {warning}" for warning in result["warnings"]])
        lines.append("")
    if result.get("errors"):
        lines.extend(["## Errors", ""])
        lines.extend([f"- {error}" for error in result["errors"]])
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    args = parse_args()
    project_root = resolve_path(args.project_root)
    assert project_root is not None
    tau_bench_dir = resolve_path(args.tau_bench_dir, project_root.parent) if args.tau_bench_dir else (project_root.parent / "tau-bench").resolve()
    base_model_path = resolve_path(args.base_model_path)
    adapter_path = resolve_path(args.adapter_path, project_root)
    output_path = resolve_path(args.output)
    assert base_model_path is not None and adapter_path is not None and output_path is not None

    warnings: list[str] = []
    errors: list[str] = []
    checks: dict[str, Any] = {}

    checks["project_root"] = {"path": str(project_root), "exists": project_root.exists()}
    if not project_root.exists():
        errors.append(f"Project root does not exist: {project_root}")

    checks["tau_bench_dir"] = {"path": str(tau_bench_dir), "exists": tau_bench_dir.exists()}
    if not tau_bench_dir.exists():
        errors.append(f"tau-bench directory does not exist: {tau_bench_dir}")

    model_checks = {
        "path": str(base_model_path),
        "exists": base_model_path.exists(),
        "config_json": (base_model_path / "config.json").exists(),
        "tokenizer_config_json": (base_model_path / "tokenizer_config.json").exists(),
        "tokenizer_files_ok": tokenizer_files_ok(base_model_path),
        "safetensors_count": len(list(base_model_path.glob("*.safetensors"))),
    }
    checks["base_model"] = model_checks
    if not model_checks["exists"]:
        errors.append(f"Base model path does not exist: {base_model_path}")
    else:
        if not model_checks["config_json"]:
            errors.append("Base model missing config.json")
        if not model_checks["tokenizer_config_json"]:
            errors.append("Base model missing tokenizer_config.json")
        if not model_checks["tokenizer_files_ok"]:
            errors.append("Base model missing tokenizer files")
        if model_checks["safetensors_count"] < 1:
            errors.append("Base model missing safetensors weights")

    adapter_checks = {
        "path": str(adapter_path),
        "exists": adapter_path.exists(),
        "adapter_config_json": (adapter_path / "adapter_config.json").exists(),
        "adapter_model_safetensors": (adapter_path / "adapter_model.safetensors").exists(),
        "training_meta_json": (adapter_path / "training_meta.json").exists(),
        "train_results_json": (adapter_path / "train_results.json").exists(),
    }
    if adapter_checks["training_meta_json"]:
        try:
            adapter_checks["training_meta_preview"] = load_json_or_jsonl(adapter_path / "training_meta.json")
        except Exception as exc:
            warnings.append(f"Could not read training_meta.json: {exc}")
    if adapter_checks["train_results_json"]:
        try:
            adapter_checks["train_results_preview"] = load_json_or_jsonl(adapter_path / "train_results.json")
        except Exception as exc:
            warnings.append(f"Could not read train_results.json: {exc}")
    checks["adapter"] = adapter_checks
    if not adapter_checks["exists"]:
        errors.append(f"Adapter path does not exist: {adapter_path}")
    else:
        if not adapter_checks["adapter_config_json"]:
            errors.append("Adapter missing adapter_config.json")
        if not adapter_checks["adapter_model_safetensors"]:
            errors.append("Adapter missing adapter_model.safetensors")

    imports = {}
    for name in ["openai", "yaml", "pandas", "rich"]:
        imports[name] = importlib.util.find_spec(name) is not None
        if not imports[name]:
            warnings.append(f"Python package not found: {name}")
    checks["python_imports"] = imports

    vllm_path = shutil.which("vllm")
    checks["vllm"] = {"available": bool(vllm_path), "path": vllm_path}
    if not vllm_path:
        warnings.append("vllm command not found in PATH.")

    checks["env_vars"] = {
        "OPENAI_API_KEY_exists": bool(__import__("os").environ.get("OPENAI_API_KEY")),
        "OPENAI_BASE_URL_exists": bool(__import__("os").environ.get("OPENAI_BASE_URL")),
        "OPENAI_API_BASE_exists": bool(__import__("os").environ.get("OPENAI_API_BASE")),
    }

    try:
        import torch

        gpu_info: dict[str, Any] = {
            "torch_imported": True,
            "cuda_available": bool(torch.cuda.is_available()),
            "device_count": int(torch.cuda.device_count()) if torch.cuda.is_available() else 0,
            "devices": [],
        }
        if torch.cuda.is_available():
            for idx in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(idx)
                gpu_info["devices"].append(
                    {
                        "index": idx,
                        "name": props.name,
                        "memory_total_gb": round(props.total_memory / (1024**3), 2),
                    }
                )
        checks["gpu"] = gpu_info
    except Exception as exc:
        warnings.append(f"torch import/GPU inspection failed: {exc}")
        checks["gpu"] = {"torch_imported": False}

    result = {"ok": len(errors) == 0, "checks": checks, "warnings": warnings, "errors": errors}
    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_md(result), encoding="utf-8")
    logger.info(f"Saved Stage 3.5 environment check to {output_path}")
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
