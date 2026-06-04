from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.endpoint_check")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def render_md(result: dict[str, Any]) -> str:
    return "\n".join(
        [
            "# vLLM Endpoint Check",
            "",
            f"- base_url: `{result.get('base_url')}`",
            f"- model: `{result.get('model')}`",
            f"- models_list_success: `{result.get('models_list_success')}`",
            f"- model_found: `{result.get('model_found')}`",
            f"- chat_success: `{result.get('chat_success')}`",
            f"- response_preview: {result.get('response_preview') or ''}",
            f"- error: {result.get('error') or ''}",
            "",
        ]
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check a local OpenAI-compatible vLLM endpoint.")
    parser.add_argument("--base-url", type=str, required=True, help="OpenAI-compatible /v1 base URL.")
    parser.add_argument("--model", type=str, required=True, help="Expected served model name.")
    parser.add_argument("--api-key", type=str, required=True, help="API key for the endpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_path = resolve_from_root(args.output)
    result: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.model,
        "models_list_success": False,
        "model_found": False,
        "chat_success": False,
        "response_preview": "",
        "error": None,
    }
    try:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Stage 3.5 endpoint check requires `openai`. Install it with `pip install openai`.") from exc

        client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=120)
        try:
            models = client.models.list()
            result["models_list_success"] = True
            model_ids = [model.id for model in getattr(models, "data", [])]
            result["model_found"] = args.model in model_ids
        except Exception as exc:
            result["error"] = f"models.list failed: {exc}"

        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": "Say OK."}],
            temperature=0,
            max_tokens=16,
        )
        result["chat_success"] = True
        preview = response.choices[0].message.content if response.choices else ""
        result["response_preview"] = (preview or "")[:200]
    except Exception as exc:
        result["error"] = str(exc)

    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_md(result), encoding="utf-8")
    logger.info(f"Saved endpoint check to {output_path}")
    return 0 if result["chat_success"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
