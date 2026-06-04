from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

import sys

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.smoke")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smoke test local Qwen OpenAI-compatible tool calling.")
    parser.add_argument("--base-url", type=str, required=True, help="OpenAI-compatible /v1 base URL.")
    parser.add_argument("--model", type=str, required=True, help="Served model name.")
    parser.add_argument("--api-key", type=str, required=True, help="Dummy or actual API key for the endpoint.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON path.")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=256, help="Max completion tokens.")
    parser.add_argument("--timeout", type=float, default=120.0, help="Request timeout in seconds.")
    return parser.parse_args()


def render_markdown(result: dict[str, Any]) -> str:
    tool_calls = result.get("tool_calls", [])
    lines = [
        "# Tool Calling Smoke Test",
        "",
        f"- base_url: `{result.get('base_url')}`",
        f"- model: `{result.get('model')}`",
        f"- status: `{result.get('status')}`",
        f"- tool_call_success: `{result.get('tool_call_success')}`",
        f"- tool_calls_count: `{result.get('tool_calls_count')}`",
        f"- finish_reason: `{result.get('finish_reason')}`",
        f"- diagnosis: {result.get('diagnosis') or ''}",
        "",
        "## Tool Calls",
        "",
        "```json",
        json.dumps(tool_calls, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Content Preview",
        "",
        result.get("content_preview") or "",
        "",
        "## Next Steps",
        "",
    ]
    if result.get("tool_call_success"):
        lines.append("- Tool calling looks structurally valid. Proceed to Stage 3.5 eval.")
    elif result.get("status") == "tool_call_in_content_only":
        lines.append("- The model described a tool call in text, but did not return structured `message.tool_calls`. Check vLLM tool parser settings.")
    elif result.get("status") == "no_tool_calls":
        lines.append("- No tool call was returned. Check `--enable-auto-tool-choice`, parser configuration, and served model compatibility.")
    else:
        lines.append("- Resolve the endpoint or schema error before continuing to tau-bench.")
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    output_path = resolve_from_root(args.output)
    result: dict[str, Any] = {
        "base_url": args.base_url,
        "model": args.model,
        "tool_call_success": False,
        "tool_call_in_content_only": False,
        "tool_calls_count": 0,
        "tool_calls": [],
        "warnings": [],
        "status": "endpoint_error",
        "diagnosis": "",
        "content_preview": "",
        "finish_reason": None,
        "raw_response_slim": None,
        "raw_response": None,
        "error": None,
    }
    try:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "Stage 3.5 smoke test requires the openai Python package. "
                "Please install it with `pip install openai`."
            ) from exc

        client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
        response = client.chat.completions.create(
            model=args.model,
            messages=[{"role": "user", "content": "What is the weather in Taipei? Use the provided tool."}],
            tools=[
                {
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "description": "Get the current weather for a city.",
                        "parameters": {
                            "type": "object",
                            "properties": {"city": {"type": "string"}},
                            "required": ["city"],
                        },
                    },
                }
            ],
            tool_choice="auto",
            temperature=args.temperature,
            max_tokens=args.max_tokens,
        )
        result["raw_response"] = response.model_dump()
        choice0 = response.choices[0] if response.choices else None
        message = choice0.message if choice0 is not None else None
        result["finish_reason"] = getattr(choice0, "finish_reason", None)
        result["raw_response_slim"] = {
            "id": getattr(response, "id", None),
            "model": getattr(response, "model", None),
            "finish_reason": result["finish_reason"],
            "message": {
                "role": getattr(message, "role", None) if message is not None else None,
                "content": getattr(message, "content", None) if message is not None else None,
                "tool_calls": [
                    call.model_dump() if hasattr(call, "model_dump") else call
                    for call in (getattr(message, "tool_calls", None) or [])
                ] if message is not None else [],
            },
        }
        choice = message
        tool_calls = getattr(choice, "tool_calls", None) if choice is not None else None
        content = getattr(choice, "content", None) if choice is not None else None
        if isinstance(content, str):
            result["content_preview"] = content[:500]
        if tool_calls:
            normalized_calls = [call.model_dump() if hasattr(call, "model_dump") else call for call in tool_calls]
            result["tool_calls"] = normalized_calls
            result["tool_calls_count"] = len(normalized_calls)
            invalid_shape = False
            for call in normalized_calls:
                function = call.get("function") if isinstance(call, dict) else None
                arguments = function.get("arguments") if isinstance(function, dict) else None
                if not isinstance(function, dict) or not function.get("name"):
                    invalid_shape = True
                if isinstance(arguments, str):
                    try:
                        json.loads(arguments)
                    except Exception:
                        result["warnings"].append("arguments_json_parse_failed")
                elif arguments is None:
                    invalid_shape = True
            if invalid_shape:
                result["status"] = "invalid_tool_call_shape"
                result["diagnosis"] = "Structured tool_calls were returned, but their shape is incomplete or inconsistent."
            else:
                result["tool_call_success"] = True
                result["status"] = "success"
                result["diagnosis"] = "Structured OpenAI-format tool_calls were returned."
        elif isinstance(content, str) and any(token in content.lower() for token in ["tool_call", "get_weather", "function", "\"city\""]):
            result["tool_call_in_content_only"] = True
            result["status"] = "tool_call_in_content_only"
            result["diagnosis"] = "The model mentioned a tool call in plain text, but did not emit structured message.tool_calls."
        else:
            result["status"] = "no_tool_calls"
            result["diagnosis"] = "The model responded without any tool call."
    except Exception as exc:
        result["error"] = str(exc)
        result["status"] = "endpoint_error"
        result["diagnosis"] = "The endpoint request failed."

    save_json(result, output_path)
    output_path.with_suffix(".md").write_text(render_markdown(result), encoding="utf-8")
    if result["error"]:
        logger.warning(f"Smoke test failed: {result['error']}")
        return 1
    if not result["tool_call_success"]:
        logger.warning("Smoke test completed but no structured tool_calls were returned.")
    logger.info(f"Saved tool-calling smoke test to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
