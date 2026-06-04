from __future__ import annotations

import json
from typing import Any


def _to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False)
    except TypeError:
        return str(value)


def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    return _to_text(value)


def _normalize_tool_call(tool_call: Any, idx: int) -> dict[str, Any] | None:
    if not isinstance(tool_call, dict):
        return None

    function = tool_call.get("function")
    if isinstance(function, dict):
        name = function.get("name") or tool_call.get("name") or tool_call.get("tool_name")
        arguments = function.get("arguments", "")
    else:
        name = tool_call.get("name") or tool_call.get("tool_name") or tool_call.get("tool")
        arguments = tool_call.get("arguments", tool_call.get("args", tool_call.get("parameters", "")))

    if not name:
        return None

    if isinstance(arguments, (dict, list)):
        arguments_text = json.dumps(_to_jsonable(arguments), ensure_ascii=False)
    else:
        arguments_text = _to_text(arguments)

    return {
        "id": str(tool_call.get("id") or f"call_{idx}"),
        "type": "function",
        "function": {
            "name": str(name),
            "arguments": arguments_text,
        },
    }


def normalize_messages_for_qwen(messages: list[dict]) -> list[dict]:
    normalized: list[dict[str, Any]] = []
    for idx, message in enumerate(messages):
        if not isinstance(message, dict):
            continue
        try:
            role = str(message.get("role") or "").lower()
            if role not in {"system", "user", "assistant", "tool"}:
                continue

            item: dict[str, Any] = {"role": role}
            content = message.get("content")

            if role == "assistant":
                tool_calls = message.get("tool_calls")
                normalized_calls: list[dict[str, Any]] = []
                if isinstance(tool_calls, list):
                    for call_idx, tool_call in enumerate(tool_calls):
                        normalized_call = _normalize_tool_call(tool_call, call_idx)
                        if normalized_call is not None:
                            normalized_calls.append(normalized_call)

                function_call = message.get("function_call")
                if function_call:
                    normalized_call = _normalize_tool_call({"id": f"call_{idx}", "function": function_call}, 0)
                    if normalized_call is not None:
                        normalized_calls.append(normalized_call)

                item["content"] = "" if content is None else _to_text(content)
                if normalized_calls:
                    item["tool_calls"] = normalized_calls
                normalized.append(_to_jsonable(item))
                continue

            if role == "tool":
                item["content"] = _to_text(content)
                if message.get("tool_call_id") is not None:
                    item["tool_call_id"] = _to_text(message.get("tool_call_id"))
                if message.get("name") is not None:
                    item["name"] = _to_text(message.get("name"))
                normalized.append(_to_jsonable(item))
                continue

            item["content"] = _to_text(content)
            normalized.append(_to_jsonable(item))
        except Exception:
            fallback_role = str(message.get("role") or "user").lower()
            normalized.append({"role": fallback_role, "content": _to_text(message.get("content"))})
    return normalized


def extract_assistant_turn_indices(messages: list[dict]) -> list[int]:
    indices: list[int] = []
    for idx, message in enumerate(messages):
        if isinstance(message, dict) and str(message.get("role") or "").lower() == "assistant":
            indices.append(idx)
    return indices
