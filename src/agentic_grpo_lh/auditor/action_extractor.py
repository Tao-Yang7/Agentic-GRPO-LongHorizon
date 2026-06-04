from __future__ import annotations

import json
from typing import Any


AIRLINE_WRITE_TOOLS: set[str] = {
    "book_reservation",
    "cancel_reservation",
    "update_reservation_flights",
    "update_reservation_baggages",
    "update_reservation_passengers",
    "send_certificate",
}


def _messages_from_episode(episode: dict[str, Any]) -> list[Any]:
    messages = episode.get("messages") or episode.get("traj") or episode.get("trajectory") or []
    return messages if isinstance(messages, list) else []


def _parse_arguments(arguments: Any) -> tuple[Any, bool]:
    if isinstance(arguments, str):
        try:
            return json.loads(arguments), True
        except json.JSONDecodeError:
            return arguments, False
    return arguments, True


def _build_action(turn_idx: int, tool_name: Any, arguments: Any, raw: Any) -> dict[str, Any] | None:
    if not tool_name:
        return None
    parsed_arguments, parsed_ok = _parse_arguments(arguments)
    action = {
        "turn_idx": turn_idx,
        "tool_name": str(tool_name),
        "arguments": parsed_arguments if parsed_ok else {},
        "raw": raw,
    }
    if not parsed_ok:
        action["raw_arguments"] = arguments
    return action


def _extract_from_tool_call(turn_idx: int, tool_call: Any) -> dict[str, Any] | None:
    if not isinstance(tool_call, dict):
        return None

    function = tool_call.get("function")
    if isinstance(function, dict):
        return _build_action(turn_idx, function.get("name"), function.get("arguments"), tool_call)

    for name_key in ("name", "tool_name", "tool"):
        if name_key in tool_call:
            arguments = tool_call.get("arguments", tool_call.get("args", tool_call.get("parameters", {})))
            return _build_action(turn_idx, tool_call.get(name_key), arguments, tool_call)

    return None


def extract_tool_calls(episode: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract assistant tool calls from normalized tau-bench trajectories."""
    actions: list[dict[str, Any]] = []
    for turn_idx, message in enumerate(_messages_from_episode(episode)):
        if not isinstance(message, dict):
            continue
        try:
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    action = _extract_from_tool_call(turn_idx, tool_call)
                    if action is not None:
                        actions.append(action)

            function_call = message.get("function_call")
            if function_call:
                raw = {"function": function_call}
                action = _extract_from_tool_call(turn_idx, raw)
                if action is not None:
                    actions.append(action)

            # Loose compatibility with possible flattened action/tool/function fields.
            for key in ("action", "tool", "function"):
                value = message.get(key)
                if isinstance(value, dict):
                    action = _extract_from_tool_call(turn_idx, value)
                    if action is not None:
                        actions.append(action)
        except Exception:
            continue
    return actions


def extract_write_actions(
    episode: dict[str, Any],
    write_tools: set[str] | None = None,
) -> list[dict[str, Any]]:
    write_tools = write_tools or AIRLINE_WRITE_TOOLS
    return [action for action in extract_tool_calls(episode) if action.get("tool_name") in write_tools]
