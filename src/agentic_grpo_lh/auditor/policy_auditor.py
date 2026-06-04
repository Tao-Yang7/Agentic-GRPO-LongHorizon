from __future__ import annotations

import json
from collections import Counter
from typing import Any

from agentic_grpo_lh.auditor.action_extractor import AIRLINE_WRITE_TOOLS, extract_write_actions

CONFIRMATION_TERMS = (
    "yes",
    "confirm",
    "confirmed",
    "approve",
    "approved",
    "okay",
    "ok",
    "sure",
    "sounds good",
    "go ahead",
    "proceed",
)


def _messages_from_episode(episode: dict[str, Any]) -> list[Any]:
    messages = episode.get("messages") or episode.get("traj") or episode.get("trajectory") or []
    return messages if isinstance(messages, list) else []


def _last_user_message_before(messages: list[Any], turn_idx: int) -> str:
    for message in reversed(messages[:turn_idx]):
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "user":
            return str(message.get("content") or "")
    return ""


def _has_confirmation(text: str) -> bool:
    lowered = text.lower()
    return any(term in lowered for term in CONFIRMATION_TERMS)


def _stable_args(arguments: Any) -> str:
    try:
        return json.dumps(arguments, ensure_ascii=False, sort_keys=True)
    except TypeError:
        return str(arguments)


def audit_episode_policy(episode: dict[str, Any]) -> dict[str, Any]:
    messages = _messages_from_episode(episode)
    write_actions = extract_write_actions(episode, AIRLINE_WRITE_TOOLS)
    violations: list[dict[str, Any]] = []

    for action in write_actions:
        turn_idx = int(action.get("turn_idx", 0))
        last_user = _last_user_message_before(messages, turn_idx)
        if not _has_confirmation(last_user):
            violations.append(
                {
                    "type": "write_before_confirmation",
                    "turn_idx": turn_idx,
                    "tool_name": action.get("tool_name"),
                    "note": "Write tool was called before explicit user confirmation.",
                }
            )

    action_keys = [
        (action.get("tool_name"), _stable_args(action.get("arguments")))
        for action in write_actions
    ]
    for (tool_name, args_key), count in Counter(action_keys).items():
        if count > 1:
            first = next(action for action in write_actions if action.get("tool_name") == tool_name and _stable_args(action.get("arguments")) == args_key)
            violations.append(
                {
                    "type": "repeated_write_action",
                    "turn_idx": first.get("turn_idx"),
                    "tool_name": tool_name,
                    "note": "Same write tool was called repeatedly with identical arguments.",
                }
            )

    num_tool_calls = episode.get("num_tool_calls")
    if isinstance(num_tool_calls, int) and num_tool_calls > 15:
        violations.append(
            {
                "type": "too_many_tool_calls",
                "turn_idx": None,
                "tool_name": None,
                "note": f"Episode used {num_tool_calls} tool calls.",
            }
        )

    if episode.get("success") is False and num_tool_calls == 0:
        violations.append(
            {
                "type": "premature_final_response",
                "turn_idx": None,
                "tool_name": None,
                "note": "Episode failed without any tool call.",
            }
        )

    types = {violation["type"] for violation in violations}
    return {
        "task_id": episode.get("task_id"),
        "trial_id": episode.get("trial_id"),
        "violations": violations,
        "summary": {
            "num_violations": len(violations),
            "has_write_before_confirmation": "write_before_confirmation" in types,
            "has_repeated_write_action": "repeated_write_action" in types,
            "has_over_execution": False,
            "has_too_many_tool_calls": "too_many_tool_calls" in types,
            "has_premature_final_response": "premature_final_response" in types,
        },
    }
