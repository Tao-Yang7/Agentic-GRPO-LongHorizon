from __future__ import annotations

from statistics import mean
from typing import Any
from collections import defaultdict


def infer_success(row: dict[str, Any]) -> bool | None:
    for key in ("success", "is_success", "succeeded", "pass", "passed"):
        value = row.get(key)
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)) and value in (0, 1):
            return bool(value)
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "success", "succeeded", "passed", "pass", "1"}:
                return True
            if lowered in {"false", "failed", "fail", "0"}:
                return False

    for key in ("reward", "score"):
        value = row.get(key)
        if isinstance(value, (int, float)):
            return value == 1
        if isinstance(value, str):
            try:
                return float(value) == 1.0
            except ValueError:
                continue
    return None


def infer_num_turns(row: dict[str, Any]) -> int | None:
    for key in ("num_turns", "turns", "n_turns"):
        value = row.get(key)
        if isinstance(value, int):
            return value
    messages = row.get("messages") or row.get("trajectory") or row.get("traj") or row.get("conversation")
    if isinstance(messages, list):
        return len(messages)
    return None


def _message_has_tool_call(message: Any) -> bool:
    if not isinstance(message, dict):
        return False
    if message.get("tool_calls"):
        return True
    if message.get("function_call"):
        return True
    role = str(message.get("role", "")).lower()
    if role in {"tool", "function"}:
        return True
    return any(key in message for key in ("tool_name", "tool_call_id", "tool_call"))


def infer_num_tool_calls(row: dict[str, Any]) -> int | None:
    for key in ("num_tool_calls", "tool_call_count", "n_tool_calls"):
        value = row.get(key)
        if isinstance(value, int):
            return value

    tool_calls = row.get("tool_calls")
    if isinstance(tool_calls, list):
        return len(tool_calls)

    messages = row.get("messages") or row.get("trajectory") or row.get("traj") or row.get("conversation")
    if isinstance(messages, list):
        count = 0
        for message in messages:
            if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
                count += len(message["tool_calls"])
            elif _message_has_tool_call(message):
                count += 1
        return count
    return None


def compute_success_rate(results: list[dict[str, Any]]) -> float:
    if not results:
        return 0.0
    successes = [infer_success(row) for row in results]
    known = [value for value in successes if value is not None]
    if not known:
        return 0.0
    return sum(1 for value in known if value) / len(known)


def compute_basic_stats(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    success_values = [infer_success(row) for row in results]
    success_count = sum(1 for value in success_values if value is True)
    failed_count = sum(1 for value in success_values if value is False)

    rewards = [row.get("reward") for row in results if isinstance(row.get("reward"), (int, float))]
    turns = [infer_num_turns(row) for row in results]
    turns = [value for value in turns if isinstance(value, int)]
    tool_calls = [infer_num_tool_calls(row) for row in results]
    tool_calls = [value for value in tool_calls if isinstance(value, int)]

    success_rate = (success_count / (success_count + failed_count)) if (success_count + failed_count) else 0.0

    return {
        "total_episodes": total,
        "success_count": success_count,
        "failed_count": failed_count,
        "success_rate": success_rate,
        "pass_at_1": success_rate,
        "avg_reward": mean(rewards) if rewards else 0.0,
        "avg_turns": mean(turns) if turns else 0.0,
        "avg_tool_calls": mean(tool_calls) if tool_calls else 0.0,
    }


def compute_pass_hat_k(results: list[dict[str, Any]], max_k: int | None = None) -> dict[str, Any]:
    """Compute strict pass_hat_k: a task passes at k only if its first k trials all pass."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        task_id = row.get("task_id")
        if task_id is None:
            continue
        grouped[str(task_id)].append(row)

    if max_k is None:
        max_k = max((len(rows) for rows in grouped.values()), default=0)
    max_k = max(0, max_k)

    out: dict[str, Any] = {"num_tasks_for_k": {}}
    for k in range(1, max_k + 1):
        eligible = 0
        passed = 0
        for rows in grouped.values():
            if len(rows) < k:
                continue
            eligible += 1
            first_k = rows[:k]
            if all(infer_success(row) is True for row in first_k):
                passed += 1
        out[f"pass_hat_{k}"] = (passed / eligible) if eligible else 0.0
        out["num_tasks_for_k"][str(k)] = eligible
    return out


def compute_per_task_results(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in results:
        task_id = row.get("task_id")
        if task_id is None:
            continue
        grouped[str(task_id)].append(row)

    per_task: dict[str, dict[str, Any]] = {}
    for task_id, rows in sorted(grouped.items(), key=lambda item: item[0]):
        successes = [infer_success(row) for row in rows]
        success_count = sum(1 for value in successes if value is True)
        rewards = [row.get("reward") for row in rows if isinstance(row.get("reward"), (int, float))]
        per_task[task_id] = {
            "trials": len(rows),
            "success_count": success_count,
            "all_success": bool(rows) and success_count == len(rows),
            "avg_reward": mean(rewards) if rewards else 0.0,
        }
    return per_task
