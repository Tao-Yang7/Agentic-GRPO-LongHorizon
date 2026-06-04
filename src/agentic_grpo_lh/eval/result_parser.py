from __future__ import annotations

from pathlib import Path
from typing import Any

from agentic_grpo_lh.eval.metrics import infer_num_tool_calls, infer_num_turns, infer_success
from agentic_grpo_lh.utils.io import load_json_or_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger(__name__)


EPISODE_LIST_KEYS = (
    "episodes",
    "results",
    "trajectories",
    "runs",
    "data",
    "tasks",
    "records",
)


def _first_present(raw: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        if key in raw:
            return raw[key]
    return None


def _extract_episode_candidates(obj: Any) -> list[dict[str, Any]]:
    if isinstance(obj, list):
        return [item for item in obj if isinstance(item, dict)]

    if not isinstance(obj, dict):
        return []

    for key in EPISODE_LIST_KEYS:
        value = obj.get(key)
        if isinstance(value, list):
            return [item for item in value if isinstance(item, dict)]

    # Some tau-bench-like files are single episode dicts.
    if any(key in obj for key in ("task_id", "reward", "success", "messages", "trajectory", "traj")):
        return [obj]

    return []


def _coerce_float(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _extract_final_response(raw: dict[str, Any], messages: Any) -> str | None:
    direct = _first_present(raw, ("final_response", "response", "answer", "final_answer"))
    if isinstance(direct, str):
        return direct

    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, dict):
                continue
            role = str(message.get("role", "")).lower()
            content = message.get("content")
            if role in {"assistant", "agent"} and isinstance(content, str):
                return content
    return None


def normalize_episode(raw: dict[str, Any], source_file: str) -> dict[str, Any]:
    messages = _first_present(raw, ("messages", "trajectory", "traj", "conversation", "dialogue"))
    tool_calls = _first_present(raw, ("tool_calls", "tools", "actions"))
    reward = _coerce_float(_first_present(raw, ("reward", "score", "episode_reward")))

    normalized: dict[str, Any] = {
        "task_id": _first_present(raw, ("task_id", "task", "id", "example_id")),
        "trial_id": _first_present(raw, ("trial_id", "trial", "seed", "run_id")),
        "reward": reward,
        "success": infer_success(raw),
        "num_turns": infer_num_turns(raw),
        "num_tool_calls": infer_num_tool_calls(raw),
        "final_response": _extract_final_response(raw, messages),
        "raw_file": source_file,
    }

    if normalized["num_turns"] is None and isinstance(messages, list):
        normalized["num_turns"] = len(messages)
    if normalized["num_tool_calls"] is None and isinstance(tool_calls, list):
        normalized["num_tool_calls"] = len(tool_calls)
    if normalized["success"] is None and reward is not None:
        normalized["success"] = reward == 1.0

    # Keep raw trajectory fields for future SFT inspection without forcing a schema.
    if isinstance(messages, list):
        normalized["messages"] = messages
    if isinstance(tool_calls, list):
        normalized["tool_calls"] = tool_calls

    return normalized


def parse_result_file(path: Path) -> list[dict[str, Any]]:
    try:
        obj = load_json_or_jsonl(path)
    except Exception as exc:
        logger.warning(f"Skipping unreadable result file {path}: {exc}")
        return []

    raw_episodes = _extract_episode_candidates(obj)
    if not raw_episodes:
        keys = list(obj.keys()) if isinstance(obj, dict) else f"{type(obj).__name__}"
        logger.warning(f"No episode-like records found in {path}; top-level={keys}")
        return []

    normalized: list[dict[str, Any]] = []
    for idx, raw in enumerate(raw_episodes):
        try:
            normalized.append(normalize_episode(raw, str(path)))
        except Exception as exc:
            logger.warning(f"Skipping malformed record {idx} in {path}: {exc}")
    return normalized
