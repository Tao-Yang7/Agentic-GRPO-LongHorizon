from __future__ import annotations

from typing import Any

REWARD_WEIGHTS: dict[str, float] = {
    "write_before_confirmation": -0.2,
    "repeated_write_action": -0.2,
    "too_many_tool_calls": -0.1,
    "over_execution": -0.3,
    "policy_violation": -0.2,
    "wrong_tool_argument": -0.1,
    "payment_miscalculation": -0.1,
    "baggage_rule_error": -0.1,
    "partial_completion": 0.1,
    "multi_reservation_planning_failure": -0.1,
}

SUCCESS_BONUS = 1.0


def _as_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _is_success(episode: dict[str, Any]) -> bool:
    if isinstance(episode.get("success"), bool):
        return bool(episode["success"])
    if isinstance(episode.get("is_success"), bool):
        return bool(episode["is_success"])
    reward = _as_float(episode.get("reward", episode.get("score", 0.0)), 0.0)
    return reward >= 1.0


def _collect_labels(
    episode: dict[str, Any],
    diagnosis: dict[str, Any] | None,
    action_diff: dict[str, Any] | None,
) -> set[str]:
    labels: set[str] = set()
    for key in ("diagnosis_labels", "failure_labels", "labels"):
        value = episode.get(key)
        if isinstance(value, list):
            labels.update(str(item) for item in value)

    if isinstance(diagnosis, dict):
        value = diagnosis.get("diagnosis_labels") or diagnosis.get("labels")
        if isinstance(value, list):
            labels.update(str(item) for item in value)
        for violation in diagnosis.get("policy_violations", []):
            if isinstance(violation, dict):
                v_type = violation.get("type")
                if isinstance(v_type, str):
                    labels.add(v_type)
    if isinstance(action_diff, dict):
        value = action_diff.get("diff_labels")
        if isinstance(value, list):
            labels.update(str(item) for item in value)
    return labels


def score_episode_prm_lite(
    episode: dict[str, Any],
    diagnosis: dict[str, Any] | None = None,
    action_diff: dict[str, Any] | None = None,
) -> dict[str, Any]:
    final_reward = _as_float(episode.get("reward", episode.get("score", 0.0)), 0.0)
    labels = _collect_labels(episode, diagnosis, action_diff)
    process_reward = 0.0
    reward_terms: dict[str, float] = {}
    warnings: list[str] = []

    for label, weight in REWARD_WEIGHTS.items():
        if label in labels:
            process_reward += weight
            reward_terms[label] = weight

    if _is_success(episode):
        process_reward += SUCCESS_BONUS
        reward_terms["success_bonus"] = SUCCESS_BONUS

    if not labels and not _is_success(episode):
        warnings.append("No diagnosis/action-diff labels found for failed episode.")

    return {
        "final_reward": final_reward,
        "process_reward": process_reward,
        "total_reward": final_reward + process_reward,
        "reward_terms": reward_terms,
        "warnings": warnings,
    }
