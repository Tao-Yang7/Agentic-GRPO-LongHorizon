from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.auditor.action_extractor import AIRLINE_WRITE_TOOLS
from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, save_json, save_jsonl
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("sft.action_aware.v3")


def resolve_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build action-aware SFT v3 data from teacher trajectories.")
    parser.add_argument("--teacher-trajectories", type=Path, required=True)
    parser.add_argument("--normal-trajectories", type=Path, default=None)
    parser.add_argument("--action-diff", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--include-normal", action="store_true")

    parser.add_argument("--full-repeat", type=int, default=1)
    parser.add_argument("--action-repeat", type=int, default=1)
    parser.add_argument("--anti-premature-repeat", type=int, default=1)
    parser.add_argument("--confirmation-repeat", type=int, default=1)
    parser.add_argument("--stop-boundary-repeat", type=int, default=2)
    parser.add_argument("--write-argument-repeat", type=int, default=2)
    parser.add_argument("--no-tool-final-repeat", type=int, default=2)
    parser.add_argument("--required-write-repeat", type=int, default=2)
    parser.add_argument("--tool-type-repeat", type=int, default=2)
    parser.add_argument("--multi-object-repeat", type=int, default=2)
    parser.add_argument("--no-extra-write-repeat", type=int, default=2)

    parser.add_argument("--max-action-samples-per-trajectory", type=int, default=None)
    parser.add_argument("--max-anti-premature-samples-per-trajectory", type=int, default=None)
    parser.add_argument("--full-ratio", type=float, default=None)
    parser.add_argument("--action-aware-ratio", type=float, default=None)
    parser.add_argument("--repaired-ratio", type=float, default=None)
    parser.add_argument("--boundary-ratio", type=float, default=None)
    parser.add_argument("--max-samples-per-task", type=int, default=None)
    parser.add_argument("--random-seed", type=int, default=42)
    return parser.parse_args()


def _load_rows(path: Path) -> list[dict[str, Any]]:
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        raise ValueError(f"Expected list/jsonl at {path}")
    return [row for row in data if isinstance(row, dict)]


def _normalize_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        x = copy.deepcopy(m)
        if str(x.get("role", "")).lower() == "assistant":
            tcs = x.get("tool_calls")
            if isinstance(tcs, list) and tcs:
                x["content"] = ""
        out.append(x)
    return out


def _assistant_tool_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or str(m.get("role", "")).lower() != "assistant":
            continue
        tcs = m.get("tool_calls")
        if not isinstance(tcs, list):
            continue
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function")
            name = fn.get("name") if isinstance(fn, dict) else tc.get("name")
            arguments = fn.get("arguments") if isinstance(fn, dict) else tc.get("arguments", {})
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except Exception:
                    pass
            calls.append(
                {
                    "turn_idx": i,
                    "tool_name": str(name) if name else None,
                    "arguments": arguments if isinstance(arguments, dict) else {},
                    "raw": copy.deepcopy(tc),
                }
            )
    return calls


def _final_assistant_index(messages: list[dict[str, Any]]) -> int | None:
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant":
            return i
    return None


def _find_recent_user_before(messages: list[dict[str, Any]], idx: int) -> int | None:
    for j in range(idx - 1, -1, -1):
        m = messages[j]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "user":
            return j
    return None


def _is_success(row: dict[str, Any]) -> bool:
    if isinstance(row.get("success"), bool):
        return row["success"]
    return row.get("reward") in (1, 1.0)


def _messages_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = row.get("messages") or row.get("traj") or row.get("trajectory") or []
    return msgs if isinstance(msgs, list) else []


def _char_len(messages: list[dict[str, Any]]) -> int:
    total = 0
    for m in messages:
        if isinstance(m, dict):
            total += len(str(m.get("content", "")))
    return total


def _task_type_from_calls(calls: list[dict[str, Any]]) -> str:
    names = [str(c.get("tool_name")) for c in calls if c.get("tool_name")]
    if any("book_reservation" == n for n in names):
        return "book"
    if any("cancel_reservation" == n for n in names):
        return "cancel"
    if any("update_reservation_flights" == n for n in names):
        return "update_flights"
    if any("update_reservation_baggages" == n for n in names):
        return "update_baggages"
    if any("update_reservation_passengers" == n for n in names):
        return "update_passengers"
    if any("transfer_to_human_agents" == n for n in names):
        return "transfer"
    if len({c.get("tool_name") for c in calls if c.get("tool_name")}) >= 3:
        return "multi_object"
    return "unknown"


def _tool_call_msg(tool_name: str, kwargs: dict[str, Any], call_id: str) -> dict[str, Any]:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": kwargs},
            }
        ],
    }


def _slice_sample(
    row: dict[str, Any],
    sample_type: str,
    messages: list[dict[str, Any]],
    source_turn_idx: int | None,
    target_tool_name: str | None,
    is_write_action: bool,
    target_arguments: dict[str, Any] | None,
    target_object_id: str | None = None,
    target_assistant_turn_indices: list[int] | None = None,
) -> dict[str, Any]:
    arguments_keys = sorted(str(k) for k in target_arguments.keys()) if isinstance(target_arguments, dict) else []
    normalized = _normalize_messages(messages)
    normalized_target_indices = list(target_assistant_turn_indices or [])
    if not normalized_target_indices:
        normalized_target_indices = []
    return {
        "source": "action_aware_sft_v3",
        "env": row.get("env", "airline"),
        "task_id": row.get("task_id"),
        "trial_id": row.get("trial_id"),
        "model": row.get("teacher_model", "gpt-4o"),
        "success": True,
        "reward": 1.0,
        "messages": normalized,
        "metadata": {
            "sample_type": sample_type,
            "task_id": row.get("task_id"),
            "trial_id": row.get("trial_id"),
            "source_turn_idx": source_turn_idx,
            "target_tool_name": target_tool_name,
            "is_write_action": bool(is_write_action),
            "arguments_keys": arguments_keys,
            "target_object_id": target_object_id,
            "source": "action_aware_sft_v3",
            "num_turns": len(normalized),
            "num_tool_calls": len(_assistant_tool_calls(normalized)),
            "target_assistant_turn_indices": normalized_target_indices,
            "strict_target_only_supervision": bool(normalized_target_indices),
        },
    }


def _last_assistant_index_in_messages(messages: list[dict[str, Any]]) -> int | None:
    for idx in range(len(messages) - 1, -1, -1):
        message = messages[idx]
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "assistant":
            return idx
    return None


def _assistant_target_for_current_slice(messages: list[dict[str, Any]]) -> list[int]:
    idx = _last_assistant_index_in_messages(messages)
    return [idx] if idx is not None else []


def _all_assistant_indices(messages: list[dict[str, Any]]) -> list[int]:
    return [
        idx
        for idx, message in enumerate(messages)
        if isinstance(message, dict) and str(message.get("role", "")).lower() == "assistant"
    ]


def _arguments_match_subset(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    for key, expected_value in expected.items():
        if actual.get(key) != expected_value:
            return False
    return True


def _find_matching_teacher_call(
    messages: list[dict[str, Any]],
    tool_name: str,
    expected_arguments: dict[str, Any] | None = None,
    start_after_turn_idx: int = -1,
) -> dict[str, Any] | None:
    expected_arguments = expected_arguments or {}
    best_by_name: dict[str, Any] | None = None
    for call in _assistant_tool_calls(messages):
        if int(call.get("turn_idx", -1)) <= start_after_turn_idx:
            continue
        if str(call.get("tool_name")) != tool_name:
            continue
        if best_by_name is None:
            best_by_name = call
        actual_arguments = call.get("arguments", {})
        if isinstance(actual_arguments, dict) and _arguments_match_subset(actual_arguments, expected_arguments):
            return call
    return best_by_name


def _parse_action_diff(path: Path | None) -> tuple[list[dict[str, Any]], list[str]]:
    if path is None:
        return [], []
    if not path.exists():
        return [], [f"action_diff_not_found:{path}"]
    data = load_json_or_jsonl(path)
    if isinstance(data, dict) and isinstance(data.get("cases"), list):
        return [x for x in data["cases"] if isinstance(x, dict)], []
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)], []
    return [], [f"action_diff_unrecognized_format:{path}"]


def _append_repeated(bucket: list[dict[str, Any]], sample: dict[str, Any], repeat: int) -> None:
    for _ in range(max(1, repeat)):
        bucket.append(copy.deepcopy(sample))


def _ensure_no_tool_final(sample: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(sample)
    msgs = out.get("messages", [])
    for i in range(len(msgs) - 1, -1, -1):
        m = msgs[i]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "assistant":
            m.pop("tool_calls", None)
            break
    return out


def _bucket_family(sample_type: str) -> str:
    if sample_type == "full":
        return "full"
    if sample_type in {"confirmation", "stop_boundary", "no_tool_final", "no_extra_write"}:
        return "boundary"
    if sample_type in {"required_write_action", "tool_type_discrimination", "multi_object_completion"}:
        return "repaired"
    return "action_aware"


def _sample_rows(
    rows: list[dict[str, Any]],
    count: int,
    rng: random.Random,
    max_samples_per_task: int | None = None,
) -> list[dict[str, Any]]:
    if count <= 0 or not rows:
        return []
    shuffled = list(rows)
    rng.shuffle(shuffled)
    if max_samples_per_task is None:
        return shuffled[:count]

    picked: list[dict[str, Any]] = []
    per_task: Counter[str] = Counter()
    for row in shuffled:
        task_id = str(row.get("task_id"))
        if per_task[task_id] >= max_samples_per_task:
            continue
        picked.append(row)
        per_task[task_id] += 1
        if len(picked) >= count:
            break
    return picked


def _rebalance_mixed_rows(
    buckets: dict[str, list[dict[str, Any]]],
    rng: random.Random,
    full_ratio: float | None,
    action_aware_ratio: float | None,
    repaired_ratio: float | None,
    boundary_ratio: float | None,
    max_samples_per_task: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ratios = {
        "full": full_ratio,
        "action_aware": action_aware_ratio,
        "repaired": repaired_ratio,
        "boundary": boundary_ratio,
    }
    provided = {k: v for k, v in ratios.items() if v is not None}
    if not provided:
        mixed = []
        for rows in buckets.values():
            mixed.extend(rows)
        return mixed, {"rebalanced": False}

    families: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for sample_type, rows in buckets.items():
        families[_bucket_family(sample_type)].extend(rows)

    available_counts = {name: len(rows) for name, rows in families.items()}
    normalized = {k: float(v) for k, v in ratios.items() if v is not None}
    ratio_sum = sum(normalized.values())
    if ratio_sum <= 0:
        mixed = []
        for rows in buckets.values():
            mixed.extend(rows)
        return mixed, {"rebalanced": False, "warning": "ratio_sum_non_positive"}
    normalized = {k: v / ratio_sum for k, v in normalized.items()}

    feasible_total = min(
        int(available_counts[name] / ratio) for name, ratio in normalized.items() if ratio > 0 and available_counts.get(name, 0) > 0
    ) if normalized else 0
    if feasible_total <= 0:
        mixed = []
        for rows in buckets.values():
            mixed.extend(rows)
        return mixed, {"rebalanced": False, "warning": "feasible_total_non_positive", "available_counts": available_counts}

    selected: list[dict[str, Any]] = []
    target_counts: dict[str, int] = {}
    for name, ratio in normalized.items():
        target_count = min(available_counts.get(name, 0), int(round(feasible_total * ratio)))
        target_counts[name] = target_count
        selected.extend(_sample_rows(families.get(name, []), target_count, rng, max_samples_per_task=max_samples_per_task))

    rng.shuffle(selected)
    return selected, {
        "rebalanced": True,
        "available_counts": available_counts,
        "target_counts": target_counts,
        "feasible_total": feasible_total,
    }


def main() -> int:
    args = parse_args()
    rng = random.Random(args.random_seed)
    teacher_path = resolve_path(args.teacher_trajectories)
    normal_path = resolve_path(args.normal_trajectories) if args.normal_trajectories else None
    diff_path = resolve_path(args.action_diff) if args.action_diff else None
    out_dir = ensure_dir(resolve_path(args.output_dir))

    high_rows = [r for r in _load_rows(teacher_path) if _is_success(r)]
    normal_rows: list[dict[str, Any]] = []
    if args.include_normal and normal_path:
        normal_rows = [r for r in _load_rows(normal_path) if _is_success(r)]
    rows = high_rows + normal_rows
    if not rows:
        raise ValueError("No success rows found.")

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_task[str(r.get("task_id"))].append(r)

    buckets: dict[str, list[dict[str, Any]]] = {
        "full": [],
        "action_turn": [],
        "anti_premature": [],
        "confirmation": [],
        "stop_boundary": [],
        "write_action_argument": [],
        "no_tool_final": [],
        "required_write_action": [],
        "tool_type_discrimination": [],
        "multi_object_completion": [],
        "no_extra_write": [],
    }
    warnings: list[str] = []
    skipped: Counter[str] = Counter()
    write_tool_counter: Counter[str] = Counter()
    arg_key_counter: Counter[str] = Counter()
    task_type_counter: Counter[str] = Counter()

    for row in rows:
        task_id = str(row.get("task_id"))
        trial_id = row.get("trial_id")
        messages = _messages_from_row(row)
        if not messages:
            warnings.append(f"empty_messages:task={task_id},trial={trial_id}")
            continue

        calls = _assistant_tool_calls(messages)
        write_calls = [c for c in calls if c.get("tool_name") in AIRLINE_WRITE_TOOLS]
        normal_calls = [c for c in calls if c.get("tool_name") and c.get("tool_name") not in AIRLINE_WRITE_TOOLS]
        task_type_counter[_task_type_from_calls(calls)] += 1

        _append_repeated(
            buckets["full"],
            _slice_sample(
                row,
                "full",
                messages,
                None,
                None,
                False,
                None,
                target_assistant_turn_indices=_all_assistant_indices(_normalize_messages(messages)),
            ),
            args.full_repeat,
        )

        action_added = 0
        for c in normal_calls:
            if args.max_action_samples_per_trajectory is not None and action_added >= args.max_action_samples_per_trajectory:
                break
            idx = int(c["turn_idx"])
            sample_messages = messages[: idx + 1]
            sample = _slice_sample(
                row,
                "action_turn",
                sample_messages,
                idx,
                c.get("tool_name"),
                False,
                c.get("arguments"),
                target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
            )
            _append_repeated(buckets["action_turn"], sample, args.action_repeat)
            action_added += 1

        anti_added = 0
        for i, c in enumerate(calls[:-1]):
            if args.max_anti_premature_samples_per_trajectory is not None and anti_added >= args.max_anti_premature_samples_per_trajectory:
                break
            next_c = calls[i + 1]
            if not next_c.get("tool_name"):
                continue
            idx = int(c["turn_idx"])
            sample_messages = messages[: idx + 2]
            sample = _slice_sample(
                row,
                "anti_premature",
                sample_messages,
                idx,
                next_c.get("tool_name"),
                bool(next_c.get("tool_name") in AIRLINE_WRITE_TOOLS),
                next_c.get("arguments"),
                target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
            )
            _append_repeated(buckets["anti_premature"], sample, args.anti_premature_repeat)
            anti_added += 1

        for c in write_calls:
            idx = int(c["turn_idx"])
            user_idx = _find_recent_user_before(messages, idx)
            if user_idx is None:
                skipped["confirmation_no_user_before_write"] += 1
            else:
                sample_messages = messages[: idx + 1]
                sample = _slice_sample(
                    row,
                    "confirmation",
                    sample_messages,
                    idx,
                    c.get("tool_name"),
                    True,
                    c.get("arguments"),
                    target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                )
                _append_repeated(buckets["confirmation"], sample, args.confirmation_repeat)

            write_tool_counter[str(c.get("tool_name"))] += 1
            for k in (c.get("arguments") or {}).keys():
                arg_key_counter[str(k)] += 1
            sample = _slice_sample(
                row,
                "write_action_argument",
                messages[: idx + 1],
                idx,
                c.get("tool_name"),
                True,
                c.get("arguments"),
                target_assistant_turn_indices=_assistant_target_for_current_slice(messages[: idx + 1]),
            )
            _append_repeated(buckets["write_action_argument"], sample, args.write_argument_repeat)

        last_assistant = _final_assistant_index(messages)
        if last_assistant is not None:
            if write_calls:
                sample_messages = messages[: last_assistant + 1]
                sample = _slice_sample(
                    row,
                    "stop_boundary",
                    sample_messages,
                    last_assistant,
                    None,
                    False,
                    None,
                    target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                )
                _append_repeated(buckets["stop_boundary"], sample, args.stop_boundary_repeat)
            # no_tool_final always available when final assistant exists
            sample_messages = messages[: last_assistant + 1]
            sample = _slice_sample(
                row,
                "no_tool_final",
                sample_messages,
                last_assistant,
                None,
                False,
                None,
                target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
            )
            sample = _ensure_no_tool_final(sample)
            _append_repeated(buckets["no_tool_final"], sample, args.no_tool_final_repeat)
        else:
            skipped["missing_final_assistant"] += 1

    # Action-diff guided samples.
    diff_cases, diff_warnings = _parse_action_diff(diff_path)
    warnings.extend(diff_warnings)
    for case in diff_cases:
        task_id = str(case.get("task_id"))
        candidates = by_task.get(task_id, [])
        if not candidates:
            skipped["diff_task_not_in_teacher"] += 1
            continue
        row = candidates[0]
        messages = _messages_from_row(row)
        if not messages:
            skipped["diff_teacher_missing_messages"] += 1
            continue
        last_assistant = _final_assistant_index(messages)
        base_context_end = last_assistant if last_assistant is not None else len(messages) - 1
        context = messages[: max(1, base_context_end + 1)]

        missing = case.get("missing_expected_action", []) or []
        for mi, m in enumerate(missing):
            tool_name = m.get("name")
            kwargs = m.get("kwargs", {}) if isinstance(m, dict) else {}
            if not tool_name:
                continue
            teacher_call = _find_matching_teacher_call(messages, str(tool_name), kwargs if isinstance(kwargs, dict) else {})
            if teacher_call is not None:
                turn_idx = int(teacher_call["turn_idx"])
                sample_messages = messages[: turn_idx + 1]
                sample = _slice_sample(
                    row,
                    "required_write_action",
                    sample_messages,
                    turn_idx,
                    str(tool_name),
                    str(tool_name) in AIRLINE_WRITE_TOOLS,
                    kwargs if isinstance(kwargs, dict) else {},
                    target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                )
            else:
                synth = context + [_tool_call_msg(str(tool_name), kwargs if isinstance(kwargs, dict) else {}, f"reqw_{task_id}_{mi}")]
                sample = _slice_sample(
                    row,
                    "required_write_action",
                    synth,
                    base_context_end,
                    str(tool_name),
                    str(tool_name) in AIRLINE_WRITE_TOOLS,
                    kwargs if isinstance(kwargs, dict) else {},
                    target_assistant_turn_indices=_assistant_target_for_current_slice(synth),
                )
            _append_repeated(buckets["required_write_action"], sample, args.required_write_repeat)

        actual = case.get("actual_write_actions", []) or []
        expected = case.get("expected_actions", []) or []
        expected_tools = [e.get("name") for e in expected if isinstance(e, dict) and e.get("name")]
        if case.get("wrong_write_action") and expected_tools:
            target_tool = str(expected_tools[0])
            teacher_call = _find_matching_teacher_call(messages, target_tool, {})
            if teacher_call is not None:
                turn_idx = int(teacher_call["turn_idx"])
                sample_messages = messages[: turn_idx + 1]
                sample = _slice_sample(
                    row,
                    "tool_type_discrimination",
                    sample_messages,
                    turn_idx,
                    target_tool,
                    target_tool in AIRLINE_WRITE_TOOLS,
                    {},
                    target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                )
            else:
                synth = context + [_tool_call_msg(target_tool, {}, f"typedisc_{task_id}")]
                sample = _slice_sample(
                    row,
                    "tool_type_discrimination",
                    synth,
                    base_context_end,
                    target_tool,
                    target_tool in AIRLINE_WRITE_TOOLS,
                    {},
                    target_assistant_turn_indices=_assistant_target_for_current_slice(synth),
                )
            _append_repeated(buckets["tool_type_discrimination"], sample, args.tool_type_repeat)

        # multi_object_completion: if expected has multiple write actions.
        exp_write = [e for e in expected if isinstance(e, dict) and e.get("name") in AIRLINE_WRITE_TOOLS]
        if len(exp_write) >= 2:
            prev_turn_idx = -1
            for cov_idx, e in enumerate(exp_write[1:], start=2):
                tool_name = str(e.get("name"))
                kwargs = e.get("kwargs", {}) if isinstance(e.get("kwargs"), dict) else {}
                target_obj = str(kwargs.get("reservation_id") or kwargs.get("passenger_id") or kwargs.get("flight_number") or f"obj_{cov_idx}")
                teacher_call = _find_matching_teacher_call(messages, tool_name, kwargs, start_after_turn_idx=prev_turn_idx)
                if teacher_call is not None:
                    turn_idx = int(teacher_call["turn_idx"])
                    prev_turn_idx = turn_idx
                    sample_messages = messages[: turn_idx + 1]
                    sample = _slice_sample(
                        row,
                        "multi_object_completion",
                        sample_messages,
                        turn_idx,
                        tool_name,
                        True,
                        kwargs,
                        target_object_id=target_obj,
                        target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                    )
                else:
                    synth = context + [_tool_call_msg(tool_name, kwargs, f"multi_{task_id}_{cov_idx}")]
                    sample = _slice_sample(
                        row,
                        "multi_object_completion",
                        synth,
                        base_context_end,
                        tool_name,
                        True,
                        kwargs,
                        target_object_id=target_obj,
                        target_assistant_turn_indices=_assistant_target_for_current_slice(synth),
                    )
                _append_repeated(buckets["multi_object_completion"], sample, args.multi_object_repeat)

        # no_extra_write: after completion, respond without extra write.
        if case.get("extra_write_action"):
            sample = _slice_sample(
                row,
                "no_extra_write",
                context,
                base_context_end,
                None,
                False,
                None,
                target_assistant_turn_indices=_assistant_target_for_current_slice(context),
            )
            sample = _ensure_no_tool_final(sample)
            _append_repeated(buckets["no_extra_write"], sample, args.no_extra_write_repeat)

        # If no_write_action flag is set and expected write exists, reinforce required_write_action.
        if case.get("no_write_action"):
            for e in exp_write[:1]:
                tool_name = str(e.get("name"))
                kwargs = e.get("kwargs", {}) if isinstance(e.get("kwargs"), dict) else {}
                teacher_call = _find_matching_teacher_call(messages, tool_name, kwargs)
                if teacher_call is not None:
                    turn_idx = int(teacher_call["turn_idx"])
                    sample_messages = messages[: turn_idx + 1]
                    sample = _slice_sample(
                        row,
                        "required_write_action",
                        sample_messages,
                        turn_idx,
                        tool_name,
                        True,
                        kwargs,
                        target_assistant_turn_indices=_assistant_target_for_current_slice(sample_messages),
                    )
                else:
                    synth = context + [_tool_call_msg(tool_name, kwargs, f"reqw2_{task_id}")]
                    sample = _slice_sample(
                        row,
                        "required_write_action",
                        synth,
                        base_context_end,
                        tool_name,
                        True,
                        kwargs,
                        target_assistant_turn_indices=_assistant_target_for_current_slice(synth),
                    )
                _append_repeated(buckets["required_write_action"], sample, args.required_write_repeat)

        # Track distributions from diff-guided targets.
        for e in exp_write:
            write_tool_counter[str(e.get("name"))] += 1
            kwargs = e.get("kwargs")
            if isinstance(kwargs, dict):
                for k in kwargs.keys():
                    arg_key_counter[str(k)] += 1

    mixed: list[dict[str, Any]] = []
    for key, rows in buckets.items():
        file_map = {
            "full": "sft_messages_full.jsonl",
            "action_turn": "sft_messages_action_turns.jsonl",
            "anti_premature": "sft_messages_anti_premature.jsonl",
            "confirmation": "sft_messages_confirmation.jsonl",
            "stop_boundary": "sft_messages_stop_boundary.jsonl",
            "write_action_argument": "sft_messages_write_action_argument.jsonl",
            "no_tool_final": "sft_messages_no_tool_final.jsonl",
            "required_write_action": "sft_messages_required_write_action.jsonl",
            "tool_type_discrimination": "sft_messages_tool_type_discrimination.jsonl",
            "multi_object_completion": "sft_messages_multi_object_completion.jsonl",
            "no_extra_write": "sft_messages_no_extra_write.jsonl",
        }
        save_jsonl(rows, out_dir / file_map[key])

    mixed, rebalance_meta = _rebalance_mixed_rows(
        buckets=buckets,
        rng=rng,
        full_ratio=args.full_ratio,
        action_aware_ratio=args.action_aware_ratio,
        repaired_ratio=args.repaired_ratio,
        boundary_ratio=args.boundary_ratio,
        max_samples_per_task=args.max_samples_per_task,
    )
    save_jsonl(mixed, out_dir / "mixed_sft_messages.jsonl")

    task_dist: Counter[str] = Counter()
    sample_type_dist: Counter[str] = Counter()
    for s in mixed:
        task_dist[str(s.get("task_id"))] += 1
        sample_type_dist[str(s.get("metadata", {}).get("sample_type"))] += 1

    def _avg_turns(samples: list[dict[str, Any]]) -> float:
        vals = [len(s.get("messages", [])) for s in samples]
        return mean(vals) if vals else 0.0

    def _avg_tool_calls(samples: list[dict[str, Any]]) -> float:
        vals = [len(_assistant_tool_calls(s.get("messages", []))) for s in samples]
        return mean(vals) if vals else 0.0

    def _avg_chars(samples: list[dict[str, Any]]) -> float:
        vals = [_char_len(s.get("messages", [])) for s in samples]
        return mean(vals) if vals else 0.0

    type_stats = {
        name: {
            "count": len(rows),
            "avg_turns": _avg_turns(rows),
            "avg_tool_calls": _avg_tool_calls(rows),
            "avg_chars": _avg_chars(rows),
        }
        for name, rows in buckets.items()
    }

    summary = {
        "inputs": {
            "teacher_trajectories": str(teacher_path),
            "normal_trajectories": str(normal_path) if normal_path else None,
            "action_diff": str(diff_path) if diff_path else None,
            "include_normal": bool(args.include_normal),
        },
        "sample_counts": dict(sorted(sample_type_dist.items())),
        "mixed_sft_messages_total": len(mixed),
        "task_id_distribution": dict(sorted(task_dist.items())),
        "task_type_distribution": dict(sorted(task_type_counter.items())),
        "type_stats": type_stats,
        "write_action_tool_distribution": dict(sorted(write_tool_counter.items())),
        "arguments_keys_distribution": dict(sorted(arg_key_counter.items())),
        "required_write_samples": len(buckets["required_write_action"]),
        "wrong_type_samples": len(buckets["tool_type_discrimination"]),
        "multi_object_samples": len(buckets["multi_object_completion"]),
        "no_extra_write_samples": len(buckets["no_extra_write"]),
        "mix_rebalance": rebalance_meta,
        "skipped_reasons": dict(sorted(skipped.items())),
        "warnings": warnings,
    }
    save_json(summary, out_dir / "action_aware_sft_summary.json")

    lines = [
        "# Action-Aware SFT v3 Summary",
        "",
        "| sample_type | count |",
        "|---|---:|",
    ]
    for k, v in sorted(sample_type_dist.items()):
        lines.append(f"| {k} | {v} |")
    lines.extend(["", "## Key Counters", ""])
    lines.append(f"- required_write_samples: {summary['required_write_samples']}")
    lines.append(f"- wrong_type_samples: {summary['wrong_type_samples']}")
    lines.append(f"- multi_object_samples: {summary['multi_object_samples']}")
    lines.append(f"- no_extra_write_samples: {summary['no_extra_write_samples']}")
    lines.append(f"- mixed_total: {summary['mixed_sft_messages_total']}")
    if rebalance_meta.get("rebalanced"):
        lines.extend(["", "## Mix Rebalance", ""])
        lines.append(f"- feasible_total: {rebalance_meta.get('feasible_total')}")
        lines.append(f"- available_counts: {rebalance_meta.get('available_counts')}")
        lines.append(f"- target_counts: {rebalance_meta.get('target_counts')}")
    lines.extend(["", "## Task Type Distribution", "", "| task_type | count |", "|---|---:|"])
    for k, v in sorted(task_type_counter.items()):
        lines.append(f"| {k} | {v} |")
    lines.extend(["", "## Write Action Tools", "", "| tool | count |", "|---|---:|"])
    for k, v in sorted(write_tool_counter.items()):
        lines.append(f"| {k} | {v} |")
    lines.extend(["", "## Argument Keys", "", "| key | count |", "|---|---:|"])
    for k, v in sorted(arg_key_counter.items()):
        lines.append(f"| {k} | {v} |")
    if skipped:
        lines.extend(["", "## Skipped", "", "| reason | count |", "|---|---:|"])
        for k, v in sorted(skipped.items()):
            lines.append(f"| {k} | {v} |")
    if warnings:
        lines.extend(["", "## Warnings", ""])
        for w in warnings[:200]:
            lines.append(f"- {w}")
    (out_dir / "action_aware_sft_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    logger.info(f"Saved action-aware v3 SFT data to {out_dir}")
    logger.info(f"mixed_total={len(mixed)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
