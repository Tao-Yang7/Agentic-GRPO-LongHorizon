from __future__ import annotations

from typing import Any

from .message_normalizer import extract_assistant_turn_indices
from .rendering import render_chat_with_tokenizer


def _common_prefix_len(a: list[int], b: list[int]) -> int:
    size = min(len(a), len(b))
    idx = 0
    while idx < size and a[idx] == b[idx]:
        idx += 1
    return idx


def build_render_twice_diff_mask(
    tokenizer: Any,
    messages: list[dict],
    max_length: int | None = None,
    truncate_long_examples: bool = False,
    target_assistant_indices: list[int] | None = None,
) -> dict[str, Any]:
    warnings: list[str] = []
    assistant_indices = extract_assistant_turn_indices(messages)
    if target_assistant_indices is not None:
        filtered = [idx for idx in target_assistant_indices if idx in assistant_indices]
        if not filtered:
            warnings.append("target_assistant_indices_empty_after_filter")
        assistant_indices = filtered
    full_render = render_chat_with_tokenizer(tokenizer, messages, add_generation_prompt=False)
    full_ids = list(full_render.get("input_ids", []))
    attention_mask = list(full_render.get("attention_mask", [1] * len(full_ids)))
    assistant_loss_mask = [0] * len(full_ids)
    fallback_used = bool(full_render.get("fallback_used"))
    warnings.extend(full_render.get("warnings", []))

    for assistant_idx in assistant_indices:
        prefix_messages = messages[:assistant_idx]
        upto_messages = messages[: assistant_idx + 1]
        prefix_render = render_chat_with_tokenizer(tokenizer, prefix_messages, add_generation_prompt=True)
        upto_render = render_chat_with_tokenizer(tokenizer, upto_messages, add_generation_prompt=False)
        fallback_used = fallback_used or bool(prefix_render.get("fallback_used")) or bool(upto_render.get("fallback_used"))
        warnings.extend(prefix_render.get("warnings", []))
        warnings.extend(upto_render.get("warnings", []))

        prefix_ids = list(prefix_render.get("input_ids", []))
        upto_ids = list(upto_render.get("input_ids", []))
        start = _common_prefix_len(prefix_ids, full_ids)
        end = _common_prefix_len(upto_ids, full_ids)
        if end <= start:
            warnings.append(f"assistant_span_empty_at_index_{assistant_idx}")
            continue
        for pos in range(start, min(end, len(assistant_loss_mask))):
            assistant_loss_mask[pos] = 1

    labels = [token_id if assistant_loss_mask[idx] == 1 else -100 for idx, token_id in enumerate(full_ids)]
    over_length = max_length is not None and len(full_ids) > max_length

    if over_length and truncate_long_examples and max_length is not None:
        full_ids = full_ids[:max_length]
        attention_mask = attention_mask[:max_length]
        assistant_loss_mask = assistant_loss_mask[:max_length]
        labels = labels[:max_length]

    num_assistant_tokens = sum(assistant_loss_mask)
    if num_assistant_tokens == 0:
        warnings.append("assistant_loss_mask_all_zero")
    if assistant_indices and num_assistant_tokens < max(4, len(assistant_indices)):
        warnings.append("assistant_token_count_suspiciously_low")
    if over_length and not truncate_long_examples:
        warnings.append("example_exceeds_max_length")

    num_tokens = len(full_ids)
    assistant_token_ratio = (num_assistant_tokens / num_tokens) if num_tokens else 0.0

    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "assistant_loss_mask": assistant_loss_mask,
        "labels": labels,
        "debug": {
            "num_tokens": num_tokens,
            "num_assistant_tokens": num_assistant_tokens,
            "assistant_token_ratio": assistant_token_ratio,
            "warnings": warnings,
            "fallback_used": fallback_used,
            "over_length": over_length,
            "target_assistant_indices": list(target_assistant_indices or []),
        },
    }
