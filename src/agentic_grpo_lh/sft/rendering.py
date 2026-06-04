from __future__ import annotations

import json
from typing import Any


def _tool_call_block(tool_call: dict[str, Any]) -> str:
    function = tool_call.get("function", {}) if isinstance(tool_call, dict) else {}
    name = function.get("name") or tool_call.get("name") or ""
    arguments = function.get("arguments") if isinstance(function, dict) else tool_call.get("arguments", "")
    if isinstance(arguments, (dict, list)):
        arguments = json.dumps(arguments, ensure_ascii=False)
    return "[TOOL_CALL]\nname: {name}\narguments: {arguments}".format(name=name, arguments=arguments or "")


def fallback_render_messages(messages: list[dict[str, Any]], add_generation_prompt: bool = False) -> str:
    parts: list[str] = []
    for message in messages:
        role = str(message.get("role") or "user")
        parts.append(f"<|im_start|>{role}")
        content = message.get("content") or ""
        if content:
            parts.append(str(content))
        if role == "assistant":
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for tool_call in tool_calls:
                    if isinstance(tool_call, dict):
                        parts.append(_tool_call_block(tool_call))
        if role == "tool" and not content:
            parts.append("")
        parts.append("<|im_end|>")
    if add_generation_prompt:
        parts.append("<|im_start|>assistant")
    return "\n".join(parts)


def _extract_encoding_fields(encoded: Any) -> tuple[list[int], list[int]]:
    if isinstance(encoded, dict):
        input_ids = encoded.get("input_ids", [])
        attention_mask = encoded.get("attention_mask")
    else:
        input_ids = getattr(encoded, "input_ids", [])
        attention_mask = getattr(encoded, "attention_mask", None)

    if input_ids and isinstance(input_ids[0], list):
        input_ids = input_ids[0]
    if attention_mask and isinstance(attention_mask[0], list):
        attention_mask = attention_mask[0]
    if attention_mask is None:
        attention_mask = [1] * len(input_ids)
    return list(input_ids), list(attention_mask)


def render_chat_text(tokenizer: Any, messages: list[dict], add_generation_prompt: bool = False) -> dict[str, Any]:
    warnings: list[str] = []
    try:
        rendered = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
        return {
            "rendered_text": str(rendered),
            "fallback_used": False,
            "warnings": warnings,
        }
    except Exception as exc:
        warnings.append(f"apply_chat_template(text) failed: {exc}")
        return {
            "rendered_text": fallback_render_messages(messages, add_generation_prompt=add_generation_prompt),
            "fallback_used": True,
            "warnings": warnings,
        }


def render_chat_with_tokenizer(
    tokenizer: Any,
    messages: list[dict],
    add_generation_prompt: bool = False,
) -> dict[str, Any]:
    warnings: list[str] = []
    text_info = render_chat_text(tokenizer, messages, add_generation_prompt=add_generation_prompt)
    warnings.extend(text_info.get("warnings", []))
    fallback_used = bool(text_info.get("fallback_used"))
    rendered_text = str(text_info.get("rendered_text") or "")

    if not fallback_used:
        try:
            encoded = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=True,
            )
            input_ids, attention_mask = _extract_encoding_fields(encoded)
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "rendered_text": rendered_text,
                "fallback_used": False,
                "warnings": warnings,
            }
        except Exception as exc:
            warnings.append(f"apply_chat_template(tokenize) failed: {exc}")
            fallback_used = True

    encoded = tokenizer(
        rendered_text,
        return_attention_mask=True,
        add_special_tokens=True,
    )
    input_ids, attention_mask = _extract_encoding_fields(encoded)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "rendered_text": rendered_text,
        "fallback_used": True,
        "warnings": warnings,
    }
