from __future__ import annotations

import unittest
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.sft.mask_builder import build_render_twice_diff_mask


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def apply_chat_template(
        self,
        messages,
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        **_: object,
    ):
        text_parts: list[str] = []
        for message in messages:
            role = message.get("role", "user")
            content = message.get("content", "")
            text_parts.append(f"<{role}>{content}")
            for tool_call in message.get("tool_calls", []) or []:
                function = tool_call.get("function", {})
                text_parts.append(f"[TOOL]{function.get('name','')}:{function.get('arguments','')}")
        if add_generation_prompt:
            text_parts.append("<assistant>")
        rendered = "".join(text_parts)
        token_ids = [ord(ch) for ch in rendered]
        if tokenize:
            return {"input_ids": token_ids, "attention_mask": [1] * len(token_ids)}
        return rendered

    def decode(self, ids):
        return "".join(chr(x) for x in ids)


class TargetOnlyMaskTest(unittest.TestCase):
    def test_mask_can_focus_last_assistant_only(self) -> None:
        tokenizer = _FakeTokenizer()
        messages = [
            {"role": "user", "content": "need help"},
            {"role": "assistant", "content": "I will inspect."},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "book_reservation", "arguments": "{\"flight_id\":\"F1\"}"},
                    }
                ],
            },
        ]
        full = build_render_twice_diff_mask(tokenizer, messages)
        targeted = build_render_twice_diff_mask(tokenizer, messages, target_assistant_indices=[2])

        self.assertGreater(sum(full["assistant_loss_mask"]), sum(targeted["assistant_loss_mask"]))
        self.assertEqual(targeted["debug"]["target_assistant_indices"], [2])
        self.assertGreater(sum(targeted["assistant_loss_mask"]), 0)


if __name__ == "__main__":
    unittest.main()
