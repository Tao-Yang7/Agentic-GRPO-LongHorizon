from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class BuildActionAwareSFTTest(unittest.TestCase):
    def test_build_action_aware_outputs(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        script = repo / "scripts" / "build_action_aware_sft.py"

        teacher_rows = [
            {
                "task_id": "1",
                "trial_id": 0,
                "success": True,
                "reward": 1.0,
                "messages": [
                    {"role": "system", "content": "policy"},
                    {"role": "user", "content": "Please cancel reservation A1"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_0",
                                "type": "function",
                                "function": {"name": "get_user_details", "arguments": "{\"user_id\":\"u1\"}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_0", "name": "get_user_details", "content": "{\"ok\":true}"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "cancel_reservation", "arguments": "{\"reservation_id\":\"A1\"}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "name": "cancel_reservation", "content": "{\"ok\":true}"},
                    {"role": "user", "content": "Also send me a certificate"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1b",
                                "type": "function",
                                "function": {"name": "send_certificate", "arguments": "{\"amount\":100}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1b", "name": "send_certificate", "content": "{\"ok\":true}"},
                    {"role": "assistant", "content": "Done. Reservation A1 canceled."},
                ],
                "teacher_model": "gpt-4o",
                "env": "airline",
            }
        ]
        normal_rows = [
            {
                "task_id": "2",
                "trial_id": 0,
                "success": True,
                "reward": 1.0,
                "messages": [
                    {"role": "user", "content": "Book me flight F1"},
                    {
                        "role": "assistant",
                        "content": "placeholder should be overwritten",
                        "tool_calls": [
                            {
                                "id": "call_2",
                                "type": "function",
                                "function": {"name": "book_reservation", "arguments": "{\"flight_id\":\"F1\"}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_2", "name": "book_reservation", "content": "{\"ok\":true}"},
                    {"role": "assistant", "content": "Booked."},
                ],
                "teacher_model": "gpt-4o",
                "env": "airline",
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            teacher_path = tmp / "high.jsonl"
            normal_path = tmp / "normal.jsonl"
            action_diff_path = tmp / "action_diff.json"
            output_dir = tmp / "out"
            _write_jsonl(teacher_path, teacher_rows)
            _write_jsonl(normal_path, normal_rows)
            action_diff = {
                "cases": [
                    {
                        "task_id": "1",
                        "no_write_action": True,
                        "wrong_write_action": True,
                        "extra_write_action": True,
                        "missing_expected_action": [
                            {"name": "cancel_reservation", "kwargs": {"reservation_id": "A1"}}
                        ],
                        "expected_actions": [
                            {"name": "cancel_reservation", "kwargs": {"reservation_id": "A1"}},
                            {"name": "send_certificate", "kwargs": {"amount": 100}},
                        ],
                        "actual_write_actions": [
                            {"name": "book_reservation", "kwargs": {"flight_id": "XX1"}}
                        ],
                    }
                ]
            }
            action_diff_path.write_text(json.dumps(action_diff, ensure_ascii=False, indent=2), encoding="utf-8")

            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--teacher-trajectories",
                    str(teacher_path),
                    "--normal-trajectories",
                    str(normal_path),
                    "--action-diff",
                    str(action_diff_path),
                    "--output-dir",
                    str(output_dir),
                    "--include-normal",
                    "--action-repeat",
                    "2",
                    "--anti-premature-repeat",
                    "2",
                    "--confirmation-repeat",
                    "1",
                    "--stop-boundary-repeat",
                    "1",
                    "--required-write-repeat",
                    "1",
                    "--tool-type-repeat",
                    "1",
                    "--multi-object-repeat",
                    "1",
                    "--no-extra-write-repeat",
                    "1",
                ],
                check=True,
                cwd=repo,
            )

            mixed_path = output_dir / "mixed_sft_messages.jsonl"
            self.assertTrue(mixed_path.exists())
            mixed_rows = [json.loads(line) for line in mixed_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertTrue(mixed_rows)

            sample_types = {row.get("metadata", {}).get("sample_type") for row in mixed_rows}
            self.assertTrue(
                {
                    "full",
                    "action_turn",
                    "anti_premature",
                    "confirmation",
                    "stop_boundary",
                    "write_action_argument",
                    "no_tool_final",
                    "required_write_action",
                    "tool_type_discrimination",
                    "multi_object_completion",
                    "no_extra_write",
                }.issubset(sample_types)
            )

            for row in mixed_rows:
                metadata = row.get("metadata", {})
                self.assertIsNotNone(metadata.get("sample_type"))
                if metadata.get("sample_type") != "full":
                    target_indices = metadata.get("target_assistant_turn_indices")
                    self.assertTrue(isinstance(target_indices, list) and len(target_indices) >= 1)
                    assistant_positions = [
                        idx for idx, msg in enumerate(row.get("messages", [])) if msg.get("role") == "assistant"
                    ]
                    for idx in target_indices:
                        self.assertIn(idx, assistant_positions)
                if metadata.get("sample_type") == "write_action_argument":
                    self.assertTrue(metadata.get("is_write_action"))
                if metadata.get("sample_type") == "required_write_action":
                    self.assertTrue(metadata.get("is_write_action"))
                if metadata.get("sample_type") == "no_tool_final":
                    last_assistant = None
                    for msg in reversed(row.get("messages", [])):
                        if msg.get("role") == "assistant":
                            last_assistant = msg
                            break
                    if last_assistant is not None:
                        tool_calls = last_assistant.get("tool_calls")
                        self.assertFalse(isinstance(tool_calls, list) and len(tool_calls) > 0)
                if metadata.get("sample_type") == "no_extra_write":
                    last_assistant = None
                    for msg in reversed(row.get("messages", [])):
                        if msg.get("role") == "assistant":
                            last_assistant = msg
                            break
                    if last_assistant is not None:
                        tool_calls = last_assistant.get("tool_calls")
                        self.assertFalse(isinstance(tool_calls, list) and len(tool_calls) > 0)
                for msg in row.get("messages", []):
                    if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list) and msg.get("tool_calls"):
                        self.assertEqual(msg.get("content"), "")
                    if msg.get("role") == "tool":
                        self.assertIn("tool_call_id", msg)
                        self.assertIn("name", msg)
                        self.assertIn("content", msg)

            # Backward compatibility: old params should still run.
            output_dir_v1 = tmp / "out_v1"
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--teacher-trajectories",
                    str(teacher_path),
                    "--normal-trajectories",
                    str(normal_path),
                    "--output-dir",
                    str(output_dir_v1),
                    "--include-normal",
                    "--action-repeat",
                    "2",
                    "--anti-premature-repeat",
                    "2",
                    "--confirmation-repeat",
                    "1",
                    "--stop-boundary-repeat",
                    "1",
                ],
                check=True,
                cwd=repo,
            )
            self.assertTrue((output_dir_v1 / "mixed_sft_messages.jsonl").exists())

            output_dir_mix = tmp / "out_mix"
            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--teacher-trajectories",
                    str(teacher_path),
                    "--normal-trajectories",
                    str(normal_path),
                    "--action-diff",
                    str(action_diff_path),
                    "--output-dir",
                    str(output_dir_mix),
                    "--include-normal",
                    "--full-ratio",
                    "0.4",
                    "--action-aware-ratio",
                    "0.3",
                    "--repaired-ratio",
                    "0.2",
                    "--boundary-ratio",
                    "0.1",
                    "--max-samples-per-task",
                    "10",
                ],
                check=True,
                cwd=repo,
            )
            summary = json.loads((output_dir_mix / "action_aware_sft_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["mix_rebalance"]["rebalanced"])
            mixed_rows = [
                json.loads(line)
                for line in (output_dir_mix / "mixed_sft_messages.jsonl").read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertTrue(mixed_rows)


if __name__ == "__main__":
    unittest.main()
