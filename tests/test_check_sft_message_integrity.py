from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class CheckSFTMessageIntegrityTest(unittest.TestCase):
    def test_integrity_detects_num_tool_calls_mismatch(self) -> None:
        repo = Path(__file__).resolve().parents[1]
        script = repo / "scripts" / "check_sft_message_integrity.py"

        rows = [
            {
                "task_id": "1",
                "trial_id": 0,
                "success": True,
                "reward": 1.0,
                "messages": [
                    {"role": "user", "content": "book"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "book_reservation", "arguments": "{}"},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_1", "name": "book_reservation", "content": "ok"},
                ],
                "metadata": {
                    "num_tool_calls": 2,
                    "tool_sequence": [{"tool_name": "book_reservation"}],
                    "write_actions": [{"tool_name": "book_reservation", "arguments": {}}],
                    "sample_type": "write_action_argument",
                    "target_assistant_turn_indices": [5],
                },
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            input_path = tmp / "sft.jsonl"
            output_json = tmp / "report.json"
            output_md = tmp / "report.md"
            with input_path.open("w", encoding="utf-8") as f:
                for row in rows:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")

            subprocess.run(
                [
                    sys.executable,
                    str(script),
                    "--input",
                    str(input_path),
                    "--output-json",
                    str(output_json),
                    "--output-md",
                    str(output_md),
                ],
                check=True,
                cwd=repo,
            )

            report = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertEqual(report["total_samples"], 1)
            self.assertEqual(report["warning_counts"].get("num_tool_calls_mismatch", 0), 1)
            self.assertEqual(report["warning_counts"].get("target_assistant_turn_index_not_assistant@5", 0), 1)
            sample = report["samples"][0]
            self.assertEqual(sample["checks"]["actual_assistant_tool_calls"], 1)
            self.assertEqual(sample["checks"]["metadata_num_tool_calls"], 2)


if __name__ == "__main__":
    unittest.main()
