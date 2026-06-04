from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import yaml


ROOT = Path(__file__).resolve().parents[1]


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Stage 2.5 cleaned Qwen SFT config.")
    parser.add_argument(
        "--input-sft-messages",
        type=Path,
        default=Path("data/stage2_cleaned_20tasks/filtered_sft_messages.jsonl"),
    )
    parser.add_argument(
        "--output-config",
        type=Path,
        default=Path("configs/stage2_5_qwen_cleaned_20tasks_notrunc.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/sft/qwen_cleaned_20tasks_notrunc"),
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=Path("data/sft/debug_cleaned_20tasks_notrunc"),
    )
    parser.add_argument(
        "--model-name-or-path",
        type=str,
        default="/data/tyang/models/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--max-length", type=int, default=9216)
    parser.add_argument("--preview-examples", type=int, default=5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_path = resolve_from_root(args.input_sft_messages)
    if not input_path.exists():
        raise FileNotFoundError(f"Filtered SFT messages not found: {input_path}")

    output_config = resolve_from_root(args.output_config)
    output_config.parent.mkdir(parents=True, exist_ok=True)

    config: dict[str, Any] = {
        "input_sft_messages": str(args.input_sft_messages).replace("\\", "/"),
        "output_dir": str(args.output_dir).replace("\\", "/"),
        "debug_dir": str(args.debug_dir).replace("\\", "/"),
        "model_name_or_path": args.model_name_or_path,
        "max_length": args.max_length,
        "format": "qwen_chat",
        "mask_strategy": "render_twice_diff",
        "include_tool_calls": True,
        "include_tool_observations": True,
        "truncate_long_examples": False,
        "preview_examples": args.preview_examples,
    }

    with output_config.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, allow_unicode=True, sort_keys=False)

    print(f"Saved cleaned Stage 2.5 config: {output_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
