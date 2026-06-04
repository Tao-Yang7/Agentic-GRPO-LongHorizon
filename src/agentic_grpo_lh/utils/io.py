from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return it as a Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def load_yaml(path: str | Path) -> dict[str, Any]:
    yaml_path = Path(path)
    if not yaml_path.exists():
        raise FileNotFoundError(f"YAML config not found: {yaml_path}")
    with yaml_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping at {yaml_path}, got {type(data).__name__}")
    return data


def save_json(obj: Any, path: str | Path) -> Path:
    json_path = Path(path)
    ensure_dir(json_path.parent)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
    return json_path


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> Path:
    jsonl_path = Path(path)
    ensure_dir(jsonl_path.parent)
    with jsonl_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False))
            f.write("\n")
    return jsonl_path


def load_json_or_jsonl(path: str | Path) -> Any:
    data_path = Path(path)
    if not data_path.exists():
        raise FileNotFoundError(f"JSON/JSONL file not found: {data_path}")

    suffix = data_path.suffix.lower()
    if suffix == ".jsonl":
        rows: list[Any] = []
        with data_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSONL at {data_path}:{line_no}: {exc}") from exc
        return rows

    if suffix == ".json":
        with data_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    raise ValueError(f"Unsupported file suffix for {data_path}; expected .json or .jsonl")
