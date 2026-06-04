from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check Stage4 GRPO runtime prerequisites.")
    parser.add_argument("--python-bin", type=Path, required=True)
    parser.add_argument("--repo-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checks: dict[str, dict] = {}
    warnings: list[str] = []

    repo_dir = args.repo_dir.resolve()
    checks["repo_dir"] = {"exists": repo_dir.exists(), "path": str(repo_dir)}
    checks["configs_dir"] = {"exists": (repo_dir / "configs").exists(), "path": str(repo_dir / "configs")}

    mods = ["verl", "ray", "deepspeed", "vllm", "torch", "transformers"]
    for mod in mods:
        found = importlib.util.find_spec(mod) is not None
        checks[f"mod:{mod}"] = {"found": found}
        if not found:
            warnings.append(f"Missing module: {mod}")

    ok = checks["repo_dir"]["exists"] and checks["configs_dir"]["exists"] and all(
        checks[f"mod:{m}"]["found"] for m in mods
    )
    summary = {"ok": ok, "checks": checks, "warnings": warnings}
    out = args.output.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved: {out}")
    if warnings:
        print("Warnings:")
        for w in warnings:
            print(f"- {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
