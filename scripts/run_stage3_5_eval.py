from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from agentic_grpo_lh.utils.io import ensure_dir, load_json_or_jsonl, load_yaml, save_json
from agentic_grpo_lh.utils.logging import get_logger

logger = get_logger("stage3_5.run_eval")


def resolve_from_root(path_value: str | Path) -> Path:
    path = Path(path_value)
    if path.is_absolute():
        return path
    return (ROOT / path).resolve()


def run_step(cmd: list[str], cwd: Path) -> tuple[bool, str]:
    try:
        completed = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or f"return_code={completed.returncode}"
            return False, message[-4000:]
        return True, ""
    except Exception as exc:
        return False, str(exc)


def failed_case_task_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    data = load_json_or_jsonl(path)
    if not isinstance(data, list):
        return set()
    out: set[str] = set()
    for row in data:
        if isinstance(row, dict) and row.get("task_id") is not None:
            out.add(str(row["task_id"]))
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage 3.5 base-vs-adapter eval pipeline.")
    parser.add_argument("--configs", type=Path, nargs="+", required=True, help="Eval config YAML paths.")
    parser.add_argument("--run-diagnostics", action="store_true", help="Run Stage 1.5-style failure diagnostics.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manual_labels = ROOT / "configs" / "manual_failure_labels_stage1.json"
    manual_expected = ROOT / "configs" / "manual_expected_actions_stage1.json"
    out_dir = ensure_dir(ROOT / "outputs" / "stage3_5_eval")
    records: list[dict[str, Any]] = []

    for config_arg in args.configs:
        config_path = resolve_from_root(config_arg)
        record: dict[str, Any] = {
            "config": str(config_path),
            "output_dir": None,
            "run_success": False,
            "analysis_success": False,
            "diagnostics_success": False,
            "summary_path": None,
            "error_message": "",
        }
        try:
            config = load_yaml(config_path)
            output_dir = resolve_from_root(config["output_dir"])
            summary_path = output_dir / "summary.json"
            record["output_dir"] = str(output_dir)
            record["summary_path"] = str(summary_path)

            run_ok, run_err = run_step(
                [sys.executable, str(ROOT / "scripts" / "run_stage1_airline.py"), "--config", str(config_path)],
                ROOT,
            )
            record["run_success"] = run_ok
            if not run_ok:
                record["error_message"] = f"run failed: {run_err}"

            analyze_ok, analyze_err = run_step(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "analyze_stage1_results.py"),
                    "--input",
                    str(output_dir),
                    "--output",
                    str(summary_path),
                ],
                ROOT,
            )
            record["analysis_success"] = analyze_ok
            if not analyze_ok and not record["error_message"]:
                record["error_message"] = f"analysis failed: {analyze_err}"

            diagnostics_ok = True
            failed_cases = output_dir / "failed_cases.jsonl"
            if args.run_diagnostics and failed_cases.exists():
                diag_cmd = [
                    sys.executable,
                    str(ROOT / "scripts" / "diagnose_failed_cases.py"),
                    "--input",
                    str(failed_cases),
                    "--output-json",
                    str(output_dir / "failure_diagnosis.json"),
                    "--output-csv",
                    str(output_dir / "failure_diagnosis.csv"),
                ]
                if manual_labels.exists():
                    diag_cmd.extend(["--manual-labels", str(manual_labels)])
                diagnosis_ok, diagnosis_err = run_step(diag_cmd, ROOT)
                diagnostics_ok = diagnostics_ok and diagnosis_ok
                if not diagnosis_ok and not record["error_message"]:
                    record["error_message"] = f"diagnosis failed: {diagnosis_err}"

                overlapping_expected = failed_case_task_ids(failed_cases) & set(
                    str(key) for key in (load_json_or_jsonl(manual_expected).keys() if manual_expected.exists() else [])
                )
                if manual_expected.exists() and overlapping_expected:
                    action_ok, action_err = run_step(
                        [
                            sys.executable,
                            str(ROOT / "scripts" / "compare_expected_actual_actions.py"),
                            "--input",
                            str(failed_cases),
                            "--manual-expected",
                            str(manual_expected),
                            "--output-json",
                            str(output_dir / "action_diff.json"),
                            "--output-md",
                            str(output_dir / "action_diff.md"),
                        ],
                        ROOT,
                    )
                    diagnostics_ok = diagnostics_ok and action_ok
                    if not action_ok and not record["error_message"]:
                        record["error_message"] = f"action diff failed: {action_err}"

                if (output_dir / "failure_diagnosis.json").exists() and (output_dir / "action_diff.json").exists():
                    taxonomy_ok, taxonomy_err = run_step(
                        [
                            sys.executable,
                            str(ROOT / "scripts" / "failure_taxonomy_summary.py"),
                            "--diagnosis",
                            str(output_dir / "failure_diagnosis.json"),
                            "--action-diff",
                            str(output_dir / "action_diff.json"),
                            "--output-json",
                            str(output_dir / "failure_taxonomy_summary.json"),
                            "--output-md",
                            str(output_dir / "failure_taxonomy_summary.md"),
                        ],
                        ROOT,
                    )
                    diagnostics_ok = diagnostics_ok and taxonomy_ok
                    if not taxonomy_ok and not record["error_message"]:
                        record["error_message"] = f"taxonomy failed: {taxonomy_err}"

            record["diagnostics_success"] = diagnostics_ok
            logger.info(
                f"Completed {config_path.name}: run={record['run_success']} "
                f"analysis={record['analysis_success']} diagnostics={record['diagnostics_success']}"
            )
        except Exception as exc:
            if not record["error_message"]:
                record["error_message"] = str(exc)
        records.append(record)

    meta_path = out_dir / "stage3_5_eval_run_meta.json"
    save_json({"runs": records}, meta_path)
    logger.info(f"Saved Stage 3.5 eval run metadata to {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
