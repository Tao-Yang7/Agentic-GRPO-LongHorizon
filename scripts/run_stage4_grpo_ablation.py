from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Stage4 GRPO ablation (vanilla / turn_discount / prm_lite).")
    parser.add_argument("--repo-dir", type=Path, required=True, help="Reference repo root containing configs/ and verl entry.")
    parser.add_argument("--python-bin", type=Path, default=Path(sys.executable), help="Python used to run verl.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/stage4_grpo_ablation"), help="Output summary dir.")
    parser.add_argument("--steps", type=int, default=30, help="Override trainer.total_training_steps for quick pilot.")
    parser.add_argument("--epochs", type=int, default=3, help="Override trainer.total_epochs for quick pilot.")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["vanilla_grpo", "turn_discount", "prm_lite"],
        help="Variant names mapped to config files.",
    )
    parser.add_argument("--dpao-max-prompt-length", type=int, default=1024, help="DPAO-style prompt length cap.")
    parser.add_argument("--dpao-max-response-length", type=int, default=1024, help="DPAO-style response length cap.")
    parser.add_argument(
        "--dpao-max-model-len",
        type=int,
        default=3072,
        help="DPAO-style rollout model length cap. Kept conservative for 24GB GPU.",
    )
    parser.add_argument(
        "--dpao-enable-filter-groups",
        action="store_true",
        help="Enable DPAO filter_groups. Default keeps all groups (your requested behavior).",
    )
    return parser.parse_args()


def variant_to_config_name(variant: str) -> str:
    mapping = {
        "vanilla_grpo": "vanilla_grpo",
        "turn_discount": "turn_discount",
        "prm_lite": "prm_lite",
        "prm_lite_lata": "prm_lite_lata",
        "lata": "lata",
        # DPAO-style knobs are injected as hydra overrides on top of vanilla_grpo.
        "dpao_prm_lite": "vanilla_grpo",
    }
    if variant not in mapping:
        raise ValueError(f"Unknown variant: {variant}")
    return mapping[variant]


def build_variant_overrides(
    variant: str,
    dpao_max_prompt_length: int,
    dpao_max_response_length: int,
    dpao_max_model_len: int,
    dpao_enable_filter_groups: bool,
) -> list[str]:
    if variant != "dpao_prm_lite":
        return []

    max_batched_tokens = dpao_max_prompt_length + dpao_max_response_length
    overrides = [
        # Keep GRPO estimator, but use DPAO-style stability knobs.
        "algorithm.adv_estimator=grpo",
        # Keep process reward from tau-bench PRM-Lite interaction config.
        "actor_rollout_ref.rollout.multi_turn.interaction_config_path=configs/interaction_config/tau_bench_airline_prm_lite.yaml",
        # DPAO-like PPO clipping.
        "actor_rollout_ref.actor.clip_ratio_low=0.2",
        "actor_rollout_ref.actor.clip_ratio_high=0.28",
        "actor_rollout_ref.actor.clip_ratio_c=10.0",
        # DPAO-like token-wise loss aggregation and dynamic batching.
        "actor_rollout_ref.actor.loss_agg_mode=token-mean",
        "actor_rollout_ref.actor.use_dynamic_bsz=true",
        "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true",
        "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true",
        "actor_rollout_ref.model.use_remove_padding=true",
        # Conservative length setup for 24GB class cards.
        f"data.max_prompt_length={dpao_max_prompt_length}",
        f"data.max_response_length={dpao_max_response_length}",
        f"actor_rollout_ref.rollout.max_model_len={dpao_max_model_len}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={max_batched_tokens}",
        f"actor_rollout_ref.rollout.max_num_seqs=4",
        "actor_rollout_ref.rollout.enable_chunked_prefill=true",
        # DPAO paper often enables group filtering; your requirement is to keep all groups.
        f"algorithm.filter_groups.enable={'true' if dpao_enable_filter_groups else 'false'}",
        "algorithm.filter_groups.metric=seq_reward",
        "algorithm.filter_groups.max_num_gen_batches=0",
    ]
    return overrides


def run_one(
    repo_dir: Path,
    python_bin: Path,
    variant: str,
    steps: int,
    epochs: int,
    output_dir: Path,
    dpao_max_prompt_length: int,
    dpao_max_response_length: int,
    dpao_max_model_len: int,
    dpao_enable_filter_groups: bool,
) -> dict[str, Any]:
    config_name = variant_to_config_name(variant)
    log_dir = output_dir / variant
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "train.log"

    cmd = [
        str(python_bin),
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={str(repo_dir / 'configs' / 'train' / 'grpo')}",
        f"--config-name={config_name}",
        f"trainer.total_training_steps={steps}",
        f"trainer.total_epochs={epochs}",
        "++ray_kwargs.ray_init={}",
        "++transfer_queue.enable=false",
        "++global_profiler.tool=none",
    ]
    cmd.extend(
        build_variant_overrides(
            variant=variant,
            dpao_max_prompt_length=dpao_max_prompt_length,
            dpao_max_response_length=dpao_max_response_length,
            dpao_max_model_len=dpao_max_model_len,
            dpao_enable_filter_groups=dpao_enable_filter_groups,
        )
    )
    start = datetime.utcnow().isoformat()
    completed = subprocess.run(
        cmd,
        cwd=repo_dir,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    end = datetime.utcnow().isoformat()
    log_path.write_text((completed.stdout or "") + "\n\n[STDERR]\n" + (completed.stderr or ""), encoding="utf-8")
    return {
        "variant": variant,
        "config_name": config_name,
        "command": cmd,
        "start_time": start,
        "end_time": end,
        "return_code": completed.returncode,
        "success": completed.returncode == 0,
        "log_path": str(log_path),
    }


def render_md(summary: dict[str, Any]) -> str:
    lines = [
        "# Stage4 GRPO Ablation Run Summary",
        "",
        "| variant | success | return_code | log |",
        "|---|---:|---:|---|",
    ]
    for row in summary.get("runs", []):
        lines.append(f"| {row['variant']} | {str(row['success']).lower()} | {row['return_code']} | {row['log_path']} |")
    lines.append("")
    lines.append("## Notes")
    lines.extend(f"- {w}" for w in summary.get("warnings", []))
    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    repo_dir = args.repo_dir.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    runs: list[dict[str, Any]] = []

    if not (repo_dir / "configs").exists():
        raise FileNotFoundError(f"Missing configs dir: {repo_dir / 'configs'}")

    for variant in args.variants:
        try:
            run_meta = run_one(
                repo_dir=repo_dir,
                python_bin=args.python_bin.resolve(),
                variant=variant,
                steps=args.steps,
                epochs=args.epochs,
                output_dir=output_dir,
                dpao_max_prompt_length=args.dpao_max_prompt_length,
                dpao_max_response_length=args.dpao_max_response_length,
                dpao_max_model_len=args.dpao_max_model_len,
                dpao_enable_filter_groups=args.dpao_enable_filter_groups,
            )
            runs.append(run_meta)
            if not run_meta["success"]:
                warnings.append(f"{variant} failed; check log: {run_meta['log_path']}")
        except Exception as exc:
            runs.append(
                {
                    "variant": variant,
                    "success": False,
                    "return_code": -1,
                    "error": str(exc),
                }
            )
            warnings.append(f"{variant} exception: {exc}")

    summary = {
        "repo_dir": str(repo_dir),
        "python_bin": str(args.python_bin.resolve()),
        "steps": args.steps,
        "epochs": args.epochs,
        "runs": runs,
        "warnings": warnings,
    }
    json_path = output_dir / "ablation_run_summary.json"
    md_path = output_dir / "ablation_run_summary.md"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_md(summary), encoding="utf-8")
    print(f"Saved: {json_path}")
    print(f"Saved: {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
