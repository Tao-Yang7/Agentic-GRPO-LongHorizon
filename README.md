# Agentic-GRPO-LongHorizon

Agentic-GRPO-LongHorizon is an engineering-focused reproduction project for long-horizon, multi-tool LLM agents on `tau-bench airline`.

The repository covers the full experimental path from baseline evaluation, failure diagnosis, teacher trajectory collection, Qwen SFT data construction, QLoRA fine-tuning, and local serving evaluation, to GRPO / DAPO-style ablation entrypoints.

## What this repository contains

- `tau-bench airline` baseline wrappers and result parsers
- trajectory normalization, failure diagnosis, and action-level diff tools
- teacher-only and teacher-student dataset builders
- Qwen-compatible SFT message formatting and assistant-only / target-turn-only loss masking
- QLoRA SFT training scripts
- local base-vs-adapter evaluation harness
- offline PRM-Lite scoring utilities
- GRPO / DAPO-style experiment launchers and configuration scaffolding

## What this repository does not contain

- `tau-bench` source code
- model weights or checkpoints
- experiment outputs, logs, or generated datasets
- automated vLLM process orchestration

## Repository structure

```text
Agentic-GRPO-LongHorizon/
├── configs/      # experiment and pipeline configs
├── docs/         # design notes and experiment documentation
├── scripts/      # runnable entry scripts
├── src/          # Python package source
├── tests/        # unit tests
├── data/         # runtime data directory (gitkept, outputs ignored)
├── outputs/      # runtime outputs directory (gitkept, outputs ignored)
├── .gitignore
├── requirements.txt
└── README.md
```

## Environment setup

### 1. Install lightweight dependencies

```bash
pip install -r requirements.txt
```

Current base dependencies:

- `pyyaml`
- `pandas`
- `tqdm`
- `rich`

### 2. Install tau-bench

```bash
git clone https://github.com/sierra-research/tau-bench
cd tau-bench
pip install -e .
```

The scripts usually assume the following layout:

```text
RL/
├── Agentic-GRPO-LongHorizon/
└── tau-bench/
```

### 3. Optional dependencies

For Stage 2.5 tokenization:

```bash
pip install transformers accelerate
```

For local OpenAI-compatible endpoint checks:

```bash
pip install openai
```

For Stage 3 QLoRA training, install the training stack in your own environment as needed:

- `torch`
- `transformers`
- `peft`
- `trl`
- `bitsandbytes`

## Quick start

### Stage 1: baseline evaluation

```bash
python scripts/run_stage1_airline.py --config configs/stage1_airline_api.yaml

python scripts/analyze_stage1_results.py \
  --input outputs/stage1_airline_api \
  --output outputs/stage1_airline_api/summary.json
```

### Stage 2: teacher trajectory dataset building

```bash
python scripts/build_stage2_teacher_dataset.py \
  --teacher-trajectories outputs/stage1_airline_gpt4o_3tasks/trajectories.jsonl \
  --student-trajectories outputs/stage1_airline_gpt4o_mini_3tasks/trajectories.jsonl \
  --output-dir data/stage2
```

### Stage 2.5: Qwen SFT format conversion

```bash
python scripts/build_qwen_sft_format.py \
  --config configs/stage2_5_qwen_sft.yaml
```

### Stage 3: QLoRA SFT

```bash
python scripts/train_qwen_sft.py \
  --config configs/stage3_qwen_qlora_sft.yaml
```

### Stage 3.5: base vs adapter evaluation

```bash
python scripts/run_stage3_5_eval.py \
  --configs configs/stage3_5_qwen_base_eval_3tasks.yaml configs/stage3_5_qwen_sft_eval_3tasks.yaml \
  --run-diagnostics
```

### Stage 4: GRPO / DAPO-style ablations

```bash
python scripts/run_stage4_grpo_ablation.py \
  --repo-dir ../agentic-grpo-longhorizon-main/agentic-grpo-longhorizon \
  --variants vanilla_grpo turn_discount prm_lite
```

DAPO-style example:

```bash
python scripts/run_stage4_grpo_ablation.py \
  --repo-dir ../agentic-grpo-longhorizon-main/agentic-grpo-longhorizon \
  --variants dpao_prm_lite \
  --steps 30 \
  --epochs 3 \
  --dpao-max-prompt-length 1024 \
  --dpao-max-response-length 1024 \
  --dpao-max-model-len 3072
```

## Key implementation points

### Action-aware SFT construction

The repository includes action-aware trajectory decomposition for long-horizon tool-use SFT.  
Instead of training only on full successful conversations, the pipeline can derive targeted supervision samples around:

- tool selection
- write-action argument generation
- confirmation before write
- continue-vs-stop decisions
- multi-object completion
- no-extra-write boundaries

Relevant files:

- [scripts/build_action_aware_sft.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_action_aware_sft.py)
- [scripts/check_sft_message_integrity.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/check_sft_message_integrity.py)

### Assistant-only / target-turn-only masking

The SFT pipeline implements render-twice-diff masking for multi-turn tool-use chat data.  
It supports:

- assistant-only masking
- target-turn-only masking through `target_assistant_turn_indices`

Relevant files:

- [src/agentic_grpo_lh/sft/mask_builder.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/sft/mask_builder.py)
- [scripts/build_qwen_sft_format.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_qwen_sft_format.py)

### PRM-Lite

The repository also includes an offline PRM-Lite scorer for process-level diagnostics and reward design.

Relevant files:

- [src/agentic_grpo_lh/reward/prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/reward/prm_lite.py)
- [scripts/score_trajectories_with_prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/score_trajectories_with_prm_lite.py)

## Tests

```bash
pytest -q tests
```

Current tests cover:

- action-aware SFT sample generation
- SFT message integrity checks
- target-only mask behavior
