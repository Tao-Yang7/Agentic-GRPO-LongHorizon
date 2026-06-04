# Agentic-GRPO-LongHorizon

这是一个面向**长链路、多工具调用 Agent** 的工程化复现项目，实验环境基于 `tau-bench airline`。  
仓库覆盖了从 baseline 评测、失败诊断、teacher 轨迹采集、Qwen SFT 数据构造、QLoRA 微调，到本地 serving 评测与 GRPO / DAPO-style 消融入口的完整实验链路。

## 项目内容

本仓库当前包含：

- `tau-bench airline` baseline wrapper 与结果解析
- 轨迹标准化、失败诊断、action-level diff、failure taxonomy
- teacher-only / teacher-student 数据构造
- Qwen SFT 数据格式转换
- assistant-only / target-turn-only loss mask
- QLoRA SFT 训练脚本
- base vs adapter 本地评测脚手架
- PRM-Lite 离线过程奖励打分
- GRPO / DAPO-style 消融脚本入口

本仓库当前不包含：

- `tau-bench` 源码
- 模型权重、LoRA checkpoint、训练输出
- 实验日志、生成数据集、评测产物
- 自动化 vLLM 进程编排

## 仓库结构

```text
Agentic-GRPO-LongHorizon/
├── configs/      # 实验配置
├── docs/         # 设计文档与实验说明
├── scripts/      # 可直接运行的脚本入口
├── src/          # Python 核心模块
├── tests/        # 单元测试
├── data/         # 运行时数据目录（默认不提交）
├── outputs/      # 运行时输出目录（默认不提交）
├── .gitignore
├── requirements.txt
└── README.md
```

说明：

- `data/` 与 `outputs/` 默认只保留 `.gitkeep`
- 仓库不提交模型文件、checkpoint、日志和实验产物

## 环境准备

### 1. 安装基础依赖

```bash
pip install -r requirements.txt
```

当前基础依赖包括：

- `pyyaml`
- `pandas`
- `tqdm`
- `rich`

### 2. 安装 tau-bench

```bash
git clone https://github.com/sierra-research/tau-bench
cd tau-bench
pip install -e .
```

默认脚本通常假设目录结构如下：

```text
RL/
├── Agentic-GRPO-LongHorizon/
└── tau-bench/
```

### 3. 可选依赖

#### Stage 2.5 / SFT tokenization

```bash
pip install transformers accelerate
```

#### 本地 OpenAI-compatible endpoint 检查

```bash
pip install openai
```

#### Stage 3 / QLoRA 训练

训练环境请按需安装：

- `torch`
- `transformers`
- `peft`
- `trl`
- `bitsandbytes`

仓库没有把这些重依赖强行写进默认 `requirements.txt`，避免污染仅做数据处理或分析的环境。

## 快速开始

### Stage 1：baseline 评测

```bash
python scripts/run_stage1_airline.py --config configs/stage1_airline_api.yaml

python scripts/analyze_stage1_results.py \
  --input outputs/stage1_airline_api \
  --output outputs/stage1_airline_api/summary.json
```

### Stage 2：teacher 数据构造

```bash
python scripts/build_stage2_teacher_dataset.py \
  --teacher-trajectories outputs/stage1_airline_gpt4o_3tasks/trajectories.jsonl \
  --student-trajectories outputs/stage1_airline_gpt4o_mini_3tasks/trajectories.jsonl \
  --output-dir data/stage2
```

### Stage 2.5：Qwen SFT 格式转换

```bash
python scripts/build_qwen_sft_format.py \
  --config configs/stage2_5_qwen_sft.yaml
```

### Stage 3：QLoRA SFT

```bash
python scripts/train_qwen_sft.py \
  --config configs/stage3_qwen_qlora_sft.yaml
```

### Stage 3.5：base vs adapter 评测

```bash
python scripts/run_stage3_5_eval.py \
  --configs configs/stage3_5_qwen_base_eval_3tasks.yaml configs/stage3_5_qwen_sft_eval_3tasks.yaml \
  --run-diagnostics
```

### Stage 4：GRPO / DAPO-style 消融

```bash
python scripts/run_stage4_grpo_ablation.py \
  --repo-dir ../agentic-grpo-longhorizon-main/agentic-grpo-longhorizon \
  --variants vanilla_grpo turn_discount prm_lite
```

DAPO-style 示例：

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

## 关键实现点

### 1. Action-aware SFT 数据构造

仓库支持将完整成功轨迹拆解为关键决策点监督样本，而不是只做 full trajectory imitation。  
重点覆盖：

- 工具选择
- 写操作参数生成
- 写前确认
- 继续执行 vs 提前结束
- 多对象完成
- no-extra-write / stop-boundary

相关脚本：

- [scripts/build_action_aware_sft.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_action_aware_sft.py)
- [scripts/check_sft_message_integrity.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/check_sft_message_integrity.py)

### 2. Assistant-only / Target-turn-only Mask

针对多轮工具调用场景下 Qwen chat template 的 token 边界问题，仓库实现了：

- `Render-Twice-Diff` assistant-only mask
- 基于 `target_assistant_turn_indices` 的 target-turn-only supervision

相关模块：

- [src/agentic_grpo_lh/sft/mask_builder.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/sft/mask_builder.py)
- [scripts/build_qwen_sft_format.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_qwen_sft_format.py)

### 3. PRM-Lite

仓库包含离线版 `PRM-Lite` 过程奖励打分器，用于：

- 给失败轨迹打可解释过程分
- 为后续 GRPO 奖励设计提供依据

相关模块：

- [src/agentic_grpo_lh/reward/prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/reward/prm_lite.py)
- [scripts/score_trajectories_with_prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/score_trajectories_with_prm_lite.py)

## 测试

```bash
pytest -q tests
```

当前测试主要覆盖：

- action-aware SFT 样本生成
- SFT message integrity 检查
- target-only mask 行为
