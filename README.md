# Agentic-GRPO-LongHorizon

一个面向长链路、多工具调用 Agent 的工程化复现项目。  
项目围绕 `tau-bench airline` 构建了从 baseline 评测、失败诊断、teacher 轨迹采集、Qwen SFT 数据构造、QLoRA 训练，到 GRPO / DAPO-style 消融入口的完整实验链路。

## 1. 项目目标

这个仓库主要解决三类问题：

1. 把 `tau-bench airline` 的工具调用闭环跑通，并沉淀稳定的评测与诊断工具。
2. 构建适合长链路 Agent 的 SFT 数据，包括 teacher 轨迹、action-aware 样本和 assistant-only loss mask。
3. 为后续 GRPO / DAPO-style 强化学习提供可复用的工程入口、奖励设计和消融脚本。

## 2. 当前包含的内容

### 已实现

- **Stage 1**: tau-bench airline baseline wrapper 与结果解析
- **Stage 1.5**: failure diagnosis、expected-vs-actual action diff、policy auditor、failure taxonomy
- **Stage 1.6**: 强弱模型 baseline 对比
- **Stage 2**: teacher / student 数据构造、teacher-only 数据扩展
- **Stage 2.5**: Qwen SFT 格式转换、assistant-only mask 预览
- **Stage 3**: QLoRA SFT 训练脚本
- **Stage 3.5**: base vs adapter 评测、endpoint 检查、routing 验证
- **Stage 4**: GRPO / DAPO-style 消融脚本入口、PRM-Lite 过程奖励打分

### 当前不包含

- `tau-bench` 源码
- 原始大模型权重、LoRA checkpoint、训练输出
- 自动化 vLLM 进程编排
- 分布式训练平台级部署

## 3. 目录结构

```text
Agentic-GRPO-LongHorizon/
├── configs/      # 实验配置
├── docs/         # 设计文档与实验说明
├── scripts/      # 可直接运行的实验/分析脚本
├── src/          # 核心 Python 模块
├── tests/        # 单元测试
├── data/         # 运行时数据输出目录（默认不提交）
├── outputs/      # 运行时实验输出目录（默认不提交）
├── requirements.txt
├── .gitignore
└── README.md
```

说明：

- `data/` 和 `outputs/` 默认只保留 `.gitkeep`
- 仓库不提交模型文件、checkpoint、日志和中间实验产物

## 4. 环境准备

### 4.1 安装基础依赖

```bash
pip install -r requirements.txt
```

当前 `requirements.txt` 只包含本仓库通用脚本的轻量依赖：

- `pyyaml`
- `pandas`
- `tqdm`
- `rich`

### 4.2 安装 tau-bench

```bash
git clone https://github.com/sierra-research/tau-bench
cd tau-bench
pip install -e .
```

默认脚本通常假设 `tau-bench` 位于当前仓库旁边，例如：

```text
RL/
├── Agentic-GRPO-LongHorizon/
└── tau-bench/
```

### 4.3 可选依赖

#### Stage 2.5 / SFT tokenization

```bash
pip install transformers accelerate
```

#### 本地 OpenAI-compatible endpoint 检查

```bash
pip install openai
```

#### Stage 3 / QLoRA 训练

请按你的训练环境自行安装：

- `torch`
- `transformers`
- `peft`
- `trl`
- `bitsandbytes`

本仓库不强行把这些重依赖写进默认 `requirements.txt`，避免污染仅做数据处理/分析的环境。

## 5. 快速开始

### 5.1 Stage 1: baseline 评测

```bash
python scripts/run_stage1_airline.py --config configs/stage1_airline_api.yaml

python scripts/analyze_stage1_results.py ^
  --input outputs/stage1_airline_api ^
  --output outputs/stage1_airline_api/summary.json
```

### 5.2 Stage 2: teacher 数据构造

```bash
python scripts/build_stage2_teacher_dataset.py ^
  --teacher-trajectories outputs/stage1_airline_gpt4o_3tasks/trajectories.jsonl ^
  --student-trajectories outputs/stage1_airline_gpt4o_mini_3tasks/trajectories.jsonl ^
  --output-dir data/stage2
```

### 5.3 Stage 2.5: Qwen SFT 格式转换

```bash
python scripts/build_qwen_sft_format.py ^
  --config configs/stage2_5_qwen_sft.yaml
```

### 5.4 Stage 3: QLoRA SFT

```bash
python scripts/train_qwen_sft.py ^
  --config configs/stage3_qwen_qlora_sft.yaml
```

### 5.5 Stage 3.5: base vs adapter 评测

```bash
python scripts/run_stage3_5_eval.py ^
  --configs configs/stage3_5_qwen_base_eval_3tasks.yaml configs/stage3_5_qwen_sft_eval_3tasks.yaml ^
  --run-diagnostics
```

### 5.6 Stage 4: GRPO / DAPO-style 消融

```bash
python scripts/run_stage4_grpo_ablation.py ^
  --repo-dir ../agentic-grpo-longhorizon-main/agentic-grpo-longhorizon ^
  --variants vanilla_grpo turn_discount prm_lite
```

#### DAPO-style 变体

```bash
python scripts/run_stage4_grpo_ablation.py ^
  --repo-dir ../agentic-grpo-longhorizon-main/agentic-grpo-longhorizon ^
  --variants dpao_prm_lite ^
  --steps 30 ^
  --epochs 3 ^
  --dpao-max-prompt-length 1024 ^
  --dpao-max-response-length 1024 ^
  --dpao-max-model-len 3072
```

默认策略：

- 保留 `PRM-Lite` 过程奖励
- 默认不丢弃全 0 / 全 1 group
- 用更保守的长度设置适配单卡显存

## 6. 关键设计点

### 6.1 Action-aware trajectory decomposition

仓库支持把完整成功轨迹拆成关键决策点监督样本，而不是只做 full trajectory imitation。  
重点覆盖：

- 工具选择
- 写操作参数生成
- 确认前置
- 继续执行 vs 提前结束
- 多对象完成
- 停止边界

对应脚本：

- [scripts/build_action_aware_sft.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_action_aware_sft.py)
- [scripts/check_sft_message_integrity.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/check_sft_message_integrity.py)

### 6.2 Assistant-only / target-turn-only loss mask

为解决多轮工具调用场景下 Qwen chat template 的 token 边界问题，仓库实现了：

- `Render-Twice-Diff` assistant-only mask
- `target_assistant_turn_indices` 驱动的 target-turn-only supervision

对应模块：

- [src/agentic_grpo_lh/sft/mask_builder.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/sft/mask_builder.py)
- [scripts/build_qwen_sft_format.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/build_qwen_sft_format.py)

### 6.3 PRM-Lite

仓库包含离线版 `PRM-Lite` 过程奖励打分器，用于：

- 给失败轨迹打可解释过程分
- 为后续 GRPO 奖励设计提供依据

对应模块：

- [src/agentic_grpo_lh/reward/prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/src/agentic_grpo_lh/reward/prm_lite.py)
- [scripts/score_trajectories_with_prm_lite.py](D:/BaiduNetdiskDownload/aaaa_now/RL/Agentic-GRPO-LongHorizon/scripts/score_trajectories_with_prm_lite.py)

## 7. 测试

```bash
pytest -q tests
```

当前测试主要覆盖：

- action-aware SFT 样本构造
- SFT message integrity 检查
- target-only mask 行为

## 8. 发布说明

这个仓库已经按公开发布做了瘦身处理：

- 删除实验产物、checkpoint、日志和缓存
- 仅保留源码、配置、文档和测试
- 默认忽略 `data/`、`outputs/`、模型文件、`*.safetensors`、`*.pt`

发布前建议再检查一次：

```bash
git init
git add .
git status
```

确认：

1. 没有 API key、token、私有地址
2. 没有模型权重或 checkpoint
3. `data/` 和 `outputs/` 中只有 `.gitkeep`

## 9. 后续工作

当前仓库重点是工程链路、数据构造和实验脚手架。  
后续可以继续推进：

- 更大规模 teacher 轨迹采集
- 更稳定的 action-aware SFT 配比搜索
- DAPO-style / PRM-Lite / LATA 的系统消融
- 面向 `tau-bench airline` 的 long-horizon RL 训练稳定性优化

## 10. License

当前仓库尚未单独附带 License 文件。  
如果你准备公开发布，建议补充 `MIT` 或 `Apache-2.0`。
