# Stage 2 Data Expansion Notes

## Purpose

The previous Stage 3 QLoRA run validated the training pipeline with 3 teacher samples. Stage 2 Data Expansion increases the number of gpt-4o teacher success trajectories to make SFT training meaningful.

## Why teacher-only?

For SFT, successful gpt-4o teacher trajectories are sufficient as demonstrations. Student failure trajectories are useful for diagnostics and PRM-Lite design, but not required for basic SFT data expansion.

## Recommended Workflow

1. Run 20-task gpt-4o teacher rollout.
2. Analyze tau-bench results.
3. Keep only reward=1 trajectories.
4. Build teacher-only Stage 2 dataset.
5. Convert to Qwen SFT format with assistant-only mask.
6. Re-run QLoRA SFT with expanded data.
7. Evaluate base Qwen vs SFT adapter later.

## Current Limitation

- 20 tasks is still small but much more meaningful than 3 samples.
- Sequence length is currently capped at 2048 for 24GB 4090 stability.
- Later experiments can scale to 50 tasks and longer max_length.
