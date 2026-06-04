# Stage 3 LoRA and QLoRA SFT

## Purpose

Stage 3 performs real supervised fine-tuning on top of the Stage 2.5 Qwen-formatted teacher trajectories. It reuses the assistant-only loss mask logic so the model only learns assistant responses and tool calls.

## Inputs

- `data/sft/qwen/qwen_sft_messages.jsonl`
- `configs/stage3_qwen_qlora_sft.yaml`
- `configs/stage3_qwen_lora_sft.yaml`

## Training Modes

1. QLoRA
   - Loads the base model in 4-bit with bitsandbytes.
   - Recommended as the default path on 4090-class GPUs.

2. LoRA
   - Loads the base model in standard precision and applies LoRA adapters.
   - Simpler conceptually, but usually needs more VRAM than QLoRA.

## Current Design

- Base model: `Qwen/Qwen2.5-7B-Instruct`
- Adapter method: PEFT LoRA
- Loss masking: render-twice-diff assistant-only mask
- Trainer backend: Hugging Face `Trainer`
- Data source: normalized Qwen messages from Stage 2.5

## Outputs

- adapter checkpoints under `outputs/stage3/...`
- tokenizer files
- `training_meta.json`
- Trainer metrics and state files

## Notes

- This stage still uses only 3 teacher samples, so it validates the training pipeline rather than delivering a useful final model.
- More training data should be added through Stage 2 data expansion before expecting meaningful downstream quality.
