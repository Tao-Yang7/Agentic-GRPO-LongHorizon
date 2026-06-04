# Stage 2.5 Qwen SFT Format Notes

## Purpose

Stage 2.5 converts teacher success trajectories into Qwen-compatible SFT message data and builds assistant-only loss mask previews.

## Why assistant-only mask?

SFT training should only learn assistant-generated content, including natural language responses and tool calls. It should not learn user simulator turns, tool observations, or system policy text.

## Current Inputs

data/stage2/sft_messages.jsonl

## Outputs

- qwen_sft_messages.jsonl
- qwen_sft_tokenized_preview.jsonl
- qwen_sft_format_summary.json
- qwen_sft_format_summary.md
- qwen_sft_errors.jsonl
- qwen_sft_mask_inspection.md

## Limitations

- Current data only contains 3 teacher success samples, which is enough to validate the pipeline but not enough to train a model.
- The render_twice_diff mask is an engineering fallback. Later stages can cross-check it against official tokenizer or chat-template assistant mask support.
- Stage 3 will handle LoRA/QLoRA SFT rather than implementing training here.
