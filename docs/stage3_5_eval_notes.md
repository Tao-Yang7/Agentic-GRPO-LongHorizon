# Stage 3.5 Evaluation Notes

## Purpose

Stage 3.5 evaluates whether the QLoRA SFT adapter improves Qwen2.5-7B on tau-bench airline compared with the base model.

## Serving Local Qwen with vLLM

Base endpoint:

```bash
CUDA_VISIBLE_DEVICES=2 vllm serve /data/tyang/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b-base \
  --host 0.0.0.0 \
  --port 8001 \
  --max-model-len 9216 \
  --gpu-memory-utilization 0.90 \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

Adapter endpoint:

```bash
CUDA_VISIBLE_DEVICES=2 vllm serve /data/tyang/models/Qwen2.5-7B-Instruct \
  --served-model-name qwen2.5-7b-sft \
  --host 0.0.0.0 \
  --port 8002 \
  --max-model-len 9216 \
  --gpu-memory-utilization 0.90 \
  --enable-lora \
  --lora-modules qwen2.5-7b-sft=/data/tyang/Agentic-GRPO-LongHorizon/outputs/stage3_qwen_qlora_sft_gpu2_full_20tasks \
  --enable-auto-tool-choice \
  --tool-call-parser hermes
```

If a single GPU cannot host both endpoints at once, run base evaluation first, stop that service, then run the adapter evaluation.

If vLLM LoRA serving is incompatible with the current adapter, a practical fallback is to merge the LoRA weights first and serve the merged model separately.

If `server5` needs your local proxy to reach the OpenAI-backed user simulator, remember that localhost agent traffic must bypass that proxy. In practice:

```bash
export http_proxy=http://127.0.0.1:7897
export https_proxy=http://127.0.0.1:7897
export NO_PROXY=127.0.0.1,localhost,0.0.0.0
export no_proxy=127.0.0.1,localhost,0.0.0.0
```

The project wrapper now injects `NO_PROXY/no_proxy` automatically for local `openai_compatible` agent endpoints, so tau-bench agent requests do not get accidentally routed through the outbound proxy while the gpt-4o user simulator still can.

## Tool Calling Smoke Test

Before running tau-bench, run `test_local_qwen_tool_calling.py`. If `message.tool_calls` is empty, tau-bench may not be able to execute tools reliably.

## Evaluation Splits

- 3tasks sanity check: `[0, 1, 2]`
- seen tasks: `[1, 4, 6, 7, 12, 13, 15, 16, 17, 18]`
- heldout tasks: `[0, 2, 3, 5, 8, 9, 10, 11, 14, 19]`

## Interpretation

- Improvement on seen tasks indicates imitation of teacher trajectories.
- Improvement on heldout tasks indicates some generalization.
- No improvement may be caused by small data, parsing/tool-calling mismatch, or adapter overfitting.

## Limitations

- Only 10 teacher success samples were used for this adapter.
- Stage 3.5 is evaluation only, not GRPO.
- GRPO should come after a reliable SFT evaluation baseline.

## Recommended Verification Order

1. Start the vLLM endpoint manually.
2. Run the environment check.
3. Run the endpoint check.
4. Run the tool-calling smoke test.
5. Run routing validation.
6. Generate the ready report.
7. Run tau-bench eval.
8. Check eval outputs.
9. Compare base vs adapter.

## Troubleshooting

### vLLM endpoint connection refused

- Check whether the vLLM service is actually running.
- Check the port and host binding.
- Try `curl http://127.0.0.1:8001/v1/models`.

### model not found

- Check whether `--served-model-name` matches `agent_model` in the eval config.

### tool_calls is empty

- Check `--enable-auto-tool-choice`.
- Check `--tool-call-parser hermes`.
- Check whether the Qwen tokenizer/chat template is compatible with the served stack.
- If content contains tool-call-like text but `tool_calls` is empty, the parser likely did not activate.

### user simulator requests go to the local endpoint

- Check whether `OPENAI_BASE_URL` or `OPENAI_API_BASE` was globally overridden.
- Check whether the openai-compatible route is isolated to the agent provider only.

### total_episodes = 0

- Check `run_stderr.log`.
- Check for AuthenticationError.
- Check endpoint connectivity.
- Check LiteLLM provider routing.
- If `http_proxy/https_proxy` are set for outbound internet access, make sure localhost agent traffic bypasses them via `NO_PROXY/no_proxy`. Otherwise local vLLM requests can fail with `502 Bad Gateway` before they even reach the endpoint.

### CUDA OOM

- Lower `max_model_len`.
- Lower `gpu_memory_utilization`.
- Stop the other endpoint.
- Make sure only one heavy endpoint is using GPU2.
