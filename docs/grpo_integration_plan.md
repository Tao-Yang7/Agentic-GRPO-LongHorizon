# GRPO Integration Plan

## Why Not Start GRPO Immediately

We should not start GRPO until we have a reliable SFT evaluation baseline.  
Current Stage 3.5 sanity results show that the adapter can run end-to-end, but it does not yet improve success on the 3-task split. Starting GRPO too early risks optimizing noisy or uninformative rewards.

## GRPO Preconditions

Before a GRPO pilot, we should have:

1. Stage 3.5 split-level evaluation completed on `sanity`, `seen`, and `heldout`.
2. SFT adapter shows at least one of:
   - seen split improvement, or
   - stable behavior plus meaningful PRM-Lite separation between better and worse trajectories.
3. PRM-Lite offline scoring confirms that process-level penalties and bonuses correlate with trajectory quality.

## GRPO Pilot Plan

Start small and controlled:

1. Use a small task subset first (for example a subset of airline tasks).
2. Use `group_size` 2 or 4.
3. Use a hybrid reward:
   - final evaluator reward
   - plus PRM-Lite process reward
4. Compute policy logprob only on assistant tokens.
5. Monitor reward distribution to avoid all-zero reward saturation.

## Reward Shape (Pilot)

Use a practical additive form:

`reward = final_success_reward + process_reward - redundancy_penalty`

The goal is not a perfect reward function on day one.  
The goal is a stable pilot where process rewards provide useful gradients and do not dominate final task success.
