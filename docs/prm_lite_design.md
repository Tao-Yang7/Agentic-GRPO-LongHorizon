# PRM-Lite Design for Agentic-GRPO-LongHorizon

## Motivation

Stage 1.5 and Stage 1.6 show that gpt-4o-mini failures are concentrated in tool argument precision, confirmation-before-write, over-execution, and multi-reservation planning. These failure modes can be converted into lightweight process rewards.

## Candidate Reward Signals

1. Write-action argument precision
   - correct reservation_id
   - correct flight_id
   - correct baggage count
   - correct payment amount

2. Confirmation-before-write
   - reward if write tool happens after explicit user confirmation
   - penalty if write_before_confirmation

3. Multi-reservation coverage
   - reward proportional to completed expected reservations
   - penalize partial completion

4. Boundary control / over-execution
   - penalty for extra write actions not requested by user
   - penalty for booking after cancellation if not required

5. Repeated write action penalty
   - penalize duplicate write action with same arguments

## Connection to Stage 2 Data

teacher_student_pairs.jsonl provides paired success/failure examples that can be used to design or validate PRM-Lite signals.

## Later Use in GRPO

PRM-Lite can be combined with final evaluator reward during GRPO:

reward = final_success_reward + process_reward - redundancy_penalty

The goal is to keep this engineering-friendly and interpretable instead of introducing a heavy reward stack too early.
