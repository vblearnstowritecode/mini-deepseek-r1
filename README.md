# Mini DeepSeek-R1: Pure GRPO on GSM8K Math

## For Humans

A miniature **DeepSeek-R1-Zero** recipe in one PyTorch file: starting from a raw **`Qwen2.5-3B` Base** model (zero SFT), trained with **Pure GRPO** and a 15-line Python math Judge on real **GSM8K** problems.

### The Idea

Each step generates **8 sampled tries** for each of **4 GSM8K problems** (`32` rollouts). A pure-Python Judge awards `+0.5` for clean `<think>...</think><answer>...</answer>` tags and `+1.0` for the exact final number. GRPO normalizes each try against its group average—no Critic model needed—while keeping a free KL leash via `disable_adapter()`.

![Mini DeepSeek-R1 Training Curve](mini_r1_training_curve.png)

### Headline Results (NVIDIA L4 · 20 GRPO Steps · 50 Unseen GSM8K Problems)

| Metric | Before GRPO | After GRPO (`640` Rollouts) | Change |
|---|---:|---:|---|
| **Unseen Math Accuracy** | 68.0% (`34/50`) | **72.0%** (`36/50`) | **+4.0 pts** (`5` flipped Wrong → Right) |
| **Format Compliance** | 86.0% | **100.0%** | **+14.0 pts** |
| **Avg Reward** | 1.11 / 1.50 | **1.22 / 1.50** | Calm KL (`0.014`) |
| **Train Rollout Math %** | 56.2% (Step 1) | **87.5%** (Step 20) | Peaked at `96.9%` |

- **Organic reasoning growth:** Even without rewarding length, average `<think>` length grew from `~54` words (Steps 1–3) to `~80–97` words (Steps 16–20).
- **Cleaner step-by-step math:** On unseen problems, the model stopped cutting off mid-paragraph and switched to explicit equations.
- **Outcome-Judge catch:** On Problem #8, the model reached the right final number (`160`) through flawed middle math—showing why labs also study process-level verification.

## For Agents

Want to run the 9 CPU unit tests or reproduce the L4/A100 GSM8K GRPO run?

👉 Read **[AGENT_REPLICATE.md](./AGENT_REPLICATE.md)**
