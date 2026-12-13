# Mini DeepSeek-R1: Pure GRPO on Real GSM8K Math (`Qwen2.5-3B` Base)

A clean, single-file PyTorch experiment recreating the **DeepSeek-R1-Zero** recipe in miniature: starting from a raw **3.1B Base model (`Qwen/Qwen2.5-3B`, zero SFT)** and training it with **Pure GRPO** (no Critic model, free LoRA Reference for KL) graded by a 15-line Python Judge on real **GSM8K** math word problems.

Run on a single Google Colab **NVIDIA L4 (24 GB)** GPU (`1.25` compute units total, `22.1 GB` peak VRAM).

---

## How It Works

1. **Zero SFT, Raw Base Model:** We wrap each GSM8K problem in a worksheet template ending in `Assistant: <think>` so the base autocomplete model enters scratchpad mode right away.
2. **Parallel Rollouts (`4 × 8 = 32` per step):** On every step, the model generates `8` sampled tries (`temperature=0.9`) for each of `4` fresh GSM8K training problems.
3. **Verifiable Python Judge (`0 GB` VRAM, max `1.5`):**
   - `+0.5` for clean `<think>...</think><answer>...</answer>` tags (with real reasoning inside `<think>`)
   - `+1.0` for matching GSM8K's exact final number
4. **GRPO Update (No Critic):** Each question's 8 tries are normalized against their own group average (`(score - mean) / std`), paired with PPO clipping (`±20%`) and a free KL leash (`model.disable_adapter()`).

---

## Live L4 Results (`50` Unseen GSM8K Test Problems, `temp=0.0`)

| Metric | Before GRPO | After 20 GRPO Steps (`640` Rollouts) | Change |
|---|---:|---:|---|
| **Unseen Math Accuracy** | `68.0%` (`34/50`) | **`72.0%`** (`36/50`) | **+4.0 pts** (`5` flipped Wrong → Right) |
| **Format Compliance** | `86.0%` | **`100.0%`** | **+14.0 pts** |
| **Avg Reward** | `1.11 / 1.50` | **`1.22 / 1.50`** | Calm KL (`0.014`) |
| **Train Rollout Math %** | `56.2%` (Step 1) | **`87.5%`** (Step 20) | Peaked at `96.9%` |

![Mini DeepSeek-R1 Training Curve](mini_r1_training_curve.png)

Notice the **right panel**: even though we **never rewarded length**, average `<think>` length grew organically from **`~54` words** (Steps 1–3) to **`~80–97` words** (Steps 16–20) as GRPO learned to spend more scratch-paper steps on hard problems.

---

## Three Real Unseen Test Examples (Before vs. After GRPO)

- **Problem #23 — Billy's DVDs (Gold: `7`) — Fixed a careless multiplication slip:**
  - *Before (`0.5`, Wrong):* Read "2 customers buy 2 DVDs each" as `2` → `3 + 2 + 0 = 5`.
  - *After (`1.5`, Right):* Broke it into explicit steps: `3 × 1 = 3`, **`2 × 2 = 4`**, `3 × 0 = 0` → **`7`**.

- **Problem #11 — App Downloads (Gold: `366`) — Stopped rambling, got structured:**
  - *Before (`0.0`, Cut off):* Wrote wordy paragraphs and hit the token cap before answering.
  - *After (`1.5`, Right):* Switched to clean equations: `60`, `60 × 3 = 180`, `180 × 0.7 = 126`, `60 + 180 + 126 = 366` → **`<answer>366</answer>`**.

- **Problem #8 — Carla's 200 GB Download (Gold: `160`) — Real-World RL Catch!**
  - *After (`1.5`, Right number via flawed middle math):* Output `160` (`80 + 80 = 160` instead of `40 + 20 + 100 = 160`). Because verifiable outcome Judges only check the final number, lucky intermediate errors can still earn full reward — showing why frontier labs also research process-level verification.

---

## Try It

Run all 9 unit tests locally on CPU (verifies GSM8K gold parsing, Judge anti-hack checks, GRPO group advantages, and tied-group handling):

```bash
python test_grpo_math.py
```

Run the full GRPO experiment on a GPU (Colab L4 / A100 / H100):

```bash
python train_mini_r1.py
```
