# Agent Replication Guide: `mini-deepseek-r1`

Exact steps to verify the GSM8K Judge and GRPO math locally and reproduce the `Qwen2.5-3B` Base Pure GRPO run.

## Prerequisites & Hardware

- **Local unit tests:** Python 3.10+, CPU only.
- **Full GPU run:** 1× NVIDIA L4 (24 GB VRAM), A100 (40/80 GB), or H100 (80 GB). Peak VRAM on L4: `22.1 GB` (`1.25` Colab compute units total).
- **Model & Dataset (ungated):** `Qwen/Qwen2.5-3B` (raw Base, zero SFT) + LoRA, evaluated on `50` unseen `gsm8k` test problems (`temperature=0.0`).

## Environment Setup

```bash
pip install -q torch transformers peft datasets accelerate matplotlib
```

(`train_mini_r1.py` also auto-installs missing packages on startup.)

## Local Verification (CPU)

Run all 9 unit tests (verifies GSM8K gold-answer parsing, Judge anti-hack checks, GRPO group advantage normalization, and tied-group handling):

```bash
python test_grpo_math.py
```

## Full GPU Experiment

Run baseline eval → 20 Pure GRPO steps (`4` prompts × `8` rollouts = `32` per step, `temperature=0.9`, PPO clip `±20%`, free LoRA-off Reference KL) → post-GRPO eval, and regenerate `mini_r1_training_curve.png`:

```bash
python train_mini_r1.py
```

## Key File Map

- `test_grpo_math.py` — 9 CPU unit tests for GSM8K parsing, Judge scoring, and GRPO advantages.
- `train_mini_r1.py` — Single-file Pure GRPO trainer, 50-problem unseen GSM8K evaluator, and chart generator.
- `mini_r1_training_curve.png` — Training accuracy, reward, and organic `<think>` length curve.
