"""
Day 8: Mini DeepSeek-R1 — Pure GRPO on Real GSM8K Math with Qwen2.5-3B (Base)

Designed for Google Colab H100 (80 GB) or A100 (40 GB).
What this script does:
  1. Loads Qwen/Qwen2.5-3B (raw Base model — ZERO SFT, ungated on HF) + LoRA.
  2. Evaluates an honest baseline on 50 UNSEEN GSM8K test problems (temperature=0).
  3. Runs Pure GRPO (no Critic model! free LoRA Reference model for KL leash):
       - 4 GSM8K train problems x 8 tries = 32 parallel rollouts per step
       - Pure Python Verifiable Judge: +0.5 clean <think>/<answer> + 1.0 exact number
       - Tracks live reward, accuracy, format %, KL drift, and avg <think> token length
  4. Re-evaluates the exact same 50 unseen GSM8K test problems after GRPO.
  5. Prints 3 real Before vs. After solutions and saves mini_r1_training_curve.png.
"""

import math
import random
import re
import subprocess
import sys
import time


def ensure_packages():
    for pkg in ("torch", "transformers", "peft", "datasets", "accelerate", "matplotlib"):
        try:
            __import__(pkg)
        except ImportError:
            print(f"Installing {pkg}...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


ensure_packages()

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. Prompt Template & Verifiable Python Judge (0 GB VRAM)
# =============================================================================

PROMPT_TEMPLATE = (
    "Solve the math problem below. First think step by step inside <think>...</think> tags, "
    "then put ONLY the final number inside <answer>...</answer> tags.\n\n"
    "User: {question}\n"
    "Assistant: <think>"
)


def parse_gsm8k_gold(answer_text):
    """Extract the ground-truth number after '#### ' in GSM8K."""
    match = re.search(r"####\s*([^\n]+)", answer_text)
    if not match:
        return None
    raw = match.group(1).strip().replace(",", "").replace("$", "")
    try:
        return float(raw)
    except ValueError:
        return None


def parse_model_number(text):
    """Extract the numeric value from inside <answer>...</answer>."""
    cleaned = text.strip().replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def grade_completion(completion_text, gold_num):
    """
    Verifiable Judge (max reward = 1.5):
      - Prepend '<think>' since the prompt ended with 'Assistant: <think>'.
      - +0.5 if it cleanly closes </think> (with >=10 chars of thinking) and <answer>...</answer>.
      - +1.0 if the number inside <answer> matches gold_num.
    """
    full_text = "<think>" + completion_text
    match = re.search(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", full_text, re.DOTALL)
    if not match:
        return 0.0, False, False, 0

    think_body = match.group(1).strip()
    answer_body = match.group(2).strip()

    if len(think_body) < 10:
        return 0.0, False, False, len(think_body.split())

    fmt_ok = True
    pred_num = parse_model_number(answer_body)
    math_ok = (pred_num is not None) and (gold_num is not None) and math.isclose(pred_num, gold_num, abs_tol=1e-4)

    reward = 0.5 + (1.0 if math_ok else 0.0)
    return reward, fmt_ok, math_ok, len(think_body.split())


def compute_group_advantages(rewards, group_size):
    """GRPO group normalization: (score - group_mean) / (group_std + 1e-8)."""
    advantages = []
    tied_groups = 0
    for i in range(0, len(rewards), group_size):
        group = rewards[i : i + group_size]
        mean = sum(group) / len(group)
        var = sum((r - mean) ** 2 for r in group) / len(group)
        std = math.sqrt(var)
        if std < 1e-6:
            tied_groups += 1
            advantages.extend([0.0] * len(group))
        else:
            advantages.extend([(r - mean) / (std + 1e-8) for r in group])
    return advantages, tied_groups


# =============================================================================
# 2. Fast Batched Evaluation on 50 Unseen GSM8K Test Problems
# =============================================================================

@torch.no_grad()
def evaluate_gsm8k(model, tokenizer, test_items, batch_size=25, max_new_tokens=320):
    model.eval()
    device = next(model.parameters()).device
    fmt_hits = 0
    math_hits = 0
    total_reward = 0.0
    total_think_words = 0
    samples = []

    for start in range(0, len(test_items), batch_size):
        chunk = test_items[start : start + batch_size]
        prompts = [PROMPT_TEMPLATE.format(question=item["question"]) for item in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            stop_strings=["</answer>", "\nUser:"],
            tokenizer=tokenizer,
        )

        for j, item in enumerate(chunk):
            gen_ids = out[j, prompt_len:]
            text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            reward, fmt_ok, math_ok, think_words = grade_completion(text, item["gold"])
            total_reward += reward
            fmt_hits += int(fmt_ok)
            math_hits += int(math_ok)
            total_think_words += think_words
            samples.append(
                {
                    "question": item["question"],
                    "gold": item["gold"],
                    "reply": "<think>" + text.strip(),
                    "reward": reward,
                    "fmt_ok": fmt_ok,
                    "math_ok": math_ok,
                }
            )

    n = len(test_items)
    model.train()
    return {
        "avg_reward": total_reward / n,
        "format_pct": 100.0 * fmt_hits / n,
        "math_pct": 100.0 * math_hits / n,
        "avg_think_words": total_think_words / n,
        "samples": samples,
    }


# =============================================================================
# 3. Token Log-Prob Helper (Memory-Efficient Microbatching)
# =============================================================================

def get_completion_logprobs(model, input_ids, attention_mask, prompt_len, requires_grad=True):
    """Compute per-token log-probabilities ONLY for the generated completion tokens."""
    ctx = torch.enable_grad() if requires_grad else torch.no_grad()
    with ctx:
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
        # Shift by 1: logit at t predicts token at t+1
        comp_logits = logits[:, prompt_len - 1 : -1, :]
        comp_targets = input_ids[:, prompt_len:]
        log_probs = F.log_softmax(comp_logits.float(), dim=-1)
        token_logp = log_probs.gather(dim=-1, index=comp_targets.unsqueeze(-1)).squeeze(-1)
    return token_logp


# =============================================================================
# 4. Plot White-Background Training Curve
# =============================================================================

def plot_training_curve(history, base_eval, post_eval, out_path="mini_r1_training_curve.png"):
    import matplotlib.pyplot as plt

    steps = history["steps"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.6), facecolor="white")

    # Left: Training Reward & Math Accuracy
    ax1.set_facecolor("white")
    ax1.plot(steps, history["math_pct"], color="#0f766e", linewidth=2.2, label="Train Rollout Math %")
    ax1.plot(steps, history["format_pct"], color="#2563eb", linewidth=1.8, linestyle="--", label="Train Format %")
    ax1.axhline(base_eval["math_pct"], color="#94a3b8", linestyle=":", linewidth=1.6, label=f"Unseen Test Before ({base_eval['math_pct']:.0f}%)")
    ax1.axhline(post_eval["math_pct"], color="#16a34a", linestyle="-.", linewidth=1.8, label=f"Unseen Test After ({post_eval['math_pct']:.0f}%)")
    ax1.set_title("Mini DeepSeek-R1 (Qwen2.5-3B Base): GSM8K Accuracy", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("GRPO Step (32 rollouts/step)")
    ax1.set_ylabel("Accuracy / Compliance (%)")
    ax1.set_ylim(-5, 105)
    ax1.grid(True, alpha=0.25)
    ax1.legend(fontsize=8.5, loc="lower right")

    # Right: Average <think> Length Over Training
    ax2.set_facecolor("white")
    ax2.plot(steps, history["think_words"], color="#d97706", linewidth=2.2, label="Avg <think> Words")
    ax2.set_title("Reasoning Length Over GRPO Training", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("GRPO Step")
    ax2.set_ylabel("Average Words Inside <think>")
    ax2.grid(True, alpha=0.25)
    ax2.legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, facecolor="white")
    print(f"Saved chart -> {out_path}")


# =============================================================================
# 5. Main GRPO Training Run
# =============================================================================

def main():
    torch.manual_seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device} | GPU: {torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'}")

    model_id = "Qwen/Qwen2.5-3B"
    print(f"\nLoading raw Base model: {model_id} (ZERO SFT, bf16)...")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    base_model.config.use_cache = True

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.print_trainable_parameters()

    # Load GSM8K
    print("\nLoading openai/gsm8k...")
    ds = load_dataset("openai/gsm8k", "main")
    train_items = [
        {"question": r["question"], "gold": parse_gsm8k_gold(r["answer"])}
        for r in ds["train"]
    ]
    test_items = [
        {"question": r["question"], "gold": parse_gsm8k_gold(r["answer"])}
        for r in list(ds["test"])[:50]
    ]
    random.shuffle(train_items)
    print(f"Train problems: {len(train_items):,} | Fixed unseen test problems: {len(test_items)}")

    # 1. Baseline Evaluation BEFORE GRPO
    print("\n" + "=" * 72)
    print("BASELINE EVALUATION (50 Unseen GSM8K Test Problems, Before GRPO)")
    print("=" * 72)
    t0 = time.time()
    base_eval = evaluate_gsm8k(model, tokenizer, test_items)
    print(
        f"BEFORE GRPO ({time.time() - t0:.1f}s) | "
        f"Math Acc: {base_eval['math_pct']:5.1f}% | "
        f"Format: {base_eval['format_pct']:5.1f}% | "
        f"Avg Reward: {base_eval['avg_reward']:.2f}/1.50 | "
        f"Avg <think> words: {base_eval['avg_think_words']:.1f}"
    )

    # 2. GRPO Training Loop
    STEPS = 20
    PROMPTS_PER_STEP = 4
    GROUP_SIZE = 8
    MAX_NEW_TOKENS = 256
    MICROBATCH = 4
    KL_COEF = 0.02
    CLIP_EPS = 0.2
    LR = 2e-5

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    history = {"steps": [], "rewards": [], "math_pct": [], "format_pct": [], "think_words": [], "kl": []}

    print("\n" + "=" * 72)
    print(f"TRAINING PURE GRPO ({STEPS} steps x {PROMPTS_PER_STEP} prompts x {GROUP_SIZE} tries = {STEPS * PROMPTS_PER_STEP * GROUP_SIZE} rollouts)")
    print("=" * 72)

    t_train = time.time()
    for step in range(STEPS):
        batch_items = train_items[(step * PROMPTS_PER_STEP) % (len(train_items) - PROMPTS_PER_STEP) :][:PROMPTS_PER_STEP]
        prompts = []
        golds = []
        for item in batch_items:
            p = PROMPT_TEMPLATE.format(question=item["question"])
            prompts.extend([p] * GROUP_SIZE)
            golds.extend([item["gold"]] * GROUP_SIZE)

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].shape[1]

        # Generate 32 parallel rollouts with temperature=0.9 for exploration
        model.eval()
        with torch.no_grad():
            seq_ids = model.generate(
                **enc,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
                stop_strings=["</answer>", "\nUser:"],
                tokenizer=tokenizer,
            )

        # Build completion mask (1 for generated non-pad tokens, 0 for padding)
        comp_ids = seq_ids[:, prompt_len:]
        comp_mask = (comp_ids != tokenizer.pad_token_id).float()
        full_attn = torch.cat([enc["attention_mask"], comp_mask.long()], dim=1)

        # Grade all 32 completions with our pure Python Judge
        rewards, fmts, maths, think_lens = [], [], [], []
        for j in range(len(prompts)):
            text = tokenizer.decode(comp_ids[j], skip_special_tokens=True)
            r, fmt_ok, math_ok, tw = grade_completion(text, golds[j])
            rewards.append(r)
            fmts.append(int(fmt_ok))
            maths.append(int(math_ok))
            think_lens.append(tw)

        advantages, tied_groups = compute_group_advantages(rewards, GROUP_SIZE)
        adv_tensor = torch.tensor(advantages, dtype=torch.float32, device=device)

        # Skip optimizer update if all 4 groups tied (zero learning signal)
        if tied_groups == PROMPTS_PER_STEP:
            kl_val = 0.0
        else:
            # Compute old_logp and ref_logp (free Reference via disable_adapter!)
            old_logps = []
            ref_logps = []
            with torch.no_grad():
                for mb in range(0, len(prompts), MICROBATCH):
                    sl = slice(mb, mb + MICROBATCH)
                    old_logps.append(get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, requires_grad=False))
                with model.disable_adapter():
                    for mb in range(0, len(prompts), MICROBATCH):
                        sl = slice(mb, mb + MICROBATCH)
                        ref_logps.append(get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, requires_grad=False))
            old_logp_all = torch.cat(old_logps, dim=0)
            ref_logp_all = torch.cat(ref_logps, dim=0)

            # 2 GRPO inner epochs over the 32 rollouts (activates PPO clipping!)
            model.train()
            model.config.use_cache = False
            kl_sum = 0.0
            kl_count = 0
            for _ in range(2):
                optimizer.zero_grad(set_to_none=True)
                total_loss_accum = 0.0
                num_mb = len(prompts) // MICROBATCH
                for mb in range(0, len(prompts), MICROBATCH):
                    sl = slice(mb, mb + MICROBATCH)
                    new_logp = get_completion_logprobs(model, seq_ids[sl], full_attn[sl], prompt_len, requires_grad=True)
                    old_lp = old_logp_all[sl]
                    ref_lp = ref_logp_all[sl]
                    mask = comp_mask[sl]
                    adv = adv_tensor[sl].unsqueeze(1)

                    ratio = torch.exp(new_logp - old_lp)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - CLIP_EPS, 1.0 + CLIP_EPS) * adv
                    policy_loss = -torch.min(surr1, surr2)

                    # Non-negative Schulman KL estimator
                    log_r = ref_lp - new_logp
                    kl_per_tok = torch.exp(log_r) - log_r - 1.0

                    tok_count = mask.sum().clamp(min=1.0)
                    loss = ((policy_loss + KL_COEF * kl_per_tok) * mask).sum() / tok_count
                    (loss / num_mb).backward()

                    kl_sum += (kl_per_tok.detach() * mask).sum().item()
                    kl_count += tok_count.item()

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            model.config.use_cache = True
            kl_val = kl_sum / max(kl_count, 1.0)

        avg_r = sum(rewards) / len(rewards)
        fmt_p = 100.0 * sum(fmts) / len(fmts)
        math_p = 100.0 * sum(maths) / len(maths)
        avg_tw = sum(think_lens) / len(think_lens)

        history["steps"].append(step + 1)
        history["rewards"].append(avg_r)
        history["format_pct"].append(fmt_p)
        history["math_pct"].append(math_p)
        history["think_words"].append(avg_tw)
        history["kl"].append(kl_val)

        if (step + 1) % 2 == 0 or step == 0:
            peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(
                f"Step {step + 1:2d}/{STEPS} | reward: {avg_r:.2f} | "
                f"math: {math_p:5.1f}% | fmt: {fmt_p:5.1f}% | "
                f"<think> words: {avg_tw:5.1f} | KL: {kl_val:.4f} | "
                f"tied: {tied_groups}/4 | VRAM: {peak_gb:.1f}GB"
            )

    print(f"\nFinished GRPO training in {time.time() - t_train:.1f}s")

    # 3. Post-GRPO Evaluation on the EXACT same 50 Unseen Test Problems
    print("\n" + "=" * 72)
    print("AFTER-GRPO EVALUATION (Same 50 Unseen GSM8K Test Problems)")
    print("=" * 72)
    t1 = time.time()
    post_eval = evaluate_gsm8k(model, tokenizer, test_items)
    print(
        f"AFTER  GRPO ({time.time() - t1:.1f}s) | "
        f"Math Acc: {post_eval['math_pct']:5.1f}% (was {base_eval['math_pct']:5.1f}%) | "
        f"Format: {post_eval['format_pct']:5.1f}% (was {base_eval['format_pct']:5.1f}%) | "
        f"Avg Reward: {post_eval['avg_reward']:.2f}/1.50 (was {base_eval['avg_reward']:.2f}) | "
        f"Avg <think> words: {post_eval['avg_think_words']:.1f} (was {base_eval['avg_think_words']:.1f})"
    )

    # 4. Print Real Before vs. After Solutions (Flipped Wins + General Samples)
    flips = [i for i in range(len(test_items)) if (not base_eval["samples"][i]["math_ok"]) and post_eval["samples"][i]["math_ok"]]
    print("\n" + "=" * 72)
    print(f"UNSEEN GSM8K TEST EXAMPLES (Flipped Wrong->Right: {len(flips)}/{len(test_items)})")
    print("=" * 72)
    show_indices = flips[:4] + [i for i in range(len(test_items)) if i not in flips[:4]][:1]
    for idx in show_indices[:5]:
        b = base_eval["samples"][idx]
        a = post_eval["samples"][idx]
        tag = "FLIPPED WRONG -> RIGHT!" if (not b["math_ok"] and a["math_ok"]) else f"before={b['math_ok']} -> after={a['math_ok']}"
        print(f"\n--- Test Problem #{idx + 1} | Gold: {b['gold']} | {tag} ---")
        print(f"Q: {b['question']}")
        print(f"[BEFORE | r={b['reward']:.1f} | math={b['math_ok']}]: {b['reply'][:420].replace(chr(10), ' ')}")
        print(f"[AFTER  | r={a['reward']:.1f} | math={a['math_ok']}]: {a['reply'][:420].replace(chr(10), ' ')}")

    plot_training_curve(history, base_eval, post_eval)


if __name__ == "__main__":
    main()
