"""
Unit tests for Day 8 Mini DeepSeek-R1 (GSM8K Judge & GRPO Group Advantages) — runs locally on CPU!
"""

import math
import re


def parse_gsm8k_gold(answer_text):
    match = re.search(r"####\s*([^\n]+)", answer_text)
    if not match:
        return None
    raw = match.group(1).strip().replace(",", "").replace("$", "")
    try:
        return float(raw)
    except ValueError:
        return None


def parse_model_number(text):
    cleaned = text.strip().replace(",", "").replace("$", "")
    nums = re.findall(r"-?\d+(?:\.\d+)?", cleaned)
    if not nums:
        return None
    try:
        return float(nums[-1])
    except ValueError:
        return None


def grade_completion(completion_text, gold_num):
    full_text = "<think>" + completion_text
    match = re.search(r"<think>(.*?)</think>\s*<answer>(.*?)</answer>", full_text, re.DOTALL)
    if not match:
        return 0.0, False, False, 0
    think_body = match.group(1).strip()
    answer_body = match.group(2).strip()
    if len(think_body) < 10:
        return 0.0, False, False, len(think_body.split())
    pred_num = parse_model_number(answer_body)
    math_ok = (pred_num is not None) and (gold_num is not None) and math.isclose(pred_num, gold_num, abs_tol=1e-4)
    return 0.5 + (1.0 if math_ok else 0.0), True, math_ok, len(think_body.split())


def compute_group_advantages(rewards, group_size):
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


def run_test(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    tests = []

    # 1. GSM8K gold parser (including commas like 70,000)
    tests.append(run_test("GSM8K gold '#### 18' -> 18.0", parse_gsm8k_gold("16-3-4=9\n#### 18") == 18.0))
    tests.append(run_test("GSM8K gold '#### 70,000' -> 70000.0", parse_gsm8k_gold("Profit\n#### 70,000") == 70000.0))

    # 2. Verifiable Judge
    r1, fmt1, math1, _ = grade_completion("16 - 3 - 4 = 9 eggs. 9 * 2 = 18.</think><answer>18</answer>", 18.0)
    tests.append(run_test(f"Perfect reply scores 1.5 (got {r1})", r1 == 1.5 and fmt1 and math1))

    r2, fmt2, math2, _ = grade_completion("16 - 3 = 13. 13 * 2 = 26.</think><answer>26</answer>", 18.0)
    tests.append(run_test(f"Right format, wrong math scores 0.5 (got {r2})", r2 == 0.5 and fmt2 and not math2))

    r3, _, _, _ = grade_completion("Janet makes $18 per day.", 18.0)
    tests.append(run_test(f"Missing tags scores 0.0 (got {r3})", r3 == 0.0))

    r4, _, _, _ = grade_completion("ok</think><answer>18</answer>", 18.0)
    tests.append(run_test(f"Empty/tiny <think> hack scores 0.0 (got {r4})", r4 == 0.0))

    r5, _, math5, _ = grade_completion("80000 * 1.5 = 120000 gain, 200000 - 130000 = 70000.</think><answer>$70,000</answer>", 70000.0)
    tests.append(run_test(f"Dollar & comma answer '$70,000' scores 1.5 (got {r5})", r5 == 1.5 and math5))

    # 3. GRPO Group Advantages (exact hand-worked example from Part 3/5!)
    adv, tied = compute_group_advantages([1.5, 1.5, 0.5, 0.5], group_size=4)
    tests.append(
        run_test(
            f"Group [1.5, 1.5, 0.5, 0.5] -> [+1, +1, -1, -1] (got {[round(a, 2) for a in adv]})",
            tied == 0
            and math.isclose(adv[0], 1.0, abs_tol=1e-5)
            and math.isclose(adv[2], -1.0, abs_tol=1e-5),
        )
    )

    # 4. Tied groups cleanly skipped (zero division-by-zero!)
    adv_tied, tied_count = compute_group_advantages([1.5, 1.5, 1.5, 1.5, 0.0, 0.0, 0.0, 0.0], group_size=4)
    tests.append(
        run_test(
            f"All-win & all-zero tied groups -> all 0.0 (tied={tied_count}/2)",
            tied_count == 2 and all(a == 0.0 for a in adv_tied),
        )
    )

    print(f"\nResult: {sum(tests)}/{len(tests)} passed.")
    assert all(tests), "Some tests failed!"


if __name__ == "__main__":
    main()
