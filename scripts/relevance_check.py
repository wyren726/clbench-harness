"""
Test set 回答相关性检查 — 用 DeepSeek 判断 prediction 是否在回答最后一个 user 的问题。

输出:
  relevance_check.jsonl  — 每题的判定 + 理由
  终端摘要表

用法:
    python NexAU/clbench/relevance_check.py --input 实训题目/test_predictions_任婉莹.jsonl --api-key sk-xxx
"""

import json
import argparse
from pathlib import Path
from openai import OpenAI

JUDGE_PROMPT = """You are checking whether a model's answer is actually responding to the user's question.

User's LAST question:
{question}

Model's answer (first 2000 chars):
{answer}

Judge:
- "yes" = the answer directly addresses the question
- "partial" = somewhat related but misses the main point, or only answers part
- "no" = off-topic, irrelevant, error message, or nonsense

Output ONLY: yes/partial/no, then a colon, then ONE sentence explaining why.
Example: "yes: The answer lists all requested items with timestamps."
"""


def check_one(client, q: str, a: str) -> tuple[str, str]:
    a = a[:2000]
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": JUDGE_PROMPT.format(question=q, answer=a)}],
        temperature=0.0,
        max_tokens=100,
    )
    text = resp.choices[0].message.content.strip()
    if ":" in text:
        label, reason = text.split(":", 1)
        label = label.strip().lower()
        reason = reason.strip()
    else:
        label = text.lower()
        reason = text
    return label, reason


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, required=True)
    p.add_argument("--api-key", type=str, required=True)
    args = p.parse_args()

    items = []
    with open(args.input) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    client = OpenAI(api_key=args.api_key, base_url="https://api.deepseek.com")
    out_path = Path(args.input).parent / "relevance_check.jsonl"
    results = []

    print(f"\n{'ID':>3}  {'R':>3}  Reason")
    print("-" * 70)

    for r in items:
        pid = r["id"]
        pred = r.get("prediction", "")
        msgs = r.get("messages", [])

        last_q = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                last_q = m.get("content", "")
                break

        if not last_q:
            results.append({"id": pid, "verdict": "?", "reason": "No question found", "q_preview": ""})
            continue

        label, reason = check_one(client, last_q, pred)
        verdict = {"yes": "✅", "partial": "⚠️", "no": "❌"}.get(label, "?")

        results.append({
            "id": pid,
            "verdict": label,
            "reason": reason,
            "q_preview": last_q[:200],
            "a_preview": pred[:200] if pred else "(empty)",
        })

        print(f"{pid:>3}  {verdict:>3}  {reason[:80]}")

    # Write output
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    yes = sum(1 for r in results if r["verdict"] == "yes")
    partial = sum(1 for r in results if r["verdict"] == "partial")
    no = sum(1 for r in results if r["verdict"] == "no")
    print(f"\n{'='*50}")
    print(f"  ✅ Yes: {yes}  ⚠️ Partial: {partial}  ❌ No: {no}")
    print(f"  📁 {out_path}")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
