"""
Test set 预测质量检查 — 扫一遍提交文件，标出明显问题。

用法:
    python NexAU/clbench/check_test.py --input 实训题目/test_predictions_任婉莹.jsonl
"""

import json
import argparse


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=str, required=True)
    args = p.parse_args()

    items = []
    with open(args.input) as f:
        for line in f:
            if line.strip():
                items.append(json.loads(line))

    api_err = iter_lim = short = 0
    lengths = []

    print(f"\n{'ID':>3}  {'Len':>6}  {'Status':<12}  Preview")
    print("-" * 80)

    for r in items:
        pid = r["id"]
        pred = r.get("prediction", "")
        plen = len(pred)
        lengths.append(plen)

        status = "✅"
        if pred.startswith("[ERROR"):
            status = "❌ API_ERR"
            api_err += 1
        elif plen < 100 and "iteration" in pred.lower():
            status = "⚠️ ITER_LIM"
            iter_lim += 1
        elif plen < 100:
            status = "⚠️ EMPTY"
            short += 1

        print(f"{pid:>3}  {plen:>6}  {status:<12}  {pred[:100].replace(chr(10), ' ')}")

    ok = len(items) - api_err - iter_lim - short
    print(f"\n{'='*50}")
    print(f"  Total {len(items)} | ✅ {ok} | ❌ API {api_err} | ⚠️ Iter {iter_lim} | ⚠️ Short {short}")
    print(f"  Avg {sum(lengths)//len(items)} chars | Median {sorted(lengths)[len(items)//2]} chars")
    print(f"{'='*50}\n")


if __name__ == "__main__":
    main()
