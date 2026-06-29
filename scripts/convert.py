"""
格式转换脚本 — 我们的 results.jsonl ↔ 官方 eval.py / 提交格式。

输入: 我们的 results.jsonl (id, prediction, messages, rubrics, ...)
输出:
  1. 官方 eval.py 格式 (idx, model_output, rubrics, messages)
  2. 提交格式 (id, prediction, messages)

用法:
  # 转换为官方 eval.py 输入（Dev set 自评用）
  python NexAU/clbench/convert.py --input output/xxx/results.jsonl --output output/xxx/official.jsonl --format eval

  # 转换为提交格式（Test set 提交用）
  python NexAU/clbench/convert.py --input output/xxx/results.jsonl --output test_predictions_任婉莹.jsonl --format submit
"""

import json
import argparse
from pathlib import Path


def to_eval_format(results: list[dict]) -> list[dict]:
    """转换为官方 eval.py 格式：idx, model_output, rubrics, messages。"""
    out = []
    for r in results:
        pred = r.get("prediction", "")
        # 清理迭代超限后缀
        for sfx in [
            "\n\n[Error: Maximum iteration limit reached.]",
            "\n\n[Note: Maximum iteration limit reached]",
        ]:
            pred = pred.replace(sfx, "")
        # 清理 validation note
        if "\n\n[Validation note:" in pred:
            pred = pred.split("\n\n[Validation note:")[0]

        out.append({
            "idx": r.get("id", r.get("idx", 0)),
            "model_output": pred.strip(),
            "rubrics": r.get("rubrics", []),
            "messages": r.get("messages", []),
            "metadata": r.get("metadata", {}),
        })
    return out


def to_submit_format(results: list[dict]) -> list[dict]:
    """转换为提交格式：id, prediction, messages。"""
    out = []
    for r in results:
        pred = r.get("prediction", "")
        for sfx in [
            "\n\n[Error: Maximum iteration limit reached.]",
            "\n\n[Note: Maximum iteration limit reached]",
        ]:
            pred = pred.replace(sfx, "")
        if "\n\n[Validation note:" in pred:
            pred = pred.split("\n\n[Validation note:")[0]

        out.append({
            "id": r.get("id", r.get("idx", 0)),
            "prediction": pred.strip(),
            "messages": r.get("messages", []),
        })
    return out


def main():
    p = argparse.ArgumentParser(description="Format converter for CL-bench Life")
    p.add_argument("--input", type=str, required=True, help="Our results.jsonl")
    p.add_argument("--output", type=str, required=True, help="Output file path")
    p.add_argument("--format", type=str, default="eval",
                   choices=["eval", "submit"],
                   help="eval = official eval.py format, submit = submission format")
    args = p.parse_args()

    # 读取
    results = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                results.append(json.loads(line))

    # 转换
    if args.format == "eval":
        converted = to_eval_format(results)
        print(f"  idx → idx, prediction → model_output, 保留 rubrics")
    else:
        converted = to_submit_format(results)
        print(f"  id, prediction, messages")

    # 写入
    with open(args.output, "w", encoding="utf-8") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"  {len(results)} items → {args.output}")

    # 提示下一步
    if args.format == "eval":
        print(f"\n  下一步:")
        print(f"  python eval_official.py --input {args.output} "
              f"--judge-model gpt-5.1 --reasoning-effort high")
    else:
        print(f"\n  提交文件已就绪: {args.output}")


if __name__ == "__main__":
    main()
