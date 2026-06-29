"""
CL-bench Life — 独立判分脚本 (DeepSeek Judge)
===============================================
读取 Agent 产出的 results.jsonl（含 prediction + rubrics），
用 DeepSeek 逐条 rubric 判 pass/fail，并分类失败原因。

用法:
    python NexAU/clbench/judge.py \
        --input output/dev_eval_xxx/results.jsonl \
        --judge-key sk-your-deepseek-key \
        [--model deepseek-chat]

输入格式 (JSONL):
    {"id": 0, "prediction": "...", "rubrics": ["...", ...], "metadata": {...}, ...}

输出 (同目录):
    judged.jsonl     — 每道题附加 _judge 和 _failure 字段
    analysis.json    — 汇总统计（按标签、按失败类别）
"""

import asyncio
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any


# ═══════════════════════════════════════════════════════════════
# Defaults
# ═══════════════════════════════════════════════════════════════

DEFAULT_MODEL = "deepseek-chat"
DEFAULT_BASE_URL = "https://api.deepseek.com/v1"
JUDGE_CONCURRENT = 5
JUDGE_TIMEOUT = 120


# ═══════════════════════════════════════════════════════════════
# Judge Prompt
# ═══════════════════════════════════════════════════════════════

JUDGE_PROMPT = """Starting now, you are a rigorous instruction-following grading teacher. Your task is to accurately grade a student's answer against each rubric criterion.

Grading Criteria
This is a strict, all-or-nothing grading system. For EACH rubric, the student's answer must perfectly satisfy every aspect of that requirement to receive a "pass". If even one aspect is not fully met, mark that rubric as "fail".

Grading Process — strictly follow, no steps may be skipped:
Step 1 — Analyze: For each rubric, list all explicit and implicit requirements (format, content, quantity, order, etc.).
Step 2 — Check: For each rubric, verify one by one whether the student's answer fully satisfies every requirement.
Step 3 — Self-Reflect: Before finalizing, conduct:
  - Completeness Check: Have ALL rubrics been reviewed with no omissions?
  - Strictness Check: Have I strictly adhered to "fully satisfied" without relaxing standards due to subjective judgment?
  - Consistency Check: Does each pass/fail decision align logically with its stated reason?
  - Objectivity Check: Are all judgments based on objective facts, not speculation?

Failure categories (pick ONE when rubric fails):
- omission:    Missing required items / didn't list all / incomplete
- extraction:  Wrong fact — incorrect name, number, date, event
- reasoning:   Logically flawed analysis, judgment, or explanation
- calculation: Numerical computation is wrong
- format:      Output doesn't follow requested format (list/table/JSON)
- hallucination: Information not present in the provided context
- other:       None of the above

Output ONLY a valid JSON object (no other text, no markdown wrapping):
{{
  "results": [
    {{
      "rubric": "<rubric text>",
      "pass": true,
      "reason": "<one sentence in English>"
    }},
    {{
      "rubric": "<rubric text>",
      "pass": false,
      "reason": "<one sentence in English>",
      "category": "omission"
    }}
  ],
  "overall_score": 0 or 1,
  "grading_rationale": "<brief summary of key grading decisions>"
}}

Student's answer:
{prediction}

Rubrics:
{rubrics_json}
"""


# ═══════════════════════════════════════════════════════════════
# Judge Logic
# ═══════════════════════════════════════════════════════════════

def classify_failure(judge_results: list[dict]) -> dict:
    """从 judge 结果中提取失败分析。"""
    failed = [r for r in judge_results if isinstance(r, dict) and not r.get("pass")]
    if not failed:
        return {"overall_pass": True, "failed_rubrics": [], "categories": {}}

    cats = defaultdict(list)
    for r in failed:
        cat = r.get("category", "other")
        cats[cat].append({
            "rubric": r.get("rubric", "")[:200],
            "reason": r.get("reason", ""),
        })

    return {
        "overall_pass": False,
        "failed_rubrics": failed,
        "categories": {k: v for k, v in cats.items()},
        "primary": max(cats, key=lambda k: len(cats[k])) if cats else "other",
    }


async def judge_one(
    sem: asyncio.Semaphore,
    item: dict,
    client: Any,
    model: str,
) -> dict:
    """判一道题。"""
    async with sem:
        prediction = item.get("prediction", "")
        rubrics = item.get("rubrics", [])

        if not rubrics:
            return {**item, "_judge": _empty_judge(0), "_failure": _empty_failure()}
        if prediction.startswith("[ERROR"):
            return {**item, "_judge": _empty_judge(len(rubrics)),
                    "_failure": {"overall_pass": False, "failed_rubrics": [],
                                 "categories": {}, "primary": "api_error"}}

        rubrics_json = json.dumps(
            [{"i": i, "criterion": r} for i, r in enumerate(rubrics)],
            ensure_ascii=False, indent=2,
        )
        prompt = JUDGE_PROMPT.format(
            prediction=prediction[:30000],
            rubrics_json=rubrics_json,
        )

        for attempt in range(3):
            try:
                resp = await asyncio.wait_for(
                    client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": prompt}],
                        temperature=0.0,
                        max_tokens=16384,
                    ),
                    timeout=JUDGE_TIMEOUT,
                )
                content = resp.choices[0].message.content or ""

                # Parse judge response — supports both new format (JSON object with "results")
                # and legacy format (flat JSON array)
                parsed = None
                # Try to parse as JSON object first
                m_obj = re.search(r'\{.*"results".*\}', content, re.DOTALL)
                if m_obj:
                    try:
                        parsed = json.loads(m_obj.group())
                        results = parsed.get("results", [])
                        overall_score = parsed.get("overall_score", 0)
                        grading_rationale = parsed.get("grading_rationale", "")
                    except json.JSONDecodeError:
                        parsed = None

                # Fallback: try legacy flat array format
                if parsed is None:
                    m_arr = re.search(r'\[.*\]', content, re.DOTALL)
                    if m_arr:
                        try:
                            results = json.loads(m_arr.group())
                            overall_score = 1 if all(r.get("pass") for r in results) else 0
                            grading_rationale = ""
                        except json.JSONDecodeError:
                            results = [{"error": "no JSON", "pass": False}]
                            overall_score = 0
                            grading_rationale = ""
                    else:
                        results = [{"error": "no JSON", "pass": False}]
                        overall_score = 0
                        grading_rationale = ""

                passed = sum(1 for r in results if r.get("pass"))
                total = len(rubrics)

                return {
                    **item,
                    "_judge": {
                        "model": model, "passed": passed, "total": total,
                        "pass_rate": passed / total if total else 0,
                        "overall_pass": passed == total,
                        "overall_score": overall_score,
                        "grading_rationale": grading_rationale,
                        "results": results,
                    },
                    "_failure": classify_failure(results),
                }
            except Exception as e:
                if attempt < 2:
                    await asyncio.sleep(3)
                else:
                    return {
                        **item,
                        "_judge": {"passed": 0, "total": len(rubrics),
                                   "pass_rate": 0, "overall_pass": False,
                                   "results": [{"error": str(e)}]},
                        "_failure": {"overall_pass": False,
                                     "failed_rubrics": [],
                                     "categories": {},
                                     "primary": "judge_error"},
                    }
        return {**item}  # unreachable


def _empty_judge(total: int) -> dict:
    return {"passed": 0, "total": total, "pass_rate": 0, "overall_pass": False,
            "results": []}


def _empty_failure() -> dict:
    return {"overall_pass": False, "failed_rubrics": [], "categories": {},
            "primary": "unknown"}


# ═══════════════════════════════════════════════════════════════
# Analysis
# ═══════════════════════════════════════════════════════════════

def build_analysis(results: list[dict], input_path: Path) -> dict:
    """从判分结果生成统计分析。"""
    total = len(results)
    passed = sum(1 for r in results
                 if r.get("_judge", {}).get("overall_pass"))
    api_failures = sum(1 for r in results
                       if r.get("status") != "success")

    # 按标签统计
    label_stats = defaultdict(lambda: {"total": 0, "pass": 0, "failed": []})
    for r in results:
        for lbl in r.get("target_labels", []):
            label_stats[lbl]["total"] += 1
            if r.get("_judge", {}).get("overall_pass"):
                label_stats[lbl]["pass"] += 1
            else:
                label_stats[lbl]["failed"].append(r["id"])

    # 按失败类别统计
    failure_cat_stats = defaultdict(lambda: {"count": 0, "examples": []})
    for r in results:
        fail = r.get("_failure", {})
        if fail.get("primary") in ("unknown", "api_error", "judge_error"):
            failure_cat_stats[fail.get("primary", "unknown")]["count"] += 1
            continue
        for cat in fail.get("categories", {}):
            failure_cat_stats[cat]["count"] += 1
        primary = fail.get("primary", "other")
        failure_cat_stats[primary]["examples"].append({
            "id": r["id"],
            "sample": ", ".join(r.get("target_labels", [])[:3]),
        })

    # 按 Dev metadata 子类统计
    subcat_stats = defaultdict(lambda: {"total": 0, "pass": 0})
    for r in results:
        meta = r.get("metadata", {})
        sub = meta.get("context_subcategory", "unknown")
        subcat_stats[sub]["total"] += 1
        if r.get("_judge", {}).get("overall_pass"):
            subcat_stats[sub]["pass"] += 1

    times = [r.get("elapsed", 0) for r in results if r.get("elapsed", 0) > 0]

    return {
        "input": str(input_path),
        "total": total,
        "agent_success": total - api_failures,
        "api_failures": api_failures,
        "overall_pass": passed,
        "pass_rate_pct": round(passed / total * 100, 1) if total else 0,
        "avg_time_s": round(sum(times) / len(times), 1) if times else 0,
        "per_label": {
            lbl: {"pass": s["pass"], "total": s["total"],
                  "rate_pct": round(s["pass"] / s["total"] * 100, 1) if s["total"] else 0,
                  "failed_ids": s["failed"][:10]}
            for lbl, s in sorted(label_stats.items())
        },
        "per_subcategory": {
            sub: {"pass": s["pass"], "total": s["total"],
                  "rate_pct": round(s["pass"] / s["total"] * 100, 1) if s["total"] else 0}
            for sub, s in sorted(subcat_stats.items())
        },
        "per_failure_category": {
            cat: {"count": s["count"], "examples": s["examples"][:5]}
            for cat, s in sorted(failure_cat_stats.items(),
                                 key=lambda x: -x[1]["count"])
        },
    }


# ═══════════════════════════════════════════════════════════════
# A/B Comparison
# ═══════════════════════════════════════════════════════════════

def compare_analyses(a1: dict, a2: dict) -> dict:
    """对比两次判分结果。"""
    diff = {
        "baseline": {"run": a1.get("input", ""), "pass_rate": a1.get("pass_rate_pct", 0)},
        "harness": {"run": a2.get("input", ""), "pass_rate": a2.get("pass_rate_pct", 0)},
        "delta_pct": round(a2.get("pass_rate_pct", 0) - a1.get("pass_rate_pct", 0), 1),
    }

    # 按子类对比
    sub_deltas = {}
    all_subs = set(a1.get("per_subcategory", {})) | set(a2.get("per_subcategory", {}))
    for sub in sorted(all_subs):
        r1 = a1.get("per_subcategory", {}).get(sub, {}).get("rate_pct", 0)
        r2 = a2.get("per_subcategory", {}).get(sub, {}).get("rate_pct", 0)
        sub_deltas[sub] = {"before": r1, "after": r2, "delta": round(r2 - r1, 1)}
    diff["per_subcategory"] = sub_deltas

    # 按标签对比
    label_deltas = {}
    all_labels = set(a1.get("per_label", {})) | set(a2.get("per_label", {}))
    for lbl in sorted(all_labels):
        r1 = a1.get("per_label", {}).get(lbl, {}).get("rate_pct", 0)
        r2 = a2.get("per_label", {}).get(lbl, {}).get("rate_pct", 0)
        label_deltas[lbl] = {"before": r1, "after": r2, "delta": round(r2 - r1, 1)}
    diff["per_label"] = label_deltas

    # 按失败类别对比
    cat_deltas = {}
    all_cats = set(a1.get("per_failure_category", {})) | set(a2.get("per_failure_category", {}))
    for cat in sorted(all_cats):
        c1 = a1.get("per_failure_category", {}).get(cat, {}).get("count", 0)
        c2 = a2.get("per_failure_category", {}).get(cat, {}).get("count", 0)
        cat_deltas[cat] = {"before": c1, "after": c2, "delta": c2 - c1}
    diff["per_failure_category"] = cat_deltas

    return diff


# ═══════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════

def _print_results_table(judged: list[dict]) -> None:
    """逐题结果表格。"""
    W = 80
    print()
    print("=" * W)
    print("  📊 Per-Question Results")
    print("=" * W)
    header = f"  {'ID':>4}  {'Passed':>8}  {'Rate':>6}  {'Status':>6}  {'Primary Failure':<20}  {'Time':>6}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in judged:
        j = r.get("_judge", {})
        fail = r.get("_failure", {})
        pid = r["id"]
        passed = j.get("passed", 0)
        total = j.get("total", 0)
        rate = f"{passed/total*100:.0f}%" if total else "N/A"
        status = "✅ PASS" if j.get("overall_pass") else "❌"
        primary = fail.get("primary", "?")
        if primary in ("unknown", "api_error", "judge_error"):
            primary = primary.replace("_", " ")
        elapsed = r.get("elapsed", 0)
        time_str = f"{elapsed:.0f}s" if elapsed else ""
        print(f"  {pid:>4}  {passed:>3}/{total:<3}   {rate:>5}  {status:<6}  {primary:<20}  {time_str:>6}")
    print("=" * W)


def _print_failure_summary(analysis: dict) -> None:
    """失败类别分布 + 关键发现。"""
    W = 80
    print()
    print("=" * W)
    print(f"  📈 Overall: {analysis['overall_pass']}/{analysis['total']} pass "
          f"({analysis['pass_rate_pct']}%)  |  "
          f"Agent success: {analysis['agent_success']}/{analysis['total']}")
    print("=" * W)

    cats = analysis.get("per_failure_category", {})
    if not cats:
        return

    # 排除 api_error / judge_error 等非真实失败
    real_cats = {k: v for k, v in cats.items()
                 if k not in ("api_error", "judge_error", "unknown")}
    if real_cats:
        total_fail = sum(v["count"] for v in real_cats.values())
        print("\n  Failure Category Breakdown:")
        print(f"  {'Category':<18} {'Count':>6}  {'Pct':>6}  {'Bar'}")
        print("  " + "-" * 55)
        for cat in sorted(real_cats, key=lambda c: real_cats[c]["count"], reverse=True):
            cnt = real_cats[cat]["count"]
            pct = cnt / total_fail * 100 if total_fail else 0
            bar = "█" * int(pct / 5) + "░" * (20 - int(pct / 5))
            print(f"  {cat:<18} {cnt:>6}  {pct:>5.0f}%  {bar}")

        # 关键洞察
        top_cat = max(real_cats, key=lambda c: real_cats[c]["count"])
        top_pct = real_cats[top_cat]["count"] / total_fail * 100 if total_fail else 0
        print(f"\n  💡 Top failure: {top_cat} ({top_pct:.0f}% of all failures)")


def _print_subcategory_table(analysis: dict) -> None:
    """按子类通过率表格。"""
    subs = analysis.get("per_subcategory", {})
    if len(subs) <= 1:
        return
    W = 80
    print()
    print("=" * W)
    print("  📂 By Subcategory")
    print("=" * W)
    print(f"  {'Subcategory':<45} {'Pass':>6}  {'Rate':>6}")
    print("  " + "-" * 62)
    for sub in sorted(subs):
        s = subs[sub]
        rate = f"{s['rate_pct']:.0f}%" if s["total"] else "N/A"
        print(f"  {sub:<45} {s['pass']:>3}/{s['total']:<2}  {rate:>6}")
    print("=" * W)


async def run_judge(input_path: Path, api_key: str, model: str):
    from openai import AsyncOpenAI

    items = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))

    print(f"⚖️  Judging {len(items)} items with {model}...")
    t0 = time.time()

    client = AsyncOpenAI(api_key=api_key, base_url=DEFAULT_BASE_URL)
    sem = asyncio.Semaphore(JUDGE_CONCURRENT)
    tasks = [asyncio.create_task(judge_one(sem, item, client, model))
             for item in items if item.get("rubrics")]
    judged = []
    for t in asyncio.as_completed(tasks):
        try:
            judged.append(await t)
        except Exception:
            import traceback
            traceback.print_exc()
    await client.close()

    elapsed = time.time() - t0
    print(f"   Done in {elapsed:.0f}s ({elapsed/60:.1f} min)")

    # 写 judged.jsonl
    out_jsonl = input_path.parent / "judged.jsonl"
    judged.sort(key=lambda x: x["id"])
    with open(out_jsonl, "w", encoding="utf-8") as f:
        for r in judged:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 写分析
    analysis = build_analysis(judged, input_path)
    out_analysis = input_path.parent / "analysis.json"
    out_analysis.write_text(json.dumps(analysis, ensure_ascii=False, indent=2))

    # 打印详细结果
    _print_results_table(judged)
    _print_failure_summary(analysis)
    _print_subcategory_table(analysis)

    print(f"\n  📁 Judged:  {out_jsonl}")
    print(f"  📁 Analysis: {out_analysis}")
    print()

    return out_analysis


def main():
    import argparse
    p = argparse.ArgumentParser(description="CL-bench Life Judge (DeepSeek)")
    p.add_argument("--input", type=str, required=True,
                   help="Path to results.jsonl (with 'prediction' + 'rubrics' fields)")
    p.add_argument("--judge-key", type=str, required=True,
                   help="DeepSeek API key")
    p.add_argument("--model", type=str, default=DEFAULT_MODEL,
                   help=f"DeepSeek model name (default: {DEFAULT_MODEL})")
    p.add_argument("--compare", type=str, nargs=2, default=None,
                   help="Compare two analysis.json files")
    args = p.parse_args()

    if args.compare:
        a1 = json.loads(Path(args.compare[0]).read_text())
        a2 = json.loads(Path(args.compare[1]).read_text())
        diff = compare_analyses(a1, a2)
        out = Path(args.compare[0]).parent / "comparison.json"
        out.write_text(json.dumps(diff, ensure_ascii=False, indent=2))
        print(json.dumps(diff, ensure_ascii=False, indent=2))
    else:
        asyncio.run(run_judge(Path(args.input), args.judge_key, args.model))


if __name__ == "__main__":
    main()
