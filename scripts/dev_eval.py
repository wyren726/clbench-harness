"""
CL-bench Life — Dev 分层抽样 + Agent 运行脚本 v2
================================================
支持按子类筛选、续跑（resume），避免重复跑已成功的题。

用法:
    # 按 Test 分布分层抽样 30 题
    python NexAU/clbench/dev_eval.py --config harness/clbench_agent.yaml --samples 30

    # 只跑 Game Logs，5 题
    python NexAU/clbench/dev_eval.py --config harness/clbench_agent.yaml \
        --subcategory "Game Logs" --samples 5

    # 续跑：跳过已有成功结果，新结果追加到同一个 output 目录
    python NexAU/clbench/dev_eval.py --config harness/clbench_agent.yaml \
        --subcategory "Game Logs" --samples 5 \
        --resume output/dev_eval_clbench_life_agent_default_t5_20260606_005331

判分:
    python NexAU/clbench/judge.py --input output/<dir>/results.jsonl --judge-key sk-xxx
"""

import asyncio
import json
import os
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

# 确保 workspace 根目录在 sys.path，让 NexAU 能 import harness/ 包
_ws_root = Path(__file__).resolve().parent.parent
if str(_ws_root) not in sys.path:
    sys.path.insert(0, str(_ws_root))
os.environ.setdefault("PROJECT_ROOT", str(_ws_root))
from collections import defaultdict
from datetime import datetime
import tiktoken

# ── 路径 ──
WORKSPACE_ROOT = Path(__file__).resolve().parent.parent
DEV_PATH = WORKSPACE_ROOT / "实训题目" / "CL-bench-Life-dev.jsonl"
OUTPUT_ROOT = WORKSPACE_ROOT / "output"

# ── 参数 ──
SAMPLE_SIZE = 30
MAX_CONCURRENT = 10
QUESTION_TIMEOUT = 600
MAX_RETRIES = 2
MIN_TOKENS = 8_000
MAX_TOKENS = 120_000
SEED = 2026


# ═══════════════════════════════════════════════════════════════
# 工具函数
# ═══════════════════════════════════════════════════════════════

def count_tokens(messages: list[dict] | str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    if isinstance(messages, str):
        return len(enc.encode(messages))
    return sum(len(enc.encode(m["content"])) for m in messages)


def split_messages(msgs: list[dict]) -> tuple[list[dict], str]:
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            return msgs[:i], msgs[i]["content"]
    raise ValueError("No user message found")


def now_ts() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


# ═══════════════════════════════════════════════════════════════
# 分层抽样：按 Test set 题型分布
# ═══════════════════════════════════════════════════════════════

def _classify_dev_item(item: dict) -> list[str]:
    """给 Dev 的一道题打标签，与 Test set 标签体系对齐。"""
    msgs = item["messages"]
    last_user = None
    for m in reversed(msgs):
        if m["role"] == "user":
            last_user = m["content"]
            break
    first_user = msgs[0]["content"]
    q = last_user.lower() if last_user else ""
    ctx = first_user.lower()

    labels = []

    # 上下文类型
    if any(kw in ctx for kw in ["discord", "removed from the group",
                                 "group chat", "@everyone"]):
        labels.append("group_chat")
    if any(kw in ctx for kw in ["email", "from:", "subject:", "to:",
                                 "james@", "susan@", "miller@", "@gmail"]):
        labels.append("email")
    if any(kw in ctx for kw in ["hand history", "chess", "super bowl",
                                 "play-by-play", "dmg to", "tft",
                                 "hearthstone", "rated ", "elo",
                                 "blinds", "small blind", "big blind"]):
        labels.append("game_log")
    if any(kw in ctx for kw in ["stepcount", "heartrate", "workout",
                                 "calories", "apple health", "health",
                                 "startdate", "creationdate",
                                 "hkcategory"]):
        labels.append("health_tracking")
    if any(kw in ctx for kw in ["balance", "transaction", "grocery",
                                 "gas", "spending", "payment", "deposit",
                                 "$", "account"]):
        labels.append("finance")
    if any(kw in ctx for kw in ["chapter", "novel", "draft", "story",
                                 "manuscript", "woke out of"]):
        labels.append("creative_writing")
    if any(kw in ctx for kw in ["article", "news", "headline",
                                 "press", "journal"]):
        labels.append("news_articles")
    if any(kw in ctx for kw in ["youtube", "netflix", "watch history",
                                 "browsing", "search history",
                                 "lucifer:", "date night"]):
        labels.append("media_history")
    if any(kw in ctx for kw in ["reddit", "comment", "upvote",
                                 "forum", "thread", "op original poster"]):
        labels.append("social_media")
    if any(kw in ctx for kw in ["imessage", "sms", "pm", "text message",
                                 "mama:", "you:"]):
        labels.append("private_chat")

    # 问题类型
    calc_kw = ["how many", "how much", "count", "number of", "total",
               "calculate", "compute", "profit", "expense", "average",
               "sum", "percentage", "cost", "much would"]
    if any(kw in q for kw in calc_kw):
        labels.append("calc")

    analysis_kw = ["analyze", "analysis", "explain", "describe",
                   "patterns", "why", "how would you", "evaluate",
                   "what do you think", "synthesi"]
    if any(kw in q for kw in analysis_kw):
        labels.append("analysis")

    list_kw = ["list of", "make a list", "list all", "enumerate",
               "create a list", "find and create a list"]
    if any(kw in q for kw in list_kw):
        labels.append("list")

    quote_kw = ["exact quote", "verbatim", "exact words",
                "specific quote", "using exact"]
    if any(kw in q for kw in quote_kw):
        labels.append("quote")

    # 难度
    if len(msgs) > 1:
        labels.append("multi")
    if len(first_user) > 100000:
        labels.append("long_ctx")

    return sorted(labels)


def compute_test_label_distribution() -> dict:
    """统计 Test set 中每种标签组合的出现次数（作为目标分布）。"""
    dist = defaultdict(int)
    with open(WORKSPACE_ROOT / "实训题目" / "CL-bench-Life-test.jsonl") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            labels = _classify_dev_item(item)
            dist[tuple(labels)] += 1
    return dict(dist)


def sample_dev_items(
    target_dist: dict | None = None,
    n: int = SAMPLE_SIZE,
    subcategory: str | None = None,
    exclude_ids: set | None = None,
) -> list[dict]:
    """
    从 Dev set 抽样。

    Args:
        target_dist: Test set 标签分布（None 时从子类随机均匀抽）
        n: 抽样数量
        subcategory: 限定子类（如 "Game Logs"），None 表示不限
        exclude_ids: 要排除的 dev idx（续跑时排除已有结果的题）
    """
    random.seed(SEED)
    exclude_ids = exclude_ids or set()

    # 1. 读取并筛选 Dev set
    dev_items: list[dict] = []
    with open(DEV_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            tok = count_tokens(item["messages"])
            if tok < MIN_TOKENS or tok > MAX_TOKENS:
                continue
            # 子类筛选
            meta_sub = item.get("metadata", {}).get("context_subcategory", "")
            if subcategory and meta_sub != subcategory:
                continue
            # 排除已有结果
            if i in exclude_ids:
                continue
            labels = tuple(_classify_dev_item(item))
            dev_items.append({"idx": i, "item": item, "tokens": tok, "labels": labels})

    if not dev_items:
        print(f"⚠️  No items match filters (subcategory={subcategory}, exclude={len(exclude_ids)} ids)")
        return []

    # 2. 抽样
    selected: list[dict] = []

    if target_dist and not subcategory:
        # 分层抽样：按 Test set 标签分布
        dev_by_labels = defaultdict(list)
        for d in dev_items:
            dev_by_labels[d["labels"]].append(d)

        total_test = sum(target_dist.values())
        quotas = {}
        for labels, cnt in target_dist.items():
            quota = max(1, round(cnt / total_test * n))
            quotas[labels] = quota

        used_idx = set()
        for labels, quota in sorted(quotas.items(), key=lambda x: -x[1]):
            pool = [d for d in dev_by_labels.get(labels, []) if d["idx"] not in used_idx]
            actual = min(quota, len(pool))
            if actual == 0:
                continue
            chosen = random.sample(pool, actual)
            for d in chosen:
                d["target_labels"] = list(labels)
                selected.append(d)
                used_idx.add(d["idx"])

        # 补足
        if len(selected) < n:
            remaining = [d for d in dev_items if d["idx"] not in used_idx]
            random.shuffle(remaining)
            for d in remaining:
                if len(selected) >= n:
                    break
                d["target_labels"] = _classify_dev_item(d["item"])
                selected.append(d)
    else:
        # 均匀随机抽样（指定子类时）
        pool = dev_items.copy()
        random.shuffle(pool)
        chosen = pool[:n]
        for d in chosen:
            d["target_labels"] = list(d["labels"])
        selected = chosen

    selected.sort(key=lambda x: x["idx"])
    return selected[:n]


# ═══════════════════════════════════════════════════════════════
# NexAU Agent Runner
# ═══════════════════════════════════════════════════════════════

async def run_one_nexau(
    sem: asyncio.Semaphore,
    info: dict,
    config_path: Path,
    t0: float,
) -> dict:
    """用 NexAU Agent 跑一道题。"""
    from nexau.archs.main_sub.agent import Agent
    from nexau.archs.main_sub.config.config import AgentConfig

    async with sem:
        idx = info["idx"]
        item = info["item"]
        msgs = item["messages"]
        hist, cur = split_messages(msgs)

        eta_s = ""
        done = getattr(run_one_nexau, "_done", 0)
        if done > 0:
            eta_s = f" ETA {int((time.time()-t0)/done*(SAMPLE_SIZE-done))}s"
        run_one_nexau._done = done + 1

        last_err = None
        for attempt in range(1, MAX_RETRIES + 1):
            t_start = time.time()
            try:
                config = AgentConfig.from_yaml(config_path)
                agent = await Agent.create(config=config)
                response = await agent.run_async(message=cur, history=hist)
                elapsed = time.time() - t_start
                pred = response[0] if isinstance(response, tuple) else response
                for suffix in [
                    "\n\n[Error: Maximum iteration limit reached.]",
                    "\n\n[Note: Maximum iteration limit reached]",
                ]:
                    if pred.endswith(suffix):
                        pred = pred[:-len(suffix)]

                meta = item.get("metadata", {})
                print(f"  ✓ [{idx}] {meta.get('context_subcategory','?')[:25]} "
                      f"{elapsed:.0f}s pred={len(pred)}c{eta_s}", flush=True)
                return {
                    "id": idx, "prediction": pred, "messages": msgs,
                    "rubrics": item.get("rubrics", []),
                    "metadata": item.get("metadata", {}),
                    "elapsed": round(elapsed, 2), "status": "success",
                    "error": None, "retries": attempt - 1,
                    "target_labels": info.get("target_labels", []),
                }
            except asyncio.TimeoutError:
                last_err = f"Timeout({QUESTION_TIMEOUT}s)"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
            print(f"  ✗ [{idx}] {last_err} (attempt {attempt}/{MAX_RETRIES})",
                  flush=True)
            if attempt < MAX_RETRIES:
                await asyncio.sleep(10.0 * (2 ** (attempt - 1)))

        print(f"  ❌ [{idx}] ALL RETRIES FAILED", flush=True)
        return {
            "id": idx, "prediction": f"[ERROR: {last_err}]",
            "messages": msgs,
            "rubrics": item.get("rubrics", []),
            "metadata": item.get("metadata", {}),
            "elapsed": 0, "status": "api_error", "error": last_err,
            "retries": MAX_RETRIES,
            "target_labels": info.get("target_labels", []),
        }


# ═══════════════════════════════════════════════════════════════
# 主流程 (Agent 运行 → 输出 results.jsonl)
# 判分用独立的 judge.py
# ═══════════════════════════════════════════════════════════════

def _load_existing_results(results_path: Path) -> tuple[set[int], list[dict]]:
    """读取已有 results.jsonl，返回 (已完成 idx 集合, 已有结果列表)。"""
    done_ids: set[int] = set()
    existing: list[dict] = []
    if results_path.exists():
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                existing.append(r)
                if r.get("status") == "success" and r.get("prediction", "").strip():
                    # 排除空回复（如 iteration limit error）
                    pred = r["prediction"].strip()
                    if not pred.startswith("[ERROR") and not pred.endswith("iteration limit reached.]"):
                        done_ids.add(r["id"])
    return done_ids, existing


async def run_eval(
    config_path: Path,
    subcategory: str | None = None,
    resume_dir: Path | None = None,
    indices: list[int] | None = None,
):
    """一轮评测：抽样 + Agent 运行 → 产出 / 追加 results.jsonl。

    Args:
        config_path: harness YAML 配置路径
        subcategory: 限定子类（None = 全量分层抽样）
        resume_dir: 续跑的已有 output 目录（None = 新建）
        indices: 指定 Dev 索引列表（None = 抽样）
    """
    import yaml
    cfg = yaml.safe_load(config_path.read_text())
    agent_name = cfg.get("name", "agent")
    tool_call_mode = cfg.get("tool_call_mode", "default")
    n_tools = len(cfg.get("tools", []))

    # ── 确定 output 目录 ──
    run_name = f"{agent_name}_{tool_call_mode}_t{n_tools}"
    if resume_dir:
        outdir = resume_dir
        if not outdir.exists():
            print(f"❌ Resume directory not found: {outdir}")
            return None
        ts = outdir.name.split("_")[-1] if "_" in outdir.name else now_ts()
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        outdir = OUTPUT_ROOT / f"dev_eval_{run_name}_{ts}"
        outdir.mkdir(parents=True, exist_ok=True)

    # ── 续跑：加载已有结果 ──
    existing_results: list[dict] = []
    exclude_ids: set[int] = set()
    if resume_dir:
        results_path = outdir / "results.jsonl"
        exclude_ids, existing_results = _load_existing_results(results_path)
        if exclude_ids:
            print(f"📋 Resume: {len(exclude_ids)} already-successful items will be skipped")
            print(f"   IDs: {sorted(exclude_ids)}")

    # ── 打印头部 ──
    print()
    print("=" * 60)
    print(f"  CL-bench Life Harness Eval")
    print("=" * 60)
    print(f"  Config:      {config_path}")
    print(f"  Subcategory: {subcategory or 'all'}")
    print(f"  Samples:     {SAMPLE_SIZE}")
    print(f"  Concurrent:  {MAX_CONCURRENT}")
    print(f"  Timeout/q:   {QUESTION_TIMEOUT}s")
    print(f"  Max retries: {MAX_RETRIES}")
    print(f"  Output:      {outdir}")
    if resume_dir:
        print(f"  Mode:        RESUME (skip {len(exclude_ids)} done, merge results)")
    print("=" * 60)

    # ── 抽样 / 指定索引 ──
    if indices:
        # 直接加载指定 Dev 索引的题目
        samples = []
        with open(DEV_PATH, encoding="utf-8") as f:
            dev_lines = f.readlines()
        for idx in indices:
            if idx < 0 or idx >= len(dev_lines):
                print(f"⚠️  Index {idx} out of range, skipping")
                continue
            if idx in exclude_ids:
                print(f"⏭️  Index {idx} already done, skipping")
                continue
            line = dev_lines[idx].strip()
            if not line:
                continue
            item = json.loads(line)
            tok = count_tokens(item["messages"])
            labels = _classify_dev_item(item)
            samples.append({"idx": idx, "item": item, "tokens": tok, "target_labels": labels})

        if not samples:
            print("\n✅ All specified indices already completed — nothing to run!")
            return outdir

        print(f"🎯 Running {len(samples)} specified indices: {sorted([s['idx'] for s in samples])}")
    else:
        target_dist = None if subcategory else compute_test_label_distribution()
        if target_dist and not subcategory:
            print(f"\n📊 Test set label distribution: {len(target_dist)} unique patterns")

        samples = sample_dev_items(
            target_dist=target_dist,
            n=SAMPLE_SIZE,
            subcategory=subcategory,
            exclude_ids=exclude_ids,
        )

        if not samples:
            print("\n✅ All items already completed — nothing to run!")
            return outdir

        print(f"🎲 Sampled {len(samples)} questions"
              f"{' from ' + subcategory if subcategory else ' from Dev set (10K–120K tokens)'}")
        print(f"   IDs: {sorted([s['idx'] for s in samples])}")

    # ── 保存 / 更新 samples.json ──
    all_sample_ids = set(exclude_ids) | {s["idx"] for s in samples}
    if resume_dir:
        # 合并新旧 sample IDs
        old_samples = json.loads((outdir / "samples.json").read_text()) if (outdir / "samples.json").exists() else []
        old_ids = {s["dev_idx"] for s in old_samples}
        new_samples = old_samples + [
            {"dev_idx": s["idx"], "tokens": s["tokens"],
             "labels": s.get("target_labels", []),
             "rubrics_n": len(s["item"].get("rubrics", [])),
             "metadata": s["item"].get("metadata", {}).get("context_subcategory", "?")}
            for s in samples if s["idx"] not in old_ids
        ]
    else:
        new_samples = [{"dev_idx": s["idx"], "tokens": s["tokens"],
                        "labels": s.get("target_labels", []),
                        "rubrics_n": len(s["item"].get("rubrics", [])),
                        "metadata": s["item"].get("metadata", {}).get("context_subcategory", "?")}
                       for s in samples]

    (outdir / "samples.json").write_text(json.dumps(new_samples, ensure_ascii=False, indent=2))
    shutil.copy(config_path, outdir / "config_snapshot.yaml")

    label_counts = defaultdict(int)
    for s in new_samples:
        for lbl in s.get("labels", []):
            label_counts[lbl] += 1
    if label_counts:
        print("   Label coverage:")
        for lbl, cnt in sorted(label_counts.items(), key=lambda x: -x[1]):
            print(f"     {lbl}: {cnt}")

    # ── 运行 Agent ──
    print(f"\n🚀 Running {len(samples)} questions...")
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    run_one_nexau._done = 0
    t0 = time.time()

    tasks = [asyncio.create_task(run_one_nexau(sem, s, config_path, t0))
             for s in samples]
    new_results = []
    for t in asyncio.as_completed(tasks):
        try:
            new_results.append(await t)
        except Exception:
            traceback.print_exc()

    total_time = time.time() - t0
    success = sum(1 for r in new_results if r["status"] == "success")

    # ── 合并 + 保存结果 ──
    all_results = existing_results + new_results
    all_results.sort(key=lambda x: x["id"])
    with open(outdir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in all_results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── 更新汇总 ──
    all_success = sum(1 for r in all_results if r["status"] == "success")
    summary = {
        "run_name": run_name, "config": str(config_path),
        "total": len(all_results),
        "success": all_success, "failed": len(all_results) - all_success,
        "total_time_s": round(total_time, 0),
        "label_coverage": {lbl: cnt for lbl, cnt in sorted(label_counts.items(), key=lambda x: -x[1])},
        "sample_ids": sorted(all_sample_ids),
        "subcategory": subcategory,
        "resumed": bool(resume_dir),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    print(f"\n{'='*60}")
    print(f"  Completed: {success}/{len(samples)} new in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  Total in dir: {len(all_results)} ({all_success} success)")
    print(f"  📁 {outdir}")
    print(f"  Next: python NexAU/clbench/judge.py --input {outdir}/results.jsonl --judge-key sk-xxx")
    print(f"{'='*60}\n")
    return outdir


# ═══════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════

def main():
    global SAMPLE_SIZE
    import argparse
    p = argparse.ArgumentParser(description="CL-bench Dev Set Evaluator v2")
    p.add_argument("--config", type=str, required=True,
                   help="Path to harness YAML config (relative to workspace)")
    p.add_argument("--samples", type=int, default=SAMPLE_SIZE,
                   help=f"Number of samples (default: {SAMPLE_SIZE})")
    p.add_argument("--subcategory", type=str, default=None,
                   help="Filter to a specific subcategory (e.g. 'Game Logs')")
    p.add_argument("--resume", type=str, default=None,
                   help="Resume into an existing output directory (skip done, merge results)")
    p.add_argument("--indices", type=str, default=None,
                   help="Comma-separated Dev indices to run (e.g. '0,5,23,24'). Overrides --samples and --subcategory.")
    args = p.parse_args()

    config_path = WORKSPACE_ROOT / args.config
    SAMPLE_SIZE = args.samples
    resume_dir = WORKSPACE_ROOT / args.resume if args.resume else None
    indices = None
    if args.indices:
        indices = [int(i.strip()) for i in args.indices.split(",") if i.strip()]
        SAMPLE_SIZE = len(indices)
    asyncio.run(run_eval(config_path,
                         subcategory=args.subcategory,
                         resume_dir=resume_dir,
                         indices=indices))


if __name__ == "__main__":
    main()
