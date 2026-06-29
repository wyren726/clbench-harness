"""
CL-bench Life — Test set 运行脚本
===================================
读取 CL-bench-Life-test.jsonl，用 NexAU Agent 运行，产出提交格式的预测文件。

用法:
    python NexAU/clbench/run_test.py --config harness/clbench_agent.yaml

输出:
    test_predictions_任婉莹.jsonl
"""

import asyncio
import json
import os
import sys
import time
import traceback
from pathlib import Path
from datetime import datetime

# 确保 workspace 根目录在 sys.path
_ws_root = Path(__file__).resolve().parent.parent
if str(_ws_root) not in sys.path:
    sys.path.insert(0, str(_ws_root))
os.environ.setdefault("PROJECT_ROOT", str(_ws_root))

WORKSPACE_ROOT = _ws_root
TEST_PATH = WORKSPACE_ROOT / "实训题目" / "CL-bench-Life-test.jsonl"
OUTPUT_ROOT = WORKSPACE_ROOT / "output"
SUBMIT_PATH = WORKSPACE_ROOT / "实训题目" / "test_predictions_任婉莹.jsonl"

MAX_CONCURRENT = 5
QUESTION_TIMEOUT = 600
MAX_RETRIES = 2


def split_messages(msgs: list[dict]) -> tuple[list[dict], str]:
    """拆分多轮消息为 history + 最后一问。"""
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            return msgs[:i], msgs[i]["content"]
    raise ValueError("No user message found")


async def run_one(sem: asyncio.Semaphore, idx: int, item: dict, config_path: Path) -> dict:
    """跑一道 Test 题。"""
    from nexau.archs.main_sub.agent import Agent
    from nexau.archs.main_sub.config.config import AgentConfig

    async with sem:
        msgs = item["messages"]
        hist, cur = split_messages(msgs)

        last_err = None
        for attempt in range(1, MAX_RETRIES + 1):
            t_start = time.time()
            try:
                config = AgentConfig.from_yaml(config_path)
                agent = await Agent.create(config=config)
                response = await agent.run_async(message=cur, history=hist)
                elapsed = time.time() - t_start
                pred = response[0] if isinstance(response, tuple) else response

                # 清理后缀
                for suffix in [
                    "\n\n[Error: Maximum iteration limit reached.]",
                    "\n\n[Note: Maximum iteration limit reached]",
                ]:
                    if pred.endswith(suffix):
                        pred = pred[:-len(suffix)]
                # 清理 validation note
                if "\n\n[Validation:" in pred:
                    pred = pred.split("\n\n[Validation:")[0]
                if "\n\n[Format note:" in pred:
                    pred = pred.split("\n\n[Format note:")[0]

                print(f"  ✓ [{idx}] {elapsed:.0f}s pred={len(pred)}c", flush=True)
                return {
                    "id": idx,
                    "prediction": pred.strip(),
                    "messages": [
                        {"role": m["role"], "content": m["content"]}
                        for m in msgs
                    ],
                    "elapsed": round(elapsed, 2),
                    "status": "success",
                    "error": None,
                }
            except asyncio.TimeoutError:
                last_err = f"Timeout({QUESTION_TIMEOUT}s)"
            except Exception as e:
                last_err = f"{type(e).__name__}: {e}"
            print(f"  ✗ [{idx}] {last_err} (attempt {attempt}/{MAX_RETRIES})", flush=True)
            if attempt < MAX_RETRIES:
                await asyncio.sleep(10.0 * (2 ** (attempt - 1)))

        print(f"  ❌ [{idx}] ALL RETRIES FAILED", flush=True)
        return {
            "id": idx,
            "prediction": f"[ERROR: {last_err}]",
            "messages": [
                {"role": m["role"], "content": m["content"]}
                for m in msgs
            ],
            "elapsed": 0,
            "status": "api_error",
            "error": last_err,
        }


async def main(config_path: Path, indices: list[int] | None = None):
    # 加载 Test set
    all_items = []
    with open(TEST_PATH, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if line:
                all_items.append((i, json.loads(line)))

    if indices:
        items = [(i, item) for i, item in all_items if i in indices]
        if not items:
            print(f"No items found for indices: {indices}")
            return
    else:
        items = all_items

    print()
    print("=" * 60)
    print(f"  CL-bench Life — Test Set Evaluation")
    print("=" * 60)
    if indices:
        print(f"  Indices:      {sorted(indices)}")
    # 创建输出目录
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    outdir = OUTPUT_ROOT / f"test_eval_{ts}"
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"  Config:      {config_path}")
    print(f"  Items:       {len(items)}")
    print(f"  Concurrent:  {MAX_CONCURRENT}")
    print(f"  Timeout/q:   {QUESTION_TIMEOUT}s")
    print(f"  Output:      {outdir}")
    print(f"  Submit:      {SUBMIT_PATH}")
    print("=" * 60)

    # 运行
    print(f"\n🚀 Running {len(items)} questions...")
    sem = asyncio.Semaphore(MAX_CONCURRENT)
    t0 = time.time()

    tasks = [asyncio.create_task(run_one(sem, idx, item, config_path))
             for idx, item in items]
    results = []
    for t in asyncio.as_completed(tasks):
        try:
            results.append(await t)
        except Exception:
            traceback.print_exc()

    total_time = time.time() - t0
    results.sort(key=lambda x: x["id"])

    # 保存 results.jsonl（同 dev_eval 格式，供分析用）
    with open(outdir / "results.jsonl", "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 保存 summary.json
    summary = {
        "total": len(results),
        "success": sum(1 for r in results if r["status"] == "success"),
        "failed": sum(1 for r in results if r["status"] != "success"),
        "total_time_s": round(total_time, 0),
    }
    (outdir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))

    # 合并提交文件（新结果覆盖同 ID 旧值，其他 ID 保留）
    existing = {}
    if SUBMIT_PATH.exists():
        with open(SUBMIT_PATH, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    existing[r["id"]] = r
    for r in results:
        existing[r["id"]] = {"id": r["id"], "prediction": r["prediction"], "messages": r["messages"]}
    with open(SUBMIT_PATH, "w", encoding="utf-8") as f:
        for pid in sorted(existing):
            f.write(json.dumps(existing[pid], ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"  Completed: {summary['success']}/{len(results)} in {total_time:.0f}s ({total_time/60:.1f} min)")
    print(f"  📁 Results: {outdir}/results.jsonl")
    print(f"  📁 Submit:  {SUBMIT_PATH}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="CL-bench Life Test Set Runner")
    p.add_argument("--config", type=str, required=True,
                   help="Path to harness YAML config")
    p.add_argument("--indices", type=str, default=None,
                   help="Comma-separated Test set indices (e.g. '7')")
    args = p.parse_args()
    config_path = WORKSPACE_ROOT / args.config
    indices = None
    if args.indices:
        indices = [int(i.strip()) for i in args.indices.split(",") if i.strip()]
    asyncio.run(main(config_path, indices=indices))
