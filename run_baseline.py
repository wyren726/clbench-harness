"""
CL-bench Life Baseline Runner
==============================
直接用 OpenAI-compatible 客户端调用 Nex-N2-Pro API。

特性：
  ✓ asyncio.Semaphore(5) 并发控制
  ✓ 断点续传 — 每完成一题立即保存
  ✓ 指数退避重试 (429/timeout/连接错误)
  ✓ 单题超时保护 (300s)
  ✓ 结构化日志（文件 + stdout）
  ✓ Ctrl+C 优雅退出
  ✓ ETA 估算
  ✓ 按类别/subcategory 统计

用法:
    python run_baseline.py --dataset dev [--max-questions 5]
"""

import asyncio
import json
import os
import random
import signal
import shutil
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import yaml
from openai import AsyncOpenAI


# ═══════════════════════════════════════════════════════════════
# 全局配置
# ═══════════════════════════════════════════════════════════════

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "clbench_agent.yaml"
DEV_PATH = PROJECT_ROOT / "实训题目" / "CL-bench-Life-dev.jsonl"
TEST_PATH = PROJECT_ROOT / "实训题目" / "CL-bench-Life-test.jsonl"
OUTPUT_ROOT = PROJECT_ROOT / "output"

MAX_CONCURRENT = 5
QUESTION_TIMEOUT = 300       # 单题超时秒数
MAX_RETRIES = 3              # 单题最大重试
RETRY_BACKOFF_BASE = 5.0     # 重试退避基数


# ═══════════════════════════════════════════════════════════════
# 工具
# ═══════════════════════════════════════════════════════════════

def now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def format_eta(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

def is_retryable(e: str) -> bool:
    kw = ["429", "rate limit", "too many requests",
          "timeout", "timed out", "connection", "connect",
          "server error", "503", "502", "500", "overloaded"]
    return any(k in e.lower() for k in kw)

def split_messages(msgs: list[dict]) -> tuple[list[dict], str]:
    """拆分为 history + 最后一问。"""
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i]["role"] == "user":
            return msgs[:i], msgs[i]["content"]
    raise ValueError("No user message found")

def load_harness_cfg(path: Path) -> dict:
    """从 YAML 读取 harness 配置。"""
    cfg = yaml.safe_load(path.read_text())
    llm = cfg["llm_config"]
    return {
        "system_prompt": cfg.get("system_prompt", ""),
        "model": llm["model"],
        "base_url": llm["base_url"],
        "api_key": llm["api_key"],
        "temperature": llm.get("temperature", 0.3),
        "max_tokens": llm.get("max_tokens", 8192),
    }


# ═══════════════════════════════════════════════════════════════
# Logger (async-safe, dual file+stdout)
# ═══════════════════════════════════════════════════════════════

class Logger:

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "a", encoding="utf-8")
        self._lk = asyncio.Lock()

    async def log(self, level: str, msg: str, **kw):
        line = json.dumps({"ts": now_iso(), "level": level, "msg": msg, **kw},
                          ensure_ascii=False)
        async with self._lk:
            self._f.write(line + "\n")
            self._f.flush()
        pfx = {"ERROR": "❌", "WARN": "⚠️", "INFO": "•"}.get(level, "•")
        print(f"  {pfx} {msg}", flush=True)

    async def close(self):
        async with self._lk:
            self._f.close()


# ═══════════════════════════════════════════════════════════════
# BaselineRunner
# ═══════════════════════════════════════════════════════════════

class BaselineRunner:

    def __init__(self, dataset: str = "dev", max_q: int | None = None):
        self.ds = dataset
        self.max_q = max_q
        self.inpath = DEV_PATH if dataset == "dev" else TEST_PATH

        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        sfx = f"_n{max_q}" if max_q else ""
        self.run_id = f"{dataset}_{ts}{sfx}"
        self.outdir = OUTPUT_ROOT / self.run_id
        self.outdir.mkdir(parents=True, exist_ok=True)

        self.pred_path = self.outdir / "predictions.jsonl"
        self.ckpt_path = self.outdir / "checkpoint.json"
        self.summary_path = self.outdir / "summary.json"
        self.log_path = self.outdir / "run.log"
        self.cfg_snap = self.outdir / "config_snapshot.yaml"

        self.logger: Logger | None = None
        self._stop = False
        self._client: AsyncOpenAI | None = None

    # ── Checkpoint ──

    def _load_ckpt(self) -> dict[int, dict]:
        if not self.ckpt_path.exists():
            return {}
        try:
            return {int(k): v for k, v
                    in json.loads(self.ckpt_path.read_text()).items()}
        except Exception:
            return {}

    async def _save_ckpt(self, results: dict[int, dict]):
        tmp = self.ckpt_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(
            {str(k): v for k, v in sorted(results.items())},
            ensure_ascii=False, indent=2))
        os.replace(tmp, self.ckpt_path)

    async def _append_pred(self, r: dict):
        with open(self.pred_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ── 单题 ──

    async def _run_one(
        self, sem: asyncio.Semaphore, idx: int, item: dict,
        total: int, h: dict, t0: float,
    ) -> dict:
        async with sem:
            msgs = item["messages"]
            hist, cur = split_messages(msgs)

            # ETA
            done = len(self._load_ckpt())
            eta = ""
            if done > 0:
                eta = f" | ETA {format_eta((time.time()-t0)/done*(total-done))}"

            last_err = None
            for attempt in range(1, MAX_RETRIES + 1):
                if self._stop:
                    break

                t_start = time.time()
                try:
                    # 构建 messages
                    api_msgs = [{"role": "system", "content": h["system_prompt"]}]
                    for m in hist:
                        api_msgs.append({"role": m["role"], "content": m["content"]})
                    api_msgs.append({"role": "user", "content": cur})

                    resp = await asyncio.wait_for(
                        self._client.chat.completions.create(
                            model=h["model"],
                            messages=api_msgs,
                            temperature=h["temperature"],
                            max_tokens=h["max_tokens"],
                        ),
                        timeout=QUESTION_TIMEOUT,
                    )

                    elapsed = time.time() - t_start
                    pred = resp.choices[0].message.content or ""
                    tok = resp.usage
                    tok_info = {}
                    if tok:
                        tok_info = {
                            "prompt_tokens": tok.prompt_tokens,
                            "completion_tokens": tok.completion_tokens,
                            "total_tokens": tok.total_tokens,
                        }

                    print(f"  ✓ [{idx+1}/{total}] {elapsed:.0f}s "
                          f"pred={len(pred)}c "
                          f"tok={tok_info.get('total_tokens','?')}{eta}", flush=True)

                    return {
                        "id": idx,
                        "prediction": pred,
                        "messages": msgs,
                        "rubrics": item.get("rubrics", []),
                        "metadata": item.get("metadata", {}),
                        "elapsed_seconds": round(elapsed, 2),
                        "token_usage": tok_info,
                        "status": "success",
                        "error": None,
                        "retry_count": attempt - 1,
                    }

                except asyncio.TimeoutError:
                    last_err = f"Timeout({QUESTION_TIMEOUT}s)"
                except Exception as e:
                    last_err = f"{type(e).__name__}: {e}"

                print(f"  ✗ [{idx+1}/{total}] {last_err} "
                      f"(attempt {attempt}/{MAX_RETRIES})", flush=True)

                if attempt < MAX_RETRIES:
                    if is_retryable(last_err):
                        wait = RETRY_BACKOFF_BASE * (2 ** (attempt - 1)) + random.uniform(0, 2)
                    else:
                        wait = RETRY_BACKOFF_BASE
                    await asyncio.sleep(wait)

            # 全部失败
            print(f"  ❌ [{idx+1}/{total}] ALL RETRIES FAILED: {last_err}", flush=True)
            return {
                "id": idx,
                "prediction": f"[ERROR: {last_err}]",
                "messages": msgs,
                "rubrics": item.get("rubrics", []),
                "metadata": item.get("metadata", {}),
                "elapsed_seconds": 0,
                "token_usage": {},
                "status": "api_error",
                "error": last_err,
                "retry_count": MAX_RETRIES,
            }

    # ── 主入口 ──

    async def run(self):
        h = load_harness_cfg(CONFIG_PATH)
        self._client = AsyncOpenAI(
            api_key=h["api_key"], base_url=h["base_url"],
            timeout=300, max_retries=0,
        )

        self.logger = Logger(self.log_path)
        shutil.copy(CONFIG_PATH, self.cfg_snap)

        # 读数据
        items = []
        with open(self.inpath, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if self.max_q and i >= self.max_q:
                    break
                line = line.strip()
                if line:
                    items.append(json.loads(line))
        total = len(items)

        ckpt = self._load_ckpt()
        todo = [i for i in range(total) if i not in ckpt]

        print()
        print("=" * 60)
        print("  CL-bench Life Baseline Runner")
        print("=" * 60)
        print(f"  Dataset:     {self.ds} ({total} questions)")
        print(f"  Done:        {len(ckpt)}")
        print(f"  To run:      {len(todo)}")
        print(f"  Concurrent:  {MAX_CONCURRENT}")
        print(f"  Model:       {h['model']}")
        print(f"  Output:      {self.outdir}")
        print("=" * 60)
        print()

        if not todo:
            print("✅ All done — nothing to run.")
            await self._finalize(items, ckpt)
            return

        def _sigint():
            self._stop = True
            print("\n⚠️  SIGINT — saving progress...\n", flush=True)
        try:
            orig = signal.signal(signal.SIGINT, lambda s, f: _sigint())
        except ValueError:
            orig = None

        sem = asyncio.Semaphore(MAX_CONCURRENT)
        t0 = time.time()
        results: dict[int, dict] = dict(ckpt)

        tasks = [asyncio.create_task(
            self._run_one(sem, i, items[i], total, h, t0))
            for i in todo if not self._stop]

        for t in asyncio.as_completed(tasks):
            try:
                r = await t
            except Exception:
                traceback.print_exc()
                continue
            results[r["id"]] = r
            await self._append_pred(r)
            await self._save_ckpt(results)

        if orig:
            try:
                signal.signal(signal.SIGINT, orig)
            except ValueError:
                pass

        await self._finalize(items, results)
        await self.logger.close()
        await self._client.close()

    # ── 汇总 ──

    async def _finalize(self, items, results):
        total = len(items)
        ok = sum(1 for r in results.values() if r["status"] == "success")
        fail = total - ok

        cat_stats: dict = {}
        for r in results.values():
            m = r.get("metadata", {})
            cat = m.get("context_category", "unknown")
            sub = m.get("context_subcategory", "unknown")
            if cat not in cat_stats:
                cat_stats[cat] = {"total": 0, "success": 0, "failed": 0, "subcategories": {}}
            cat_stats[cat]["total"] += 1
            if r["status"] == "success":
                cat_stats[cat]["success"] += 1
            else:
                cat_stats[cat]["failed"] += 1
            if sub not in cat_stats[cat]["subcategories"]:
                cat_stats[cat]["subcategories"][sub] = {"total": 0, "success": 0, "failed": 0}
            cat_stats[cat]["subcategories"][sub]["total"] += 1
            if r["status"] == "success":
                cat_stats[cat]["subcategories"][sub]["success"] += 1
            else:
                cat_stats[cat]["subcategories"][sub]["failed"] += 1

        times = [r["elapsed_seconds"] for r in results.values()
                 if r.get("elapsed_seconds", 0) > 0]
        s = {
            "run_id": self.run_id,
            "dataset": self.ds,
            "total": total, "success": ok, "failed": fail,
            "avg_elapsed": round(sum(times)/len(times), 2) if times else 0,
            "total_elapsed": round(sum(times), 2),
            "per_category": cat_stats,
        }
        self.summary_path.write_text(json.dumps(s, ensure_ascii=False, indent=2))

        print()
        print("=" * 60)
        print("  📊 Summary")
        print("=" * 60)
        print(f"  Total: {total} | Success: {ok} | Failed: {fail}")
        if times:
            print(f"  Avg: {sum(times)/len(times):.1f}s/q | Total: {sum(times):.0f}s")
        print()
        for cat, st in cat_stats.items():
            rate = st["success"]/st["total"]*100 if st["total"] else 0
            print(f"  {cat}: {st['success']}/{st['total']} ({rate:.0f}%)")
            for sub, ss in st.get("subcategories", {}).items():
                sr = ss["success"]/ss["total"]*100 if ss["total"] else 0
                print(f"    ↳ {sub}: {ss['success']}/{ss['total']} ({sr:.0f}%)")
        print(f"\n  📁 {self.outdir}")
        print("=" * 60)
        print()


# ═══════════════════════════════════════════════════════════════
# Entry
# ═══════════════════════════════════════════════════════════════

def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", choices=["dev", "test"], default="dev")
    p.add_argument("--max-questions", type=int, default=None)
    a = p.parse_args()
    asyncio.run(BaselineRunner(a.dataset, a.max_questions).run())


if __name__ == "__main__":
    main()
