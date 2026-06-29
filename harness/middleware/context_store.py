"""
Context Store Middleware v3 — 启动时建 BM25 索引，工具精准检索。

在 Agent 启动前：
1. 拼接所有消息为完整上下文文本
2. 分块 + 建 BM25 索引
3. 索引 + 原文一起存入 GlobalStorage

工具通过 agent_state.global_storage 读取，BM25 一次查询即可定位到最相关段落，
避免模型反复 grep 渔猎。
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

from nexau.archs.main_sub.execution.hooks import (
    BeforeAgentHookInput,
    HookResult,
    Middleware,
)

from .bm25_index import BM25Index, chunk_text

if TYPE_CHECKING:
    pass

logger = logging.getLogger(__name__)

CONTEXT_KEY = "clbench:context"
INDEX_KEY = "clbench:bm25_index"
CHUNKS_KEY = "clbench:chunks"

# 单条消息超过此阈值时压缩该条（已验证，不影响已跑通的 Game Logs 题）
SINGLE_MSG_THRESHOLD = 500_000
# 总上下文超过此阈值时压缩最大那条（针对多轮累积溢出，如 Test[29] 464K 3轮）
TOTAL_CTX_THRESHOLD = 400_000
COMPACT_TOP_K = 40


class ContextStoreMiddleware(Middleware):
    """Agent 启动前将上下文 + BM25 索引 + 结构化数据存入 GlobalStorage。

    超长上下文（>500K chars）自动触发 BM25 压缩：用问题检索最相关 chunk，
    仅将 Top-K chunk 送入 LLM，其余部分保留在 GlobalStorage 中供工具调用。
    """

    def before_agent(self, hook_input: BeforeAgentHookInput) -> HookResult:
        messages = hook_input.messages
        agent_state = hook_input.agent_state

        # 1. 拼接完整上下文（处理 NexAU Message / dict / TextBlock 多种格式）
        def _msg_text(msg) -> str:
            content = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", "")
            if isinstance(content, list):
                # NexAU TextBlock list
                return "".join(
                    b.text if hasattr(b, "text") else str(b)
                    for b in content
                )
            return str(content)

        parts: list[str] = []
        for msg in messages:
            text = _msg_text(msg)
            if text:
                parts.append(text)

        full_context = "\n".join(parts)

        # 2. 分块 + 建 BM25 索引
        t0 = time.time()
        chunks = chunk_text(full_context)
        bm25 = BM25Index()
        bm25.build(chunks)

        # 3. 超长上下文压缩
        compacted = False
        # 判断是否需要压缩：单条巨大 或 多轮累积过大
        max_msg_len = max((len(_msg_text(m)) for m in messages), default=0)
        need_compact = (max_msg_len > SINGLE_MSG_THRESHOLD or
                        len(full_context) > TOTAL_CTX_THRESHOLD)

        if need_compact:
            # 提取问题（最后一条 user 消息）
            question = ""
            for msg in reversed(messages):
                text = _msg_text(msg)
                role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
                if text and role == "user":
                    question = text
                    break

            if question:
                # 用 BM25 检索最相关的 chunk，按原文顺序排列
                results = bm25.search(question, top_k=COMPACT_TOP_K)
                results.sort(key=lambda r: r["line_start"])
                compacted_text = "\n\n[...context compacted by BM25...]\n\n".join(
                    f"[Lines {r['line_start']}-{r['line_end']}]\n{r['text']}"
                    for r in results
                )

                # 确定要压缩的目标：只压缩最大的那条 user 消息
                target_len = max_msg_len if max_msg_len > SINGLE_MSG_THRESHOLD else 50_000

                # 附加原文末尾 2000 字符，确保问题不被截断
                largest_text = ""
                for msg in messages:
                    text = _msg_text(msg)
                    role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
                    if role == "user" and len(text) >= target_len:
                        largest_text = text
                        break
                compacted_text += "\n\n[...tail of original context...]\n\n" + largest_text[-2000:]

                # 替换最大的那条 user 消息
                new_messages = []
                for msg in messages:
                    text = _msg_text(msg)
                    role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", "")
                    if role == "user" and len(text) >= target_len:
                        # 替换为压缩文本，适配 NexAU TextBlock 格式
                        if isinstance(msg, dict):
                            new_msg = dict(msg)
                            new_msg["content"] = compacted_text
                        else:
                            # NexAU Message — 替换 content 为纯文本 TextBlock
                            from nexau.core.messages import TextBlock
                            new_msg = type(msg)(
                                role=msg.role,
                                content=[TextBlock(text=compacted_text)],
                            )
                        new_messages.append(new_msg)
                    else:
                        new_messages.append(msg)

                # 重建压缩后的索引
                mini_chunks = chunk_text(compacted_text)
                bm25 = BM25Index()
                bm25.build(mini_chunks)
                chunks = mini_chunks
                compacted = True

                logger.info(
                    "ContextStoreMiddleware: compacted %d→%d chars (%d chunks), "
                    "full context still in GlobalStorage for tools",
                    len(full_context), len(compacted_text), len(mini_chunks),
                )

                # 返回修改后的消息
                elapsed = time.time() - t0
                agent_state.global_storage.set(CONTEXT_KEY, full_context)
                agent_state.global_storage.set(INDEX_KEY, bm25)
                agent_state.global_storage.set(CHUNKS_KEY, chunks)
                return HookResult.with_modifications(messages=new_messages)

        elapsed = time.time() - t0

        # 5. 存入 GlobalStorage（正常路径）
        agent_state.global_storage.set(CONTEXT_KEY, full_context)
        agent_state.global_storage.set(INDEX_KEY, bm25)
        agent_state.global_storage.set(CHUNKS_KEY, chunks)

        logger.info(
            "ContextStoreMiddleware: %d chars, %d chunks, built in %.2fs%s",
            len(full_context), len(chunks), elapsed,
            " [compacted]" if compacted else "",
        )

        return HookResult.no_changes()


