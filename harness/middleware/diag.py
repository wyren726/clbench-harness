"""
诊断 Middleware — 记录每次 LLM 调用的 token 统计到 stderr + 文件。

文件输出路径: output/diag.log（追加模式），方便实验后回溯分析。
"""

from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

from nexau.archs.main_sub.execution.hooks import (
    BeforeModelHookInput,
    HookResult,
    Middleware,
)

# 文件输出路径（相对于 workspace root）
_DIAG_LOG = Path(__file__).resolve().parent.parent.parent / "output" / "diag.log"


def _extract_text(blk) -> str:
    if hasattr(blk, 'text'):
        return blk.text or ''
    if isinstance(blk, dict):
        return blk.get('text', '') or ''
    return str(blk)


class DiagMiddleware(Middleware):
    """在每个 model call 前记录消息数量和角色序列。"""

    def before_model(self, hook_input: BeforeModelHookInput) -> HookResult:
        messages = hook_input.messages
        agent_state = hook_input.agent_state
        run_id = getattr(agent_state, 'run_id', '?') if agent_state else '?'

        # 收集数据
        total_chars = 0
        roles = []
        sized = []

        for i, msg in enumerate(messages):
            role = msg.role.value if hasattr(msg, 'role') else str(msg.get('role', '?'))
            content = msg.content if hasattr(msg, 'content') else msg.get('content', '')
            if isinstance(content, list):
                chars = sum(len(_extract_text(p)) for p in content)
            elif isinstance(content, str):
                chars = len(content)
            else:
                chars = 0
            total_chars += chars
            roles.append(f"{role}({chars//4:+,}t)")
            sized.append((i, role, chars))

        sized.sort(key=lambda x: -x[2])

        # 格式化输出
        ts = datetime.now().strftime("%H:%M:%S")
        lines = [
            f"[{ts}] Run={run_id} Call#{hook_input.current_iteration}: "
            f"{len(messages)} msgs, ~{total_chars//4:,} tokens",
            f"  Roles: {' → '.join(roles)}",
            "  Top-3:",
        ]
        for i, role, chars in sized[:3]:
            lines.append(f"    [{i}] {role}: ~{chars//4:,} tokens")

        # 输出到 stderr
        print(file=sys.stderr)
        for line in lines:
            print(f"[DIAG] {line}", file=sys.stderr)

        # 输出到文件
        try:
            os.makedirs(_DIAG_LOG.parent, exist_ok=True)
            with open(_DIAG_LOG, "a") as f:
                for line in lines:
                    f.write(f"[DIAG] {line}\n")
                f.write("\n")
        except Exception:
            pass  # 文件写入失败不阻塞实验

        return HookResult.no_changes()
