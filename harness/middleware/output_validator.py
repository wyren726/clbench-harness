"""
Output Validator — after_agent 后处理：校验数值来源 + 格式问题。

检查：
1. 回答中的小数是否来自 Calculator（防心算）
2. 比率方向混淆（同时出现 X× 和 0.X）
3. 表格列数不一致
"""

import re
import logging

from nexau.archs.main_sub.execution.hooks import (
    AfterAgentHookInput, AfterToolHookInput, HookResult, Middleware,
)

logger = logging.getLogger(__name__)
_CALC_HISTORY_KEY = "clbench:calc_history"


class OutputValidatorMiddleware(Middleware):

    def after_tool(self, hook_input: AfterToolHookInput) -> HookResult:
        if (hook_input.tool_name or "").lower() != "calculator":
            return HookResult.no_changes()
        if not isinstance(hook_input.tool_output, str):
            return HookResult.no_changes()

        gs = hook_input.agent_state.global_storage
        history = gs.get(_CALC_HISTORY_KEY) or []
        history.append(str(hook_input.tool_output))
        gs.set(_CALC_HISTORY_KEY, history)
        return HookResult.no_changes()

    def after_agent(self, hook_input: AfterAgentHookInput) -> HookResult:
        response = hook_input.agent_response or ""
        gs = hook_input.agent_state.global_storage
        all_warnings: list[str] = []

        # 1. 数值校验
        calc_history = gs.get(_CALC_HISTORY_KEY) or []
        if calc_history:
            calc_results = set()
            for h in calc_history:
                m = re.search(r'-?\d+\.?\d*', str(h))
                if m:
                    calc_results.add(m.group())

            unverified = []
            for num in re.findall(r'\d+\.\d+', response):
                if re.match(r'^\d{4}\.\d{2}$', num):  # 跳过日期
                    continue
                if not any(self._approx_match(num, cr) for cr in calc_results):
                    unverified.append(num)

            if unverified:
                all_warnings.append(
                    f"Numbers not from Calculator: {', '.join(unverified[:8])}. "
                    "If these are calculation results, use Calculator to verify them."
                )

        # 2. 格式校验
        all_warnings.extend(self._check_format(response))

        if all_warnings:
            note = "\n\n[Validation: " + " | ".join(all_warnings) + "]"
            return HookResult.with_modifications(agent_response=response + note)

        return HookResult.no_changes()

    # ── helpers ──

    @staticmethod
    def _approx_match(num_str: str, calc_result: str) -> bool:
        """回答数字与 Calculator 结果精度对齐后是否一致。"""
        try:
            resp_val = float(num_str)
            calc_val = float(calc_result)
        except ValueError:
            return False
        decimal_places = len(num_str.split(".")[1]) if "." in num_str else 0
        return round(calc_val, decimal_places) == resp_val

    @staticmethod
    def _check_format(response: str) -> list[str]:
        warnings = []

        # 比率方向混淆
        if re.search(r'\d+\.?\d*\s*×', response) and \
           re.search(r'(?<!\d\.)\s0\.\d{1,3}\b', response):
            warnings.append(
                "Both X× and 0.X ratios found — verify direction matches rubric"
            )

        # 表格列数不一致
        table_lines = re.findall(r'^\|.+\|$', response, re.MULTILINE)
        if len(table_lines) >= 3:
            cols = [len([c for c in l.split('|') if c.strip()]) for l in table_lines]
            if len(set(cols)) > 1:
                warnings.append(f"Table columns inconsistent: {cols}")

        return warnings
