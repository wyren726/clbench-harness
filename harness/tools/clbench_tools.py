"""
CL-bench Life 自定义工具实现 v3。

BM25 检索替代正则 grep——一次查询定位最相关段落，避免模型反复渔猎。
上下文由 ContextStoreMiddleware 在 Agent 启动前分块 + 建索引并存入 GlobalStorage。

工具：
  - calculator:      确定性数学计算
  - search_context:  BM25 语义检索，返回最相关的上下文 chunk
  - extract_quotes:  从 BM25 相关 chunk 中提取精确原文引用
  - count_items:     在完整上下文中计数
  - verify_claim:    校验断言是否有据可查（先在相关 chunk 中查）
"""

import json
import re
import math
import ast
import operator as op

_CONTEXT_KEY = "clbench:context"
_INDEX_KEY = "clbench:bm25_index"
_CHUNKS_KEY = "clbench:chunks"


def _get_context(agent_state) -> str:
    if agent_state is None:
        return ""
    return agent_state.global_storage.get(_CONTEXT_KEY, "")


def _get_index(agent_state):
    """获取 BM25 索引。"""
    if agent_state is None:
        return None
    return agent_state.global_storage.get(_INDEX_KEY, None)


def _get_chunks(agent_state) -> list:
    if agent_state is None:
        return []
    return agent_state.global_storage.get(_CHUNKS_KEY, [])


# ── 安全的数学计算器（不变）────────────────────────────────

_SAFE_OPS = {
    ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul,
    ast.Div: op.truediv, ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod, ast.Pow: op.pow, ast.USub: op.neg,
}
_SAFE_FUNCS = {
    "abs": abs, "round": round, "min": min, "max": max,
    "sum": sum, "len": len, "int": int, "float": float,
    "sqrt": math.sqrt,
}


def _safe_eval(node):
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.BinOp):
        left = _safe_eval(node.left)
        right = _safe_eval(node.right)
        op_func = _SAFE_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsafe operator: {type(node.op).__name__}")
        return op_func(left, right)
    if isinstance(node, ast.UnaryOp):
        operand = _safe_eval(node.operand)
        op_func = _SAFE_OPS.get(type(node.op))
        if op_func is None:
            raise ValueError(f"Unsafe unary operator: {type(node.op).__name__}")
        return op_func(operand)
    if isinstance(node, ast.Call):
        func_name = node.func.id if isinstance(node.func, ast.Name) else None
        if func_name not in _SAFE_FUNCS:
            raise ValueError(f"Unsafe function: {func_name}")
        args = [_safe_eval(a) for a in node.args]
        return _SAFE_FUNCS[func_name](*args)
    if isinstance(node, ast.List):
        return [_safe_eval(e) for e in node.elts]
    if isinstance(node, ast.Tuple):
        return tuple(_safe_eval(e) for e in node.elts)
    raise ValueError(f"Unsafe expression type: {type(node).__name__}")


def calculator(expression: str) -> str:
    """安全地计算数学表达式。"""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        result = _safe_eval(tree.body)
    except ZeroDivisionError:
        return "Error: Division by zero"
    except (SyntaxError, ValueError) as e:
        return f"Error: {e}"
    except Exception as e:
        return f"Error: {e}"

    if isinstance(result, float):
        if abs(result) < 1e-10:
            result = 0.0
        result = round(result, 10)
        if result == int(result):
            result = int(result)

    return str(result)


# ── 上下文检索 v3: BM25 语义搜索 ─────────────────────────

def search_context(query: str, top_k: int = 5, agent_state=None) -> str:
    """
    用 BM25 在上下文中检索与 query 最相关的段落。

    上下文已由 ContextStoreMiddleware 自动分块 + 建索引，
    本工具返回 Top-K 最相关 chunk 的完整内容（含行号范围）。

    Args:
        query: 用自然语言描述你要找什么。例如：
               "which games did the player lose"
               "hand history where Hero had pocket Jacks"
               "Athene Ascent Pro 7 features and growth rate"
        top_k: 返回最相关的 K 个段落（默认 5）

    Returns:
        最相关的上下文段落，含行号范围。直接阅读这些段落即可回答问题。
    """
    bm25 = _get_index(agent_state)
    if bm25 is None:
        return "Error: BM25 index not available. Ensure ContextStoreMiddleware is enabled."

    if not query:
        return "Error: query is required"

    results = bm25.search(query, top_k=top_k)

    if not results:
        return f"No relevant content found for: '{query}'"

    out_parts = [f"Top {len(results)} most relevant section(s) for: \"{query}\"\n"]
    for i, r in enumerate(results):
        out_parts.append(
            f"── Section {i+1} (score: {r['score']}, "
            f"lines {r['line_start']}-{r['line_end']}) ──\n"
            f"{r['text']}\n"
        )

    return "\n".join(out_parts)


# ── 精确引用提取 v3: 从 BM25 相关 chunk 中提取 ───────────

def extract_quotes(topic: str, max_quotes: int = 10, agent_state=None) -> str:
    """
    从上下文中提取与 topic 相关的精确原文引用。

    先通过 BM25 找到相关段落，再从中提取包含 topic 的句子/行。

    Args:
        topic: 要查找的主题或关键词
        max_quotes: 最多返回多少条引用（默认 10）

    Returns:
        精确引用列表，含行号
    """
    bm25 = _get_index(agent_state)
    if bm25 is None:
        return "Error: BM25 index not available."

    if not topic:
        return "Error: topic is required"

    # 先用 BM25 找到相关段落
    results = bm25.search(topic, top_k=3)
    if not results:
        return f"No relevant content found for topic '{topic}'"

    # 在相关段落中逐行搜索 topic
    quotes = []
    seen = set()
    try:
        pattern = re.compile(re.escape(topic), re.IGNORECASE)
    except Exception:
        return f"Error: invalid topic '{topic}'"

    for r in results:
        for line in r["text"].split("\n"):
            if pattern.search(line):
                clean = line.strip()
                if clean and clean not in seen:
                    seen.add(clean)
                    quotes.append(clean[:500])

    if not quotes:
        return f"No exact quotes found for topic '{topic}' in relevant sections"

    total = len(quotes)
    quotes = quotes[:max_quotes]

    result = f"Found {total} quote(s) for '{topic}'"
    if total > max_quotes:
        result += f" (showing first {max_quotes})"
    result += ":\n\n"
    for i, q in enumerate(quotes):
        result += f"  {i+1}. \"{q}\"\n"

    return result


# ── 计数工具（不变，全文搜索）─────────────────────────────

def count_items(pattern: str, agent_state=None) -> str:
    """
    在完整上下文中统计匹配给定模式的项目数量。

    Args:
        pattern: 要匹配的正则表达式或关键词

    Returns:
        匹配计数及去重匹配项列表
    """
    text = _get_context(agent_state)
    if not text or not pattern:
        return "Error: no context available"

    try:
        regex = re.compile(pattern, re.IGNORECASE | re.MULTILINE)
    except re.error:
        regex = re.compile(re.escape(pattern), re.IGNORECASE | re.MULTILINE)

    matches = regex.findall(text)
    count = len(matches)
    unique = list(dict.fromkeys(matches))

    result = f"Found {count} match(es) for pattern '{pattern}'\n"
    if unique:
        result += f"Unique matches: {len(unique)}\n"
        limit = min(len(unique), 20)
        for i, m in enumerate(unique[:limit]):
            result += f"  {i+1}. {m[:200]}\n"
        if len(unique) > limit:
            result += f"  ... and {len(unique) - limit} more unique items\n"

    return result


# ── 事实校验 v3: 先在 BM25 相关 chunk 中查 ───────────────

def verify_claim(claim: str, agent_state=None) -> str:
    """
    校验一个断言是否在上下文中有据可查。

    先用 BM25 找到相关段落，再验证关键词是否在其中出现。

    Args:
        claim: 待验证的断言（一句话）

    Returns:
        ✅ VERIFIED / ❌ NOT FOUND / ⚠️ PARTIAL
    """
    bm25 = _get_index(agent_state)
    if bm25 is None:
        return "Error: BM25 index not available"

    if not claim:
        return "Error: claim is required"

    # 提取 claim 中的关键词
    words = re.findall(r'\b[A-Za-z0-9][A-Za-z0-9\'\-]{2,}\b', claim)
    stopwords = {"the", "and", "for", "that", "this", "with", "from", "have",
                 "was", "were", "are", "not", "but", "all", "can", "has", "had",
                 "its", "his", "her", "their", "our", "your", "been", "will",
                 "would", "could", "should", "than", "then", "also", "just",
                 "into", "over", "such", "only", "other", "some", "these",
                 "those", "which", "what", "when", "where", "who", "whom"}
    keywords = [w for w in words if w.lower() not in stopwords]

    if not keywords:
        return "⚠️  Partial: No verifiable keywords found in claim"

    # 用 BM25 找相关段落，搜索范围缩小到 Top-3 chunk
    results = bm25.search(claim, top_k=3)
    search_text = "\n".join(r["text"] for r in results).lower() if results else ""

    # 如果 BM25 没结果，fallback 到全文
    if not search_text:
        search_text = _get_context(agent_state).lower()

    found = []
    missing = []
    for kw in keywords:
        if kw.lower() in search_text:
            found.append(kw)
        else:
            missing.append(kw)

    if not missing:
        return f"✅  VERIFIED: All {len(keywords)} key terms found: {', '.join(keywords[:10])}"
    elif len(missing) == len(keywords):
        return f"❌  NOT FOUND: None of {len(keywords)} key terms appear in relevant context"
    else:
        return (f"⚠️  PARTIAL: {len(found)}/{len(keywords)} key terms found. "
                f"Missing: {', '.join(missing[:10])}")


# ── 聚合统计 v1: 从上下文提取结构化数据 + 分组聚合 ────────

def aggregate_stats(
    data_description: str,
    fields: str = "",
    group_by: str = "",
    operation: str = "avg",
    agent_state=None,
) -> str:
    """
    从上下文中提取结构化数据，按指定字段分组聚合。

    支持 JSON 数组、Markdown 表格、键值行等多种格式。
    一次调用替代数十次 Calculator 手动聚合。

    Args:
        data_description: 描述要查找什么数据（用于 BM25 定位）
        fields: 逗号分隔的要聚合的字段名，留空则自动发现
        group_by: 分组字段名，留空则不分组
        operation: avg / sum / count / min / max

    Returns:
        Markdown 表格格式的聚合结果
    """
    bm25 = _get_index(agent_state)
    full_text = _get_context(agent_state)

    if bm25 is None:
        return "Error: BM25 index not available"

    if not data_description:
        return "Error: data_description is required"

    operation = operation.strip().lower()
    if operation not in ("avg", "sum", "count", "min", "max"):
        return f"Error: unknown operation '{operation}'. Use avg, sum, count, min, or max."

    field_list = [f.strip() for f in fields.split(",") if f.strip()] if fields else []
    group_by = group_by.strip()

    if not records:
        results = bm25.search(data_description, top_k=5)
        if not results:
            return f"No data found matching '{data_description}'"
        search_text = "\n".join(r["text"] for r in results)
        records = _parse_records(search_text, full_text)

    if not records:
        return f"Found relevant text but could not detect structured data (JSON, table, or key-value records). Try using SearchContext to inspect the data format first."

    # 3. 自动发现字段（如果未指定）
    all_keys = list(records[0].keys())
    if not field_list:
        field_list = [k for k in all_keys if k != group_by]

    # 验证字段名
    numeric_fields = []
    for f_name in field_list:
        for rec in records:
            val = rec.get(f_name)
            if val is not None and _is_numeric(val):
                numeric_fields.append(f_name)
                break
    if not numeric_fields:
        return (f"Fields found but none are numeric: {field_list}. "
                f"Available fields in data: {all_keys}")

    # 4. 分组
    groups: dict[str, list[dict]] = {}
    for rec in records:
        key = str(rec.get(group_by, "_all")) if group_by else "_all"
        if key not in groups:
            groups[key] = []
        groups[key].append(rec)

    # 5. 聚合
    op_funcs = {
        "sum": lambda vals: sum(vals),
        "avg": lambda vals: sum(vals) / len(vals) if vals else 0,
        "count": lambda vals: len(vals),
        "min": lambda vals: min(vals),
        "max": lambda vals: max(vals),
    }
    op_fn = op_funcs[operation]
    op_label = {"sum": "Sum", "avg": "Avg", "count": "Count", "min": "Min", "max": "Max"}[operation]

    # 构建结果表
    headers = [group_by or "group"] + [f"{op_label}({f})" for f in numeric_fields]
    rows = []
    for key in sorted(groups.keys()):
        recs = groups[key]
        row = [key]
        for f_name in numeric_fields:
            vals = [_to_float(rec.get(f_name)) for rec in recs if _to_float(rec.get(f_name)) is not None]
            result = op_fn(vals) if vals else 0
            if isinstance(result, float):
                result = round(result, 4)
            row.append(str(result))
        rows.append(row)

    # 输出 Markdown 表格
    header_line = "| " + " | ".join(headers) + " |"
    sep_line = "|" + "|".join(["---" for _ in headers]) + "|"
    data_lines = ["| " + " | ".join(row) + " |" for row in rows]

    summary = (f"Aggregated {len(records)} records from {len(groups)} group(s) "
               f"({operation} over {len(numeric_fields)} field(s)):\n\n")
    return summary + "\n".join([header_line, sep_line] + data_lines)


def _parse_records(search_text: str, full_text: str) -> list[dict]:
    """尝试从文本中解析结构化记录。返回记录列表或空列表。"""
    # 策略 1: JSON 数组
    records = _try_parse_json(search_text)
    if records:
        return records
    records = _try_parse_json(full_text)
    if records:
        return records

    # 策略 2: Markdown 表格（管道符分隔）
    records = _try_parse_md_table(search_text)
    if records:
        return records

    # 策略 3: 键值行（每行 field:value 或 field=value 格式，空行分隔记录）
    records = _try_parse_keyvalue(search_text)
    if records:
        return records

    return []


def _try_parse_json(text: str) -> list[dict]:
    """在文本中查找 JSON 数组并解析为记录列表。"""
    # 找最外层的 JSON 数组
    bracket_depth = 0
    start = -1
    for i, ch in enumerate(text):
        if ch == "[":
            if bracket_depth == 0:
                start = i
            bracket_depth += 1
        elif ch == "]":
            bracket_depth -= 1
            if bracket_depth == 0 and start >= 0:
                json_str = text[start:i + 1]
                try:
                    data = json.loads(json_str)
                    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                        return data
                except (json.JSONDecodeError, ValueError):
                    pass
                start = -1
    return []


def _try_parse_md_table(text: str) -> list[dict]:
    """解析 Markdown 表格（管道分隔符）。"""
    lines = text.strip().split("\n")
    header_line = None
    sep_line_idx = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("|") and "---" in stripped:
            header_line = lines[i - 1].strip() if i > 0 else None
            sep_line_idx = i
            break

    if header_line is None or sep_line_idx < 0:
        return []

    headers = [h.strip() for h in header_line.split("|") if h.strip()]
    if not headers:
        return []

    records = []
    for line in lines[sep_line_idx + 1:]:
        stripped = line.strip()
        if not stripped.startswith("|"):
            continue
        cells = [c.strip() for c in stripped.split("|") if c.strip()]
        if len(cells) != len(headers):
            continue
        records.append(dict(zip(headers, cells)))

    return records if records else []


def _try_parse_keyvalue(text: str) -> list[dict]:
    """解析键值行（key: value 或 key=value），空行分隔记录。"""
    # 查找 field:value 格式的行
    kv_pattern = re.compile(r'^"?(\w+)"?\s*[:=]\s*(.+)$', re.MULTILINE)
    matches = kv_pattern.findall(text)
    if len(matches) < 3:  # 至少 3 个键值对才认为是结构化数据
        return []

    # 按空行分组
    blocks = re.split(r'\n\s*\n', text)
    records = []
    for block in blocks:
        rec = {}
        for m in kv_pattern.finditer(block):
            key = m.group(1).strip()
            val = m.group(2).strip().rstrip(",")
            rec[key] = val
        if rec:
            records.append(rec)

    return records if len(records) >= 2 else []  # 至少 2 条记录


def _is_numeric(val) -> bool:
    """检查值是否为数字。"""
    if isinstance(val, (int, float)):
        return True
    if isinstance(val, str):
        try:
            float(val.strip().replace(",", "").replace("%", ""))
            return True
        except (ValueError, TypeError):
            pass
    return False


def _to_float(val) -> float | None:
    """将值转为 float。"""
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str):
        try:
            return float(val.strip().replace(",", "").replace("%", ""))
        except (ValueError, TypeError):
            pass
    return None
