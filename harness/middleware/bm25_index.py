"""
BM25 上下文索引 — 零外部依赖，纯 Python 实现。

对上下文文本做智能分块 + BM25 检索，替代正则 grep。
一次查询即可定位到最相关段落，避免模型反复渔猎。
"""

from __future__ import annotations

import math
import re
from collections import defaultdict


# ── 分块器 ──────────────────────────────────────────────

def chunk_text(
    text: str,
    max_chunk_chars: int = 3000,
    min_chunk_chars: int = 100,
    overlap_lines: int = 3,
) -> list[dict]:
    """
    按自然边界（段落 + 换行）将文本分块，相邻块之间滑动重叠。

    策略：
    1. 先按连续空行（段落边界）拆分
    2. 超大块按单换行进一步拆分
    3. 过小块与相邻块合并
    4. 每个 chunk 末尾追加下个 chunk 的前 N 行（overlap）

    重叠保证：如果一段信息恰好跨在 chunk 边界上，两个 chunk 都会包含完整内容，
    BM25 可以独立地从任意一个 chunk 中找到它。

    返回：[{"id": 0, "text": "...", "line_start": 1, "line_end": 10}, ...]
    """
    if not text:
        return []

    lines = text.split("\n")

    # 1. 按段落边界（空行）分组
    paragraphs: list[tuple[int, int]] = []
    current_start = 0
    for i, line in enumerate(lines):
        if line.strip() == "" and i > current_start:
            paragraphs.append((current_start, i))
            current_start = i + 1
    if current_start < len(lines):
        paragraphs.append((current_start, len(lines)))

    # 2. 对大段按单换行进一步拆分，尽量在完整句边界处切断
    _SENTENCE_END = re.compile(r'[.。！？!?]\s*$')
    chunks_raw: list[tuple[int, int]] = []
    for start, end in paragraphs:
        para_text = "\n".join(lines[start:end])
        if len(para_text) <= max_chunk_chars:
            chunks_raw.append((start, end))
        else:
            sub_start = start
            sub_chars = 0
            for j in range(start, end):
                line_chars = len(lines[j]) + 1
                if sub_chars + line_chars > max_chunk_chars and j > sub_start:
                    # 回溯到最近的完整句行（以 . 。 ！ ？ 结尾的行）
                    cut = j
                    for k in range(j - 1, sub_start, -1):
                        if _SENTENCE_END.search(lines[k]):
                            cut = k + 1  # 切在这个句子之后
                            break
                    chunks_raw.append((sub_start, cut))
                    sub_start = cut
                    # 重新统计 sub_chars
                    sub_chars = 0
                    for ll in range(sub_start, j + 1):
                        sub_chars += len(lines[ll]) + 1
                else:
                    sub_chars += line_chars
            if sub_start < end:
                chunks_raw.append((sub_start, end))

    # 3. 合并过小的 chunk
    merged: list[tuple[int, int]] = []
    i = 0
    while i < len(chunks_raw):
        start, end = chunks_raw[i]
        chunk_text_val = "\n".join(lines[start:end])
        if len(chunk_text_val) < min_chunk_chars and i + 1 < len(chunks_raw):
            _, next_end = chunks_raw[i + 1]
            end = next_end
            i += 1
        merged.append((start, end))
        i += 1

    # 4. 构建带 overlap 的 chunk
    chunks: list[dict] = []
    for idx, (start, end) in enumerate(merged):
        base_text = "\n".join(lines[start:end])

        # 从下一个 chunk 取前 overlap_lines 行追加到末尾
        if idx + 1 < len(merged) and overlap_lines > 0:
            next_start, next_end = merged[idx + 1]
            overlap_end = min(next_start + overlap_lines, next_end)
            overlap_text = "\n".join(lines[next_start:overlap_end])
            chunk_text_val = base_text + "\n" + overlap_text if overlap_text else base_text
        else:
            chunk_text_val = base_text

        chunks.append({
            "id": idx,
            "text": chunk_text_val,
            "line_start": start + 1,   # 1-based
            "line_end": end,           # 1-based（实际截止行号，不含 overlap）
        })

    return chunks


# ── BM25 实现 ───────────────────────────────────────────

class BM25Index:
    """
    简化的 BM25 全文检索索引。

    不支持增量更新——每次从 chunk 列表构建新索引。
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.chunks: list[dict] = []
        self._doc_freqs: dict[str, int] = {}     # term → 包含该 term 的文档数
        self._doc_lengths: list[int] = []          # 每个文档的词数
        self._term_freqs: list[dict[str, int]] = []  # 每个文档的 term frequency
        self._avgdl: float = 0.0
        self._built = False

    def _tokenize(self, text: str) -> list[str]:
        """简单分词：提取字母数字序列，转小写，过滤单字符。"""
        tokens = re.findall(r'[a-zA-Z0-9]{2,}', text.lower())
        return tokens

    def build(self, chunks: list[dict]) -> None:
        """从 chunk 列表构建索引。"""
        self.chunks = chunks
        self._doc_lengths = []
        self._term_freqs = []
        self._doc_freqs = defaultdict(int)

        for chunk in chunks:
            tokens = self._tokenize(chunk["text"])
            tf: dict[str, int] = defaultdict(int)
            for t in tokens:
                tf[t] += 1
            self._term_freqs.append(dict(tf))
            self._doc_lengths.append(len(tokens))
            for term in tf:
                self._doc_freqs[term] += 1

        n_docs = len(chunks)
        self._avgdl = sum(self._doc_lengths) / n_docs if n_docs else 1.0
        self._built = True

    def _idf(self, term: str) -> float:
        """计算 IDF。"""
        n = len(self.chunks)
        df = self._doc_freqs.get(term, 0)
        return math.log((n - df + 0.5) / (df + 0.5) + 1.0)

    def search(self, query: str, top_k: int = 10) -> list[dict]:
        """
        BM25 检索，返回 Top-K 最相关 chunk。

        返回：[{"chunk_id": 0, "score": 12.34, "text": "...",
               "line_start": 1, "line_end": 10}, ...]
        """
        if not self._built:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        # 计算每个文档的 BM25 分数
        scores: list[tuple[int, float]] = []
        for doc_id in range(len(self.chunks)):
            score = 0.0
            doc_len = self._doc_lengths[doc_id]
            tf = self._term_freqs[doc_id]
            for term in query_tokens:
                if term not in tf:
                    continue
                idf = self._idf(term)
                f = tf[term]
                numerator = f * (self.k1 + 1.0)
                denominator = f + self.k1 * (1.0 - self.b + self.b * doc_len / self._avgdl)
                score += idf * numerator / denominator
            if score > 0:
                scores.append((doc_id, score))

        # 按分数排序
        scores.sort(key=lambda x: -x[1])
        top = scores[:top_k]

        results = []
        for doc_id, score in top:
            chunk = self.chunks[doc_id]
            results.append({
                "chunk_id": doc_id,
                "score": round(score, 2),
                "text": chunk["text"][:2000],  # 截断过长文本
                "line_start": chunk["line_start"],
                "line_end": chunk["line_end"],
            })

        return results
