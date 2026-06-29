# CL-bench Life: Agent Harness Optimization

Systematic optimization of an LLM agent harness for long-context understanding tasks on the CL-bench Life benchmark, under a fixed base model constraint (Nex-N2-Pro).

## Overview

CL-bench Life is a long-context understanding benchmark with 405 questions (5,348 rubrics) spanning 9 real-life context categories — chat logs, game logs (JSON/PGN/tables), transaction records, emails, and health tracking data. Contexts range from 5K to 280K tokens (average 19K), with 60% of questions requiring multi-turn reasoning.

This project optimizes the agent harness (system prompt, tools, middleware) to improve evaluation pass rates **without changing the base model**. The work focuses on the Game Logs subcategory (45 questions), with generalization testing on Group Conversations (5 questions).

**Key results on 34 Game Logs questions:**
- Omission-type failure proportion reduced from 75% → 39% (−48%)
- Rubric-level pass rate: 78%
- Zero context overflow, zero iteration exhaustion across all runs

## Architecture

```
Agent.run_async()
    │
    ├─ ContextStoreMiddleware (before_agent)
    │   · Concatenates messages → full context text
    │   · Chunks text + builds BM25 index
    │   · Injects into GlobalStorage for transparent tool access
    │
    ├─ Reasoning Loop ──┐
    │   Tools:           │  DiagMiddleware (before_model)
    │   · SearchContext  │   · Token consumption snapshots
    │   · Calculator     │   · Role sequence logging
    │   · AggregateStats │
    │   · CountItems     │
    │   · ExtractQuotes  │
    │   · VerifyClaim    │
    │   ─────────────────┘
    │
    └─ OutputValidatorMiddleware (after_agent)
        · Appends validation hints (number source, format)
```

### 6 Agent Tools — Mapped to 5 Failure Modes

| Tool | Failure Mode | Key Capability |
|------|:---:|------|
| SearchContext | Location | BM25 semantic retrieval, Top-K chunk ranking |
| ExtractQuotes | Extraction | Precise citation from BM25-matched chunks |
| CountItems | Extraction | Full-text regex counting with dedup |
| Calculator | Calculation | AST safe-eval, operator whitelist, injection-proof |
| VerifyClaim | Omission | Keyword coverage check against BM25 chunks |
| AggregateStats | Calculation + Extraction | JSON/table/key-value parsing + group aggregation |

### 3-Layer Middleware Pipeline

| Middleware | Hook | Purpose |
|------|------|------|
| ContextStoreMiddleware | before_agent | Build BM25 index, inject into GlobalStorage; auto-compress super-long contexts (>400K chars) |
| DiagMiddleware | before_model | Per-call token snapshots, role sequence logging |
| OutputValidatorMiddleware | after_tool + after_agent | Calculator result tracking, numeric validation, format checks |

## Iteration History

The harness evolved through multiple diagnostic-repair-validate cycles:

| # | Problem Found | Diagnostic Evidence | Change | Effect |
|:--:|------|------|------|:--:|
| 1 | Tools required `text` parameter; context too large for function call args | ID 5 SearchContext parameter overflow | ContextStoreMiddleware: inject context into GlobalStorage before agent starts | ID 0: +1 rubric |
| 2 | Model repeatedly switched regex keywords → "fishing loop"; messages inflated from 6→28, 25 iterations exhausted, 0/11 | ID 55 DiagMiddleware log: keyword drift "Athene Ascent Pro" → "Athene features" → "accumulation value" | BM25 full-text index replacing regex grep; smart chunker with overlap | ID 55: 0→9/11 (+9) |
| 3 | 130 Calculator calls exhausted 50 iterations | ID 30 Call#4: 14 consecutive Calculators; 0/16 rubrics | AggregateStats tool: JSON/table/key-value parsing + group aggregation | ID 30: 0→15/16 (+15) |
| 4 | Model ignored AggregateStats, still looped Calculator | ID 25: 0 AggregateStats calls, 4-group hourly means all wrong | System prompt enforced "NEVER call Calculator in a loop" | Zero iteration exhaustion across 34 questions |
| 5 | Model silently relaxed search criteria when no data matched | ID 44: relaxed "NordicGM01 vs 1.e4" to all openings | CANNOT-ANSWER principle in system prompt | ID 44: 11/12→12/12 |
| 6 | Ratio direction ambiguity, Game ID vs Game Number | ID 22: 8/15→8/15; ID 43: 10/12→7/12 | IDENTIFIER + FORMAT_CHECK rules | **Reverted** — no improvement, ID 43 regressed |
| 7 | Test[7] 352K tokens exceeded API 262K limit | API 400 error | BM25 context compression: Top-40 chunks via question retrieval | Compression successful but XML format broke AggregateStats downstream |

## Project Structure

```
clbench-harness/
├── config/
│   ├── clbench_agent.yaml       # Agent harness config (tools + middleware)
│   └── clbench_baseline.yaml    # Baseline config (no tools, for A/B)
├── harness/
│   ├── middleware/
│   │   ├── bm25_index.py        # Pure Python BM25 engine + smart chunker
│   │   ├── context_store.py     # ContextStoreMiddleware
│   │   ├── diag.py              # DiagMiddleware (token/role logging)
│   │   └── output_validator.py  # OutputValidatorMiddleware
│   └── tools/
│       ├── clbench_tools.py     # Tool implementations
│       ├── Calculator.yaml      # Tool schema definitions
│       ├── SearchContext.yaml
│       ├── ExtractQuotes.yaml
│       ├── CountItems.yaml
│       ├── VerifyClaim.yaml
│       └── AggregateStats.yaml
├── scripts/
│   ├── convert.py               # Data conversion utilities
│   ├── judge.py                 # Custom judge with rubric-level failure classification
│   ├── dev_eval.py             # Dev set evaluation runner
│   ├── run_test.py             # Test set evaluation runner
│   ├── check_test.py           # Test set validation
│   └── relevance_check.py      # BM25 relevance validation
├── run_baseline.py              # Baseline runner (OpenAI-compatible client)
├── eval_official.py             # Official judge API evaluation
├── analyze_data.py              # Dataset statistics and analysis
├── smoke_test.py                # Quick API connectivity test
├── requirements.txt
└── README.md
```

## Setup

```bash
# 1. Clone and install dependencies
git clone https://github.com/wyren726/clbench-harness.git
cd clbench-harness
pip install -r requirements.txt

# 2. Set API credentials (required)
export CLBENCH_API_KEY="your-api-key"
export CLBENCH_BASE_URL="https://northgate.xiaobei.top/v1"  # optional

# 3. Place benchmark data
# Download CL-bench-Life-dev.jsonl and CL-bench-Life-test.jsonl
# into a `实训题目/` directory at the project root.

# 4. Quick smoke test
python smoke_test.py
```

## Key Technical Details

### BM25 Search Engine
- Zero-dependency pure Python implementation
- Smart chunker: paragraph boundary detection → sentence alignment → sliding overlap (3-line)
- Replaces naive regex grep that caused model "fishing loops"
- Reduces search tool calls from 5–6 to 1–2 per question

### AggregateStats
- Auto-detects JSON arrays, Markdown tables, and key-value blocks
- Three-tier fallback parsing strategy
- Compresses 130 independent Calculator calls into a single batch operation
- Eliminated "iteration exhaustion" failure mode on computation-heavy questions

### ContextStoreMiddleware
- Before-agent hook: builds BM25 index and injects into GlobalStorage
- Tools access context transparently — model never sees raw index
- Auto-compresses super-long contexts (>400K chars) via BM25 Top-40 retrieval

### DiagMiddleware
- Per-call token snapshots and role sequence logging
- Enabled discovery of the "fishing loop" anti-pattern (ID 55: 6→28 messages)
- Revealed AggregateStats under-utilization (ID 25: 0 calls, all manual)
- Identified tool interference on simple reasoning tasks (ID 289 regression)

## Known Limitations

- **Format coverage**: AggregateStats parser supports JSON, Markdown tables, and key-value blocks, but not XML or nested Slack JSON schemas
- **BM25 parameters**: k1=1.5, b=0.75 (classic defaults) — no systematic grid search was performed
- **No dense retrieval baseline**: BM25 was chosen for zero-dependency and low-latency; no comparison against embedding-based retrieval (FAISS + text-embedding-3-small)
- **Batch evaluation**: 34-question full experiment was run in 3–4 batches due to API concurrency limits; cross-batch variance was not analyzed
- **Judge calibration**: Self-built judge (DeepSeek-V4) showed ~6pp upward bias compared to official judge (GPT-5.1)
- **Group Conversations generalization**: Tool chain designed for computation-heavy Game Logs showed negative transfer on extraction-heavy chat tasks (ID 289: 25→20)

## License

MIT
