"""Analyze CL-bench-Life dev set: token counts, turn stats, rubric stats."""
import json
import tiktoken
import statistics
from collections import Counter

enc = tiktoken.get_encoding('cl100k_base')

total_tokens = []
per_sample_info = []

with open('实训题目/CL-bench-Life-dev.jsonl', 'r') as f:
    for i, line in enumerate(f):
        item = json.loads(line)
        msgs = item['messages']
        token_count = sum(len(enc.encode(m['content'])) for m in msgs)
        total_tokens.append(token_count)

        num_turns = sum(1 for m in msgs if m['role'] == 'user')
        num_rubrics = len(item.get('rubrics', []))

        per_sample_info.append({
            'idx': i, 'tokens': token_count, 'num_msgs': len(msgs),
            'num_turns': num_turns, 'num_rubrics': num_rubrics,
            'cat': item.get('metadata', {}).get('context_category', 'unknown'),
            'subcat': item.get('metadata', {}).get('context_subcategory', 'unknown'),
        })

# ── Overall token stats ──
print('=' * 60)
print('Dev Set Token 统计 (tiktoken cl100k_base)')
print('=' * 60)
print(f'  总题数: {len(total_tokens)}')
print(f'  平均 tokens/题: {statistics.mean(total_tokens):.0f}')
print(f'  中位数 tokens/题: {statistics.median(total_tokens):.0f}')
print(f'  最小 tokens/题: {min(total_tokens)}')
print(f'  最大 tokens/题: {max(total_tokens)}')
print(f'  标准差: {statistics.stdev(total_tokens):.0f}')

# ── Token distribution ──
buckets = {10: 0, 15: 0, 20: 0, 30: 0, 50: 0, 100: 0, 150: 0, 200: 0, 256: 0}
for t in total_tokens:
    for b in sorted(buckets.keys()):
        if t <= b * 1000:
            buckets[b] += 1
            break
    else:
        buckets[256] += 1

print()
print('Token 分布 (千tokens)')
print('-' * 40)
for b in sorted(buckets.keys()):
    bar = '█' * (buckets[b] // 5)
    print(f'  ≤{b:>3}k: {buckets[b]:>3} 题  {bar}')

# ── Over 256K ──
over_256k = [info for info in per_sample_info if info['tokens'] > 256000]
print()
print(f'超过 256K 的题目: {len(over_256k)} 题')
if over_256k:
    print('-' * 60)
    for info in sorted(over_256k, key=lambda x: -x['tokens']):
        print(f'  [{info["idx"]}] {info["tokens"]} tok | {info["num_turns"]} turns | {info["subcat"]}')

# ── Multi-turn stats ──
num_turns_list = [info['num_turns'] for info in per_sample_info]
print()
print('多轮对话统计')
print('-' * 40)
print(f'  平均 turns/题: {statistics.mean(num_turns_list):.1f}')
print(f'  中位数 turns/题: {statistics.median(num_turns_list):.0f}')
print(f'  最大 turns/题: {max(num_turns_list)}')
turn_dist = Counter(num_turns_list)
for turns, cnt in sorted(turn_dist.items()):
    print(f'  {turns} turns: {cnt} 题')

# ── Rubric stats ──
rubrics_list = [info['num_rubrics'] for info in per_sample_info]
print()
print('Rubrics 统计')
print('-' * 40)
print(f'  平均 rubrics/题: {statistics.mean(rubrics_list):.1f}')
print(f'  中位数 rubrics/题: {statistics.median(rubrics_list):.0f}')
print(f'  最大 rubrics/题: {max(rubrics_list)}')
print(f'  总 rubrics 数: {sum(rubrics_list)}')

# ── Per-category token stats ──
print()
print('各类别 Token 统计')
print('-' * 60)
cats = ['Behavioral Records & Activity Trails', 'Communication & Social Interactions', 'Fragmented Information & Revisions']
for cat in cats:
    ct = [info['tokens'] for info in per_sample_info if info['cat'] == cat]
    over = sum(1 for t in ct if t > 256000)
    print(f'  {cat}:')
    print(f'    avg={statistics.mean(ct):.0f}  median={statistics.median(ct):.0f}  max={max(ct)}  >256k={over}')

# ── Per-subcategory token stats ──
print()
print('各子类 Token 统计 (平均)')
print('-' * 60)
subcats = sorted(set((info['cat'], info['subcat']) for info in per_sample_info))
for cat, subcat in subcats:
    ct = [info['tokens'] for info in per_sample_info if info['cat'] == cat and info['subcat'] == subcat]
    over = sum(1 for t in ct if t > 256000)
    print(f'  [{cat[:20]}] {subcat}: avg={statistics.mean(ct):.0f}, max={max(ct)}, >256k={over}')

# ── Last-user-message token stats (this is what goes in as the "prompt") ──
print()
print('最后一轮 User 消息 Token 统计')
print('-' * 60)
last_user_tokens = []
with open('实训题目/CL-bench-Life-dev.jsonl', 'r') as f:
    for line in f:
        item = json.loads(line)
        msgs = item['messages']
        # Find last user message
        for m in reversed(msgs):
            if m['role'] == 'user':
                last_user_tokens.append(len(enc.encode(m['content'])))
                break
print(f'  平均: {statistics.mean(last_user_tokens):.0f}')
print(f'  中位数: {statistics.median(last_user_tokens):.0f}')
print(f'  最小: {min(last_user_tokens)}')
print(f'  最大: {max(last_user_tokens)}')
