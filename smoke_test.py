"""Quick smoke test: verify NexAU Agent API works with our config and API."""
import asyncio
import json
from pathlib import Path

from nexau.archs.main_sub.agent import Agent
from nexau.archs.main_sub.config.config import AgentConfig

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "config" / "clbench_agent.yaml"
DEV_PATH = PROJECT_ROOT / "实训题目" / "CL-bench-Life-dev.jsonl"


async def main():
    # 1. Load config
    print("1. Loading config from:", CONFIG_PATH)
    config = AgentConfig.from_yaml(CONFIG_PATH)
    print(f"   Agent name: {config.name}")
    print(f"   Model: {config.llm_config.model}")
    print(f"   Base URL: {config.llm_config.base_url}")

    # 2. Load first question
    with open(DEV_PATH, "r") as f:
        item = json.loads(f.readline())

    messages = item["messages"]
    print(f"\n2. First question: {len(messages)} messages")
    for i, m in enumerate(messages):
        preview = m["content"][:80].replace("\n", " ")
        print(f"   [{i}] {m['role']}: {preview}...")

    # 3. Split into history + prompt
    last_user_idx = None
    for i in range(len(messages) - 1, -1, -1):
        if messages[i]["role"] == "user":
            last_user_idx = i
            break
    history = messages[:last_user_idx]
    current_prompt = messages[last_user_idx]["content"]
    print(f"\n3. Split: {len(history)} history msgs, prompt length={len(current_prompt)}")
    print(f"   Prompt preview: {current_prompt[:200]}...")

    # 4. Run agent (must use Agent.create() in async context)
    print("\n4. Running agent...")
    agent = await Agent.create(config=config)
    response = await agent.run_async(
        message=current_prompt,
        history=history,
    )
    if isinstance(response, tuple):
        response_text = response[0]
    else:
        response_text = response

    print(f"\n5. Response ({len(response_text)} chars):")
    print(response_text[:500])
    
    # Show rubrics
    rubrics = item.get("rubrics", [])
    print(f"\n6. Rubrics ({len(rubrics)} total, showing first 3):")
    for r in rubrics[:3]:
        print(f"   - {r[:150]}")

    print("\n✅ Smoke test passed!")


if __name__ == "__main__":
    asyncio.run(main())
