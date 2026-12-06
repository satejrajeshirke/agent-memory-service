# Agent Memory Service

![CI](https://github.com/satejrajeshirke/agent-memory-service/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

**Long-term memory for AI agents.** LLMs forget everything between sessions. This service watches conversations, **extracts durable facts about the user**, keeps them consistent as they change, and returns the most useful ones to inject into the next prompt. It is a self-hosted take on the memory layer popularised by Mem0 and agent frameworks.

```
chat turns ─► extractor ─► candidate memories ─┬─ similar to an existing one?   ─► REINFORCE (no duplicate)
              (LLM structured output             ├─ same slot (location, employer)? ─► SUPERSEDE (old one kept as history)
               or offline rules)                 └─ otherwise                    ─► ADD
query ─► score = 0.6·relevance + 0.2·recency(half-life 30d) + 0.2·importance ─► top-k ─► prompt context block
```

## Features

- **Extraction from user turns only.** Assistant messages are never stored as facts about the user. The LLM extractor returns typed memories (`identity`, `preference`, `fact`, `goal`, `constraint`) with an importance score from 1 to 5. An offline rule extractor handles common statements ("my name is…", "I moved to…", "I'm allergic to…").
- **No duplicates.** A near-identical memory reinforces the existing one (raising its access count and importance) instead of adding a copy.
- **Contradictions resolved by slots.** "I moved to Mumbai" supersedes "User lives in Pune". The old memory is kept with a `superseded_by` link, so history can be audited.
- **Retrieval ranked by relevance, recency and importance.** Recency decays with a configurable half-life and is refreshed whenever a memory is used, so frequently used memories stay current and stale ones fade.
- **Per-user isolation and the right to be forgotten:** `DELETE /memories/{user}` removes all of a user's memories.
- **SQLite persistence** (stdlib, no server), with sparse embeddings stored compactly.
- **`/context` endpoint** returns a ready-to-paste "Known facts about the user" block for your agent's system prompt.

## Quick start

```bash
pip install -r requirements.txt
export LLM_MODEL=groq:llama-3.3-70b-versatile   # optional; unset = rule-based extraction
uvicorn memory.api:app --reload
```

```bash
curl -X POST localhost:8000/memories/observe -H "Content-Type: application/json" -d '{
  "user_id": "u1",
  "messages": [{"role": "user", "content": "I live in Pune. I am vegetarian and I am allergic to peanuts."}]}'

curl "localhost:8000/memories/u1/context?query=suggest+a+restaurant"
# {"context": "Known facts about the user:\n- User is allergic to peanuts\n- User is vegetarian\n- User lives in Pune"}
```
*(Illustrative. The order depends on the scoring.)*

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/memories/observe` | Extract and store memories from chat turns. Returns ADD, REINFORCE or SUPERSEDE for each. |
| `POST` | `/memories?user_id=` | Add one memory directly |
| `POST` | `/memories/search` | Ranked memories with relevance and recency breakdown |
| `GET` | `/memories/{user_id}/context?query=` | Prompt-ready context block |
| `GET` | `/memories/{user_id}?history=true` | All memories, including superseded ones |
| `DELETE` | `/memories/{user_id}[?memory_id=]` | Forget one memory or all of them |

## Tests

`pytest -q` runs 14 offline tests with an injectable clock: rule and LLM extraction, reinforcement instead of duplication, slot supersession and history, user isolation, forgetting, relevance ranking, **exact half-life decay maths** (90 days = 3 half-lives = 0.125), recency refresh on use, persistence across restarts, and the API flows.

## License

MIT
