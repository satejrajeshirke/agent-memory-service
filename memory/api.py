"""FastAPI service: extract memories from chats, search them, list history, forget."""

from __future__ import annotations

import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from memory.extract import Candidate, LLMExtractor, RuleExtractor
from memory.store import MemoryStore

app = FastAPI(title="Agent Memory Service", version="1.0.0")


def _extractor():
    model = os.getenv("LLM_MODEL", "")
    if not model:
        return RuleExtractor()
    from langchain.chat_models import init_chat_model

    return LLMExtractor(init_chat_model(model, temperature=0))


app.state.store = MemoryStore(os.getenv("MEMORY_DB", "memories.db"))
app.state.extractor = _extractor()


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str


class ObserveIn(BaseModel):
    user_id: str = Field(min_length=1, max_length=128)
    messages: list[Turn] = Field(min_length=1)


class SearchIn(BaseModel):
    user_id: str
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)


@app.post("/memories/observe")
def observe(body: ObserveIn) -> dict:
    """Extract memories from the user's turns (assistant turns are never treated as facts about the user)."""
    user_text = "\n".join(m.content for m in body.messages if m.role == "user")
    actions = [app.state.store.add(body.user_id, c) | {"text": c.text} for c in app.state.extractor.extract(user_text)]
    return {"actions": actions}


@app.post("/memories", status_code=201)
def add(user_id: str, memory: Candidate) -> dict:
    return app.state.store.add(user_id, memory)


@app.post("/memories/search")
def search(body: SearchIn) -> list[dict]:
    return [
        {"id": s.memory.id, "text": s.memory.text, "category": s.memory.category,
         "score": s.score, "relevance": s.relevance, "recency": s.recency}
        for s in app.state.store.search(body.user_id, body.query, body.k)
    ]


@app.get("/memories/{user_id}")
def list_memories(user_id: str, history: bool = False) -> list[dict]:
    return [m.__dict__ for m in app.state.store.list(user_id, include_superseded=history)]


@app.get("/memories/{user_id}/context")
def context(user_id: str, query: str, k: int = 5) -> dict:
    """Ready-to-inject system-prompt block for an agent."""
    hits = app.state.store.search(user_id, query, k)
    lines = "\n".join(f"- {s.memory.text}" for s in hits)
    return {"context": f"Known facts about the user:\n{lines}" if hits else ""}


@app.delete("/memories/{user_id}")
def forget(user_id: str, memory_id: str | None = None) -> dict:
    n = app.state.store.forget(user_id, memory_id)
    if memory_id and n == 0:
        raise HTTPException(404, "Memory not found")
    return {"deleted": n}
