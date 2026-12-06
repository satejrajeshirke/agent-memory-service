"""Turn conversation turns into candidate memories.

LLMExtractor uses structured output. RuleExtractor is an offline extractor for common
first-person statements, used in tests and when no model is configured.
Each candidate can carry a `slot` (e.g. "location"): a newer memory in the same slot
supersedes the older one instead of piling up contradictions.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

Category = Literal["identity", "preference", "fact", "goal", "constraint"]


class Candidate(BaseModel):
    text: str = Field(description="Self-contained memory in third person, e.g. 'User is vegetarian'")
    category: Category
    importance: int = Field(ge=1, le=5, description="5 = critical (allergies, hard constraints)")
    slot: str | None = Field(default=None, description="Single-valued attribute this sets, e.g. location, employer, name")


class Candidates(BaseModel):
    memories: list[Candidate] = Field(default_factory=list)


class Extractor(Protocol):
    def extract(self, user_text: str) -> list[Candidate]: ...


PROMPT = """Extract durable facts about the USER worth remembering across conversations:
identity, preferences, goals, constraints (allergies, budgets, deadlines) and stable facts.
Ignore small talk and one-off requests. Write each memory as a self-contained sentence about
'User'. Set `slot` for single-valued attributes (name, location, employer, role, diet)."""


class LLMExtractor:
    def __init__(self, llm: Any) -> None:
        self._llm = llm.with_structured_output(Candidates)

    def extract(self, user_text: str) -> list[Candidate]:
        return self._llm.invoke([SystemMessage(PROMPT), HumanMessage(user_text)]).memories


_V = r"([^.,;!?]+?)"
_END = r"(?=$|[.,;!?]|\s+(?:and|but|so)\s)"
RULES: list[tuple[re.Pattern[str], str, Category, int, str | None]] = [
    (re.compile(rf"\bmy name is {_V}{_END}", re.I), "User's name is {0}", "identity", 4, "name"),
    (re.compile(rf"\bi (?:live|am based|moved) (?:in|to) {_V}{_END}", re.I), "User lives in {0}", "identity", 3, "location"),
    (re.compile(rf"\bi work (?:at|for) {_V}{_END}", re.I), "User works at {0}", "identity", 3, "employer"),
    (re.compile(rf"\bi(?:'m| am) (?:a|an) {_V} (?:at|by profession){_END}", re.I), "User is a {0}", "identity", 3, "role"),
    (re.compile(rf"\bi(?:'m| am) allergic to {_V}{_END}", re.I), "User is allergic to {0}", "constraint", 5, None),
    (re.compile(rf"\bi(?:'m| am) (vegetarian|vegan|pescatarian){_END}", re.I), "User is {0}", "constraint", 4, "diet"),
    (re.compile(rf"\bi (?:really )?(?:like|love|enjoy) {_V}{_END}", re.I), "User likes {0}", "preference", 2, None),
    (re.compile(rf"\bi (?:prefer) {_V}{_END}", re.I), "User prefers {0}", "preference", 3, None),
    (re.compile(rf"\bi (?:hate|dislike|don't like) {_V}{_END}", re.I), "User dislikes {0}", "preference", 2, None),
    (re.compile(rf"\bmy goal is to {_V}{_END}|\bi want to {_V}{_END}", re.I), "User wants to {0}", "goal", 3, None),
]


class RuleExtractor:
    def extract(self, user_text: str) -> list[Candidate]:
        out: list[Candidate] = []
        for pattern, template, category, importance, slot in RULES:
            for m in pattern.finditer(user_text):
                value = next(g for g in m.groups() if g).strip()
                out.append(Candidate(text=template.format(value), category=category, importance=importance, slot=slot))
        return out
