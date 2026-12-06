"""SQLite-backed memory store with dedup, slot-based supersession and decayed retrieval."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer

from memory.extract import Candidate

SCHEMA = """
CREATE TABLE IF NOT EXISTS memories (
    id TEXT PRIMARY KEY,
    user_id TEXT NOT NULL,
    text TEXT NOT NULL,
    category TEXT NOT NULL,
    importance INTEGER NOT NULL,
    slot TEXT,
    embedding TEXT NOT NULL,
    created_at REAL NOT NULL,
    last_accessed REAL NOT NULL,
    access_count INTEGER NOT NULL DEFAULT 0,
    superseded_by TEXT
);
CREATE INDEX IF NOT EXISTS idx_user_active ON memories(user_id, superseded_by);
"""
DAY = 86_400.0


@dataclass
class Memory:
    id: str
    user_id: str
    text: str
    category: str
    importance: int
    slot: str | None
    created_at: float
    last_accessed: float
    access_count: int
    superseded_by: str | None


@dataclass
class Scored:
    memory: Memory
    score: float
    relevance: float
    recency: float


class MemoryStore:
    def __init__(
        self,
        path: str = ":memory:",
        dup_threshold: float = 0.8,
        half_life_days: float = 30.0,
        weights: tuple[float, float, float] = (0.6, 0.2, 0.2),  # relevance, recency, importance
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA)
        self._lock = threading.Lock()
        self._vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=2**15, alternate_sign=False)
        self.dup_threshold = dup_threshold
        self.half_life_days = half_life_days
        self.weights = weights
        self.clock = clock

    # ------------------------------------------------------------------ helpers
    def _embed(self, text: str) -> np.ndarray:
        v = self._vec.transform([text.lower()]).toarray()[0]
        n = np.linalg.norm(v)
        return v / n if n else v

    def _rows(self, sql: str, args: tuple) -> list[tuple[Memory, np.ndarray]]:
        out = []
        for r in self._conn.execute(sql, args).fetchall():
            d = dict(r)
            emb = d.pop("embedding")
            out.append((Memory(**d), _unpack(emb, self._vec.n_features)))
        return out

    def _active(self, user_id: str) -> list[tuple[Memory, np.ndarray]]:
        return self._rows("SELECT * FROM memories WHERE user_id=? AND superseded_by IS NULL", (user_id,))

    # ------------------------------------------------------------------ writes
    def add(self, user_id: str, c: Candidate) -> dict:
        """Returns {"action": ADD | REINFORCE | SUPERSEDE, "id": ..., "replaced": [...]}."""
        now = self.clock()
        emb = self._embed(c.text)
        with self._lock:
            active = self._active(user_id)
            best = max(((m, float(e @ emb)) for m, e in active), key=lambda x: x[1], default=(None, 0.0))
            if best[0] is not None and best[1] >= self.dup_threshold:
                m = best[0]
                self._conn.execute(
                    "UPDATE memories SET access_count=access_count+1, last_accessed=?, importance=MAX(importance, ?) WHERE id=?",
                    (now, c.importance, m.id),
                )
                self._conn.commit()
                return {"action": "REINFORCE", "id": m.id, "similarity": round(best[1], 3)}

            new_id = uuid.uuid4().hex[:12]
            replaced = [m.id for m, _ in active if c.slot and m.slot == c.slot]
            self._conn.execute(
                "INSERT INTO memories VALUES (?,?,?,?,?,?,?,?,?,0,NULL)",
                (new_id, user_id, c.text, c.category, c.importance, c.slot, _pack(emb), now, now),
            )
            for old in replaced:
                self._conn.execute("UPDATE memories SET superseded_by=? WHERE id=?", (new_id, old))
            self._conn.commit()
            return {"action": "SUPERSEDE" if replaced else "ADD", "id": new_id, "replaced": replaced}

    def forget(self, user_id: str, memory_id: str | None = None) -> int:
        """Delete one memory, or everything for a user (right to be forgotten)."""
        with self._lock:
            if memory_id:
                cur = self._conn.execute("DELETE FROM memories WHERE user_id=? AND id=?", (user_id, memory_id))
            else:
                cur = self._conn.execute("DELETE FROM memories WHERE user_id=?", (user_id,))
            self._conn.commit()
            return cur.rowcount

    # ------------------------------------------------------------------ reads
    def list(self, user_id: str, include_superseded: bool = False) -> list[Memory]:
        sql = "SELECT * FROM memories WHERE user_id=?" + ("" if include_superseded else " AND superseded_by IS NULL")
        return [m for m, _ in self._rows(sql + " ORDER BY created_at, rowid", (user_id,))]

    def search(self, user_id: str, query: str, k: int = 5, min_relevance: float = 0.05, touch: bool = True) -> list[Scored]:
        now = self.clock()
        q = self._embed(query)
        w_rel, w_rec, w_imp = self.weights
        scored = []
        for m, e in self._active(user_id):
            rel = float(e @ q)
            if rel < min_relevance:
                continue
            age_days = max(0.0, (now - m.last_accessed) / DAY)
            rec = 0.5 ** (age_days / self.half_life_days)
            score = w_rel * rel + w_rec * rec + w_imp * (m.importance / 5)
            scored.append(Scored(m, round(score, 4), round(rel, 4), round(rec, 4)))
        scored.sort(key=lambda s: s.score, reverse=True)
        top = scored[:k]
        if touch and top:
            with self._lock:
                self._conn.executemany(
                    "UPDATE memories SET last_accessed=?, access_count=access_count+1 WHERE id=?",
                    [(now, s.memory.id) for s in top],
                )
                self._conn.commit()
        return top


def _pack(v: np.ndarray) -> str:
    idx = np.nonzero(v)[0]
    return json.dumps({"i": idx.tolist(), "v": np.round(v[idx], 6).tolist()})


def _unpack(s: str, dim: int) -> np.ndarray:
    d = json.loads(s)
    v = np.zeros(dim)
    v[d["i"]] = d["v"]
    return v
