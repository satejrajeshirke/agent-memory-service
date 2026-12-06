import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

from memory.extract import Candidate, Candidates, LLMExtractor, RuleExtractor
from memory.store import DAY, MemoryStore


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(clock):
    return MemoryStore(clock=clock)


def C(text, slot=None, importance=3, category="fact"):
    return Candidate(text=text, category=category, importance=importance, slot=slot)


# ------------------------------------------------------------------ extraction
def test_rule_extractor_finds_typed_memories():
    out = RuleExtractor().extract(
        "Hi, my name is Priya and I live in Pune. I'm allergic to peanuts. I really like Python but I hate Java."
    )
    texts = {c.text: c for c in out}
    assert texts["User's name is Priya"].slot == "name"
    assert texts["User lives in Pune"].slot == "location"
    assert texts["User is allergic to peanuts"].importance == 5
    assert "User likes Python" in texts and "User dislikes Java" in texts


def test_rule_extractor_ignores_small_talk():
    assert RuleExtractor().extract("What's the weather like today? Thanks!") == []


def test_llm_extractor_uses_structured_output():
    fake = type("F", (), {"with_structured_output": lambda self, s: RunnableLambda(
        lambda m: Candidates(memories=[C("User is learning LangGraph", category="goal")]))})()
    assert LLMExtractor(fake).extract("I'm learning LangGraph")[0].category == "goal"


# ------------------------------------------------------------------ store writes
def test_add_then_duplicate_is_reinforced(store):
    a = store.add("u1", C("User likes Python programming"))
    b = store.add("u1", C("User likes python programming!", importance=4))
    assert a["action"] == "ADD" and b["action"] == "REINFORCE" and b["id"] == a["id"]
    [m] = store.list("u1")
    assert m.importance == 4 and m.access_count == 1


def test_slot_supersedes_old_value_and_keeps_history(store):
    old = store.add("u1", C("User lives in Pune", slot="location"))
    new = store.add("u1", C("User lives in Bengaluru", slot="location"))
    assert new["action"] == "SUPERSEDE" and new["replaced"] == [old["id"]]
    assert [m.text for m in store.list("u1")] == ["User lives in Bengaluru"]
    history = store.list("u1", include_superseded=True)
    assert history[0].superseded_by == new["id"]


def test_users_are_isolated(store):
    store.add("alice", C("User is vegetarian", slot="diet"))
    assert store.search("bob", "vegetarian") == []
    assert store.list("bob") == []


def test_forget_one_and_all(store):
    a = store.add("u1", C("User likes tea"))
    store.add("u1", C("User works at Acme", slot="employer"))
    assert store.forget("u1", a["id"]) == 1
    assert store.forget("u1") == 1 and store.list("u1") == []


# ------------------------------------------------------------------ retrieval
def test_search_ranks_relevant_first(store):
    store.add("u1", C("User is allergic to peanuts", importance=5))
    store.add("u1", C("User likes cricket"))
    store.add("u1", C("User works at Acme Corp", slot="employer"))
    hits = store.search("u1", "any food allergies like peanuts?")
    assert hits[0].memory.text == "User is allergic to peanuts"


def test_recency_decay_and_importance_break_ties(store, clock):
    store.add("u1", C("User likes jazz music", importance=2))
    clock.t += 90 * DAY
    store.add("u1", C("User likes rock music", importance=2))
    hits = store.search("u1", "music", touch=False)
    assert hits[0].memory.text == "User likes rock music"
    assert hits[0].recency == 1.0 and hits[1].recency == pytest.approx(0.125)  # 3 half-lives


def test_search_touch_refreshes_recency(store, clock):
    store.add("u1", C("User likes chess"))
    clock.t += 60 * DAY
    store.search("u1", "chess")
    assert store.search("u1", "chess", touch=False)[0].recency == 1.0


def test_persistence(tmp_path, clock):
    db = str(tmp_path / "m.db")
    MemoryStore(db, clock=clock).add("u1", C("User prefers dark mode"))
    assert MemoryStore(db, clock=clock).list("u1")[0].text == "User prefers dark mode"


# ------------------------------------------------------------------ API
@pytest.fixture
def client(clock):
    from memory.api import app

    app.state.store = MemoryStore(clock=clock)
    app.state.extractor = RuleExtractor()
    return TestClient(app)


def test_api_observe_search_context(client):
    r = client.post("/memories/observe", json={"user_id": "u1", "messages": [
        {"role": "user", "content": "I live in Pune. I'm vegetarian."},
        {"role": "assistant", "content": "I live in the cloud and I like pizza."},
    ]}).json()
    assert {a["text"] for a in r["actions"]} == {"User lives in Pune", "User is vegetarian"}
    ctx = client.get("/memories/u1/context", params={"query": "suggest a vegetarian dinner place"}).json()["context"]
    assert ctx.startswith("Known facts about the user:") and "User is vegetarian" in ctx


def test_api_update_flow_and_history(client):
    for city in ("Pune", "Mumbai"):
        client.post("/memories/observe", json={"user_id": "u1", "messages": [{"role": "user", "content": f"I moved to {city}."}]})
    assert [m["text"] for m in client.get("/memories/u1").json()] == ["User lives in Mumbai"]
    assert len(client.get("/memories/u1", params={"history": True}).json()) == 2


def test_api_forget_missing_returns_404(client):
    assert client.delete("/memories/u1", params={"memory_id": "nope"}).status_code == 404
