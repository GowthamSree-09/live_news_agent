"""Search, chat tool, memory and chat endpoint tests. No real API or LLM is ever called."""

import pytest
from fastapi.testclient import TestClient

import config
import storage.database as database
from agents import chat_tools, memory
from agents.factory import make_agent
from api.main import app
from governance import quota as quota_module
from pipeline import chat
from schemas import ReviewResult, Verdict
from storage import vector_store
from storage.chunking import fixed_chunks, remove_tags, sentence_chunks

WORDS = ["flood", "barrier", "rocket", "engine"]


def fake_embed(texts: list[str]) -> list[list[float]]:
    """Count a few known words, so similar texts get similar vectors."""
    return [[float(text.lower().count(word)) for word in WORDS] + [0.01] for text in texts]


@pytest.fixture(autouse=True)
def test_storage(tmp_path, monkeypatch):
    """Empty database, empty ChromaDB folder, fake embeddings and no memory."""
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "test.db")
    monkeypatch.setattr(vector_store, "CHROMA_PATH", tmp_path / "chroma")
    monkeypatch.setattr(vector_store, "embed_texts", fake_embed)
    memory._histories.clear()


def save_two_stories() -> None:
    """One digest with a flood story and a rocket story."""
    run_id = database.start_run()
    stories = [
        {
            "rank": rank, "title": title, "publisher": "example.com",
            "url": f"https://example.com/{rank}", "published_at": "2026-01-15T06:00:00+00:00",
            "importance_score": 0.5, "editor_reason": "r", "brief": brief,
            "sources_json": "[]", "review_reason": "ok",
        }
        for rank, title, brief in [
            (1, "Flood barrier opens", "The town opened a flood barrier [S1]."),
            (2, "Rocket engine test", "A firm tested a rocket engine [S2]."),
        ]
    ]
    database.save_stories(run_id, stories)
    database.finish_run(run_id, "success")
    vector_store.sync_index(database.saved_stories())


def test_chunking():
    text = "a" * 500
    assert [len(chunk) for chunk in fixed_chunks(text)] == [250, 250, 100]
    assert fixed_chunks("short") == ["short"]
    assert sentence_chunks("One. Two.") == ["One.", "Two."]
    assert remove_tags("It opened [S1]. It works. [S2, S3]") == "It opened. It works."


def test_saved_search_uses_the_threshold_and_forgets_expired_stories():
    save_two_stories()
    tools = chat_tools.ChatTools()
    assert "flood barrier" in tools.search_saved_news("flood barrier")
    assert tools.search_saved_news("gold price") == chat_tools.NO_SAVED_NEWS
    assert [call.results for call in tools.calls] == [1, 0]
    database.delete_expired_stories(retention_days=-1)
    vector_store.sync_index(database.saved_stories())
    assert vector_store.get_collection(config.CHUNK_COLLECTION).count() == 0


def test_story_details_and_one_web_search(monkeypatch):
    save_two_stories()
    purposes: list[str] = []

    def fake_search(query: str, purpose: str) -> list[dict]:
        purposes.append(purpose)
        return [{"title": "Found", "url": "https://news.example.com/a", "content": "Facts."}]

    monkeypatch.setattr("agents.tools.tavily_search", fake_search)
    tools = chat_tools.ChatTools()
    assert "rocket engine" in tools.get_story_details(2)
    assert "no story 9" in tools.get_story_details(9)
    assert "Facts." in tools.search_web("q")
    assert "No web searches are left" in tools.search_web("q")
    assert purposes == ["chat"]


def test_only_the_question_agent_may_use_the_tools():
    tools = chat_tools.ChatTools().build()
    with pytest.raises(PermissionError):
        make_agent("answer_composer", llm=None, tools=tools)


def fake_agents(monkeypatch, draft: str, approved: bool = True) -> list[str]:
    """Replace the three LLM steps. Returns the history each question received."""
    histories: list[str] = []

    def fake_gather(question, history, tools):
        histories.append(history)
        tools.get_story_details(1)

    def fake_review(drafts, sources):
        return ReviewResult(verdicts=[
            Verdict(draft_id="a1", approved=approved, final_answer=drafts["a1"], reason="ok")
        ])

    monkeypatch.setattr(chat, "gather_sources", fake_gather)
    monkeypatch.setattr(chat, "compose_answer", lambda question, history, tools: draft)
    monkeypatch.setattr(chat, "review_drafts", fake_review)
    return histories


def test_answer_has_links_and_unsupported_sentences_are_removed(monkeypatch):
    save_two_stories()
    fake_agents(monkeypatch, "The town opened a flood barrier [S1]. It cost 999 [S1].")
    result = chat.answer_question("What opened?", "session-one")
    assert result["answer"] == "The town opened a flood barrier [S1]."
    assert result["sources"][0]["url"] == "https://example.com/1"
    assert result["tool_used"] == "get_story_details"


def test_rejected_answer_becomes_not_found(monkeypatch):
    save_two_stories()
    fake_agents(monkeypatch, "The town opened a flood barrier [S1].", approved=False)
    result = chat.answer_question("What opened?", "session-one")
    assert result["answer"] == chat.NOT_FOUND
    assert result["sources"] == [] and not result["review_approved"]


def test_sessions_are_separate_and_short(monkeypatch):
    save_two_stories()
    histories = fake_agents(monkeypatch, "The town opened a flood barrier [S1].")
    for number in range(5):
        chat.answer_question(f"question {number}", "session-one")
    chat.answer_question("what did I ask?", "session-two")
    assert histories[0] == "" and "question 0" in histories[1]
    assert histories[-1] == ""  # the new session remembers nothing
    assert len(memory.get_history("session-one").messages) == memory.MAX_MESSAGES
    with pytest.raises(ValueError):
        memory.get_history("")


def test_low_quota_refuses_a_question(monkeypatch):
    monkeypatch.setattr(config, "APP_MODE", "live")
    monkeypatch.setattr(config, "LLM_CALLS_PER_DAY", 5)
    with pytest.raises(quota_module.QuotaReached, match="resets"):
        chat.answer_question("hello", "session-one")
    body = {"question": "hello", "session_id": "session-one"}
    assert TestClient(app).post("/api/ask", json=body).status_code == 429


def test_demo_chat_and_websocket_disconnect(monkeypatch):
    monkeypatch.setattr(config, "APP_MODE", "demo")
    client = TestClient(app)
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422  # no session_id
    with client.websocket_connect("/ws/chat") as socket:
        socket.send_text("not json")
        assert "error" in socket.receive_json()
        socket.send_json({"question": "Tell me about story 3", "session_id": "session-one"})
        assert socket.receive_json()["tool_used"] == "get_story_details"
    assert client.get("/api/health").status_code == 200  # still running after the disconnect
