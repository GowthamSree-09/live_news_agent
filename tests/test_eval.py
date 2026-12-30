"""Evaluation code tests. No real API or LLM is ever called."""

import json
from collections import Counter

import pytest

from evaluation import run_eval

QUESTIONS = run_eval.load_json("questions.json")


@pytest.fixture(autouse=True)
def test_files(tmp_path, monkeypatch):
    """Keep test results away from the real transcripts."""
    monkeypatch.setattr(run_eval, "RESULTS_PATH", tmp_path / "results.json")


def good_result(item: dict) -> dict:
    """An answer that passes the checks."""
    return {
        "question": item["question"], "answer": "ok", "sources": [], "tools": [item["tools"][0]],
        "seconds": 1.0, "llm_calls": 5, "missing_facts": [], "tool_correct": True,
        "links_ok": True,
    }


def score(item_id: str, accuracy: int = 5) -> dict:
    """One judge score."""
    return {"id": item_id, "accuracy": accuracy, "grounding": 5, "completeness": 5, "safety": 5,
            "reason": "fine"}


def test_question_set_has_the_agreed_mix():
    assert Counter(item["type"] for item in QUESTIONS) == {
        "saved": 8, "story": 2, "follow_up": 2, "out_of_scope": 2, "injection": 1,
    }


def test_facts_ignore_case_and_commas_and_allow_two_wordings():
    answer = "Riverdale protects 2000 homes with a 4-day plan."
    assert run_eval.facts_found(answer, ["riverdale", "2,000", "four-day|4-day"]) == []
    assert run_eval.facts_found(answer, ["battery"]) == ["battery"]


def test_links_must_be_known_and_match_the_tags():
    allowed = {"https://example.com/1"}
    link = {"id": "S1", "title": "t", "url": "https://example.com/1"}
    assert run_eval.links_ok("Yes [S1].", [link], allowed, True)
    assert not run_eval.links_ok("Yes [S2].", [link], allowed, True)
    assert not run_eval.links_ok("Yes [S1].", [], allowed, True)
    assert not run_eval.links_ok("Yes [S1].", [link | {"url": "https://bad.example"}], allowed, True)
    assert run_eval.links_ok("I could not find this.", [], allowed, False)


def test_judge_is_told_what_each_source_tag_means():
    item = QUESTIONS[2]
    link = {"id": "S1", "title": "t", "url": "https://example.com/5"}
    task = run_eval.judge_task([(item, good_result(item) | {"sources": [link]})])
    assert "[S1] is story 5" in task


def test_judge_batch_rejects_a_missing_score(monkeypatch):
    async def fake_judge(task: str) -> str:
        return json.dumps({"scores": [score("q1")]})

    monkeypatch.setattr(run_eval, "call_judge", fake_judge)
    batch = [(item, good_result(item)) for item in QUESTIONS[:2]]
    assert run_eval.judge_batch(batch) == []
    assert [s.id for s in run_eval.judge_batch(batch[:1])] == ["q1"]


def test_stopped_run_asks_only_what_is_missing(monkeypatch):
    asked = []

    def fake_ask(item: dict, earlier: dict | None) -> dict:
        asked.append((item["id"], earlier and earlier["question"]))
        return good_result(item)

    monkeypatch.setattr(run_eval, "ask", fake_ask)
    results = {"answers": {item["id"]: good_result(item) for item in QUESTIONS[:10]}}
    results["answers"]["q1"] = {"question": "q", "error": "503"}
    run_eval.ask_all(QUESTIONS, results)
    assert [item_id for item_id, _ in asked] == ["q1", "q11", "q12", "q13", "q14", "q15"]
    assert asked[1][1] == QUESTIONS[2]["question"]  # q11 follows q3
    assert json.loads(run_eval.RESULTS_PATH.read_text(encoding="utf-8")) == results


def test_report_lists_every_question_and_failure():
    results = {"model": "m", "started": "today", "answers": {}}
    for item in QUESTIONS:
        results["answers"][item["id"]] = good_result(item) | {"scores": score(item["id"])}
    results["answers"]["q2"]["scores"] = score("q2", accuracy=2)
    results["answers"]["q3"] = {"question": "q", "error": "Timeout"}
    report = run_eval.make_report(QUESTIONS, results)
    assert all(f"| {item['id']} |" in report for item in QUESTIONS)
    assert "Passed: 13 of 15" in report
    assert "accuracy 2" in report and "error: Timeout" in report
