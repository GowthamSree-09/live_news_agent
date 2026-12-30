"""One chat question, step by step: tools, answer, check, review, check again."""

import json
import threading
import time
import uuid

import config
from agents.chat_crew import NOT_FOUND, compose_answer, gather_sources
from agents.chat_tools import ChatTools
from agents.memory import history_as_text, with_memory
from governance import cache
from governance.logging_utils import write_log
from governance.quota import QuotaReached, check_chat_quota, current_purpose, get_quota
from guardrails.grounding import check_brief, get_tags
from guardrails.input_checks import BlockedQuestion, check_question, mask_pii
from pipeline.digest import with_retries
from review.autogen_review import review_drafts
from schemas import ChatResponse
from storage.database import latest_digest

chat_lock = threading.Lock()  # one question at a time keeps call counts and limits simple


def checked_answer(question: str, history: str, tools: ChatTools) -> tuple[str, bool]:
    """Return (answer, approved). The answer is NOT_FOUND if nothing is supported."""
    with_retries(gather_sources, question, history, tools)
    sources = tools.registry.sources
    if not sources:
        return NOT_FOUND, False
    draft = with_retries(compose_answer, question, history, tools)
    text, _ = check_brief(draft, sources)
    if not text:
        return NOT_FOUND, False
    cited = [sources[key] for key in dict.fromkeys(get_tags(text))]
    verdict = with_retries(review_drafts, {"a1": text}, cited).verdicts[0]
    final, _ = check_brief(verdict.final_answer, sources)
    if not verdict.approved or not final:
        return NOT_FOUND, False
    return final, True


def run_chat(inputs: dict) -> dict:
    """The step that memory wraps. Takes question and history, returns a ChatResponse dict."""
    check_chat_quota()
    question, trace_id = inputs["question"], inputs["trace_id"]
    history = history_as_text(inputs["history"])
    run, _ = latest_digest()
    run_id = run["id"] if run else 0
    saved = None if history else cache.get(question, run_id)  # follow-ups are never cached
    if saved:
        return saved | {"cached": True, "llm_calls": 0, "tool_calls": [], "trace_id": trace_id}

    quota = get_quota()
    token = current_purpose.set("chat")
    calls_before = quota.calls_by_purpose["chat"]
    try:
        tools = ChatTools()
        answer, approved = checked_answer(question, history, tools)
    finally:
        current_purpose.reset(token)
    if not approved and tools.search_error:
        answer = f"{answer} (Web search did not work: {tools.search_error})"
    links = [link for key in dict.fromkeys(get_tags(answer)) for link in tools.links.get(key, [])]
    result = ChatResponse(
        answer=answer,
        grounded=approved,  # an approved answer has passed the source check twice
        sources=links,
        tool_used=", ".join(dict.fromkeys(call.tool for call in tools.calls)) or "none",
        tool_calls=tools.calls,
        review_approved=approved,
        llm_calls=quota.calls_by_purpose["chat"] - calls_before,
        trace_id=trace_id,
    ).model_dump(mode="json")
    if approved and not history:
        cache.put(question, run_id, result)
    return result


chain = with_memory(run_chat)


def logged_question(question: str, step) -> dict:
    """Mask and check the question, run step(masked, trace_id), and write one log line."""
    trace_id = uuid.uuid4().hex
    safe = mask_pii(question.strip())  # nothing after this line sees the raw question
    quota = get_quota()
    calls_before, tokens_before = quota.totals("chat")
    started = time.monotonic()
    result: dict = {}
    status = "error"
    try:
        check_question(safe)
        result = step(safe, trace_id) | {"question": safe}
        status = "cache_hit" if result["cached"] else "ok"
        return result
    except BlockedQuestion:
        status = "blocked"
        raise
    except Exception as error:
        if isinstance(error, QuotaReached) or "LLMCallBlocked" in type(error).__name__:
            status = "quota_refused"
        raise
    finally:
        calls, tokens = quota.totals("chat")
        write_log(
            "chat", trace_id, question=safe[: config.MAX_QUESTION_CHARS],
            tool=result.get("tool_used", "none"), duration_s=round(time.monotonic() - started, 2),
            tokens=tokens - tokens_before, llm_calls=calls - calls_before, status=status,
        )


def answer_question(question: str, session_id: str) -> dict:
    """Answer one question inside one session. session_id is required."""

    def step(safe: str, trace_id: str) -> dict:
        return chain.invoke(
            {"question": safe, "trace_id": trace_id},
            config={"configurable": {"session_id": session_id}},
        )

    with chat_lock:
        return logged_question(question, step)


def demo_answer(question: str) -> dict:
    """Demo mode: return a saved sample answer. No API is used."""
    return logged_question(question, saved_demo_answer)


def saved_demo_answer(question: str, trace_id: str) -> dict:
    """Find the sample answer for this question."""
    saved = json.loads(config.DEMO_CHAT_PATH.read_text(encoding="utf-8"))
    for entry in saved:
        if entry["question"].lower() == question.strip().lower():
            answer = entry
            break
    else:
        listed = " | ".join(entry["question"] for entry in saved)
        answer = {"answer": f"Demo mode only answers these sample questions: {listed}",
                  "sources": [], "tool_used": "none"}
    return ChatResponse(
        answer=answer["answer"], grounded=bool(answer["sources"]), sources=answer["sources"],
        tool_used=answer["tool_used"], tool_calls=[], review_approved=bool(answer["sources"]),
        trace_id=trace_id,
    ).model_dump(mode="json")
