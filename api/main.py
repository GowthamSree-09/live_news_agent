"""The web app. Run from the project folder:  python -m api.main"""

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager

import config  # must come before CrewAI

import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, ValidationError

from api.scheduler import next_update, start_scheduler
from governance.quota import QuotaReached, check_digest_quota, get_quota
from guardrails.input_checks import BlockedQuestion
from pipeline import chat, digest
from storage.database import count_usage_today, latest_digest

PAGE = config.BASE_DIR / "api" / "static" / "index.html"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Connect the limiter and start the schedule; stop it on shutdown."""
    get_quota()
    if config.APP_MODE == "live":
        digest.update_search_index()  # stories saved earlier become searchable
    app.state.scheduler = start_scheduler()
    yield
    if app.state.scheduler:
        app.state.scheduler.shutdown(wait=False)


app = FastAPI(title="Live News Research Agent", lifespan=lifespan)


def usage_today() -> dict:
    """Today's free usage and the limits."""
    return {
        "llm_calls": count_usage_today("gemini"),
        "llm_limit": config.LLM_CALLS_PER_DAY,
        "searches": count_usage_today("tavily"),
        "search_limit": config.SEARCHES_PER_DAY,
    }


def demo_stories() -> dict:
    """Load the fictional sample digest."""
    return json.loads(config.DEMO_DIGEST_PATH.read_text(encoding="utf-8"))


@app.get("/")
def page() -> FileResponse:
    """The single web page."""
    return FileResponse(PAGE)


@app.get("/api/digest")
def get_digest() -> dict:
    """The latest top stories, with times and usage."""
    base = {"mode": config.APP_MODE, "usage": usage_today(), "next_update": None}
    if config.APP_MODE != "live":
        sample = demo_stories()
        return base | sample | {"running": False, "step": "", "error": None, "llm_calls": None}
    run, rows = latest_digest()
    stories = []
    for row in rows:
        row["sources"] = json.loads(row.pop("sources_json"))
        stories.append(row)
    return (
        base
        | digest.status
        | {
            "stories": stories,
            "last_updated": run["finished_at"] if run else None,
            "digest_llm_calls": run["llm_calls"] if run else None,
            "next_update": next_update(app.state.scheduler),
        }
    )


@app.post("/api/refresh", status_code=202)
def refresh() -> dict:
    """Start a digest now."""
    if config.APP_MODE != "live":
        raise HTTPException(400, "Demo mode shows sample data and makes no API calls.")
    if digest.status["running"]:
        raise HTTPException(409, "A digest is already running.")
    try:
        check_digest_quota()
    except QuotaReached as error:
        digest.log_digest("quota_refused", time.monotonic(), llm_calls=0, tokens=0)
        raise HTTPException(429, str(error)) from None
    if not digest.start_refresh():
        raise HTTPException(409, "A digest is already running.")
    return {"started": True}


class Question(BaseModel):
    """What the browser sends. Both fields are required."""

    question: str = Field(min_length=1)
    session_id: str = Field(min_length=8, max_length=100)


def reply_to(request: Question) -> dict:
    """Answer in demo or live mode. Errors become an HTTPException with a safe message."""
    if not request.question.strip():
        raise HTTPException(422, "Please type a question.")
    try:
        if config.APP_MODE != "live":
            return chat.demo_answer(request.question)
        return chat.answer_question(request.question, request.session_id)
    except BlockedQuestion as error:
        raise HTTPException(400, str(error)) from None
    except QuotaReached as error:
        raise HTTPException(429, str(error)) from None
    except Exception as error:
        print(config.redact(f"Chat failed: {type(error).__name__}: {error}")[:800])
        raise HTTPException(502, digest.friendly_error(error, "question")) from None


@app.post("/api/ask")
def ask(request: Question) -> dict:
    """Ask one question. (A plain def runs in a background thread.)"""
    return reply_to(request)


@app.websocket("/ws/chat")
async def chat_socket(socket: WebSocket) -> None:
    """Multi-turn chat: send {"question", "session_id"}, receive an answer each time."""
    await socket.accept()
    try:
        while True:
            try:
                request = Question.model_validate_json(await socket.receive_text())
                await socket.send_json(await asyncio.to_thread(reply_to, request))
            except ValidationError:
                await socket.send_json({"error": "Send a question and a session_id."})
            except HTTPException as error:
                await socket.send_json({"error": error.detail})
    except WebSocketDisconnect:
        pass  # the browser left; the server keeps running


@app.get("/api/health")
def health() -> dict:
    """Mode, which keys exist (yes or no only) and today's usage."""
    keys = {
        "gemini": bool(config.GEMINI_API_KEY),
        "currents": bool(config.CURRENTS_API_KEY),
        "tavily": bool(config.TAVILY_API_KEY),
    }
    return {"mode": config.APP_MODE, "keys_present": keys, "usage": usage_today()}


if __name__ == "__main__":
    sys.stdout.reconfigure(errors="replace")  # Windows terminals may not show every symbol
    uvicorn.run(app, host="127.0.0.1", port=8000)
