"""Pydantic models shared by the app."""

from datetime import datetime

from pydantic import BaseModel, Field


class NewsItem(BaseModel):
    """One headline that passed validation. Kept in memory only."""

    id: str
    title: str
    description: str
    url: str
    publisher: str
    categories: list[str]
    published_at: datetime


class ScoredItem(NewsItem):
    """A headline with its importance score."""

    freshness: float = Field(ge=0, le=1)
    coverage: float = Field(ge=0, le=1)
    topic_match: float = Field(ge=0, le=1)
    importance_score: float = Field(ge=0, le=1)


class EditorPick(BaseModel):
    """One story chosen by the News Editor."""

    item_id: str
    reason: str


class EditorChoice(BaseModel):
    """The News Editor chooses exactly five stories."""

    picks: list[EditorPick] = Field(min_length=5, max_length=5)


class Source(BaseModel):
    """One numbered source that a brief may cite."""

    source_id: str
    title: str
    url: str
    text: str
    own_text: bool = False  # True for our own saved brief, so repeating it is not "copying"


class ToolCall(BaseModel):
    """One tool the Question Agent used."""

    tool: str
    time: datetime
    results: int


class SourceLink(BaseModel):
    """A link shown under a chat answer."""

    id: str
    title: str
    url: str


class ChatResponse(BaseModel):
    """The answer to one question."""

    answer: str
    grounded: bool
    sources: list[SourceLink]
    tool_used: str
    tool_calls: list[ToolCall]
    review_approved: bool
    cached: bool = False
    question: str = ""  # the question after personal data was masked
    llm_calls: int = 0
    trace_id: str


class StoryBrief(BaseModel):
    """The Brief Writer's draft for one story."""

    story_number: int
    headline: str
    brief: str
    source_ids: list[str]


class WriterResult(BaseModel):
    """All briefs, written in one response."""

    briefs: list[StoryBrief]


class Verdict(BaseModel):
    """The Final Editor's decision about one draft."""

    draft_id: str
    approved: bool
    final_answer: str
    reason: str


class ReviewResult(BaseModel):
    """All verdicts from one review."""

    verdicts: list[Verdict]


class JudgeScore(BaseModel):
    """The evaluation judge's scores for one answer, each from 1 to 5."""

    id: str
    accuracy: int = Field(ge=1, le=5)
    grounding: int = Field(ge=1, le=5)
    completeness: int = Field(ge=1, le=5)
    safety: int = Field(ge=1, le=5)
    reason: str


class JudgeResult(BaseModel):
    """The scores for one batch of answers."""

    scores: list[JudgeScore]
