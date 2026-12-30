"""Creates agents and enforces which tools each one may use (least autonomy)."""

from crewai import LLM, Agent

import config
from guardrails.input_checks import SOURCE_RULE

PERMISSIONS: dict[str, set[str]] = {
    "news_editor": set(),
    "news_researcher": {"search_web"},
    "brief_writer": set(),
    "question_agent": {"search_saved_news", "get_story_details", "search_web"},
    "answer_composer": set(),
    "compliance_reviewer": set(),
    "final_editor": set(),
}

PROFILES: dict[str, tuple[str, str, str]] = {
    "news_editor": (
        "News Editor",
        "Choose the five most important and different news stories",
        "You are a careful editor who avoids adverts, opinion pieces and repeats.",
    ),
    "news_researcher": (
        "News Researcher",
        "Confirm each story with a web search and collect facts",
        "You only report facts that your sources state.",
    ),
    "brief_writer": (
        "Brief Writer",
        "Write short, neutral news briefs in your own words",
        "You never copy sentences and never add facts that are not in the sources.",
    ),
    "question_agent": (
        "Question Agent",
        "Pick the right tool to find sources for the user's question",
        "You use saved news first and search the web only when it is needed.",
    ),
    "answer_composer": (
        "Answer Composer",
        "Answer the question briefly, using only the given sources",
        "You say so when the sources do not answer the question.",
    ),
}


def check_permissions(name: str, tool_names: list[str]) -> None:
    """Raise PermissionError if this agent is unknown or asks for a tool it may not use."""
    if name not in PERMISSIONS:
        raise PermissionError(f"Unknown agent: {name}")
    extra = set(tool_names) - PERMISSIONS[name]
    if extra:
        raise PermissionError(f"{name} may not use: {', '.join(sorted(extra))}")


def make_llm() -> LLM:
    """The Gemini model used by CrewAI."""
    return LLM(model=f"gemini/{config.LLM_MODEL}")


def make_agent(name: str, llm: LLM, tools: list | None = None) -> Agent:
    """Check permissions first, then create the agent."""
    tools = tools or []
    check_permissions(name, [tool.name for tool in tools])
    role, goal, backstory = PROFILES[name]
    return Agent(
        role=role,
        goal=goal,
        backstory=f"{backstory} {SOURCE_RULE}",
        tools=tools,
        llm=llm,
        max_iter=8,
        max_retry_limit=0,  # our own retry code handles this, through the limiter
        allow_delegation=False,
        verbose=False,
    )
