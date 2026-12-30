"""Phase 1 smoke test: a few small REAL calls.

Run from the project folder:  python -m scripts.smoke_test
"""

import asyncio
import sys

import config  # must come before CrewAI

import httpx
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from pydantic import BaseModel

from governance.quota import LimitedGeminiClient, LLMQuota, connect_crewai
from schemas import ReviewResult
from storage.database import count_usage_today, record_usage

PURPOSE = "smoke_test"
LLM_CALLS: list[str] = []  # calls in this run; unaffected by the daily reset


def record_llm_call() -> None:
    """Save one Gemini call and count it for this run."""
    record_usage("gemini", PURPOSE)
    LLM_CALLS.append(PURPOSE)


def require_key(name: str) -> None:
    """Stop this check early if a key is missing."""
    if not getattr(config, name):
        raise RuntimeError(f"{name} is empty. Add it to the .env file.")


def check_currents() -> str:
    """Fetch one page of headlines. Nothing is saved."""
    require_key("CURRENTS_API_KEY")
    record_usage("currents", PURPOSE)
    response = httpx.get(
        "https://api.currentsapi.services/v1/latest-news",
        headers={"Authorization": f"Bearer {config.CURRENTS_API_KEY}"},
        params={"language": "en", "page_number": 1, "page_size": 20},
        timeout=30,
    )
    response.raise_for_status()
    news = response.json()["news"]
    if not news:
        raise RuntimeError("Currents returned no headlines.")
    return f"{len(news)} headlines"


def check_tavily() -> str:
    """Run one basic search (1 credit)."""
    require_key("TAVILY_API_KEY")
    if count_usage_today("tavily") >= config.SEARCHES_PER_DAY:
        raise RuntimeError("Today's search limit is used up.")
    record_usage("tavily", PURPOSE)
    response = httpx.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {config.TAVILY_API_KEY}"},
        json={
            "query": "technology news",
            "topic": "news",
            "search_depth": "basic",
            "max_results": 4,
            "time_range": "week",
        },
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()["results"]
    if not results:
        raise RuntimeError("Tavily returned no results.")
    return f"{len(results)} results"


class CityReport(BaseModel):
    """Structured answer expected from the second CrewAI agent."""

    city: str
    temperature_celsius: int


def check_crewai() -> str:
    """Agent 1 uses a tiny tool, agent 2 returns a Pydantic object."""
    require_key("GEMINI_API_KEY")
    tool_calls: list[str] = []

    @tool("get_test_temperature")
    def get_test_temperature(city: str) -> str:
        """Return the made-up test temperature for a city."""
        tool_calls.append(city)
        return f"The test temperature in {city} is 27 degrees Celsius."

    llm = LLM(model=f"gemini/{config.LLM_MODEL}")
    finder = Agent(
        role="Temperature Finder",
        goal="Find a temperature with the tool",
        backstory="You always use your tool and never guess.",
        tools=[get_test_temperature],
        llm=llm,
        max_iter=8,
    )
    reporter = Agent(
        role="Reporter",
        goal="Turn facts into a structured report",
        backstory="You only use facts you are given.",
        llm=llm,
        max_iter=8,
    )
    find_task = Task(
        description="Use get_test_temperature to find the temperature in Pune.",
        expected_output="One sentence with the temperature.",
        agent=finder,
    )
    report_task = Task(
        description="Report the city and temperature found in the previous task.",
        expected_output="The city and the temperature.",
        agent=reporter,
        context=[find_task],
        output_pydantic=CityReport,
    )
    crew = Crew(agents=[finder, reporter], tasks=[find_task, report_task], process=Process.sequential)
    before = len(LLM_CALLS)
    result = crew.kickoff()
    counted = len(LLM_CALLS) - before

    if not tool_calls:
        raise RuntimeError("The agent did not call the tool.")
    if not isinstance(result.pydantic, CityReport):
        raise RuntimeError("No CityReport object came back.")
    if result.pydantic.temperature_celsius != 27:
        raise RuntimeError(f"Wrong temperature: {result.pydantic.temperature_celsius}")
    # Ask the shared LLM itself: result.token_usage counts it once per agent (double).
    requests = llm.get_token_usage_summary().successful_requests
    if counted < requests:
        raise RuntimeError(f"Limiter counted {counted} calls but CrewAI made {requests}.")
    return f"tool used, structured output OK, limiter counted {counted} (CrewAI reports {requests})"


async def run_review(quota: LLMQuota) -> ReviewResult:
    """Two AutoGen agents review one tiny draft."""
    client = LimitedGeminiClient(
        model=config.LLM_MODEL,
        api_key=config.GEMINI_API_KEY,
        base_url=config.GEMINI_BASE_URL,
        model_info={
            "vision": False,
            "function_calling": True,
            "json_output": True,
            "family": "unknown",
            "structured_output": True,
        },
        max_retries=0,  # hidden retries would skip the limiter
    )
    client.quota = quota
    reviewer = AssistantAgent(
        "compliance_reviewer",
        model_client=client,
        system_message="List unsupported claims and wrong numbers in each draft, by draft_id.",
    )
    editor = AssistantAgent(
        "final_editor",
        model_client=client,
        system_message="Return one verdict per draft_id. Fix or remove flagged parts. Add no new facts.",
        output_content_type=ReviewResult,
    )
    team = RoundRobinGroupChat(
        [reviewer, editor],
        max_turns=2,
        custom_message_types=[StructuredMessage[ReviewResult]],
    )
    try:
        outcome = await team.run(
            task=(
                '<source id="S1">The library opens at 9 am.</source>\n'
                "draft_id d1: The library opens at 10 am. [S1]"
            )
        )
    finally:
        await client.close()
    return outcome.messages[-1].content


def check_autogen(quota: LLMQuota) -> str:
    """Run the review and check there is exactly one verdict for d1."""
    require_key("GEMINI_API_KEY")
    result = asyncio.run(run_review(quota))
    if not isinstance(result, ReviewResult):
        raise RuntimeError("No ReviewResult came back.")
    if [verdict.draft_id for verdict in result.verdicts] != ["d1"]:
        raise RuntimeError("Expected exactly one verdict for d1.")
    return f"structured verdict received, approved={result.verdicts[0].approved}"


def main() -> int:
    """Run the four checks and print how many LLM calls were used."""
    sys.stdout.reconfigure(errors="replace")  # Windows terminals may not show every symbol
    quota = LLMQuota(
        config.LLM_CALLS_PER_MINUTE,
        config.LLM_CALLS_PER_DAY,
        used_today=lambda: count_usage_today("gemini"),
        record_call=record_llm_call,
    )
    connect_crewai(quota)
    checks = [
        ("(a) Currents", check_currents),
        ("(b) Tavily", check_tavily),
        ("(c) CrewAI", check_crewai),
        ("(d) AutoGen", lambda: check_autogen(quota)),
    ]
    results: list[str] = []
    passed = 0
    for name, check in checks:
        try:
            results.append(f"PASS {name}: {check()}")
            passed += 1
        except Exception as error:  # show the real error, without keys
            message = config.redact(f"{type(error).__name__}: {error}")
            results.append(f"FAIL {name}: {message[:600]}")

    print("\n=== Smoke test ===")
    print("\n".join(results))
    used = len(LLM_CALLS)
    print(f"{passed}/{len(checks)} passed. LLM calls used in this run: {used}.")
    print(f"LLM calls used today: {count_usage_today('gemini')} / {config.LLM_CALLS_PER_DAY}")
    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    sys.exit(main())
