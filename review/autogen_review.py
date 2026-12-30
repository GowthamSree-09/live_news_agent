"""The independent AutoGen review: Compliance Reviewer, then Final Editor."""

import asyncio

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import StructuredMessage
from autogen_agentchat.teams import RoundRobinGroupChat

import config
from agents.factory import check_permissions
from guardrails.input_checks import SOURCE_RULE, wrap_source
from governance.quota import LimitedGeminiClient, QuotaReached, get_quota
from schemas import ReviewResult, Source, Verdict

REVIEWER_PROMPT = (
    "You are a compliance reviewer. For each draft_id, list unsupported claims, wrong numbers "
    "or dates, copied text, bias and unsafe content. Compare only with the sources. " + SOURCE_RULE
)
EDITOR_PROMPT = (
    "You are the final editor. Return exactly one verdict for every draft_id. In final_answer, "
    "give the draft unchanged, or correct it by removing or fixing the flagged parts. Add no new "
    "facts. Keep a source tag such as [S1] at the end of every sentence. Set approved to true if "
    "final_answer is safe to publish, and false if it cannot be fixed. Give a short reason. "
    + SOURCE_RULE
)


async def run_team(task: str):
    """One review round: two LLM calls. Returns the Final Editor's content."""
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
    client.quota = get_quota()
    for name in ("compliance_reviewer", "final_editor"):
        check_permissions(name, [])
    reviewer = AssistantAgent(
        "compliance_reviewer", model_client=client, system_message=REVIEWER_PROMPT
    )
    editor = AssistantAgent(
        "final_editor",
        model_client=client,
        system_message=EDITOR_PROMPT,
        output_content_type=ReviewResult,
    )
    team = RoundRobinGroupChat(
        [reviewer, editor],
        max_turns=2,
        custom_message_types=[StructuredMessage[ReviewResult]],
    )
    try:
        outcome = await team.run(task=task)
    finally:
        await client.close()
    usages = [message.models_usage for message in outcome.messages if message.models_usage]
    client.quota.add_tokens(sum(u.prompt_tokens + u.completion_tokens for u in usages))
    return outcome.messages[-1].content


def is_complete(result: object, draft_ids: set[str]) -> bool:
    """True if there is exactly one verdict for every draft."""
    if not isinstance(result, ReviewResult):
        return False
    return sorted(verdict.draft_id for verdict in result.verdicts) == sorted(draft_ids)


def review_drafts(drafts: dict[str, str], sources: list[Source]) -> ReviewResult:
    """Review all drafts together. A missing or invalid result rejects them: never approve."""
    source_text = "\n".join(wrap_source(s.source_id, f"{s.title}\n{s.text}") for s in sources)
    draft_text = "\n".join(f"draft_id {key}: {text}" for key, text in drafts.items())
    task = f"Sources:\n{source_text}\n\nDrafts:\n{draft_text}"
    for _ in range(2):
        try:
            result = asyncio.run(run_team(task))
        except Exception as error:
            # AutoGen wraps errors in its own, so look at the message too.
            if "QuotaReached" in str(error):
                raise QuotaReached("Today's free LLM limit is used up.") from error
            if "validation error" not in str(error).lower():
                raise  # a connection or API problem, not a bad verdict
            continue
        if is_complete(result, set(drafts)):
            return result
    return ReviewResult(
        verdicts=[
            Verdict(draft_id=key, approved=False, final_answer="", reason="No valid review.")
            for key in drafts
        ]
    )
