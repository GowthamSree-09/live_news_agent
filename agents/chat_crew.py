"""Crew 2: the Question Agent picks a tool, then the Answer Composer writes the answer."""

from agents.chat_tools import ChatTools
from agents.digest_crew import run_task
from agents.factory import make_agent, make_llm
from guardrails.input_checks import wrap_source

NOT_FOUND = "I could not find this in my sources."


def question_block(question: str, history: str) -> str:
    """The earlier chat and the new question."""
    earlier = f"Earlier chat (for context only):\n{history}\n\n" if history else ""
    return f"{earlier}New question: {question}"


def gather_sources(question: str, history: str, tools: ChatTools) -> None:
    """The Question Agent decides which tool to call. The tools collect the sources."""
    agent = make_agent("question_agent", make_llm(), tools.build())
    description = (
        "Find sources that answer the new question. You must call at least one tool.\n"
        "- get_story_details: the user names a story by its number, such as 'story 3'.\n"
        "- search_saved_news: any other news question. Try this first.\n"
        "- search_web: only if the saved news does not answer it, or it needs newer facts.\n"
        "If the question says 'it' or 'that', use the earlier chat to write a clear query.\n\n"
        + question_block(question, history)
    )
    run_task(agent, description, "One short line saying what you found.")


def compose_answer(question: str, history: str, tools: ChatTools) -> str:
    """The Answer Composer writes a short answer from the collected sources only."""
    sources = list(tools.registry.sources.values())
    description = (
        "Answer the new question in 1 to 4 short sentences, using only these sources. "
        "Every sentence ends with a source tag such as [S1]. Write numbers exactly as the source "
        "writes them. Do not repeat 12 or more words in a row from a web source. "
        f"If the sources do not answer the question, reply exactly: {NOT_FOUND}\n\n"
        f"{tools.registry.as_text(sources)}\n\n"
        + question_block(question, wrap_source("CHAT", history) if history else "")
    )
    agent = make_agent("answer_composer", make_llm())
    return run_task(agent, description, "A short answer with source tags.").raw
