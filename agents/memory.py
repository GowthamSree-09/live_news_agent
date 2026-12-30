"""Session memory with LangChain Core. Each browser session has its own history."""

from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.messages import BaseMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.runnables.history import RunnableWithMessageHistory

from storage.chunking import remove_tags

MAX_MESSAGES = 6


class ShortHistory(InMemoryChatMessageHistory):
    """A chat history that keeps only the last MAX_MESSAGES messages."""

    def add_messages(self, messages: list[BaseMessage]) -> None:
        """Add messages, then drop the oldest ones."""
        super().add_messages(messages)
        self.messages = self.messages[-MAX_MESSAGES:]


_histories: dict[str, ShortHistory] = {}


def get_history(session_id: str) -> ShortHistory:
    """Return this session's history. There is no shared default session."""
    if not session_id or not session_id.strip():
        raise ValueError("A session_id is required.")
    return _histories.setdefault(session_id, ShortHistory())


def history_as_text(messages: list[BaseMessage]) -> str:
    """The earlier chat as plain lines, without old source tags."""
    names = {"human": "User", "ai": "Assistant"}
    return "\n".join(f"{names[m.type]}: {remove_tags(str(m.content))}" for m in messages)


def with_memory(step) -> RunnableWithMessageHistory:
    """Wrap a function so it receives the history and its answer is remembered."""
    return RunnableWithMessageHistory(
        RunnableLambda(step),
        get_history,
        input_messages_key="question",
        history_messages_key="history",
        output_messages_key="answer",
    )
