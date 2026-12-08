from typing import Iterator

from core.conversation import Conversation
from llm.base import LLMAdapter


class Orchestrator:
    """Ties the pieces together. Knows nothing about specific vendors."""

    def __init__(self, llm: LLMAdapter, conversation: Conversation, system_prompt: str):
        self.llm = llm
        self.conversation = conversation
        self.system_prompt = system_prompt

    def handle(self, user_text: str) -> Iterator[str]:
        """Take user text, stream back the reply, and record both in history."""
        self.conversation.add("user", user_text)
        reply_parts: list[str] = []
        try:
            for chunk in self.llm.stream(self.conversation.messages, self.system_prompt):
                reply_parts.append(chunk)
                yield chunk
        except Exception:
            # Don't keep a user message that never got an answer.
            self.conversation.messages.pop()
            raise
        self.conversation.add("assistant", "".join(reply_parts))