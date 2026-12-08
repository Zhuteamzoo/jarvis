"""The one interface every LLM adapter must follow.

The rest of Jarvis only ever talks to this, so swapping Gemini for Claude
or a local model means writing a new adapter, not touching anything else.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Iterator


@dataclass
class Message:
    role: str      # "user" or "assistant"
    content: str


class LLMAdapter(ABC):
    @abstractmethod
    def stream(self, messages: list[Message], system_prompt: str) -> Iterator[str]:
        """Yield the reply as text chunks as they are generated."""
        ...