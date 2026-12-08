from llm.base import Message


class Conversation:
    """Holds the running chat history."""

    def __init__(self, max_messages: int = 40):
        self.max_messages = max_messages
        self.messages: list[Message] = []

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role, content))
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]

    def reset(self) -> None:
        self.messages.clear()