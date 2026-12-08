import time
from typing import Iterator

from google import genai
from google.genai import errors, types

from llm.base import LLMAdapter, Message

RETRYABLE = {429, 500, 503, 504}


class GeminiAdapter(LLMAdapter):
    def __init__(self, model: str, fallback_model: str | None = None,
                 retries: int = 3):
        self.models = [model] + ([fallback_model] if fallback_model else [])
        self.retries = retries
        self.client = genai.Client()

    def stream(self, messages: list[Message], system_prompt: str) -> Iterator[str]:
        contents = [
            types.Content(
                role="model" if m.role == "assistant" else "user",
                parts=[types.Part(text=m.content)],
            )
            for m in messages
        ]
        config = types.GenerateContentConfig(system_instruction=system_prompt)

        last_error = None
        for model in self.models:
            for attempt in range(self.retries):
                started = False
                try:
                    for chunk in self.client.models.generate_content_stream(
                        model=model, contents=contents, config=config
                    ):
                        if chunk.text:
                            started = True
                            yield chunk.text
                    return
                except errors.APIError as e:
                    # Never retry once text has started, or the reply would repeat.
                    if started or e.code not in RETRYABLE:
                        raise
                    last_error = e
                    time.sleep(2 ** attempt)  # waits 1s, 2s, 4s
        raise last_error