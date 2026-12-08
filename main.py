from pathlib import Path

import yaml
from dotenv import load_dotenv

from core.conversation import Conversation
from core.orchestrator import Orchestrator
from llm import create_llm

import time

ROOT = Path(__file__).parent


def main() -> None:
    load_dotenv(ROOT / ".env")
    config = yaml.safe_load((ROOT / "config.yaml").read_text())
    system_prompt = (ROOT / "llm" / "prompts" / "system_prompt.txt").read_text().strip()

    jarvis = Orchestrator(
        llm=create_llm(config),
        conversation=Conversation(config["conversation"]["max_messages"]),
        system_prompt=system_prompt,
    )

    print("Jarvis online. Type /reset to clear history, /quit to exit.\n")
    while True:
        try:
            user_text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_text:
            continue
        if user_text == "/quit":
            break
        if user_text == "/reset":
            jarvis.conversation.reset()
            print("(history cleared)\n")
            continue

        print("Jarvis: ", end="", flush=True)
        start = time.time()
        first = None
        try:
            for chunk in jarvis.handle(user_text):
                if first is None:
                    first = time.time() - start
                print(chunk, end="", flush=True)
        except Exception as e:
            print(f"\n[error] {e}")
        print(f"\n[first word {first or 0:.1f}s, total {time.time() - start:.1f}s]\n")

if __name__ == "__main__":
    main()