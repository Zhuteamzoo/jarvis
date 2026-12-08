from llm.base import LLMAdapter


def create_llm(config: dict) -> LLMAdapter:
    """Build whichever adapter config.yaml asks for."""
    provider = config["llm"]["provider"]
    if provider == "gemini":
        from llm.gemini_adapter import GeminiAdapter
        return GeminiAdapter(
            model=config["llm"]["gemini"]["model"],
            fallback_model=config["llm"]["gemini"].get("fallback_model"),
)
    raise ValueError(f"Unknown LLM provider: {provider}")