"""Thin wrapper around the OpenAI client. The only place that talks to the model."""
from functools import lru_cache

from openai import AsyncOpenAI

from app.config import settings


@lru_cache
def get_client() -> AsyncOpenAI:
    return AsyncOpenAI(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        timeout=settings.llm_timeout_s,
    )


def build_messages(user_messages: list[dict]) -> list[dict]:
    """Prepend our system prompt (Mistral recommends always setting one)."""
    return [{"role": "system", "content": settings.system_prompt}, *user_messages]
