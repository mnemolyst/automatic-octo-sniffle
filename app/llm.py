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


def build_game_messages(guesses: list[tuple[str, str]]) -> list[dict]:
    """Prepend our system prompt that explains the game and add the guesses so far."""
    history = [f"round {i}: {a} - {b}" for i, (a, b) in enumerate(guesses, start=1)]
    if len(history) == 0:
        user_message = {"role": "user", "content": "This is the first turn. Your first word:"}
    else:
        user_message = {"role": "user", "content": '\n'.join(history) + "\nYour word:"}

    return [
        {"role": "system", "content": settings.game_system_prompt},
        user_message
    ]
