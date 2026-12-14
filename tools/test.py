import asyncio

from openai import AsyncOpenAI
from app.main import ResponseGuess
from app.llm import build_game_messages

client = AsyncOpenAI(base_url="http://localhost:11434/v1", api_key="dummy")
async def main():
    messages = build_game_messages([
        ("meeting", "helicopter"),
        ("flight", "business"),
        ("luxury", "suit")
    ])
    print(messages)
    resp = await client.chat.completions.create(
        #model="qwen2.5:1.5b",
        model="mistral:7b",
        messages=messages,
        max_tokens=100,
        response_format={"type": "json_schema",
                         "json_schema": {"name": "guess", "schema": ResponseGuess.model_json_schema(), "strict": True}},
    )
    print(resp.choices[0].finish_reason)
    print(ResponseGuess.model_validate_json(resp.choices[0].message.content))

asyncio.run(main())
