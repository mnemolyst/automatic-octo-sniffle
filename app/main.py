"""FastAPI service: auth, rate limiting, streaming, and metrics in front of an LLM."""
import json
import logging
import time
import asyncio
from collections import defaultdict, deque
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field, StringConstraints, AfterValidator, ValidationError
from openai.types.shared_params import ResponseFormatJSONSchema

from app.config import settings
from app.llm import build_messages, build_game_messages, get_client

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

app = FastAPI(title="LLM Service")

# ---------- Metrics (scraped by Prometheus at /metrics) ----------
REQUESTS = Counter("llm_requests_total", "Chat requests", ["status"])
LATENCY = Histogram("llm_request_seconds", "End-to-end request latency")
TTFT = Histogram("llm_time_to_first_token_seconds", "Time to first streamed token")
TOKENS = Counter("llm_tokens_total", "Tokens processed", ["kind"])  # prompt / completion


# ---------- Request schema ----------
class Message(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: str = Field(min_length=1, max_length=20_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=50)
    stream: bool = False
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.15, ge=0, le=2)  # Mistral's suggested default


Word = Annotated[str, StringConstraints(strip_whitespace=True, to_lower=True, pattern=r"^\w+$", max_length=20)]

class ResponseGuess(BaseModel):
    reason: str = Field(max_length=140)
    word: Word


class RequestGuess(BaseModel):
    word: Word


class Turn(BaseModel):
    guess1: RequestGuess
    guess2: RequestGuess


def validate_model(name: str) -> str:
    models = settings.llm_models.split(',')
    models.append("HUMAN")
    if name.strip() in models:
        return name
    else:
        raise ValueError


class TurnRequest(BaseModel):
    player1: Annotated[str, AfterValidator(validate_model)]
    player2: Annotated[str, AfterValidator(validate_model)]
    history: list[Turn] = Field(max_length=100)
    max_tokens: int = Field(default=512, ge=1, le=4096)
    temperature: float = Field(default=0.15, ge=0, le=2)  # Mistral's suggested default


response_format: ResponseFormatJSONSchema = {"type": "json_schema", "json_schema": {"name": "guess", "schema": ResponseGuess.model_json_schema(), "strict": True}}


# ---------- Auth + rate limiting ----------
_hits: dict[str, deque] = defaultdict(deque)


def require_api_key(x_api_key: str = Header(default="")) -> str:
    if x_api_key not in settings.api_keys:
        raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")
    # Sliding 60-second window per key. In-memory = per-process; Redis would be the
    # production upgrade (good talking point in the write-up).
    now = time.monotonic()
    q = _hits[x_api_key]
    while q and now - q[0] > 60:
        q.popleft()
    if len(q) >= settings.rate_limit_per_minute:
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    q.append(now)
    return x_api_key


# ---------- Routes ----------
@app.get("/health")
async def health():
    return {"status": "ok", "model": settings.llm_model,
            "models": [m.strip() for m in settings.llm_models.split(",")]}


@app.get("/metrics")
async def metrics():
    return PlainTextResponse(generate_latest(), media_type=CONTENT_TYPE_LATEST)


async def get_guess(model, messages) -> ResponseGuess | None:
    if model == "HUMAN":
        return None

    client = get_client()
    start = time.perf_counter()
    try:
        resp = await client.chat.completions.create(model=model, messages=messages, response_format=response_format, max_tokens=settings.llm_max_tokens, temperature=settings.llm_temperature)
    except Exception as e:
        REQUESTS.labels("error").inc()
        raise HTTPException(status_code=502, detail=f"Model backend error: {e}")
    resp_content = resp.choices[0].message.content
    log.info("messages=%r", messages)
    log.info("model=%s finish=%s tokens=%s/%s %.2fs reply=%r", model,
             resp.choices[0].finish_reason,
             resp.usage.prompt_tokens if resp.usage else "?",
             resp.usage.completion_tokens if resp.usage else "?",
             time.perf_counter() - start, resp_content)
    if resp_content is None:
        REQUESTS.labels("error").inc()
        raise HTTPException(status_code=502, detail="Model response is None")
    try:
        validated = ResponseGuess.model_validate_json(resp_content)
    except ValidationError as e:
        log.warning("model=%s reply did not validate: %s", model, e)
        REQUESTS.labels("error").inc()
        raise HTTPException(status_code=502, detail=f"Model response did not validate. Errors: {e}")
    LATENCY.observe(time.perf_counter() - start)
    REQUESTS.labels("ok").inc()
    if resp.usage:
        TOKENS.labels("prompt").inc(resp.usage.prompt_tokens)
        TOKENS.labels("completion").inc(resp.usage.completion_tokens)

    return validated


@app.post("/turn")
async def turn(req: TurnRequest, _key: str = Depends(require_api_key)):
    response = {}
    messages = build_game_messages([(m.guess1.word, m.guess2.word) for m in req.history])

    g1, g2 = await asyncio.gather(
        get_guess(req.player1, messages),
        get_guess(req.player2, messages)
    )

    response["player1"] = g1
    response["player2"] = g2

    return response


@app.post("/chat")
async def chat(req: ChatRequest, _key: str = Depends(require_api_key)):
    client = get_client()
    messages = build_messages([m.model_dump() for m in req.messages])
    params = dict(model=settings.llm_model, messages=messages,
                  max_tokens=req.max_tokens, temperature=req.temperature)

    if not req.stream:
        start = time.perf_counter()
        try:
            resp = await client.chat.completions.create(**params)
        except Exception as e:
            REQUESTS.labels("error").inc()
            raise HTTPException(status_code=502, detail=f"Model backend error: {e}")
        LATENCY.observe(time.perf_counter() - start)
        REQUESTS.labels("ok").inc()
        if resp.usage:
            TOKENS.labels("prompt").inc(resp.usage.prompt_tokens)
            TOKENS.labels("completion").inc(resp.usage.completion_tokens)
        return {"content": resp.choices[0].message.content, "model": resp.model,
                "usage": resp.usage.model_dump() if resp.usage else None}

    async def event_stream():
        start = time.perf_counter()
        first = True
        try:
            stream = await client.chat.completions.create(
                **params, stream=True, stream_options={"include_usage": True})
            async for chunk in stream:
                if chunk.usage:
                    TOKENS.labels("prompt").inc(chunk.usage.prompt_tokens)
                    TOKENS.labels("completion").inc(chunk.usage.completion_tokens)
                if chunk.choices and chunk.choices[0].delta.content:
                    if first:
                        TTFT.observe(time.perf_counter() - start)
                        first = False
                    yield f"data: {json.dumps({'content': chunk.choices[0].delta.content})}\n\n"
            yield "data: [DONE]\n\n"
            REQUESTS.labels("ok").inc()
        except Exception as e:
            REQUESTS.labels("error").inc()
            yield f"data: {json.dumps({'error': str(e)})}\n\n"
        finally:
            LATENCY.observe(time.perf_counter() - start)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


# Web UI. Mounted last so it never shadows the API routes.
app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True), name="static")
