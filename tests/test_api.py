"""Unit tests mock the model, so CI never needs a GPU or a running LLM."""
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from app import main
from app.main import app

client = TestClient(app)
HEADERS = {"X-API-Key": "test-key"}
MODELS = {"model-a": "http://a.test/v1", "model-b": "http://b.test/v1"}


@pytest.fixture(autouse=True)
def test_settings():
    """Fixed settings, so results don't depend on the developer's env."""
    main._hits.clear()
    with patch.object(main.settings, "llm_models", MODELS), \
         patch.object(main.settings, "service_api_keys", "test-key"):
        yield


def fake_completion(content):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=3),
    )


def fake_guess(word, reason="because"):
    return fake_completion(json.dumps({"reason": reason, "word": word}))


def mock_client(return_value=None, side_effect=None):
    fake = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=AsyncMock(return_value=return_value, side_effect=side_effect))))
    return patch("app.main.get_client", return_value=fake)


def post_turn(player1="model-a", player2="model-b", history=(), headers=HEADERS):
    body = {
        "player1": player1,
        "player2": player2,
        "history": [{"guess1": {"word": a}, "guess2": {"word": b}} for a, b in history],
    }
    return client.post("/turn", headers=headers, json=body)


def test_health_lists_models():
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["models"] == ["model-a", "model-b"]


def test_rejects_missing_key():
    assert post_turn(headers={}).status_code == 401


def test_two_models_each_return_a_guess():
    replies = {"model-a": fake_guess("Cat"), "model-b": fake_guess("dog")}
    with mock_client(side_effect=lambda **kwargs: replies[kwargs["model"]]) as get_client:
        r = post_turn()
    assert r.status_code == 200
    assert r.json() == {"player1": {"reason": "because", "word": "cat"},
                        "player2": {"reason": "because", "word": "dog"}}
    assert sorted(c.args[0] for c in get_client.call_args_list) == sorted(MODELS.values())


def test_human_player_gets_no_guess():
    with mock_client(fake_guess("dog")) as get_client:
        r = post_turn(player1="HUMAN")
        create = get_client.return_value.chat.completions.create
    assert r.status_code == 200
    assert r.json()["player1"] is None
    assert r.json()["player2"]["word"] == "dog"
    assert create.call_count == 1


def test_prompt_has_system_message_and_history():
    with mock_client(fake_guess("pet")) as get_client:
        post_turn(history=[("cat", "dog")])
        sent = get_client.return_value.chat.completions.create.call_args.kwargs["messages"]
    assert sent[0] == {"role": "system", "content": main.settings.game_system_prompt}
    assert "cat - dog" in sent[1]["content"]


def test_backend_failure_returns_502():
    with mock_client(side_effect=RuntimeError("down")):
        assert post_turn().status_code == 502


@pytest.mark.parametrize("content", [None, "not json", '{"word": "cat"}',
                                     '{"reason": "r", "word": "two words"}'])
def test_bad_model_reply_returns_502(content):
    with mock_client(fake_completion(content)):
        assert post_turn().status_code == 502


def test_rate_limit():
    with mock_client(fake_guess("cat")), \
         patch.object(main.settings, "rate_limit_per_minute", 2):
        codes = [post_turn().status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_rejects_unknown_model():
    with mock_client(fake_guess("cat")):
        assert post_turn(player1="not-a-model").status_code == 422
