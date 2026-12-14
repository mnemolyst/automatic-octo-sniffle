"""All settings come from environment variables"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Model backend (any OpenAI-compatible server) ---
    llm_base_url: str = "http://localhost:11434/v1"
    llm_models: dict[str, str] = {
        "qwen2.5-7b": "https://mnemolyst--mind-meld-vllm-demo-qwenserver-dev.us-east.modal.direct/v1",
        "mistral-7b": "https://mnemolyst--mind-meld-vllm-demo-mistralserver-dev.us-east.modal.direct/v1",
    }
    llm_api_key: str = "dummy"          # Ollama ignores it; vLLM/hosted APIs check it
    llm_timeout_s: float = 120.0
    llm_max_tokens: int = 240
    llm_temperature: float = 0.15

    # --- Our own API ---
    service_api_keys: str = "dev-key"   # comma-separated list of keys clients may use
    rate_limit_per_minute: int = 30
    system_prompt: str = "You are a helpful assistant. Answer concisely."
    game_system_prompt: str = "You are playing a game of word association with another player. Each round consists of both players guessing a word. You will be given the history of all rounds played so far. The game ends in success when both players guess the same word in the same round. Guess a word that connects the two words in the most recent round, and give a reason in one short sentence for your guess. Do not guess any word that appears in the history."

    @property
    def api_keys(self) -> set[str]:
        return {k.strip() for k in self.service_api_keys.split(",") if k.strip()}


settings = Settings()
