"""All settings come from environment variables"""
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # --- Model backend (any OpenAI-compatible server) ---
    llm_base_url: str = "http://localhost:11434/v1"
    llm_model: str = "mistral:7b"
    llm_api_key: str = "dummy"          # Ollama ignores it; vLLM/hosted APIs check it
    llm_timeout_s: float = 120.0

    # --- Our own API ---
    service_api_keys: str = "dev-key"   # comma-separated list of keys clients may use
    rate_limit_per_minute: int = 30
    system_prompt: str = "You are a helpful assistant. Answer concisely."

    @property
    def api_keys(self) -> set[str]:
        return {k.strip() for k in self.service_api_keys.split(",") if k.strip()}


settings = Settings()
