"""Runtime settings, loaded from the environment or a local .env file."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

Provider = Literal["groq", "openai", "anthropic", "ollama"]

DEFAULT_MODELS: dict[str, str] = {
    "groq": "openai/gpt-oss-120b",
    "anthropic": "claude-opus-5-6",
    "ollama": "qwen3:8b",
}

# Estimated input tokens of page content per extraction call. Groq's free tier
# allows roughly 8K tokens per minute and Ollama defaults to a small context window.
DEFAULT_CONTEXT_TOKENS: dict[str, int] = {
    "groq": 4_000,
    "ollama": 4_000,
    "openai": 16_000,
    "anthropic": 16_000,
}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_ignore_empty=True, extra="ignore")

    llm_provider: Provider = "groq"
    llm_model: str | None = None
    groq_api_key: SecretStr | None = None
    openai_api_key: SecretStr | None = None
    anthropic_api_key: SecretStr | None = None
    ollama_base_url: str = "http://localhost:11434/v1"
    llm_input_price: float | None = Field(default=None, ge=0)
    llm_output_price: float | None = Field(default=None, ge=0)

    tavily_api_key: SecretStr | None = None
    serpapi_api_key: SecretStr | None = None

    max_pages: int = Field(default=8, ge=1, le=30)
    max_rounds: int = Field(default=2, ge=1, le=5)
    pages_per_round: int = Field(default=4, ge=1, le=10)
    concurrency: int = Field(default=2, ge=1, le=10)
    page_timeout_s: float = Field(default=25, gt=0)
    domain_timeout_s: float = Field(default=300, gt=0)
    context_tokens: int | None = Field(default=None, ge=500)

    @property
    def model(self) -> str:
        model = self.llm_model or DEFAULT_MODELS.get(self.llm_provider)
        if not model:
            raise ValueError(f"Set LLM_MODEL when LLM_PROVIDER={self.llm_provider}")
        return model

    @property
    def context_budget(self) -> int:
        return self.context_tokens or DEFAULT_CONTEXT_TOKENS[self.llm_provider]
