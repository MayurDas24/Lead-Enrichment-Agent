"""Build the configured LLM client."""

from lead_agent.config import Settings
from lead_agent.llm.anthropic_client import AnthropicClient
from lead_agent.llm.base import LLMClient
from lead_agent.llm.openai_compatible import OpenAICompatibleClient

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


def create_llm(settings: Settings) -> LLMClient:
    """Raise ValueError with a fixable message when configuration is incomplete."""
    provider, model = settings.llm_provider, settings.model
    price = None
    if settings.llm_input_price is not None and settings.llm_output_price is not None:
        price = (settings.llm_input_price, settings.llm_output_price)
    if provider == "ollama":
        return OpenAICompatibleClient(
            provider, model, "ollama", settings.ollama_base_url, price or (0.0, 0.0)
        )

    keys = {
        "groq": settings.groq_api_key,
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
    }
    secret = keys[provider]
    if secret is None:
        raise ValueError(
            f"{provider.upper()}_API_KEY is not set. Copy .env.example to .env and add it, "
            "or use --no-llm for a crawl-only run."
        )
    if provider == "anthropic":
        return AnthropicClient(model, secret.get_secret_value(), price)
    base_url = GROQ_BASE_URL if provider == "groq" else None
    return OpenAICompatibleClient(provider, model, secret.get_secret_value(), base_url, price)
