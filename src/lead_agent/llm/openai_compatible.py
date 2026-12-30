"""OpenAI, Groq and Ollama, which all speak the Chat Completions protocol."""

import asyncio
import logging
from typing import Any

import openai
from openai.lib._pydantic import to_strict_json_schema
from pydantic import BaseModel

from lead_agent.llm.base import LLMClient, LLMError, RawCompletion

log = logging.getLogger(__name__)


class OpenAICompatibleClient(LLMClient):
    def __init__(
        self,
        provider: str,
        model: str,
        api_key: str,
        base_url: str | None = None,
        price: tuple[float, float] | None = None,
    ) -> None:
        super().__init__(model, price)
        self.provider = provider
        # Free-tier limits are per minute across the whole key. Parallel calls would only take
        # quota from each other until one runs out of retries, so they queue instead.
        self._slots = asyncio.Semaphore(4 if provider == "openai" else 1)
        # The SDK honours Retry-After on 429s, which matters on free-tier token limits.
        self._client = openai.AsyncOpenAI(
            api_key=api_key, base_url=base_url, max_retries=6, timeout=120
        )

    async def _complete(self, system: str, user: str, schema: type[BaseModel]) -> RawCompletion:
        extra: dict[str, Any] = {}
        if "gpt-oss" in self.model:
            extra["reasoning_effort"] = "low"
        try:
            async with self._slots:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema.__name__,
                            "strict": True,
                            "schema": to_strict_json_schema(schema),
                        },
                    },
                    max_completion_tokens=2_500,
                    **extra,
                )
        except openai.BadRequestError as exc:
            # Groq intermittently rejects its own output as invalid JSON, but returns the text.
            # Our validation then either accepts it or names the exact problem for the retry.
            # The error carries no usage, so these tokens cannot be counted.
            body = exc.body if isinstance(exc.body, dict) else {}
            if exc.code == "json_validate_failed" or "Failed to generate JSON" in exc.message:
                text = str(body.get("failed_generation") or "")
                log.debug("provider rejected generation: %s", text)
                return RawCompletion(text, 0, 0, problem=None if text else "no JSON produced")
            raise LLMError(f"{self.provider} HTTP 400: {exc.message[:200]}") from exc
        except openai.APIStatusError as exc:
            raise LLMError(f"{self.provider} HTTP {exc.status_code}: {exc.message[:200]}") from exc
        except openai.APIConnectionError as exc:
            raise LLMError(f"{self.provider} unreachable: {exc}") from exc

        choice = response.choices[0]
        problem = None
        if choice.message.refusal:
            problem = "model refused"
        elif choice.finish_reason != "stop":
            problem = f"finish_reason={choice.finish_reason}"
        usage = response.usage
        return RawCompletion(
            text=choice.message.content or "",
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            problem=problem,
        )

    async def aclose(self) -> None:
        await self._client.close()
