"""Claude via the official Anthropic SDK and native structured outputs."""

import anthropic
from pydantic import BaseModel

from lead_agent.llm.base import LLMClient, LLMError, RawCompletion


class AnthropicClient(LLMClient):
    provider = "anthropic"

    def __init__(
        self, model: str, api_key: str | None, price: tuple[float, float] | None = None
    ) -> None:
        super().__init__(model, price)
        # api_key=None lets the SDK resolve credentials from the environment.
        self._client = anthropic.AsyncAnthropic(api_key=api_key, max_retries=4, timeout=120)

    async def _complete(self, system: str, user: str, schema: type[BaseModel]) -> RawCompletion:
        try:
            response = await self._client.messages.create(
                model=self.model,
                max_tokens=8_000,
                system=system,
                messages=[{"role": "user", "content": user}],
                output_config={
                    "effort": "low",
                    "format": {
                        "type": "json_schema",
                        "schema": anthropic.transform_schema(schema),
                    },
                },
            )
        except anthropic.APIStatusError as exc:
            raise LLMError(f"anthropic HTTP {exc.status_code}: {exc.message[:200]}") from exc
        except anthropic.APIConnectionError as exc:
            raise LLMError(f"anthropic unreachable: {exc}") from exc

        text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
        stop = response.stop_reason
        return RawCompletion(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            problem=None if stop == "end_turn" else f"stop_reason={stop}",
        )

    async def aclose(self) -> None:
        await self._client.close()
