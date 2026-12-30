"""Provider-neutral interface for structured LLM calls, with usage accounting."""

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TypeVar

from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

# USD per 1M tokens (input, output). Checked 2026-12-30. Set LLM_INPUT_PRICE and
# LLM_OUTPUT_PRICE for other models; an unknown price is reported as null, never as 0.
PRICES: dict[str, tuple[float, float]] = {
    "openai/gpt-oss-120b": (0.33, 0.71),
    "openai/gpt-oss-20b": (0.17, 0.36),
    "claude-opus-5-6": (4.00, 20.00),
    "claude-sonnet-5-6": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class LLMError(Exception):
    """The provider failed or returned output that does not satisfy the schema."""


@dataclass
class RawCompletion:
    text: str
    input_tokens: int
    output_tokens: int
    problem: str | None = None  # truncation, refusal, ...


@dataclass
class UsageTracker:
    """Accumulates real token counts for one domain, including failed attempts."""

    calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def add(self, completion: RawCompletion) -> None:
        self.calls += 1
        self.input_tokens += completion.input_tokens
        self.output_tokens += completion.output_tokens


class LLMClient(ABC):
    provider: str
    model: str

    def __init__(self, model: str, price: tuple[float, float] | None = None) -> None:
        self.model = model
        self.price = price or PRICES.get(model)

    @abstractmethod
    async def _complete(self, system: str, user: str, schema: type[BaseModel]) -> RawCompletion:
        """Make one schema-constrained call. Raise LLMError on provider failure."""

    async def aclose(self) -> None:  # noqa: B027 - optional hook
        """Release network resources."""

    def cost(self, usage: UsageTracker) -> float | None:
        if self.price is None:
            return None
        total = usage.input_tokens * self.price[0] + usage.output_tokens * self.price[1]
        return round(total / 1_000_000, 6)

    async def structured(
        self, system: str, user: str, schema: type[T], usage: UsageTracker, attempts: int = 3
    ) -> T:
        """Return a validated `schema` instance, feeding the problem back on each retry."""
        prompt, problem = user, ""
        for attempt in range(attempts):
            completion = await self._complete(system, prompt, schema)
            usage.add(completion)
            if completion.problem:
                problem = completion.problem
            else:
                try:
                    return schema.model_validate_json(completion.text)
                except ValidationError as exc:
                    first = exc.errors()[0]
                    where = ".".join(str(part) for part in first["loc"]) or "document"
                    problem = f"{exc.error_count()} schema errors; {where}: {first['msg']}"
            log.warning("%s attempt %d unusable: %s", schema.__name__, attempt + 1, problem)
            prompt = f"{user}\n\nYour previous answer was rejected ({problem}). Return valid JSON."
        raise LLMError(f"no valid {schema.__name__} after {attempts} attempts: {problem}")
