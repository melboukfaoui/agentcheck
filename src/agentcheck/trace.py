"""What an agent did during one run: tool calls, token usage, and final output.

Agents receive a `Tracer` and report into it. The runner turns it into a `Trace`
(a plain, serializable record) and adds timing.
"""

from __future__ import annotations

import time
from typing import Any

from pydantic import BaseModel, Field

# USD per 1M tokens (input, output). Unknown models cost 0 so the harness never crashes.
PRICING: dict[str, tuple[float, float]] = {
    "claude-fable-5-2": (8.00, 40.00),
    "claude-opus-5-5": (4.00, 20.00),
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
}


class ToolCall(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    output: Any = None
    error: str | None = None
    latency_ms: float = 0.0


class Usage(BaseModel):
    model: str | None = None
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def cost_usd(self) -> float:
        price_in, price_out = PRICING.get(self.model or "", (0.0, 0.0))
        return (self.input_tokens * price_in + self.output_tokens * price_out) / 1_000_000


class Trace(BaseModel):
    output: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: list[Usage] = Field(default_factory=list)
    latency_ms: float = 0.0
    error: str | None = None

    @property
    def cost_usd(self) -> float:
        return sum(u.cost_usd for u in self.usage)

    @property
    def tool_names(self) -> list[str]:
        return [c.name for c in self.tool_calls]


class Tracer:
    """Handed to the agent under test. The agent calls these methods as it works."""

    def __init__(self, trial: int = 0, seed: int = 0) -> None:
        self.trial = trial
        self.seed = seed
        self._trace = Trace()

    def tool_call(
        self,
        name: str,
        args: dict[str, Any] | None = None,
        output: Any = None,
        error: str | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        self._trace.tool_calls.append(
            ToolCall(name=name, args=args or {}, output=output, error=error, latency_ms=latency_ms)
        )

    def run_tool(self, name: str, fn: Any, args: dict[str, Any]) -> Any:
        """Execute `fn(**args)`, record it, and return the output (or an error string)."""
        start = time.perf_counter()
        try:
            out = fn(**args)
            err = None
        except Exception as exc:  # tool failures are data, not crashes
            out, err = f"error: {exc}", f"{type(exc).__name__}: {exc}"
        self.tool_call(name, args, out, err, (time.perf_counter() - start) * 1000)
        return out

    def usage(self, model: str | None, input_tokens: int, output_tokens: int) -> None:
        self._trace.usage.append(
            Usage(model=model, input_tokens=input_tokens, output_tokens=output_tokens)
        )

    def finish(self, output: str, latency_ms: float, error: str | None = None) -> Trace:
        self._trace.output = output
        self._trace.latency_ms = latency_ms
        self._trace.error = error
        return self._trace
