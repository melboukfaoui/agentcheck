"""LLM-as-judge: Claude grades an agent's output against a plain-English rubric.

Structured outputs guarantee the verdict comes back as valid JSON, so we never
regex-parse "PASS"/"FAIL" out of free text.
"""

from __future__ import annotations

import threading

from pydantic import BaseModel

JUDGE_SYSTEM = """You are a strict evaluator for an AI agent's responses.
You get the user's request, the agent's final reply, and a rubric.
Decide whether the reply satisfies the rubric. Judge only what the rubric asks about.
If the rubric is ambiguous, prefer failing over passing. Keep the reason to one sentence."""


class Verdict(BaseModel):
    reason: str
    passed: bool


class ClaudeJudge:
    """Thread-safe judge with an in-memory cache, so repeated trials don't pay twice
    for byte-identical outputs."""

    def __init__(self, model: str = "claude-opus-5-5") -> None:
        import anthropic  # optional dependency, imported lazily

        self.model = model
        self.client = anthropic.Anthropic()
        self._cache: dict[tuple[str, str, str], tuple[bool, str]] = {}
        self._lock = threading.Lock()

    def __call__(self, *, task: str, output: str, rubric: str) -> tuple[bool, str]:
        key = (task, output, rubric)
        with self._lock:
            if key in self._cache:
                return self._cache[key]

        prompt = (
            f"<request>\n{task}\n</request>\n\n"
            f"<agent_reply>\n{output}\n</agent_reply>\n\n"
            f"<rubric>\n{rubric}\n</rubric>"
        )
        response = self.client.beta.messages.parse(
            model=self.model,
            max_tokens=4000,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": prompt}],
            output_format=Verdict,
            # If a safety classifier declines, retry on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal" or response.parsed_output is None:
            result = (False, f"judge returned no verdict (stop_reason={response.stop_reason})")
        else:
            result = (response.parsed_output.passed, response.parsed_output.reason)

        with self._lock:
            self._cache[key] = result
        return result
