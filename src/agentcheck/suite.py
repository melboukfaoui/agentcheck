"""Loading eval suites from YAML.

A suite is a list of cases. Each case has an input and a list of expectations:

    cases:
      - id: refund-broken-item
        input: "Order A1001 arrived broken, I want a refund."
        expect:
          - tool_called: {name: lookup_order, args: {order_id: A1001}}
          - tool_order: [lookup_order, issue_refund]
          - contains: refund
          - llm_judge: "Confirms the refund and apologises."
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator


class Expectation(BaseModel):
    kind: str
    params: Any = None


class Case(BaseModel):
    id: str
    input: str
    tags: list[str] = Field(default_factory=list)
    expect: list[Expectation] = Field(default_factory=list)

    @field_validator("expect", mode="before")
    @classmethod
    def _parse_expect(cls, raw: Any) -> list[dict[str, Any]]:
        out = []
        for item in raw or []:
            if isinstance(item, dict) and "kind" in item:
                out.append(item)
            elif isinstance(item, dict) and len(item) == 1:
                ((kind, params),) = item.items()
                out.append({"kind": kind, "params": params})
            else:
                raise ValueError(f"each expectation must be a single-key mapping, got {item!r}")
        return out


class Suite(BaseModel):
    name: str
    description: str = ""
    agent: str | None = None  # "module:function", can be overridden on the CLI
    trials: int = 3
    cases: list[Case]

    @field_validator("cases")
    @classmethod
    def _unique_ids(cls, cases: list[Case]) -> list[Case]:
        seen: set[str] = set()
        for c in cases:
            if c.id in seen:
                raise ValueError(f"duplicate case id: {c.id}")
            seen.add(c.id)
        return cases


def load_suite(path: str | Path) -> Suite:
    data = yaml.safe_load(Path(path).read_text())
    return Suite.model_validate(data)
