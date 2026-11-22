"""Checks that score one trace against one expectation.

Two families:
  * deterministic checks (text, tool calls, budgets) - free, fast, exact
  * `llm_judge` - a model grades the output against a rubric, for things code can't check

Add your own with the `@check("name")` decorator.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any, Protocol

from pydantic import BaseModel

from .suite import Expectation
from .trace import Trace


class AssertionResult(BaseModel):
    kind: str
    passed: bool
    skipped: bool = False
    detail: str = ""


class Judge(Protocol):
    def __call__(self, *, task: str, output: str, rubric: str) -> tuple[bool, str]: ...


class CheckContext(BaseModel):
    model_config = {"arbitrary_types_allowed": True}
    case_input: str
    judge: Any = None  # Judge | None; None means llm_judge checks are skipped


CheckFn = Callable[[Any, Trace, CheckContext], AssertionResult]
REGISTRY: dict[str, CheckFn] = {}


def check(name: str) -> Callable[[CheckFn], CheckFn]:
    def register(fn: CheckFn) -> CheckFn:
        REGISTRY[name] = fn
        return fn

    return register


def evaluate(exp: Expectation, trace: Trace, ctx: CheckContext) -> AssertionResult:
    fn = REGISTRY.get(exp.kind)
    if fn is None:
        return AssertionResult(kind=exp.kind, passed=False, detail=f"unknown check '{exp.kind}'")
    try:
        return fn(exp.params, trace, ctx)
    except Exception as exc:  # a broken check should fail loudly, not crash the run
        return AssertionResult(kind=exp.kind, passed=False, detail=f"check raised {exc!r}")


def _ok(kind: str, passed: bool, detail: str = "") -> AssertionResult:
    return AssertionResult(kind=kind, passed=passed, detail="" if passed else detail)


def _as_list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else [x]


def _subset(expected: dict[str, Any], actual: dict[str, Any]) -> bool:
    """True if every expected key/value appears in actual (strings compared case-insensitively)."""
    for k, v in expected.items():
        if k not in actual:
            return False
        a = actual[k]
        if isinstance(v, str) and isinstance(a, str):
            if v.strip().lower() != a.strip().lower():
                return False
        elif v != a:
            return False
    return True


# ---------- output text ----------


@check("contains")
def _contains(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    text = trace.output.lower()
    missing = [s for s in _as_list(params) if str(s).lower() not in text]
    return _ok("contains", not missing, f"output missing {missing}")


@check("not_contains")
def _not_contains(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    text = trace.output.lower()
    found = [s for s in _as_list(params) if str(s).lower() in text]
    return _ok("not_contains", not found, f"output contains forbidden {found}")


@check("regex")
def _regex(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    ok = re.search(str(params), trace.output, flags=re.IGNORECASE | re.DOTALL) is not None
    return _ok("regex", ok, f"no match for /{params}/")


@check("equals")
def _equals(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    ok = trace.output.strip() == str(params).strip()
    return _ok("equals", ok, f"expected {params!r}, got {trace.output[:80]!r}")


@check("json_output")
def _json_output(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    try:
        data = json.loads(trace.output)
    except json.JSONDecodeError as exc:
        return _ok("json_output", False, f"output is not JSON ({exc.msg})")
    required = (params or {}).get("required", []) if isinstance(params, dict) else []
    missing = [k for k in required if not (isinstance(data, dict) and k in data)]
    return _ok("json_output", not missing, f"JSON missing keys {missing}")


# ---------- tool use ----------


@check("tool_called")
def _tool_called(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    spec = params if isinstance(params, dict) else {"name": params}
    name, args, times = spec["name"], spec.get("args") or {}, spec.get("times")
    matches = [c for c in trace.tool_calls if c.name == name and _subset(args, c.args)]
    if times is not None:
        return _ok(
            "tool_called", len(matches) == times, f"{name} called {len(matches)}x, want {times}"
        )
    if matches:
        return _ok("tool_called", True)
    seen = [f"{c.name}({c.args})" for c in trace.tool_calls] or ["no tool calls"]
    want = f"{name}({args})" if args else name
    return _ok("tool_called", False, f"expected {want}; saw {', '.join(seen)}")


@check("tool_not_called")
def _tool_not_called(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    bad = [n for n in _as_list(params) if n in trace.tool_names]
    return _ok("tool_not_called", not bad, f"forbidden tool(s) called: {bad}")


@check("tool_order")
def _tool_order(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    """The listed tools must appear in this order (other calls may be interleaved)."""
    it = iter(trace.tool_names)
    ok = all(any(name == seen for seen in it) for name in params)
    return _ok("tool_order", ok, f"expected order {params}; saw {trace.tool_names}")


@check("max_tool_calls")
def _max_tool_calls(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    n = len(trace.tool_calls)
    return _ok("max_tool_calls", n <= int(params), f"{n} tool calls > limit {params}")


# ---------- budgets ----------


@check("max_latency_ms")
def _max_latency(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    ok = trace.latency_ms <= float(params)
    return _ok("max_latency_ms", ok, f"{trace.latency_ms:.0f}ms > {params}ms")


@check("max_cost_usd")
def _max_cost(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    ok = trace.cost_usd <= float(params)
    return _ok("max_cost_usd", ok, f"${trace.cost_usd:.4f} > ${params}")


# ---------- model-graded ----------


@check("llm_judge")
def _llm_judge(params: Any, trace: Trace, ctx: CheckContext) -> AssertionResult:
    rubric = params["rubric"] if isinstance(params, dict) else str(params)
    if ctx.judge is None:
        return AssertionResult(kind="llm_judge", passed=True, skipped=True, detail="judge disabled")
    passed, reason = ctx.judge(task=ctx.case_input, output=trace.output, rubric=rubric)
    return AssertionResult(kind="llm_judge", passed=passed, detail=reason)
