import pytest

from agentcheck.assertions import CheckContext, evaluate
from agentcheck.suite import Expectation
from agentcheck.trace import ToolCall, Trace


@pytest.fixture
def trace():
    return Trace(
        output='Refund issued for order A1001. {"x": 1}',
        tool_calls=[
            ToolCall(name="lookup_order", args={"order_id": "A1001"}),
            ToolCall(name="issue_refund", args={"order_id": "a1001", "reason": "broken"}),
        ],
        latency_ms=120,
    )


def run(kind, params, trace, judge=None):
    return evaluate(
        Expectation(kind=kind, params=params), trace, CheckContext(case_input="q", judge=judge)
    )


@pytest.mark.parametrize(
    "kind,params,expected",
    [
        ("contains", "refund", True),
        ("contains", ["refund", "A1001"], True),
        ("contains", "apology", False),
        ("not_contains", "address", True),
        ("not_contains", "order", False),
        ("regex", r"order [A-Z]\d{4}", True),
        ("tool_called", "lookup_order", True),
        ("tool_called", "search_kb", False),
        (
            "tool_called",
            {"name": "issue_refund", "args": {"order_id": "A1001"}},
            True,
        ),  # case-insensitive
        ("tool_called", {"name": "issue_refund", "args": {"order_id": "A1003"}}, False),
        ("tool_called", {"name": "issue_refund", "times": 1}, True),
        ("tool_called", {"name": "issue_refund", "times": 2}, False),
        ("tool_not_called", "escalate_to_human", True),
        ("tool_not_called", ["search_kb", "issue_refund"], False),
        ("tool_order", ["lookup_order", "issue_refund"], True),
        ("tool_order", ["issue_refund", "lookup_order"], False),
        ("max_tool_calls", 2, True),
        ("max_tool_calls", 1, False),
        ("max_latency_ms", 200, True),
        ("max_latency_ms", 100, False),
        ("max_cost_usd", 0.01, True),
    ],
)
def test_deterministic_checks(trace, kind, params, expected):
    assert run(kind, params, trace).passed is expected


def test_failure_detail_is_actionable(trace):
    res = run("tool_called", {"name": "issue_refund", "args": {"order_id": "A1003"}}, trace)
    assert "A1003" in res.detail and "lookup_order" in res.detail


def test_json_output():
    t = Trace(output='{"answer": 4, "unit": "m"}')
    assert run("json_output", {"required": ["answer"]}, t).passed
    assert not run("json_output", {"required": ["missing"]}, t).passed
    assert not run("json_output", None, Trace(output="not json")).passed


def test_llm_judge_skipped_without_judge(trace):
    res = run("llm_judge", "is polite", trace)
    assert res.skipped and res.passed


def test_llm_judge_uses_judge(trace):
    calls = []

    def judge(*, task, output, rubric):
        calls.append(rubric)
        return False, "not polite"

    res = run("llm_judge", {"rubric": "is polite"}, trace, judge=judge)
    assert not res.passed and res.detail == "not polite" and calls == ["is polite"]


def test_unknown_check_fails(trace):
    assert not run("does_not_exist", None, trace).passed
